"""Public actions shared by the desktop and integration tests."""
import json
import threading
import time
from pathlib import Path

from . import __version__, data, ml, pipeline, queue
from .conversation import chat_action, rate
from .library import Library
from .monitor import Monitor, sensor_history
from .modules import BY_KEY
from .myai import read_external
from .paths import PROJECT, local_path, record_path
from .planning import check_prompt, check_sources, create_model, number
from .preferences import UI_DEFAULTS, interface
from .reports import history, report
from .redaction import diagnostic_text
from .store import DEFAULTS, new_id, row, setting, title


def library(store):
    with store.connection() as db:
        items = [row(r) for r in db.execute("SELECT * FROM items ORDER BY favorite DESC,updated DESC")]
        for item in items:
            item["path"] = str(store.root / record_path(item["kind"], item["path"]))
        jobs = []
        # The dashboard polls on every active run. Editor changes and image input
        # can span megabytes. Keep them on disk unless the job is opened explicitly.
        for r in db.execute("""SELECT id,kind,name,created,updated,started,ended,status,device,command,
                    stage,progress,error,latest,priority,after,run_at,pid,birth,attempt,favorite,tags,notes,
                    CASE WHEN kind IN ('vision_import','vision_predict','imaging_import','imaging_generate','imaging_encoder_import')
                       THEN json_remove(params,'$.paths','$.annotations','$.changes','$.source','$.mask','$.path')
                       ELSE params END AS params,
                    CASE WHEN kind='vision_predict' THEN json_remove(result,'$.predictions','$.metrics')
                       ELSE result END AS result
                    FROM jobs ORDER BY created DESC"""):
            if r["kind"] == "compare_logits":
                r = {**r, "result": "{}"}
            jobs.append(row(r))
        ratings = dict(db.execute("SELECT id,score FROM ratings"))
        guided = pipeline.guided_jobs(db)
        for job in jobs:
            if job["kind"] == "train" and job["id"] in guided:
                job["guided"] = guided[job["id"]]
            if job["kind"] in ("arena", "distill_compare"):
                for answer in job["result"].get("answers", []):
                    answer["score"] = ratings.get(answer["id"])
        return dict(items=items, jobs=jobs, settings=DEFAULTS | setting(db, "preferences", {}),
                    interface=UI_DEFAULTS | setting(db, "interface", {}),
                    chats=[row(r) for r in db.execute("SELECT * FROM chats ORDER BY updated DESC")],
                    activity=[dict(time=r["time"], text=diagnostic_text(r["text"]))
                              for r in db.execute("SELECT * FROM activity ORDER BY rowid DESC LIMIT 150")],
                    queue_paused=setting(db, "queue_paused", False), root=str(store.root), version=__version__)


def desktop_path(p):
    """Validate all ancestors, volume type and final object before an OS file dialog action."""
    if set(p) != {"path", "mode"} or p["mode"] not in ("reveal", "save"):
        raise ValueError("Недопустимая операция с файлом.")
    save = p["mode"] == "save"
    path = local_path(p["path"], exists=not save)
    if save:
        if (path.suffix.lower() not in {".txt", ".json", ".jsonl", ".csv", ".md"}
                or not path.parent.is_dir() or path.is_dir()):
            raise ValueError("Выберите локальный текстовый файл.")
    if path.is_file() and path.lstat().st_nlink != 1:
        raise ValueError("Выберите файл без дополнительных жёстких ссылок.")
    return {"path": str(path), "exists": path.exists()}


def collection(store, kind, p):
    if kind == "recipe":
        meta = {"sources": check_sources(store, p["sources"]),
                "seed": number(p.get("seed", 42), 0, 2**53-1, "Seed", integer=True)}
    else:
        if not isinstance(p.get("cases"), list) or not 1 <= len(p["cases"]) <= 500:
            raise ValueError("Укажите от 1 до 500 проверочных вопросов.")
        cases = []
        for case in p["cases"]:
            expected = case.get("expected")
            if expected is not None and not isinstance(expected, str):
                raise ValueError("Ожидаемый ответ должен быть строкой.")
            cases.append(dict(prompt=check_prompt(case["prompt"]), expected=expected,
                              category=title(case.get("category") or "Общее")))
        meta = {"cases": cases}
    name = title(p["name"])
    key = new_id()
    folder = store.directory(kind, key)
    folder.mkdir()
    (folder / (kind + ".json")).write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    store.register(kind, name, folder, meta, key=key)
    return store.item(key)


class Studio:
    def __init__(self, store, *, session=None, initial=None):
        self.store = store.initialize()
        self.library = Library(store, session, initial)
        pipeline.initialize(store)
        self.dispatcher = queue.Dispatcher(store)
        self.monitor = Monitor()
        self.external = None
        self.stop = threading.Event()
        self.last_seen = time.monotonic()
        self.detach = False
        self.health = None
        self.refresh()

    def refresh(self):
        self.external = read_external()
        with self.store.connection() as db:
            leases = db.execute("""SELECT pid,birth FROM jobs WHERE status='running'
                                  AND pid IS NOT NULL AND birth IS NOT NULL""").fetchall()
        self.monitor.sample(self.external, self.store.settings(), leases=leases)
        self.monitor.persist(self.store)

    def tick(self):
        if self.library.active:
            return
        with self.library.access():
            if time.time() - self.monitor.current["time"] >= 2:
                self.refresh()
            self.dispatcher.tick(self.monitor.current, self.external)
            pipeline.tick(self)

    def release(self):
        if self.library.active:
            return
        with self.store.connection(write=True) as db:
            for job in db.execute("SELECT id,kind FROM jobs WHERE status='running' AND command IN ('run','save')").fetchall():
                command = 'pause' if job["kind"] in queue.PAUSABLE else 'stop'
                db.execute("UPDATE jobs SET command=?,updated=? WHERE id=?", (command, time.time(), job["id"]))
        self.dispatcher.recover()

    def busy(self, *, running_only=False):
        if self.library.active:
            return True
        with self.store.connection() as db:
            if db.execute("SELECT 1 FROM jobs WHERE status='running' LIMIT 1").fetchone():
                return True
            if running_only or setting(db, "queue_paused", False):
                return False
            if pipeline.busy(self.store):
                return True
            return bool(db.execute("""SELECT 1 FROM jobs WHERE
                (status='queued' AND NOT EXISTS (SELECT 1 FROM jobs AS child JOIN json_each(jobs.after) part
                ON child.id=part.value WHERE child.status IN ('stopped','failed','interrupted','paused')))
                LIMIT 1""").fetchone())

    def call(self, action, p):
        if not isinstance(p, dict):
            raise ValueError("Ожидался объект параметров.")
        self.last_seen = time.monotonic()
        self.detach = action == "detach"
        if action == "detach":
            return {"busy": self.busy()}
        if action.startswith("storage_"):
            return self.library.command(self, action, p)
        if action == "device_probe":
            from .device_probe import probe
            with self.library.access(exclusive=True):
                return probe(self, p)
        if action in ("state", "hardware", "job", "history", "energy", "search", "local_models", "source_info"):
            return self.dispatch(action, p)
        with self.library.access():
            return self.dispatch(action, p)

    def dispatch(self, action, p):
        store, hw = self.store, self.monitor.current
        prefix, separator, _ = action.partition("_")
        if separator and prefix in BY_KEY:
            return BY_KEY[prefix].backend.action(self, action, p)
        if action == "interface":
            return interface(store, p)
        if action == "desktop_path":
            return desktop_path(p)
        if action in ("runtime_info", "runtime_install"):
            from . import optional_runtime
            return optional_runtime.describe() if action == "runtime_info" else optional_runtime.install(store, p)
        if action == "demo_info":
            lang = "en" if p.get("language") == "en" else "ru"
            path = PROJECT / "examples" / f"routes-{lang}.jsonl"
            with path.open(encoding="utf-8") as f:
                return dict(path=str(path), name="Parcel routing" if lang=="en" else "Сортировка посылок",
                            count=sum(1 for line in f if line.strip()), language=lang)
        if action.startswith("pipeline_"):
            return pipeline.action(self, action, p)
        if action.startswith(("teacher_", "distill_")):
            from .distill import action as distill_action
            return distill_action(self, action, p)
        if action == "state":
            state = library(store)
            if self.health:
                state["activity"].insert(0, {"time": time.time(), "text": self.health})
            return {**state, "hardware": hw, "external": self.external}
        if action in ("settings", "environment", "energy"):
            from . import preferences
            if action == "settings":
                return preferences.save(store, p)
            return preferences.energy(store) if action == "energy" else preferences.diagnostic(store)
        if action == "hardware":
            seconds = number(p.get("seconds", 3600), 1, 86400, "Диапазон истории")
            with store.connection() as db:
                return {"current": hw, "history": sensor_history(db, time.time() - seconds)}
        if action == "update":
            return store.annotate(p)
        if action == "job":
            return store.job(p["id"])
        if action == "submit":
            return queue.submit(store, p, hw, self.external)
        if action == "control":
            return queue.control(store, p["id"], p["action"], hw, self.external)
        if action == "schedule":
            return queue.schedule(store, p)
        if action == "queue":
            return queue.pause_queue(store, p["paused"])
        if action == "history":
            return history(store, p["id"], p.get("limit", 1200))
        if action == "report":
            return report(store, p["id"], p["format"], p.get("lang"))
        if action == "rate":
            return rate(store, p)
        if action == "presets":
            return ml.presets(p.get("vocab_size", 16384))
        if action == "language_profile":
            from .text_profiles import recommend
            return recommend(store, hw, self.external, p)
        if action == "estimate":
            return ml.estimate(p["config"], p.get("train", {}))
        if action == "local_models":
            from .local import Endpoint
            return {"models": Endpoint(p["endpoint"], "").models()}
        if action == "link_gguf":
            from .gguf import link_gguf
            return link_gguf(store, p)
        if action == "create_model":
            return create_model(store, p)
        if action in ("recipe", "suite"):
            return collection(store, action, p)
        if action == "preview":
            paths = p["paths"]
            if not isinstance(paths, list) or not 1 <= len(paths) <= 2048:
                raise ValueError("Выберите до 2048 файлов или каталогов.")
            return data.preview([local_path(path) for path in paths], p.get("options", {}))
        if action == "documents":
            return data.documents(store.path_for(p["dataset"], "dataset"), p.get("query", ""),
                                  p.get("offset", 0), p.get("limit", 40), p.get("filters"))
        if action == "inspect_document":
            return data.inspect_document(store.path_for(p["dataset"], "dataset"), p["id"],
                                         store.path_for(p["tokenizer"], "tokenizer"))
        if action == "inspect_tokenizer":
            return data.inspect_tokenizer(store.path_for(p["tokenizer"], "tokenizer"), p["text"])
        if action == "retrieve":
            return data.retrieve(store.path_for(p["knowledge"], "knowledge"), p["query"], p.get("options", {}))
        if action == "search":
            options = p.get("options", {})
            if options.get("intelligent"):
                from .local import configured_endpoint
                return data.search(p["query"], options, configured_endpoint(store).complete)
            return data.search(p["query"], options)
        if action == "source_info":
            return data.source_info(p["source"])
        if action == "chat" or action.startswith("chat_"):
            return chat_action(store, action, p)
        raise ValueError("Неизвестное действие.")
