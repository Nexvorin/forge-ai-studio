"""Persistent queue. A worker owns one leased row. No process is killed on disconnect."""
import os
import subprocess
import sys
import time

import psutil

from .paths import CACHE, PROJECT, identifier
from .monitor import temperature_limit
from .modules import MODULE_INFER, MODULE_TRAIN
from .redaction import diagnostic_text
from .planning import DISTILL, INFERENCE, TRAIN, card_for, device_guard, number, prepare_job
from .store import dump, get, log, new_id, row, set_setting, setting, title

PAUSABLE = MODULE_TRAIN | {"train", "prepare", "revise", "train_tokenizer", "build_index", "download", "export_dataset",
            "synthesize", "distill_generate", "distill_judge", "distill_pack", "distill_eval", "distill_compare"}
FINISHED = {"completed": "Завершено", "paused": "На паузе", "stopped": "Остановлено",
            "failed": "Ошибка", "interrupted": "Прервано"}


def scheduling(db, data, current=None):
    previous = current or {}
    priority = number(data.get("priority", previous.get("priority", 0)), -10, 10, "Приоритет", integer=True)
    when = data.get("run_at", previous.get("run_at"))
    if when is not None:
        number(when, 0, 32_503_680_000, "Дата старта")
    after = data.get("after", previous.get("after", []))
    if not isinstance(after, list) or len(after) > 64:
        raise ValueError("Укажите до 64 зависимостей.")
    stack = list(after)
    seen = set()
    while stack:
        key = identifier(stack.pop())
        if key == previous.get("id"):
            raise ValueError("В зависимостях образовался цикл.")
        if key not in seen:
            seen.add(key)
            stack.extend(get(db, "jobs", key)["after"])
    return priority, when, list(dict.fromkeys(after))


def check_conflicts(db, params):
    study = params.get("study") or params.get("distill_id")
    if study and db.execute("""SELECT 1 FROM jobs WHERE status IN ('running','queued') AND
                              (json_extract(params,'$.study')=? OR json_extract(params,'$.distill_id')=?)""",
                            (study, study)).fetchone():
        raise ValueError("В этом эксперименте уже запущена задача.")
    if params.get("chat") and db.execute(
        """SELECT 1 FROM jobs WHERE kind='generate' AND status IN ('running','queued')
           AND json_extract(params,'$.chat')=?""", (params["chat"],)
    ).fetchone():
        raise ValueError("Для этого чата уже создаётся ответ.")


PYTORCH_JOBS = TRAIN | INFERENCE | MODULE_TRAIN | MODULE_INFER | {"distill_cache", "distill_eval", "distill_compare"}


def guard_resume(job, hardware, external, settings):
    device_guard(job["device"], hardware, external, settings, pytorch=job["kind"] in PYTORCH_JOBS)
    if job["device"] == "cpu":
        return
    limits = job["params"].get("limits", {})
    card = card_for(job["device"], hardware)
    bound = temperature_limit(card, limits)
    if bound and job["result"].get("temperature_pause"):
        restart = bound - limits.get("hysteresis", settings["hysteresis"])
        if card["temp"] > restart:
            raise ValueError(f"Дождитесь охлаждения видеокарты до {restart:g} °C.")
    if bound and card["temp"] >= bound:
        raise ValueError("Температура достигла ограничения этой задачи.")
    if limits.get("energy_kwh") and card.get("power") is None:
        raise ValueError("Недоступен датчик мощности для контроля лимита энергии.")


def submit(store, data, hardware, external, *, key=None):
    kind = data["kind"]
    name = title(data["name"])
    params, device = prepare_job(store, kind, data.get("params", {}))
    params["output_id"] = new_id()
    if device != "cpu":
        device_guard(device, hardware, external, store.settings(), pytorch=kind in PYTORCH_JOBS)
    now = time.time()
    key = new_id() if key is None else identifier(key)
    with store.connection(write=True) as db:
        if db.execute("SELECT 1 FROM jobs WHERE id=?", (key,)).fetchone():
            raise ValueError("Задача с этим идентификатором уже создана.")
        priority, run_at, after = scheduling(db, data)
        check_conflicts(db, params)
        db.execute("""INSERT INTO jobs(id,kind,name,params,created,updated,device,priority,after,run_at)
                      VALUES(?,?,?,?,?,?,?,?,?,?)""",
                   (key, kind, name, dump(params), now, now, device, priority, dump(after), run_at))
        log(db, "В очереди · " + name)
        return get(db, "jobs", key)


def schedule(store, data):
    with store.connection(write=True) as db:
        job = get(db, "jobs", data["id"])
        if job["status"] != "queued":
            raise ValueError("Изменять расписание можно только в очереди.")
        priority, run_at, after = scheduling(db, data, job)
        db.execute("UPDATE jobs SET priority=?,run_at=?,after=?,updated=? WHERE id=?",
                   (priority, run_at, dump(after), time.time(), job["id"]))
        return get(db, "jobs", job["id"])


def pause_queue(store, paused):
    if type(paused) is not bool:
        raise ValueError("Укажите, нужно ли приостановить запуск новых задач.")
    with store.connection(write=True) as db:
        set_setting(db, "queue_paused", paused)
        log(db, "Приостановлен запуск новых задач" if paused else "Очередь продолжена")
    return {"queue_paused": paused}


def control(store, key, action, hardware, external):
    settings = store.settings()
    with store.connection(write=True) as db:
        job = get(db, "jobs", key)
        status, command = job["status"], job["command"]
        now = time.time()
        if action in ("resume", "retry"):
            allowed = {"failed"} if action == "retry" else {"paused", "interrupted"}
            if job["kind"] in ({"train"} | DISTILL | MODULE_TRAIN) and action == "resume":
                allowed.add("stopped")
            if status not in allowed:
                raise ValueError("Эту задачу сейчас нельзя продолжить.")
            check_conflicts(db, job["params"])
            guard_resume(job, hardware, external, settings)
            db.execute("""UPDATE jobs SET command='run',status='queued',stage='В очереди',updated=?,
                          error=NULL,ended=NULL,pid=NULL,birth=NULL,run_at=NULL WHERE id=?""", (now, key))
        elif action == "stop" and status in ("queued", "paused", "interrupted"):
            db.execute("UPDATE jobs SET status='stopped',stage='Остановлено',ended=?,updated=? WHERE id=?",
                       (now, now, key))
        elif action == "pause" and status == "queued":
            db.execute("UPDATE jobs SET status='paused',stage='На паузе',updated=? WHERE id=?", (now, key))
        elif status == "running" and (action == "stop" or action == "pause" and job["kind"] in PAUSABLE
                                      or action == "save" and job["kind"] in ({"train"} | MODULE_TRAIN)):
            if command == "stop" or (command == "pause" and action != "stop"):
                raise ValueError("Сначала дождитесь завершения текущей команды.")
            db.execute("UPDATE jobs SET command=?,updated=? WHERE id=?", (action, now, key))
        else:
            raise ValueError("Действие недоступно в текущем состоянии задачи.")
        label = {"resume": "Продолжить", "retry": "Повторить", "save": "Сохранить",
                 "stop": "Остановить", "pause": "Пауза"}[action]
        log(db, f"{label} · {job['name']}")
        return get(db, "jobs", key)


def finish(store, job, status, result=None, error=None):
    now = time.time()
    if error:
        error = diagnostic_text(error)
    with store.connection(write=True) as db:
        changed = db.execute("""UPDATE jobs SET status=?,stage=?,updated=?,ended=?,error=?,command='run',
                        result=?,progress=CASE WHEN ?='completed' THEN 1 ELSE progress END
                        WHERE id=? AND attempt=? AND status='running'""",
                             (status, FINISHED[status], now, now, error, dump(result or {}), status,
                              job["id"], job["attempt"])).rowcount
        if changed:
            log(db, FINISHED[status] + " · " + job["name"])


def process_alive(pid, birth):
    try:
        return pid and birth and abs(psutil.Process(pid).create_time() - birth) < 0.01
    except psutil.AccessDenied:
        return True
    except psutil.Error:
        return False


def lane(kind):
    if kind in TRAIN or kind in MODULE_TRAIN:
        return "train"
    if kind in DISTILL:
        return "distill"
    if kind in INFERENCE or kind in MODULE_INFER or kind == "synthesize":
        return "inference"
    return "download" if kind == "download" else "data"


def worker_environment(store, device, threads=1):
    cache = CACHE
    temp = cache / "Temp"
    temp.mkdir(parents=True, exist_ok=True)
    allowed = ("SystemRoot", "WINDIR", "SystemDrive", "ComSpec", "LOCALAPPDATA", "APPDATA",
               "USERPROFILE", "ProgramFiles", "ProgramFiles(x86)", "ProgramData", "CommonProgramFiles",
               "NUMBER_OF_PROCESSORS", "PROCESSOR_ARCHITECTURE", "PROCESSOR_IDENTIFIER",
               "CUDA_VISIBLE_DEVICES", "FORGE_AI_ROOT", "FORGE_SESSION_DIR", "PATH", "PATHEXT", "HOME", "LANG")
    env = {key: os.environ[key] for key in allowed if key in os.environ}
    env.update({"FORGE_HOME": str(store.root), "FORGE_CACHE": str(cache), "PYTHONDONTWRITEBYTECODE": "1",
           "TORCH_FORCE_WEIGHTS_ONLY_LOAD": "1",
           "TEMP": str(temp), "TMP": str(temp), "PYTHONUTF8": "1", "PYTHONNOUSERSITE": "1",
           "HF_HUB_DISABLE_TELEMETRY": "1", "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
           "HF_HOME": str(cache / "huggingface"), "TORCH_HOME": str(cache / "torch"),
           "CUDA_CACHE_PATH": str(cache / "cuda"), "TORCHINDUCTOR_CACHE_DIR": str(cache / "inductor"),
           "TOKENIZERS_PARALLELISM": "false", "RAYON_NUM_THREADS": "1", "OMP_NUM_THREADS": str(threads),
           "MKL_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "CUDA_DEVICE_ORDER": "PCI_BUS_ID"})
    if device == "cpu":
        env["CUDA_VISIBLE_DEVICES"] = "-1"
    return env


class Dispatcher:
    def __init__(self, store):
        self.store = store
        self.children = {}
        self.stale = set()

    def recover(self):
        for key, process in list(self.children.items()):
            if process.poll() is not None:
                del self.children[key]
        with self.store.connection() as db:
            running = [row(r) for r in db.execute("SELECT * FROM jobs WHERE status='running'")]
        for job in running:
            if job["id"] in self.children or process_alive(job["pid"], job["birth"]):
                if time.time() - job["updated"] < 600:
                    self.stale.discard(job["id"])
                elif job["id"] not in self.stale:
                    self.stale.add(job["id"])
                    warning = "Нет связи с процессом 10 минут. Возможна долгая операция или зависание."
                    self.store.event(job["id"], "warning", {"message": warning})
                    with self.store.connection(write=True) as db:
                        log(db, job["name"] + " · " + warning)
                continue
            self.stale.discard(job["id"])
            if not job["pid"] and time.time() - job["updated"] < 30:
                continue
            finish(self.store, job, "interrupted", job["result"],
                   "Процесс завершился вне очереди. Проверьте журнал и продолжите с сохранённой версии.")

    def claim(self, hardware, external):
        settings = self.store.settings()
        with self.store.connection(write=True) as db:
            if setting(db, "queue_paused"):
                return
            active = list(db.execute("SELECT kind,device FROM jobs WHERE status='running'"))
            lanes = [lane(r["kind"]) for r in active]
            gpu_busy = any(r["device"] != "cpu" for r in active)
            waiting = db.execute("""SELECT * FROM jobs WHERE status='queued' AND (run_at IS NULL OR run_at<=?)
                                    ORDER BY priority DESC,created""", (time.time(),))
            for raw in waiting:
                job = row(raw)
                group = lane(job["kind"])
                if lanes.count(group) >= (2 if group == "download" else 1):
                    continue
                if (group == "distill" and {"inference", "train"} & set(lanes)
                        or "distill" in lanes and group in ("train", "inference")):
                    continue
                if group in ("inference", "data") and "train" in lanes and job["kind"] in ("import_model", "import_myai"):
                    continue
                if any(get(db, "jobs", dep)["status"] != "completed" for dep in job["after"]):
                    continue
                if job["device"] != "cpu":
                    if gpu_busy:
                        continue
                    try:
                        guard_resume(job, hardware, external, settings)
                    except ValueError as exc:
                        if job["stage"] != str(exc):
                            db.execute("UPDATE jobs SET stage=? WHERE id=?", (diagnostic_text(str(exc)), job["id"]))
                        continue
                now = time.time()
                db.execute("""UPDATE jobs SET status='running',stage='Подготовка',started=COALESCE(started,?),
                              updated=?,attempt=attempt+1,pid=NULL,birth=NULL WHERE id=?""",
                           (now, now, job["id"]))
                log(db, "Запуск · " + job["name"])
                return get(db, "jobs", job["id"])

    def tick(self, hardware, external):
        self.recover()
        job = self.claim(hardware, external)
        if not job:
            return
        try:
            flags = subprocess.CREATE_NO_WINDOW | subprocess.BELOW_NORMAL_PRIORITY_CLASS if os.name == "nt" else 0
            threads = min(os.cpu_count() or 1, max(1, self.store.settings()["threads"]))
            if job["kind"] in TRAIN | INFERENCE | MODULE_TRAIN | MODULE_INFER:
                requested = job["params"].get("train", job["params"].get("options", {})).get("threads", threads)
                if type(requested) is int:
                    threads = min(os.cpu_count() or 1, max(1, requested))
            if external and external["status"] == "running":
                threads = min(threads, 2)
            proc = subprocess.Popen(
                [sys.executable, "-X", "utf8", "-B", "-s", "-m", "forge.worker", job["id"], str(job["attempt"])],
                cwd=PROJECT, env=worker_environment(self.store, job["device"], threads), creationflags=flags,
                stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                close_fds=True, start_new_session=os.name != "nt")
            self.children[job["id"]] = proc
        except OSError:
            finish(self.store, job, "failed", error="Не удалось запустить процесс. Проверьте окружение Forge.")
