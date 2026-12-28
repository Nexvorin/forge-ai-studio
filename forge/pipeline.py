"""Durable, finite sequences over the ordinary queue, with no shell actions."""
import html
import json
import sqlite3
import threading
import time

from . import ml, queue
from .data.clean import settings as prepare_settings
from .paths import identifier, managed
from .planning import check_sources, device_guard, limits_for, number, prepare_job
from .reports import html_summary
from .store import dump, log, new_id, setting, title

_LOCK = threading.RLock()
_LABELS = {
    "download": "Загрузка", "prepare": "Подготовка", "revise": "Правка",
    "train_tokenizer": "Словарь", "benchmark": "Замер", "train": "Обучение",
    "evaluate": "Проверка", "report": "Отчёт",
}
_TRAIN_KEYS = {"base", "checkpoint", "config", "tokenizer", "sources", "train", "limits"}
_FIELDS = {
    "name", "job", "dataset", "paths", "training", "prep", "preset", "vocab_size", "train",
    "limits", "seconds", "benchmark", "auto_batch", "suite", "max_tokens", "report",
    "priority", "run_at", "after", "lang", "guided",
}


PIPELINE_SCHEMA = """CREATE TABLE IF NOT EXISTS pipelines(
            id TEXT PRIMARY KEY, name TEXT NOT NULL, status TEXT NOT NULL,
            created REAL NOT NULL, updated REAL NOT NULL, plan TEXT NOT NULL,
            steps TEXT NOT NULL, message TEXT, report TEXT)"""


def initialize(store):
    with store.connection(write=True) as db:
        db.execute(PIPELINE_SCHEMA)


def busy(store):
    with store.connection() as db:
        return bool(db.execute("SELECT 1 FROM pipelines WHERE status='active' LIMIT 1").fetchone())


def _parse(raw):
    if raw is None:
        raise ValueError("Цепочка не найдена.")
    return {**raw, "steps": json.loads(raw["steps"]), "plan": json.loads(raw["plan"])}


def _get(store, key):
    with store.connection() as db:
        return _parse(db.execute("SELECT * FROM pipelines WHERE id=?", (identifier(key),)).fetchone())


def _update(store, chain, status, message=None, report=None):
    with store.connection(write=True) as db:
        db.execute("UPDATE pipelines SET status=?, updated=?, message=?, report=? WHERE id=?",
                   (status, time.time(), message, report, chain["id"]))
        label = {"active": "Цепочка продолжена", "failed": "Ошибка цепочки", "paused": "Цепочка на паузе",
                 "completed": "Цепочка завершена", "stopped": "Цепочка остановлена"}[status]
        log(db, label + " · " + chain["name"])


def _public(store, chain, db):
    states = dict(db.execute("SELECT id,status FROM jobs WHERE id IN (SELECT value FROM json_each(?))",
                             (dump(chain["steps"]),)))
    steps = []
    for kind, key in chain["steps"].items():
        if kind == "report":
            status = "completed" if chain["report"] else "pending"
            steps.append(dict(kind=kind, status=status, id=None))
        else:
            steps.append(dict(kind=kind, id=key if key in states else None, status=states.get(key, "pending")))
    plan = chain["plan"]
    return dict(id=chain["id"], name=chain["name"], status=chain["status"], message=chain["message"],
                created=chain["created"], updated=chain["updated"], steps=steps,
                priority=plan["priority"], run_at=plan["run_at"], seconds=plan.get("seconds"),
                device=plan.get("device"), source=plan.get("job"), suite=plan.get("suite"),
                guided=plan.get("guided") is True,
                report=str(managed(store.root, chain["report"])) if chain["report"] else None)


def guided_jobs(db):
    """Return only references, without copying private paths or prompts to UI storage."""
    if not db.execute("SELECT 1 FROM sqlite_schema WHERE type='table' AND name='pipelines'").fetchone():
        return {}
    return dict(db.execute("""SELECT json_extract(steps,'$.train'),id FROM pipelines
                              WHERE json_valid(steps) AND json_valid(plan)
                              AND json_type(plan,'$.guided')='true'"""))


def _training(store, fields):
    if not isinstance(fields, dict) or fields.keys() - _TRAIN_KEYS:
        raise ValueError("Проверьте параметры запуска в конструкторе.")
    normalized, _ = prepare_job(store, "train", fields)
    return {k: v for k, v in normalized.items() if k in _TRAIN_KEYS}


def _new(studio, p):
    store = studio.store
    name = title(p.get("name"))
    if p.keys() - _FIELDS or len(p.keys() & {"job", "dataset", "paths", "training"}) != 1:
        raise ValueError("Укажите ровно один источник и проверьте параметры цепочки.")
    for key in ("train", "prep", "limits"):
        if key in p and not isinstance(p[key], dict):
            raise ValueError("Ожидался раздел настроек.")
    for key in ("benchmark", "auto_batch", "report", "guided"):
        if key in p and type(p[key]) is not bool:
            raise ValueError("Для переключателей ожидается логическое значение.")
    with store.connection() as db:
        priority, run_at, after = queue.scheduling(db, p)
    plan = dict(priority=priority, run_at=run_at, after=after, lang="en" if p.get("lang") == "en" else "ru")
    steps = {}
    # Each step gets an immutable ID *before* the first submission. This is the
    # journal for the crash window between queue.submit() and the next tick.
    if "job" in p:
        source = store.job(p["job"])
        kind = source["kind"]
        if kind not in {"download", "prepare", "revise", "train_tokenizer", "benchmark", "train"}:
            raise ValueError("Продолжите загрузку данных, подготовку, словарь, замер или обучение.")
        if kind == "download":
            if source["params"]["options"].get("license_confirmed") is not True:
                raise ValueError("Для этой загрузки не подтверждены права.")
            if source["params"]["source"].get("provider") == "models":
                raise ValueError("Выберите загрузку текстов, а не весов.")
        plan["job"] = steps[kind] = source["id"]
        if source["id"] not in after and len(after) >= 64:
            raise ValueError("Для задачи в цепочке доступно ещё до 63 зависимостей.")
        if kind == "train_tokenizer":
            plan["dataset"] = source["params"]["dataset"]
        if kind == "benchmark":
            if source["params"].get("distill_id"):
                raise ValueError("Продолжите этот замер в разделе дистилляции.")
            plan["training"] = _training(store, {k: v for k, v in source["params"].items() if k in _TRAIN_KEYS})
    elif "training" in p:
        plan["training"] = _training(store, p["training"])
    elif "dataset" in p:
        plan["dataset"] = check_sources(store, [{"id": p["dataset"]}])[0]["id"]
    else:
        params, _ = prepare_job(store, "prepare", {"paths": p["paths"]})
        plan["paths"] = params["paths"]

    if "paths" in plan or "download" in steps:
        plan["prep"] = prepare_settings(p.get("prep", {}))
        steps["prepare"] = new_id()
    if "train" not in steps:
        plan["seconds"] = number(p.get("seconds"), 1, 315360000, "Лимит секунд обучения", integer=True)
        if "training" in plan:
            train = plan["training"]["train"]
        else:
            if "train_tokenizer" not in steps:
                plan["vocab_size"] = number(p.get("vocab_size", 4096), 262, 262144, "Словарь", integer=True)
                steps["train_tokenizer"] = new_id()
            preset = p.get("preset", "tiny")
            variants = ml.presets(plan.get("vocab_size", 4096))
            if not isinstance(preset, str) or preset not in variants:
                raise ValueError("Выберите архитектуру из списка.")
            plan["preset"] = preset
            train = ml.estimate(variants[preset], p.get("train", {}))["train"]
            if train["mode"].startswith("lora"):
                raise ValueError("Для адаптера задайте исходную модель в конструкторе.")
            plan["limits"] = limits_for(store.settings(), p.get("limits", {}))
        if train.get("objective", "standard") != "standard":
            raise ValueError("Настройте специальную функцию потерь в разделе дистилляции.")
        plan["train"] = {**train, "max_seconds": plan["seconds"], "auto_batch": False}
        plan["device"] = train["device"]
        device_guard(plan["device"], studio.monitor.current, studio.external, store.settings(), pytorch=True)
        if p.get("benchmark", True) and "benchmark" not in steps:
            steps["benchmark"] = new_id()
        plan["auto_batch"] = p.get("auto_batch", False)
        if plan["auto_batch"] and "benchmark" not in steps:
            raise ValueError("Для подбора микропакета включите замер скорости.")
        steps["train"] = new_id()
    if p.get("suite"):
        plan["suite"] = store.item(p["suite"], "suite")["id"]
        plan["max_tokens"] = number(p.get("max_tokens", 64), 1, 4096, "Токенов на ответ", integer=True)
        steps["evaluate"] = new_id()
    if p.get("report", True):
        steps["report"] = new_id()
    if p.get("guided"):
        if "paths" not in plan or list(steps) != ["prepare", "train_tokenizer", "train", "report"]:
            raise ValueError("Для пошагового проекта укажите файлы и оставьте только подготовку, словарь, обучение и отчёт.")
        plan["guided"] = True
    if "job" in p and "train" in steps and plan["job"] == steps["train"] and not plan.get("suite") and (run_at or after):
        raise ValueError("Для отложенного старта выберите задачу проверки модели.")
    if len(steps) <= int("job" in p):
        raise ValueError("Выберите хотя бы одно действие после обучения.")
    key, now = new_id(), time.time()
    with store.connection(write=True) as db:
        db.execute("""INSERT INTO pipelines(id,name,status,created,updated,plan,steps)
                      VALUES(?,?,'active',?,?,?,?)""", (key, name, now, now, dump(plan), dump(steps)))
        log(db, "Создана цепочка · " + name)
    return _get(store, key)


def _params(store, plan, kind, results):
    if kind == "prepare":
        paths = plan.get("paths")
        if "download" in results:
            folder = store.path_for(results["download"]["item_id"], "download")
            paths = [str(managed(folder, item["path"])) for item in results["download"]["files"]]
        return dict(paths=paths, options=plan["prep"])
    if kind == "evaluate":
        return dict(model=results["train"]["item_id"], checkpoint="last", suite=plan["suite"],
                    options=dict(max_tokens=plan["max_tokens"], device="cpu", threads=1, temperature=0,
                                 seed=42, chat=True))
    dataset = plan.get("dataset") or (results.get("prepare") or results.get("revise") or {}).get("item_id")
    if kind == "train_tokenizer":
        return dict(dataset=dataset, options=dict(algorithm="byte_bpe", vocab_size=plan["vocab_size"]))
    train = dict(plan["train"])
    if kind == "benchmark":
        train["auto_batch"] = plan["auto_batch"]
    elif "benchmark" in results:
        train["batch_size"] = results["benchmark"]["batch_size"]
    if "training" in plan:
        return {**plan["training"], "train": train}
    tokenizer = store.item(results["train_tokenizer"]["item_id"], "tokenizer")
    config = ml.presets(tokenizer["meta"]["vocab_size"])[plan["preset"]]
    return dict(config=config, train=train, tokenizer=tokenizer["id"], sources=[{"id": dataset}],
                limits=plan["limits"])


def _label(chain, kind):
    if chain["plan"].get("lang") == "en":
        return {"download":"Download", "prepare":"Preparation", "revise":"Revision", "train_tokenizer":"Vocabulary",
                "benchmark":"Benchmark", "train":"Training", "evaluate":"Evaluation", "report":"Report"}[kind]
    return _LABELS[kind]


def _report(store, chain, results):
    """A short summary from committed results. No full history scan on the dispatcher thread."""
    steps = chain["steps"]
    directory = store.directory("report", steps["report"])
    directory.mkdir(exist_ok=True)
    path = managed(directory, "pipeline.html")
    if not path.exists():
        job = store.job(steps["train"])
        with store.connection() as db:
            count = db.execute("SELECT count(*) FROM events WHERE job=? AND kind='metric'",
                               (job["id"],)).fetchone()[0]
            last_check = db.execute("""SELECT payload FROM events WHERE job=? AND kind='metric'
                AND json_extract(payload,'$.val_loss') IS NOT NULL ORDER BY seq DESC LIMIT 1""",
                                    (job["id"],)).fetchone()
        recent = [json.loads(last_check[0])] if last_check else []
        if job["latest"]:
            recent.append(job["latest"])
        en = chain["plan"].get("lang") == "en"
        page = html_summary(job, {"metrics": recent, "metric_count": count, "samples": []}, chain["plan"].get("lang"))
        extra = ["<h2>" + ("Pipeline · " if en else "Цепочка · ") + html.escape(chain["name"]) + "</h2>"]
        for kind, result in results.items():
            extra.append("<p>" + _label(chain, kind) + " · " + identifier(steps[kind]) + "</p>")
            if kind == "benchmark":
                extra.append(f"<p>{'Speed' if en else 'Скорость'} · {float(result['tps']):.1f} {'tok/s' if en else 'ток/с'}</p>")
            if kind == "evaluate":
                extra.append(f"<p>{'Questions' if en else 'Вопросов'} · {int(result['total'])}. {'With reference' if en else 'С эталоном'} · {int(result['checked'])}.</p>")
                if result["exact"] is not None:
                    extra.append(f"<p>{'Exact match' if en else 'Точное совпадение'} · {float(result['exact']):.1%}</p>")
                for answer in result["cases"]:
                    extra.append("<h3>" + html.escape(answer["prompt"]) + "</h3>")
                    extra.append("<pre>" + html.escape(answer["text"]) + "</pre>")
        content = page.replace("</body>", "".join(extra) + "</body>")
        tmp = managed(directory, "pipeline.tmp")
        tmp.write_text(content, encoding="utf-8")
        tmp.replace(path)
    return str(path.relative_to(store.root))


def _advance(studio, chain):
    store = studio.store
    plan = chain["plan"]
    # Most ticks only check a running task. Avoid repeatedly decoding large
    # manifests, tokenizer metadata and answer sets before a transition.
    with store.connection() as db:
        jobs = {r["id"]: r for r in db.execute("""
            SELECT id,kind,status FROM jobs WHERE id IN (SELECT value FROM json_each(?))""",
            (dump(chain["steps"]),))}
    last = None
    for kind, key in chain["steps"].items():
        job = jobs.get(key)
        if job is None:
            if key == plan.get("job"):
                raise ValueError("Исходная задача недоступна.")
            with store.connection() as db:
                results = {r["kind"]: json.loads(r["result"]) for r in db.execute("""
                    SELECT kind,result FROM jobs WHERE id IN (SELECT value FROM json_each(?))""",
                    (dump(chain["steps"]),))}
            if kind == "report":
                path = _report(store, chain, results)
                _update(store, chain, "completed", report=path)
                return
            params = _params(store, plan, kind, results)
            first = last in (None, plan.get("job"))
            after = list(plan["after"]) if first else []
            if last and last not in after:
                after.append(last)
            data = dict(kind=kind, name=chain["name"][:155] + " · " + _label(chain, kind),
                        params=params, priority=plan["priority"], after=after,
                        run_at=plan["run_at"] if first else None)
            queue.submit(store, data, studio.monitor.current, studio.external, key=key)
            return
        if job["kind"] != kind:
            raise ValueError("Тип задачи в цепочке изменился.")
        if job["status"] in ("queued", "running"):
            return
        if job["status"] != "completed":
            _update(store, chain, "paused", "Проверьте задачу «" + _label(chain, kind) + "» и продолжите её в очереди.")
            return
        last = key
    _update(store, chain, "completed")


def tick(studio):
    with _LOCK, studio.store.connection() as db:
        if setting(db, "queue_paused", False):
            return
        active = db.execute("SELECT * FROM pipelines WHERE status='active' ORDER BY created").fetchall()
        for raw in active:
            chain = _parse(raw)
            try:
                _advance(studio, chain)
            except (ValueError, KeyError, TypeError, OSError, sqlite3.IntegrityError) as exc:
                message = str(exc) if isinstance(exc, ValueError) else "Проверьте доступность данных и хранилища."
                _update(studio.store, chain, "failed", message)


def action(studio, act, p):
    store = studio.store
    with _LOCK:
        if act == "pipeline_list":
            with store.connection() as db:
                rows = db.execute("""SELECT * FROM pipelines
                    ORDER BY status IN ('completed','stopped'),created DESC""")
                return {"items": [_public(store, _parse(r), db) for r in rows]}
        if act == "pipeline_new":
            chain = _new(studio, p)
        elif act == "pipeline_control":
            current = _get(store, p["id"])
            target = {"pause": "paused", "resume": "active", "stop": "stopped"}.get(p.get("action"))
            allowed = {"active": {"paused", "stopped"}, "paused": {"active", "stopped"},
                       "failed": {"active", "stopped"}}
            if target not in allowed.get(current["status"], set()):
                raise ValueError("Сейчас это действие с цепочкой недоступно.")
            _update(store, current, target)
            chain = _get(store, current["id"])
        else:
            raise ValueError("Неизвестное действие с цепочкой.")
        with store.connection() as db:
            return _public(store, chain, db)
