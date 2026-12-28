"""Инвентаризация, проверяемая очистка и автономная копия локальной библиотеки."""
import hashlib
import hmac
import json
import os
import re
import shutil
import sqlite3
import stat
import time
from collections import defaultdict
from contextlib import closing
from dataclasses import dataclass, field
from pathlib import Path

from .data.common import checkpoint, progress, sha256, sqlite_control
from .paths import FOLDERS, local_path, record_path
from .store import DEFAULTS, dump, log, new_id, setting

_CATEGORIES = {
    "vision_dataset": "Изображения для распознавания", "vision_model": "Модели распознавания",
    "imaging_dataset": "Изображения с подписями", "imaging_model": "Генеративные модели",
    "imaging_result": "Созданные изображения", "imaging_encoder": "Текстовые энкодеры",
    "model": "Модели", "dataset": "Датасеты", "tokenizer": "Токенизаторы",
    "knowledge": "Индексы баз знаний", "download": "Загрузки", "export": "Экспорт",
    "recipe": "Смеси данных", "suite": "Проверочные задания", "run": "Запуски",
    "cache": "Кэш", "checkpoint": "Контрольные точки",
    "log": "Журналы", "report": "Отчёты", "distill": "Дистилляция",
    "adapter": "LoRA-адаптеры", "temporary": "Временные файлы",
    "protected": "Служебные и нераспознанные файлы",
}
_KINDS = {name: kind for kind, name in FOLDERS.items()}
_ID = re.compile(r"[0-9a-f]{32}")
_VERSION = re.compile(r"step-[0-9]{10}-[0-9a-f]{8}")
_PACK_FILE = re.compile(r"(?:(?:train|val|test)\.(?:bin|idx|mask)|(?:packing|meta)\.json)")
_DB_SUFFIXES = ("", "-wal", "-shm", "-journal")
_PARTIAL_JOBS = {
    "datasets": {"prepare", "revise", "synthesize"},
    "tokenizers": {"train_tokenizer", "import_tokenizer"},
    "knowledge": {"build_index"}, "downloads": {"download"},
    "models": {"import_model", "import_myai", "import_adapter"},
    "exports": {"export_tokenizer", "export_dataset", "export_model"},
}
_STALE = "Состав или зависимости изменились. Повторите предпросмотр."
_ACTIVE = {
    "queued": "Ожидает запуска", "running": "Выполняется", "failed": "Доступен повтор",
    "paused": "На паузе", "interrupted": "Можно возобновить", "stopped": "Можно продолжить",
}


def _safe_stat(path):
    info = path.lstat()
    if stat.S_ISLNK(info.st_mode) or getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT:
        raise ValueError("Ссылка или точка подключения")
    if not stat.S_ISDIR(info.st_mode):
        if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
            raise ValueError("Файл с несколькими ссылками или специальный файл")
    return info


def _check_store(store):
    local_path(store.root)
    for suffix in _DB_SUFFIXES:
        try:
            info = _safe_stat(store.path.with_name(store.path.name + suffix))
        except FileNotFoundError:
            if not suffix:
                raise ValueError("База студии не найдена.") from None
        else:
            if not stat.S_ISREG(info.st_mode):
                raise ValueError("Ожидался файл базы студии.")


def _valid_part(name):
    return (name not in (".", "..") and ":" not in name and not name.endswith((" ", "."))
            and (os.name != "nt" or not Path(name).is_reserved()))


@dataclass(frozen=True, slots=True)
class _Entry:
    directory: bool
    size: int
    modified: int
    created: float
    device: int
    inode: int

    @classmethod
    def read(cls, path):
        info = _safe_stat(path)
        directory = stat.S_ISDIR(info.st_mode)
        return cls(directory, 0 if directory else info.st_size, info.st_mtime_ns,
                   getattr(info, "st_birthtime", info.st_ctime), info.st_dev, info.st_ino)

    def signature(self):
        return self.directory, self.size, self.modified, self.device, self.inode


@dataclass
class _Tree:
    entries: dict[Path, _Entry] = field(default_factory=dict)
    issues: dict[Path, str] = field(default_factory=dict)


def _scan(root, starts=None):
    """Walk only explicitly managed roots. A blocked entry is never descended into."""
    tree = _Tree()
    stack = list(starts) if starts is not None else [Path(name) for name in FOLDERS.values()]
    while stack:
        relative = stack.pop()
        path = root / relative
        try:
            if not _valid_part(relative.name):
                raise ValueError("Недопустимое имя")
            info = tree.entries[relative] = _Entry.read(path)
            if info.directory:
                with os.scandir(path) as entries:
                    stack.extend(relative / entry.name for entry in entries)
            elif len(relative.parts) == 1:
                raise ValueError("Вместо служебного каталога обнаружен файл")
        except (ValueError, OSError) as exc:
            reason = str(exc) if isinstance(exc, ValueError) else "Недоступно для чтения"
            tree.issues[relative] = f"{reason} · {relative}"
    return tree


def _root_warnings(store):
    managed = set(FOLDERS.values()) | {store.path.name + suffix for suffix in _DB_SUFFIXES}
    warnings, extra = [], 0
    with os.scandir(store.root) as entries:
        for entry in entries:
            if re.fullmatch(r"\.forge-clean-[0-9a-f]{32}", entry.name):
                warnings.append(f"Обнаружен каталог незавершённой очистки · {entry.name}")
            elif entry.name not in managed:
                extra += 1
    if extra:
        warnings.append(f"В корне библиотеки есть объекты вне учёта, очистки и переноса · {extra}")
    return warnings


def _digest(root, entries, *values):
    h = hashlib.sha256(dump([str(root), *values]).encode())
    for path in sorted(entries):
        h.update(dump([str(path), *entries[path].signature()]).encode())
    return h.hexdigest()


def _record_path(record):
    return record_path(record["kind"], record["path"])


def _json_file(path, limit=4 << 20):
    info = _safe_stat(path)
    if not stat.S_ISREG(info.st_mode) or info.st_size > limit:
        raise ValueError("Недопустимый служебный файл.")
    obj = json.loads(path.read_text("utf-8"))
    if not isinstance(obj, dict):
        raise ValueError("Ожидался объект JSON.")
    return obj


def _refs(data):
    if isinstance(data, str):
        yield data
    elif isinstance(data, dict):
        for key, value in data.items():
            if key not in ("prompt", "content", "text", "question", "answer", "expected", "notes", "comment"):
                yield from _refs(value)
    elif isinstance(data, (tuple, list)):
        for obj in data:
            yield from _refs(obj)


def _relative(value, root):
    """Lexical comparison only, including paths to documents inside archives."""
    if not isinstance(value, str) or not value or "\0" in value or len(value) > 32767:
        return None
    if "/" not in value and "\\" not in value:
        return None
    path = Path(value)
    if path.is_absolute():
        if not path.is_relative_to(root):
            return None
        path = path.relative_to(root)
    if not path.parts or path.parts[0].lower() not in _KINDS or ".." in path.parts:
        return None
    return path


@dataclass
class _Object:
    relative: Path
    key: str
    kind: str
    name: str
    item_id: str | None = None
    created: float = 0
    last_used: float = 0
    entries: dict[Path, _Entry] = field(default_factory=dict)
    blocked: list[str] = field(default_factory=list)
    dependencies: dict = field(default_factory=dict)

    def use(self, kind, uid, name, reason, used=0):
        self.last_used = max(self.last_used, used or 0)
        if reason:
            self.dependencies[kind, uid] = dict(kind=kind, id=uid, name=name, reason=reason)

    @property
    def cleanable(self):
        return bool(self.entries) and not self.blocked and not self.dependencies

    def row(self, root):
        files = [entry for entry in self.entries.values() if not entry.directory]
        deps = list(self.dependencies.values())
        category = "Обработанные данные" if self.kind == "cache" and self.relative.parts[0] == "packs" else _CATEGORIES[self.kind]
        return dict(key=self.key, kind=self.kind, category=category, name=self.name,
                    path=str(root / self.relative), id=self.item_id, created=self.created,
                    last_used=max(self.created, self.last_used), bytes=sum(f.size for f in files),
                    files=len(files), dependencies=deps, cleanable=self.cleanable,
                    blocked=list(dict.fromkeys(self.blocked + [d["reason"] + " · " + d["name"] for d in deps])))


def _recoverable(job):
    if job["status"] == "stopped":
        return job["kind"] == "train" or job["kind"].startswith("distill_")
    return job["status"] != "completed"


def _checkpoints(root, parent, children):
    pointers = set()
    for mark in ("last", "best"):
        pointer = parent.relative / (mark + ".json")
        if pointer not in parent.entries:
            continue
        try:
            name = _json_file(root / pointer, 512)["name"]
            if not isinstance(name, str) or not _VERSION.fullmatch(name) or pointer.parent / "checkpoints" / name not in children:
                raise ValueError
            pointers.add(name)
        except (KeyError, ValueError, OSError, TypeError):
            parent.blocked.append("Повреждён указатель контрольной точки")
    fallback = next((item for item in sorted(children, reverse=True) if item.name not in pointers), None)
    for path, item in children.items():
        if path.name in pointers or path == fallback or not pointers:
            item.blocked.append("Актуальная или резервная контрольная точка")
        if parent.blocked:
            item.blocked.extend(parent.blocked)
            continue
        try:
            base = root / path
            manifest = _json_file(base / "manifest.json")
            if sha256(base / "manifest.json") != _json_file(base / "manifest.sha256", 256)["sha256"]:
                raise ValueError
            names = {file.relative_to(path).as_posix() for file, e in item.entries.items() if not e.directory}
            if names != set(manifest["files"]) | {"manifest.json", "manifest.sha256"}:
                raise ValueError
            if manifest.get("manual"):
                item.blocked.append("Сохранено вручную")
        except (OSError, KeyError, ValueError, TypeError):
            item.blocked.append("Не удалось проверить состав контрольной точки")



def _objects(store, db, tree):
    objects, groups, problems = {}, defaultdict(dict), defaultdict(list)
    records = {}
    for row in db.execute("SELECT id,kind,name,path,meta,created,updated,favorite FROM items"):
        path = _record_path(row)
        if path in records:
            raise ValueError("Несколько записей ссылаются на один каталог.")
        records[path] = dict(row, meta=json.loads(row["meta"]))
        groups[path]
    for relative, info in tree.entries.items():
        if len(relative.parts) >= 2:
            groups[Path(*relative.parts[:2])][relative] = info
    for relative, reason in tree.issues.items():
        top = Path(*relative.parts[:2])
        problems[top].append(reason)
        if len(relative.parts) >= 2:
            groups[top]

    jobs = {row["id"]: dict(row, params=json.loads(row["params"])) for row in db.execute(
        "SELECT id,name,kind,params,result,latest,status,updated,favorite FROM jobs")}
    owners = {j["params"].get("output_id"): j for j in jobs.values()}
    for path, entries in groups.items():
        catalog, key = path.parts
        record = records.get(path)
        if record:
            kind = record["kind"]
            if kind == "pack":
                kind = "cache"
            if kind == "model" and record["meta"].get("adapter"):
                kind = "adapter"
            obj = _Object(path, "item:" + record["id"], kind, record["name"], record["id"],
                          record["created"], record["updated"])
            if record["favorite"]:
                obj.blocked.append("Объект в избранном")
        else:
            job = jobs.get(key) if catalog in ("runs", "logs") else owners.get(key)
            kind = {"packs": "cache", "reports": "report", "logs": "log",
                    "distillation": "distill", "runs": "run"}.get(catalog, "temporary")
            if not _ID.fullmatch(key):
                kind = "protected"
            obj = _Object(path, f"{kind}:{catalog}:{key}", kind, job["name"] if job else key)
            names = [file.relative_to(path).as_posix() for file, e in entries.items() if not e.directory]
            if kind == "cache" and not all(_PACK_FILE.fullmatch(n) for n in names):
                obj.blocked.append("В кэше есть посторонние файлы")
            if kind == "log" and not all(re.fullmatch(r"[0-9a-f]{32}\.json", n) for n in names):
                obj.blocked.append("В журнале есть посторонние файлы")
            if kind == "report" and not all(re.fullmatch(r"report\.(?:json|csv|html)|pipeline\.html", n) for n in names):
                obj.blocked.append("В отчёте есть посторонние файлы")
            if kind == "distill":
                obj.blocked.append("История эксперимента и происхождение данных")
            if kind == "protected" or kind in ("temporary", "run") and not job:
                obj.blocked.append("Не удалось подтвердить принадлежность объекта студии")
            if kind == "temporary" and job and job["kind"] not in _PARTIAL_JOBS.get(catalog, ()):
                obj.blocked.append("Каталог не соответствует типу задачи")
            if kind == "run" and job and job["kind"] not in ("benchmark", "train"):
                obj.blocked.append("Нет соответствующего запуска обучения или замера")
            if kind == "temporary" and job and job["status"] == "completed":
                obj.blocked.append("Завершённый результат без записи в библиотеке")
            if kind == "run" and job and job["kind"] == "train":
                obj.blocked.append("История обучения без записи модели")
            if job and job["favorite"]:
                obj.blocked.append("Задача в избранном")
        objects[path] = obj
        obj.entries = entries
        obj.blocked.extend(problems[path])
        obj.blocked.extend(problems[Path(catalog)])
        if path not in entries or not entries[path].directory:
            obj.blocked.append("Каталог отсутствует или недоступен")
            continue
        obj.created = obj.created or entries[path].created
        obj.last_used = max(obj.last_used, max(e.modified for e in entries.values()) / 1e9)
        if catalog not in ("runs", "distillation"):
            continue
        versions = {}
        for file, entry in entries.items():
            parts = file.parts
            if len(parts) < 4:
                continue
            group = Path(*parts[:4])
            if catalog == "runs" and parts[2] == "checkpoints" and _VERSION.fullmatch(parts[3]):
                if group not in versions:
                    versions[group] = _Object(group, f"checkpoint:{key}:{parts[3]}", "checkpoint",
                                              f"{obj.name} · #{int(parts[3][5:15])}")
                child = versions[group]
            elif catalog == "distillation" and parts[3] == "targets" and _ID.fullmatch(parts[2]):
                if group not in objects:
                    owner = jobs.get(parts[2], {})
                    child = _Object(group, f"cache:distill:{key}:{parts[2]}", "cache",
                                    owner.get("name", "Данные учителя"))
                    if owner.get("kind") != "distill_cache" or owner["params"].get("study") != key:
                        child.blocked.append("Не подтверждён источник кэша")
                    child.blocked.extend(problems[path])
                    objects[group] = child
                child = objects[group]
            else:
                continue
            child.entries[file] = entry
            if file == group:
                child.created = entry.created
                if not entry.directory:
                    child.blocked.append("Ожидался служебный каталог")
            child.last_used = max(child.last_used, entry.modified / 1e9)
        if versions:
            _checkpoints(store.root, obj, versions)
            objects.update(versions)
    _dependencies(store.root, db, records, jobs, objects)
    return objects


def _dependencies(root, db, records, jobs, objects):
    by_id, versions, by_job = defaultdict(list), defaultdict(list), defaultdict(list)
    for path, obj in objects.items():
        if obj.item_id:
            by_id[obj.item_id].append(obj)
        if len(path.parts) == 2:
            if obj.item_id != path.name and obj.kind != "log":
                by_id[path.name].append(obj)
            if path.parts[0] in ("runs", "logs"):
                by_job[path.name].append(obj)
        elif obj.kind == "checkpoint":
            versions[path.name].append(obj)
            by_job[path.parts[1]].append(obj)
        else:
            by_id[path.parts[2]].append(obj)
            by_job[path.parts[2]].append(obj)

    def link(owner_kind, uid, name, reason, used, data, own=None):
        matched = {}
        for value in _refs(data):
            if _ID.fullmatch(value):
                for obj in by_id.get(value, ()):
                    matched[obj.key] = obj
            elif _VERSION.fullmatch(value):
                for obj in versions.get(value, ()):
                    matched[obj.key] = obj
            elif (path := _relative(value, root)) is not None:
                for depth in (2, 4):
                    if len(path.parts) >= depth and (obj := objects.get(Path(*path.parts[:depth]))):
                        matched[obj.key] = obj
        for target in matched.values():
            if own and (target is own or target.relative.is_relative_to(own.relative)):
                continue
            target.use(owner_kind, uid, name, reason, used)
            if len(target.relative.parts) == 4:
                parent = objects[Path(*target.relative.parts[:2])]
                if parent is not own:
                    parent.use(owner_kind, uid, name, reason, used)

    by_meta = {}
    for path, record in records.items():
        obj = objects[path]
        by_meta[obj.item_id] = record["meta"]
        link(obj.kind, obj.item_id, obj.name, "Использует объект", obj.last_used, record["meta"], own=obj)
    for uid, job in jobs.items():
        p, updated = job["params"], job["updated"]
        reason = _ACTIVE.get(job["status"], "Задача") if _recoverable(job) else ""
        if job["favorite"]:
            reason = reason or "Задача в избранном"
        for obj in by_job.get(uid, ()):
            obj.use("job", uid, job["name"], reason, updated)
        link("job", uid, job["name"], reason, updated, [p, json.loads(job["result"]), json.loads(job["latest"])])
        if not p.get("tokenizer") or not p.get("sources"):
            continue
        token_hash = by_meta.get(p["tokenizer"], {}).get("fingerprint")
        for source in p["sources"]:
            dataset_hash = by_meta.get(source.get("id"), {}).get("dataset_hash") if isinstance(source, dict) else None
            if token_hash and dataset_hash:
                key = hashlib.sha256(f"3:{dataset_hash}:{token_hash}".encode()).hexdigest()[:32]
                if cached := objects.get(Path("packs", key)):
                    cached.use("job", uid, job["name"], reason, updated)

    for row in db.execute("SELECT * FROM chats"):
        link("chat", row["id"], row["name"], "Чат", row["updated"],
             [row["model"], row["knowledge"], row["checkpoint"], json.loads(row["options"])])
    for row in db.execute("""SELECT chat,name,m.created,m.meta FROM messages m
                              JOIN chats c ON c.id=m.chat WHERE m.meta!='{}'"""):
        link("chat", row["chat"], row["name"], "Источники чата", row["created"], json.loads(row["meta"]))
    for row in db.execute("SELECT * FROM teachers"):
        link("teacher", row["id"], row["name"], "Учитель", row["updated"],
             [json.loads(row["meta"]), json.loads(row["probe"] or "{}")])
    for row in db.execute("SELECT * FROM studies"):
        link("study", row["id"], row["name"], "Эксперимент", row["created"],
             [row["snapshot"], row["id"], json.loads(row["params"]), json.loads(row["tests"]), json.loads(row["final"])])
    for row in db.execute("""SELECT study,name,c.updated,origin FROM candidates c JOIN studies s ON s.id=c.study
                             WHERE origin!='{}'"""):
        link("study", row["study"], row["name"], "Происхождение примера", row["updated"], json.loads(row["origin"]))
    for key, value in db.execute("SELECT key,value FROM settings"):
        link("settings", key, key, "Сохранённые настройки", 0, json.loads(value))
    for uid, job in jobs.items():
        if _recoverable(job):
            for used, payload in db.execute("""SELECT time,payload FROM events WHERE job=?
                         AND kind NOT IN ('sample','metric','environment','packs')""", (uid,)):
                link("job", uid, job["name"], "Журнал незавершённой задачи", used, json.loads(payload))
    if _has_pipelines(db):
        for row in db.execute("SELECT * FROM pipelines"):
            link("pipeline", row["id"], row["name"], "Отчёт цепочки", row["updated"], row["report"])
            if row["status"] not in ("completed", "stopped"):
                steps = json.loads(row["steps"])
                step_refs = [jobs[k]["params"] for k in steps.values() if k in jobs]
                link("pipeline", row["id"], row["name"], "Цепочка задач", row["updated"],
                     [json.loads(row["plan"]), steps, step_refs])


def _has_pipelines(db):
    return db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='pipelines'").fetchone()


def inventory(store):
    _check_store(store)
    tree = _scan(store.root)
    with store.connection() as db:
        db.execute("BEGIN")
        objects = _objects(store, db, tree)
    rows = [obj.row(store.root) for obj in objects.values()]
    rows.sort(key=lambda row: (row["category"], -row["bytes"], row["key"]))
    reclaimable = {p: e.size for obj in objects.values() if obj.cleanable for p, e in obj.entries.items()}
    sizes = sum(entry.size for entry in tree.entries.values())
    for suffix in _DB_SUFFIXES:
        try:
            sizes += _safe_stat(store.path.with_name(store.path.name + suffix)).st_size
        except FileNotFoundError:
            pass
    return dict(root=str(store.root), bytes=sizes, free=shutil.disk_usage(store.root).free,
                reclaimable=sum(reclaimable.values()), items=rows,
                warnings=sorted(tree.issues.values()) + _root_warnings(store))



def _cleanup_plan(store, db, keys):
    if (not isinstance(keys, list) or not keys
            or not all(isinstance(k, str) and 0 < len(k) <= 200 for k in keys)):
        raise ValueError("Выберите объекты из списка хранилища.")
    keys = sorted(set(keys))
    tree = _scan(store.root)
    by_key = {obj.key: obj for obj in _objects(store, db, tree).values()}
    selected, entries, blocked, consequences = [], {}, [], []
    for key in keys:
        obj = by_key.get(key)
        if obj is None:
            blocked.append("Объект отсутствует в текущем списке")
            continue
        selected.append(obj)
        entries.update(obj.entries)
        blocked.extend(f"{reason} · {obj.name}" for reason in obj.row(store.root)["blocked"])
        if obj.item_id and obj.relative.parts[0] == "runs":
            consequences.append(f"Модель будет удалена со всеми точками, включая ручные сохранения. · {obj.name}")
        elif obj.item_id:
            consequences.append(f"Из библиотеки будет удалена запись вместе с файлами. · {obj.name}")
        elif obj.kind == "cache":
            consequences.append(f"Для повторного использования потребуется пересоздать кэш. · {obj.name}")
        elif obj.kind == "log":
            consequences.append(f"Файлы диагностики станут недоступны. История задач сохранится. · {obj.name}")
        elif obj.kind == "checkpoint":
            consequences.append(f"Восстановление из точки станет недоступно. · {obj.name}")
        else:
            consequences.append(f"Файлы объекта будут удалены без возможности отмены. · {obj.name}")
    files = [dict(path=str(store.root / path), bytes=entries[path].size)
             for path in sorted(entries) if not entries[path].directory]
    folders = [str(store.root / path) for path in sorted(entries) if entries[path].directory]
    digest = _digest(store.root, entries, keys, blocked, consequences)
    return dict(keys=keys, files=files, bytes=sum(f["bytes"] for f in files), count=len(files),
                directories=folders, blocked=blocked, consequences=consequences, digest=digest,
                possible=not blocked), selected


def preview_cleanup(store, keys):
    _check_store(store)
    with store.connection() as db:
        db.execute("BEGIN")
        return _cleanup_plan(store, db, keys)[0]


def _confirm(plan, digest):
    if not plan["possible"]:
        raise ValueError("Операция недоступна. " + " ".join(plan["blocked"][:3]))
    if (not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest)
            or not hmac.compare_digest(plan["digest"], digest)):
        raise ValueError(_STALE)


def _assert_entry(root, relative, previous):
    path = local_path(root / relative)
    if _Entry.read(path).signature() != previous.signature():
        raise ValueError(_STALE)
    return path


def _remove_exact(root, entries):
    """Never recursively delete an arbitrary tree, even in a private staging folder."""
    removed = count = 0
    warnings = []
    for relative in sorted(entries, key=lambda r: len(r.parts), reverse=True):
        info = entries[relative]
        try:
            if info.directory:
                path = local_path(root / relative)
                current = _Entry.read(path)
                if (current.device, current.inode) != (info.device, info.inode):
                    raise ValueError(_STALE)
                path.rmdir()
            else:
                _assert_entry(root, relative, info).unlink()
                removed += info.size
                count += 1
        except (ValueError, OSError):
            warnings.append(f"Не удалено · {root / relative}")
    return removed, count, warnings


def cleanup(store, keys, digest, *, confirmed=False):
    if confirmed is not True:
        raise ValueError("Требуется явное подтверждение удаления.")
    _check_store(store)
    stage = store.root / (".forge-clean-" + new_id())
    created = False
    staged, entries = [], {}
    try:
        with store.connection(write=True) as db:
            plan, selected = _cleanup_plan(store, db, keys)
            _confirm(plan, digest)
            stage.mkdir()
            created = True
            paths = {obj.relative for obj in selected}
            for obj in selected:
                if any(p in paths for p in obj.relative.parents):
                    continue
                source = _assert_entry(store.root, obj.relative, obj.entries[obj.relative])
                name = Path("__".join(obj.relative.parts))
                target = local_path(stage / name, exists=False)
                source.rename(target)
                staged.append((source, target))
                expected = {name / p.relative_to(obj.relative): e for p, e in obj.entries.items()}
                actual = _scan(stage, [name])
                if (actual.issues or set(actual.entries) != set(expected)
                        or any(e.signature() != expected[p].signature() for p, e in actual.entries.items())):
                    raise ValueError(_STALE)
                entries.update(actual.entries)
            for obj in selected:
                if obj.item_id:
                    if db.execute("DELETE FROM items WHERE id=?", (obj.item_id,)).rowcount != 1:
                        raise ValueError(_STALE)
            log(db, f"Очистка хранилища (объекты / файлы) · {len(selected)} / {plan['count']}")
    except BaseException:
        for source, target in reversed(staged):
            if os.path.lexists(source):
                raise RuntimeError(f"Путь занят. Исходные файлы сохранены в другой папке. · {target}") from None
            local_path(target).rename(local_path(source, exists=False))
        if created:
            stage.rmdir()
        raise
    size, count, warnings = _remove_exact(stage, entries)
    try:
        stage.rmdir()
    except OSError:
        warnings.append(f"Остались занятые файлы · {stage}")
    return dict(removed=plan["keys"], bytes=size, count=count, warnings=warnings)



def _legacy_import(folder, files_root, tree):
    for name in ("working.sqlite3", "documents.sqlite3"):
        path = folder / name
        if path not in tree.entries or folder / "meta.json" in tree.entries:
            continue
        source = local_path(files_root / path)
        if tree.issues or not stat.S_ISREG(_safe_stat(source).st_mode):
            return True
        with closing(sqlite3.connect(source.as_uri() + "?mode=ro&immutable=1", uri=True)) as db:
            db.execute("PRAGMA trusted_schema=OFF")
            state = db.execute("SELECT value FROM state WHERE id=1").fetchone()
            return bool(state and not json.loads(state[0]).get("portable"))
    return False


def _check_references(db, root, tree, files_root=None):
    files_root = files_root or root
    if _has_pipelines(db):
        for row in db.execute("SELECT status,report FROM pipelines"):
            if row["status"] == "active":
                raise ValueError("Поставьте активные цепочки на паузу.")
            if row["report"] and _relative(row["report"], root) not in tree.entries:
                raise ValueError("Не найден отчёт цепочки задач.")
    for row in db.execute("SELECT kind,path,meta FROM items"):
        relative = _record_path(row)
        if relative not in tree.entries or not tree.entries[relative].directory:
            raise ValueError(f"Не найден каталог объекта · {relative}")
        meta = json.loads(row["meta"])
        for field_name in ("source_path", "embedding_model", "provenance"):
            path = _relative(meta.get(field_name), root)
            if path is not None and path not in tree.entries:
                raise ValueError(f"Отсутствует зависимость · {path}")
    for row in db.execute("SELECT kind,status,params FROM jobs WHERE status!='completed'"):
        if not _recoverable(row):
            continue
        if row["status"] == "running":
            raise ValueError("Дождитесь завершения работающих задач или поставьте их на паузу.")
        params = json.loads(row["params"])
        if row["kind"] == "prepare" and any(_relative(s, root) for s in params.get("paths", [])):
            folder = Path("datasets", params["output_id"])
            if _legacy_import(folder, files_root, tree):
                raise ValueError("Сначала завершите импорт из файлов библиотеки, начатый в прежней версии.")
        if row["kind"] == "distill_pack":
            from .distill.transfer import derived_id
            for stage in range(50):
                folder = Path("datasets", derived_id(params["output_id"], str(stage)))
                if _legacy_import(folder, files_root, tree):
                    raise ValueError("Сначала завершите сборку одобренных данных прежней версии.")
    if db.execute("PRAGMA foreign_key_check").fetchone():
        raise ValueError("Обнаружены нарушенные связи в базе студии.")


def _move_plan(store, destination, *, copied=False):
    _check_store(store)
    archived = getattr(store, "archived", False)
    checksum, counts, starts = store.snapshot() if archived else (None, {}, None)
    tree = _scan(store.root, starts)
    blocked, warnings = sorted(tree.issues.values()), _root_warnings(store)
    free, target = 0, str(destination)
    try:
        dest = local_path(destination, exists=False)
        target = str(dest)
        if dest.is_relative_to(store.root) or store.root.is_relative_to(dest):
            raise ValueError("Каталоги источника и копии не должны пересекаться.")
        if os.path.lexists(dest):
            raise ValueError("Для копии нужна новая папка, которой ещё нет на диске.")
        if not dest.parent.is_dir():
            raise ValueError("Родительская папка не найдена.")
        free = shutil.disk_usage(dest.parent).free
        if os.name == "nt" and dest.drive.upper() == os.environ.get("SystemDrive", "C:").upper():
            warnings.append("Выбран системный диск. Для больших наборов рекомендуется другой SSD.")
    except ValueError as exc:
        blocked.append(str(exc))
    except OSError:
        blocked.append("Не удалось проверить доступность диска назначения.")
    with store.connection() as db:
        db.execute("BEGIN")
        size = db.execute("PRAGMA page_size").fetchone()[0] * db.execute("PRAGMA page_count").fetchone()[0]
        version = db.execute("PRAGMA user_version").fetchone()[0]
        preferences = setting(db, "preferences", {})
        disk_reserve = round(preferences.get("disk_gb", DEFAULTS["disk_gb"]) * (1 << 30))
        try:
            _check_references(db, store.root, tree)
        except ValueError as exc:
            blocked.append(str(exc))
    count, reserve = 1, size
    for path, entry in tree.entries.items():
        if entry.directory:
            continue
        count += 1
        size += entry.size
        if path.name in ("working.sqlite3", "documents.sqlite3", "index.sqlite3"):
            reserve = max(reserve, entry.size)
        elif path.name.endswith((".sqlite3-wal", ".sqlite3-shm", ".sqlite3-journal")):
            blocked.append(f"Есть журнал незакрытой рабочей базы · {path}")
    required = size + max(reserve, 128 << 20) + disk_reserve
    if not copied and free < required:
        blocked.append("На диске недостаточно места для копии и проверки рабочих баз.")
    digest = _digest(store.root, tree.entries, target, version, checksum)
    plan = dict(source=str(store.root), destination=target, count=count, bytes=size, free=free,
                required=required, reserve_bytes=disk_reserve, digest=digest, blocked=blocked, warnings=warnings,
                possible=not blocked, **counts)
    if archived:
        plan["source_sha256"] = checksum
    return plan, tree


def preview_move(store, destination):
    return _move_plan(store, destination)[0]


_PATH_FIELDS = {
    "path", "paths", "source_path", "source", "inputs", "provenance", "embedding_model",
    "checkpoint", "file", "folder", "run_dir", "output_dir", "directory", "model_path",
}


def _relocate(value, source, destination, key=None):
    if isinstance(value, dict):
        return {k: _relocate(v, source, destination, k) for k, v in value.items()}
    if isinstance(value, list):
        return [_relocate(v, source, destination, key) for v in value]
    if key in _PATH_FIELDS and isinstance(value, str) and Path(value).is_absolute():
        if (relative := _relative(value, source)) is not None:
            return str(destination / relative)
    return value


def _rewrite_column(db, table, column, source, destination, ordered=False):
    # Static table/column allowlist only. Resolve JSON paths individually, never search/replace user text.
    select = f"SELECT rowid,{column} FROM {table} WHERE {column} IS NOT NULL AND instr({column},'/') + instr({column},'\\')>0"
    write = f"UPDATE {table} SET {column}=? WHERE rowid=?"
    for rowid, raw in db.execute(select):
        data = json.loads(raw)
        changed = _relocate(data, source, destination)
        if changed != data:
            encoded = json.dumps(changed, sort_keys=True) if ordered else dump(changed)
            db.execute(write, (encoded, rowid))


def _integrity(db):
    if db.execute("PRAGMA integrity_check").fetchone()[0] != "ok" or db.execute("PRAGMA foreign_key_check").fetchone():
        raise ValueError("Копия базы не прошла проверку целостности.")


def _backup_catalog(store, target, dest, tree, control):
    fields = {
        "settings": ("value",), "items": ("meta",), "jobs": ("params", "latest", "result"),
        "chats": ("options",), "messages": ("meta",), "teachers": ("meta", "probe"),
        "studies": ("params", "tests", "final"), "candidates": ("origin", "validation", "judge"),
        "decisions": ("previous",), "events": ("payload",),
    }
    with closing(sqlite3.connect(target)) as db, sqlite_control(db, control):
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA trusted_schema=OFF")
        db.execute("PRAGMA foreign_keys=ON")
        with store.connection() as source:
            source.execute("BEGIN")
            version = source.execute("PRAGMA user_version").fetchone()[0]
            _check_references(source, store.root, tree)
            source.backup(db, pages=1024, progress=lambda *_: checkpoint(control))
        if db.execute("PRAGMA user_version").fetchone()[0] != version:
            raise ValueError("Не совпадает версия копии базы.")
        with db:
            if _has_pipelines(db):
                fields["pipelines"] = ("plan",)
            for table, columns in fields.items():
                for column in columns:
                    checkpoint(control)
                    _rewrite_column(db, table, column, store.root, dest)
            if getattr(store, "archived", False):
                db.execute("""UPDATE jobs SET status='paused',stage='На паузе',command='run',
                              pid=NULL,birth=NULL WHERE status='queued'""")
                log(db, "Копия проверена. Ожидавшие задачи переведены на паузу.")
            log(db, f"Библиотека скопирована. Источник · {store.root}")
        _check_references(db, dest, tree, target.parent)
        _integrity(db)


def _rebase_work_db(path, source, destination, control):
    # The content, splits and training hashes stay identical. Only the source fields can change.
    from functools import lru_cache

    @lru_cache(maxsize=1024)
    def relocate(value):
        return _relocate(value, source, destination, "source")

    with closing(sqlite3.connect(path)) as db, sqlite_control(db, control):
        db.execute("PRAGMA trusted_schema=OFF")
        db.execute("PRAGMA foreign_keys=ON")
        db.create_function("relocate", 1, relocate, deterministic=True)
        tables = {r[0] for r in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        if (path.name == "index.sqlite3" and "chunks" not in tables
                or path.name != "index.sqlite3" and "docs" not in tables):
            raise ValueError(f"Не распознана структура рабочей базы · {path.name}")
        with db:
            for table in ("docs", "named_sources", "chunks"):
                if table in tables:
                    db.execute(f"UPDATE {table} SET source=relocate(source) WHERE relocate(source)<>source")
            if "origins" in tables:
                _rewrite_column(db, "origins", "data", source, destination)
            if "state" in tables:
                if "chunks" in tables:
                    _rewrite_column(db, "state", "identity", source, destination, ordered=True)
                else:
                    _rewrite_column(db, "state", "value", source, destination)
        _integrity(db)


def _update_managed(path, relative, source, destination, checksum, control):
    parts = relative.parts
    database = len(parts) == 3 and (parts[0], parts[2]) in {
        ("datasets", "documents.sqlite3"), ("datasets", "working.sqlite3"), ("knowledge", "index.sqlite3")
    }
    metadata = (len(parts) == 3 and (parts[0], parts[2]) in {
        ("datasets", "meta.json"), ("knowledge", "meta.json"), ("models", "link.json")
    }) or (len(parts) == 4 and parts[0] == "distillation" and parts[3] == "manifest.json")
    if not database and not metadata:
        return False
    if sha256(path, control) != checksum:
        raise ValueError(f"Контрольная сумма копии не совпадает · {relative}")
    if database:
        _rebase_work_db(path, source, destination, control)
        return True
    original = _json_file(path, 64 << 20)
    changed = _relocate(original, source, destination)
    if changed != original:
        path.write_text(dump(changed), "utf-8")
        if changed != _json_file(path, 64 << 20):
            raise ValueError(f"Не удалось проверить пути в копии · {relative}")
        return True
    return False



def _copy_file(source, dst, control, report):
    digest = hashlib.sha256()
    with source.open("rb") as src:
        while block := src.read(4 << 20):
            checkpoint(control)
            dst.write(block)
            digest.update(block)
            report(len(block))
        dst.flush()
        os.fsync(dst.fileno())
    return digest.hexdigest()


def _discard_stage(stage, owned):
    # Partial files from an interrupted copy can have changed size. Check identity before unlinking.
    entries = {}
    for relative in owned:
        try:
            entry = _Entry.read(local_path(stage / relative))
            if (owned[relative].device, owned[relative].inode) == (entry.device, entry.inode):
                entries[relative] = entry
        except (OSError, ValueError):
            continue
    _remove_exact(stage, entries)
    try:
        stage.rmdir()
    except OSError:
        raise RuntimeError(f"Копия не опубликована. Остались временные файлы. · {stage}") from None


def move_library(store, destination, digest, *, confirmed=False, emit=None, control=None):
    """Publish one verified copy. Selection of the new root is a separate service operation."""
    if confirmed is not True:
        raise ValueError("Требуется явное подтверждение переноса.")
    checkpoint(control)
    plan, tree = _move_plan(store, destination)
    _confirm(plan, digest)
    dest = Path(plan["destination"])
    stage = local_path(dest.parent / (".forge-copy-" + new_id()), exists=False)
    stage.mkdir()
    owned, checksums = {}, {}
    done, last = 0, 0

    def report(size):
        nonlocal done, last
        done += size
        now = time.monotonic()
        if now - last >= 0.25:
            progress(emit, "Копирование с проверкой SHA-256", done, plan["bytes"])
            last = now

    try:
        progress(emit, "Подготовка копии", 0, plan["bytes"])
        for relative in sorted(tree.entries):
            checkpoint(control)
            info = tree.entries[relative]
            source = _assert_entry(store.root, relative, info)
            target = local_path(stage / relative, exists=False)
            if info.directory:
                target.mkdir()
            else:
                with target.open("xb") as dst:
                    owned[relative] = _Entry.read(target)
                    checksum = _copy_file(source, dst, control, report)
                _assert_entry(store.root, relative, info)
                if _update_managed(target, relative, store.root, dest, checksum, control):
                    checksum = sha256(target, control)
                os.utime(target, ns=(info.modified, info.modified))
                if target.stat().st_mtime_ns != info.modified:
                    raise ValueError("Файловая система назначения не сохраняет точность времени изменения.")
                checksums[relative] = checksum
            owned[relative] = _Entry.read(target)
        if getattr(store, "archived", False):
            for name in set(FOLDERS.values()):
                relative = Path(name)
                if relative not in tree.entries:
                    target = local_path(stage / relative, exists=False)
                    target.mkdir()
                    owned[relative] = _Entry.read(target)
        progress(emit, "Резервное копирование SQLite", done, plan["bytes"])
        checkpoint(control)
        catalog = Path(store.path.name)
        target = stage / catalog
        with target.open("xb"):
            pass
        owned[catalog] = _Entry.read(target)
        _backup_catalog(store, target, dest, tree, control)
        owned[catalog] = _Entry.read(target)
        checksums[catalog] = sha256(target, control)
        size = sum(entry.size for entry in owned.values())
        manifest = hashlib.sha256()
        verified = 0
        progress(emit, "Проверка новой библиотеки", verified, size)
        for relative, checksum in sorted(checksums.items()):
            checkpoint(control)
            path = _assert_entry(stage, relative, owned[relative])
            if sha256(path, control) != checksum:
                raise ValueError(f"Контрольная сумма копии не совпадает · {relative}")
            manifest.update(dump([str(relative), checksum]).encode())
            verified += owned[relative].size
            if time.monotonic() - last >= 0.25 or verified == size:
                progress(emit, "Сверка SHA-256", verified, size)
                last = time.monotonic()
        current, _ = _move_plan(store, destination, copied=True)
        _confirm(current, digest)
        snapshot = _scan(stage)
        if (snapshot.issues or set(snapshot.entries) != set(owned) - {catalog} or
                set(os.listdir(stage)) != set(FOLDERS.values()) | {catalog.name}):
            raise ValueError("Состав новой библиотеки изменился.")
        for relative, entry in snapshot.entries.items():
            previous = owned[relative]
            if ((entry.device, entry.inode) != (previous.device, previous.inode)
                    or not entry.directory and entry.signature() != previous.signature()):
                raise ValueError(_STALE)
        _assert_entry(stage, catalog, owned[catalog])
        checkpoint(control)
        if os.path.lexists(local_path(dest, exists=False)):
            raise ValueError("Папка назначения уже занята.")
        local_path(stage).rename(dest)
        return dict(source=plan["source"], destination=str(dest), bytes=size, count=len(checksums),
                    verified=True, manifest_sha256=manifest.hexdigest(), warnings=plan["warnings"])
    except BaseException:
        _discard_stage(stage, owned)
        raise
