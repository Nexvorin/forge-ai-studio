"""SQLite is the shared source of truth for the UI service and workers."""
import json
import sqlite3
import stat
import time
import uuid
from contextlib import contextmanager
from pathlib import Path
from .redaction import diagnostic_text

from .paths import FOLDERS, HOME, identifier, local_path, managed, record_path

SCHEMA = """
CREATE TABLE IF NOT EXISTS settings(key TEXT PRIMARY KEY, value TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS items(
 id TEXT PRIMARY KEY, kind TEXT NOT NULL, name TEXT NOT NULL, path TEXT UNIQUE NOT NULL,
 created REAL NOT NULL, updated REAL NOT NULL, meta TEXT NOT NULL,
 favorite INTEGER NOT NULL DEFAULT 0, tags TEXT NOT NULL DEFAULT '[]', notes TEXT NOT NULL DEFAULT ''
);
CREATE TABLE IF NOT EXISTS jobs(
 id TEXT PRIMARY KEY, kind TEXT NOT NULL, name TEXT NOT NULL, params TEXT NOT NULL,
 created REAL NOT NULL, updated REAL NOT NULL, started REAL, ended REAL,
 status TEXT NOT NULL DEFAULT 'queued', device TEXT NOT NULL, command TEXT NOT NULL DEFAULT 'run',
 stage TEXT NOT NULL DEFAULT 'В очереди', progress REAL, error TEXT, result TEXT NOT NULL DEFAULT '{}',
 latest TEXT NOT NULL DEFAULT '{}', priority INTEGER NOT NULL, after TEXT NOT NULL, run_at REAL,
 pid INTEGER, birth REAL, attempt INTEGER NOT NULL DEFAULT 0,
 favorite INTEGER NOT NULL DEFAULT 0, tags TEXT NOT NULL DEFAULT '[]', notes TEXT NOT NULL DEFAULT ''
);
CREATE INDEX IF NOT EXISTS jobs_pending ON jobs(status, priority DESC, created);
CREATE TABLE IF NOT EXISTS events(
 seq INTEGER PRIMARY KEY, job TEXT NOT NULL REFERENCES jobs(id),
 kind TEXT NOT NULL, time REAL NOT NULL, payload TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS event_hist ON events(job,kind,seq);
CREATE TABLE IF NOT EXISTS activity(time REAL NOT NULL, text TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS chats(
 id TEXT PRIMARY KEY, name TEXT NOT NULL, model TEXT NOT NULL REFERENCES items(id),
 checkpoint TEXT NOT NULL, knowledge TEXT REFERENCES items(id),
 options TEXT NOT NULL, created REAL NOT NULL, updated REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS messages(
 id TEXT PRIMARY KEY, chat TEXT NOT NULL REFERENCES chats(id), role TEXT NOT NULL,
 content TEXT NOT NULL, meta TEXT NOT NULL, created REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS chat_hist ON messages(chat,created);
CREATE TABLE IF NOT EXISTS ratings(id TEXT PRIMARY KEY, score INTEGER NOT NULL CHECK(score BETWEEN 1 AND 5));
CREATE TABLE IF NOT EXISTS sensors(time REAL PRIMARY KEY, data TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS teachers(
 id TEXT PRIMARY KEY, name TEXT NOT NULL, meta TEXT NOT NULL, probe TEXT,
 created REAL NOT NULL, updated REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS studies(
 id TEXT PRIMARY KEY, name TEXT NOT NULL, version INTEGER NOT NULL, parent TEXT REFERENCES studies(id),
 created REAL NOT NULL, params TEXT NOT NULL, tests TEXT NOT NULL, final TEXT NOT NULL,
 snapshot TEXT REFERENCES items(id), phase TEXT NOT NULL DEFAULT 'created'
);
CREATE TABLE IF NOT EXISTS candidates(
 id TEXT PRIMARY KEY, study TEXT NOT NULL REFERENCES studies(id), job TEXT NOT NULL REFERENCES jobs(id),
 slot INTEGER NOT NULL, variant INTEGER NOT NULL, revision INTEGER NOT NULL, stage INTEGER NOT NULL,
 teacher TEXT NOT NULL, status TEXT NOT NULL, created REAL NOT NULL, updated REAL NOT NULL,
 candidate TEXT NOT NULL, validation TEXT NOT NULL, origin TEXT NOT NULL, comment TEXT NOT NULL DEFAULT '',
 judge TEXT, score INTEGER, UNIQUE(study,slot,variant,revision)
);
CREATE UNIQUE INDEX IF NOT EXISTS one_choice ON candidates(study,slot) WHERE status='accepted';
CREATE INDEX IF NOT EXISTS review ON candidates(study,status,slot);
CREATE TABLE IF NOT EXISTS decisions(
 id INTEGER PRIMARY KEY, candidate TEXT NOT NULL REFERENCES candidates(id),
 time REAL NOT NULL, action TEXT NOT NULL, previous TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS usage(
 job TEXT NOT NULL REFERENCES jobs(id), study TEXT NOT NULL REFERENCES studies(id),
 attempt INTEGER NOT NULL, seconds REAL NOT NULL, tokens INTEGER NOT NULL, energy REAL,
 bytes INTEGER NOT NULL, requests INTEGER NOT NULL, reserved INTEGER NOT NULL DEFAULT 0,
 PRIMARY KEY(job, attempt)
);
CREATE INDEX IF NOT EXISTS consumption ON usage(study);
CREATE TABLE IF NOT EXISTS power_day(
 day TEXT NOT NULL, job TEXT NOT NULL REFERENCES jobs(id), kwh REAL, seconds REAL NOT NULL,
 cost REAL, incomplete INTEGER NOT NULL, PRIMARY KEY(day, job)
);
CREATE TABLE IF NOT EXISTS preferences(
 id TEXT PRIMARY KEY, study TEXT NOT NULL REFERENCES studies(id),
 chosen TEXT NOT NULL REFERENCES candidates(id), rejected TEXT NOT NULL REFERENCES candidates(id),
 created REAL NOT NULL, revoked REAL
);
CREATE UNIQUE INDEX IF NOT EXISTS active_preference ON preferences(chosen, rejected) WHERE revoked IS NULL;
CREATE INDEX IF NOT EXISTS study_preferences ON preferences(study,revoked);
PRAGMA user_version=4;
"""
DEFAULTS = {
    "tariff": None, "gpu_temp": None, "hysteresis": 5, "disk_gb": 2,
    "ram_gb": None, "vram_gb": None, "energy_kwh": None, "busy_guard": True,
    "busy_threshold": 65, "device": "cpu", "threads": 2, "profile": "balanced",
    "endpoint": "http://127.0.0.1:1234/v1", "local_model": "", "expert": False,
}
JSON_FIELDS = {"meta", "params", "result", "latest", "after", "tags", "options"}


def new_id():
    return uuid.uuid4().hex


def dump(data):
    return json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",", ":"))


def row(raw):
    data = dict(raw)
    if data.get("error"):
        data["error"] = diagnostic_text(data["error"])
    if data.get("stage"):
        data["stage"] = diagnostic_text(data["stage"])
    for key in JSON_FIELDS & data.keys():
        data[key] = json.loads(data[key])
    if "favorite" in data:
        data["favorite"] = bool(data["favorite"])
    return data


def title(value):
    if not isinstance(value, str) or not value.strip() or len(value) > 180:
        raise ValueError("Введите название длиной от 1 до 180 символов.")
    return value.strip()


def log(db, message):
    db.execute("INSERT INTO activity VALUES(?, ?)", (time.time(), diagnostic_text(message)))


def setting(db, key, fallback=None):
    result = db.execute("SELECT value FROM settings WHERE key=?", (key,)).fetchone()
    return json.loads(result[0]) if result else fallback


def set_setting(db, key, value):
    db.execute("INSERT OR REPLACE INTO settings VALUES(?, ?)", (key, dump(value)))


def get(db, table, key):
    if table not in ("items", "jobs", "chats", "messages"):
        raise ValueError("Неизвестная коллекция.")
    found = db.execute(f"SELECT * FROM {table} WHERE id=?", (identifier(key),)).fetchone()
    if not found:
        raise ValueError("Объект не найден в лаборатории.")
    return row(found)


class Store:
    def __init__(self, root=HOME):
        self.root = local_path(Path(root), exists=False)
        self.path = managed(self.root, "studio.sqlite3")

    def initialize(self):
        self.root.mkdir(parents=True, exist_ok=True)
        for folder in FOLDERS.values():
            managed(self.root, folder).mkdir(exist_ok=True)
        with self.connection() as db:
            if db.execute("PRAGMA user_version").fetchone()[0] > 4:
                raise RuntimeError("Хранилище создано более новой версией студии.")
            db.execute("PRAGMA journal_mode=WAL")
            db.executescript(SCHEMA)
        return self

    @contextmanager
    def connection(self, *, write=False):
        # Explicit transactions keep the read/validate/write of a queue command indivisible.
        for suffix in ("", "-shm", "-wal", "-journal"):
            path = local_path(str(self.path) + suffix, exists=False)
            try:
                info = path.lstat()
            except FileNotFoundError:
                continue
            if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
                raise ValueError("Небезопасный файл базы данных. Проверьте каталог библиотеки.")
        db = sqlite3.connect(self.path, timeout=10, isolation_level=None)
        db.row_factory = sqlite3.Row
        try:
            db.execute("PRAGMA trusted_schema=OFF")
            db.execute("PRAGMA foreign_keys=ON")
            db.execute("PRAGMA synchronous=FULL")
            if write:
                db.execute("BEGIN IMMEDIATE")
            yield db
            if db.in_transaction:
                db.commit()
        finally:
            db.close()

    def directory(self, kind, key):
        return managed(self.root, Path(FOLDERS[kind]) / identifier(key))

    def settings(self):
        with self.connection() as db:
            return DEFAULTS | setting(db, "preferences", {})

    def job(self, key):
        with self.connection() as db:
            return get(db, "jobs", key)

    def item(self, key, kind=None):
        with self.connection() as db:
            item = get(db, "items", key)
        if kind and item["kind"] != kind:
            raise ValueError("Выбран объект другого типа.")
        item["path"] = str(managed(self.root, record_path(item["kind"], item["path"])))
        return item

    def path_for(self, key, kind):
        return Path(self.item(key, kind)["path"])

    def register(self, kind, name, path, meta, *, key=None, replace=False):
        key = identifier(key) if key else new_id()
        now = time.time()
        if not isinstance(path, (str, Path)) or not Path(path).is_relative_to(self.root):
            raise ValueError("Неверный каталог результата.")
        relative = record_path(kind, Path(path).relative_to(self.root))
        managed(self.root, relative)
        sql = """INSERT INTO items(id,kind,name,path,created,updated,meta)
                 VALUES(?,?,?,?,?,?,?)"""
        if replace:
            sql += """ ON CONFLICT(id) DO UPDATE SET updated=excluded.updated,meta=excluded.meta
                       WHERE items.kind=excluded.kind AND items.path=excluded.path"""
        with self.connection(write=True) as db:
            result = db.execute(sql, (key, kind, title(name), str(relative), now, now, dump(meta)))
            if not result.rowcount:
                raise ValueError("Идентификатор уже относится к другому результату.")
            if not replace:
                log(db, "Добавлено в библиотеку · " + name)
        return key

    def event(self, job, kind, payload):
        if kind == "warning" and isinstance(payload, dict) and "message" in payload:
            payload = {**payload, "message": diagnostic_text(payload["message"])}
        with self.connection() as db:
            db.execute("INSERT INTO events(job,kind,time,payload) VALUES(?,?,?,?)",
                       (job, kind, time.time(), dump(payload)))

    def annotate(self, data):
        key = identifier(data.get("id"))
        updates = {}
        if "name" in data:
            updates["name"] = title(data["name"])
        if "favorite" in data:
            if type(data["favorite"]) is not bool:
                raise ValueError("Некорректное значение избранного.")
            updates["favorite"] = data["favorite"]
        if "notes" in data:
            if not isinstance(data["notes"], str) or len(data["notes"]) > 50_000:
                raise ValueError("Сократите заметку до 50 000 символов.")
            updates["notes"] = data["notes"]
        if "tags" in data:
            if not isinstance(data["tags"], list) or len(data["tags"]) > 30:
                raise ValueError("Допустимо до 30 меток.")
            updates["tags"] = dump(list(dict.fromkeys(title(tag) for tag in data["tags"])))
        if not updates:
            raise ValueError("Не указаны изменения.")
        with self.connection(write=True) as db:
            for table in ("items", "jobs"):
                parts = ", ".join(f"{key}=?" for key in updates)
                if db.execute(f"UPDATE {table} SET {parts}, updated=? WHERE id=?",
                              (*updates.values(), time.time(), key)).rowcount:
                    log(db, "Изменены свойства · " + get(db, table, key)["name"])
                    break
            else:
                raise ValueError("Объект не найден.")
        return self.item(key) if table == "items" else self.job(key)
