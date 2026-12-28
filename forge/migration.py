"""Read a closed, explicitly chosen Forge 0.2/0.3 library without opening it for writing."""
import json
import os
import sqlite3
from contextlib import closing, contextmanager
from functools import lru_cache
from pathlib import Path

from . import storage
from .data.common import sha256
from .modules import OUTPUTS
from .paths import FOLDERS, identifier, local_path
from .pipeline import PIPELINE_SCHEMA
from .planning import KINDS
from .preferences import validate_interface, validate_preferences
from .store import SCHEMA, Store, dump, setting


def _schema(db):
    # Compare against a schema created by the same SQLite runtime, never replay imported SQL.
    return frozenset((kind, name, table, " ".join(sql.split())) for kind, name, table, sql in db.execute(
        "SELECT type,name,tbl_name,sql FROM sqlite_schema WHERE sql IS NOT NULL"))


@lru_cache(maxsize=2)
def expected_schema(pipelines):
    with closing(sqlite3.connect(":memory:")) as db:
        db.executescript(SCHEMA)
        if pipelines:
            db.execute(PIPELINE_SCHEMA)
        return _schema(db)


def _records(db):
    validate_preferences(setting(db, "preferences", {}))
    validate_interface(setting(db, "interface", {}))
    if type(setting(db, "queue_paused", False)) is not bool:
        raise ValueError("Нарушена структура настроек очереди.")
    if db.execute("SELECT 1 FROM jobs WHERE status='running' LIMIT 1").fetchone():
        raise ValueError("Завершите или приостановите задачи в исходной студии и закройте её.")
    for row in db.execute("SELECT id,kind,path,meta,tags FROM items"):
        identifier(row["id"])
        storage._record_path(row)
        for key, shape in (("meta", dict), ("tags", list)):
            data = json.loads(row[key])
            if not isinstance(data, shape):
                raise ValueError("Повреждено описание объекта библиотеки.")
            dump(data)
    for row in db.execute("SELECT id,kind,status,params,result,latest,after,tags FROM jobs"):
        identifier(row["id"])
        if (row["kind"] not in KINDS or row["status"] not in
                ("queued", "interrupted", "stopped", "completed", "failed", "paused")):
            raise ValueError("В библиотеке найдена задача неизвестного типа или состояния.")
        for key, shape in (("params", dict), ("result", dict), ("latest", dict), ("after", list), ("tags", list)):
            data = json.loads(row[key])
            if not isinstance(data, shape):
                raise ValueError("Повреждены сведения о задаче.")
            dump(data)


class ArchivedStore(Store):
    """Only for verified copies of paused libraries. SQLite must not create even a sidecar."""
    archived = True

    def initialize(self):
        raise ValueError("Исходная библиотека доступна только для чтения.")

    def check_closed(self):
        storage._check_store(self)
        if any(os.path.lexists(str(self.path) + suffix) for suffix in ("-wal", "-shm", "-journal")):
            raise ValueError("Найден журнал SQLite. Закройте исходную студию штатно и повторите проверку.")

    @contextmanager
    def connection(self, *, write=False):
        if write:
            raise ValueError("Исходная библиотека доступна только для чтения.")
        self.check_closed()
        try:
            with closing(sqlite3.connect(self.path.as_uri() + "?mode=ro&immutable=1", uri=True)) as db:
                db.row_factory = sqlite3.Row
                db.execute("PRAGMA trusted_schema=OFF")
                db.execute("PRAGMA query_only=ON")
                db.execute("PRAGMA cell_size_check=ON")
                db.setlimit(sqlite3.SQLITE_LIMIT_LENGTH, 128 << 20)
                if (db.execute("PRAGMA user_version").fetchone()[0] != 4 or
                        _schema(db) != expected_schema(bool(storage._has_pipelines(db)))):
                    raise ValueError("Нужна библиотека Forge AI Studio 0.2 или 0.3 без сторонних изменений схемы.")
                yield db
        except sqlite3.DatabaseError as exc:
            raise ValueError("База выбранной библиотеки повреждена или несовместима.") from exc

    def snapshot(self):
        self.check_closed()
        catalog = storage._Entry.read(self.path)
        checksum = sha256(self.path)
        with self.connection() as db:
            storage._integrity(db)
            _records(db)
            counts = dict(objects=db.execute("SELECT count(*) FROM items").fetchone()[0],
                          jobs=db.execute("SELECT count(*) FROM jobs").fetchone()[0],
                          queued=db.execute("SELECT count(*) FROM jobs WHERE status='queued'").fetchone()[0])
        self.check_closed()
        storage._assert_entry(self.root, Path(self.path.name), catalog)
        # 0.2 shipped without the six optional vision/imaging directories.
        starts = [Path(name) for name in FOLDERS.values()
                  if name not in OUTPUTS.values() or os.path.lexists(self.root / name)]
        return checksum, counts, starts


def chosen_library(active, source, destination, session):
    root, target = local_path(source), local_path(destination, exists=False)
    for protected in (active.root, session):
        if not protected:
            continue
        for path in (root, target):
            if protected.is_relative_to(path) or path.is_relative_to(protected):
                raise ValueError("Выберите отдельные папки вне открытой библиотеки и её служебного каталога.")
    return ArchivedStore(root)
