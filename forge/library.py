"""Serialize library maintenance with API writes and worker dispatch."""
import sqlite3
import threading
import time
from contextlib import closing, contextmanager
from pathlib import Path

from . import pipeline, queue, storage
from .data.common import Interrupted, atomic, read_object, readonly
from .migration import ArchivedStore, chosen_library
from .paths import HOME, local_path, managed
from .store import Store, dump, log


def _existing_store(root):
    store = Store(local_path(root))
    if not store.path.is_file():
        raise ValueError("Не найден перенесённый каталог. Проверьте подключение диска.")
    try:
        storage._check_store(store)
        # A normal mode=ro connection can create an empty WAL and shared memory
        # in a closed library. Do not mark the previous library as busy on return.
        has_journal = any(Path(str(store.path) + suffix).exists() for suffix in ("-wal", "-shm", "-journal"))
        with (closing(readonly(store.path)) if has_journal else ArchivedStore(store.root).connection()) as db:
            tables = {r[0] for r in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    except sqlite3.DatabaseError:
        raise ValueError("Не удалось прочитать выбранную библиотеку.") from None
    if not {"items", "jobs", "settings", "events", "chats"} <= tables:
        raise ValueError("Выбранная база не относится к библиотеке студии.")
    return store


def current_home(session, initial=HOME):
    path = managed(session, "library.json")
    if not path.exists():
        return initial
    selected = read_object(path, limit=16384)
    if not isinstance(selected.get("initial"), str) or not isinstance(selected.get("root"), str):
        raise ValueError("Повреждена настройка расположения библиотеки.")
    # A distinct launcher profile must never inherit another test or user's library.
    if Path(selected["initial"]) != initial:
        return initial
    return _existing_store(selected["root"]).root


def switch(studio, session, dest, *, returning=False):
    if session is None:
        raise ValueError("Переключение доступно в настольной студии.")
    current = local_path(session, exists=False)
    current.mkdir(exist_ok=True, parents=True)
    path = managed(current, "library.json")
    initial = studio.library.initial
    if current_home(session, initial) != studio.store.root:
        raise ValueError("Местоположение изменилось вне студии. Проверенная копия сохранена.")
    store = _existing_store(dest).initialize()
    pipeline.initialize(store)
    dispatcher = queue.Dispatcher(store)
    with store.connection(write=True) as db:
        if returning and db.execute("SELECT 1 FROM jobs WHERE status='queued' LIMIT 1").fetchone():
            from .store import set_setting
            set_setting(db, "queue_paused", True)
        log(db, "Открыта проверенная копия · " + str(dest))
    record = dict(initial=str(initial), root=str(dest), previous=str(studio.store.root))
    atomic(path, dump(record).encode("utf-8"))
    studio.store, studio.dispatcher = store, dispatcher


class Library:
    def __init__(self, store, session=None, initial=None):
        self.session = session
        self.initial = Path(initial or store.root)
        self.lock = threading.Lock()
        self.writers = 0
        self.active = False
        self.transfer = {"status": "idle"}
        self.cancel = threading.Event()

    @contextmanager
    def access(self, *, exclusive=False):
        with self.lock:
            if self.active or exclusive and self.writers:
                raise ValueError("Выполняется операция с библиотекой. Дождитесь завершения и повторите.")
            if exclusive:
                self.active = True
            self.writers += 1
        try:
            yield
        finally:
            with self.lock:
                self.writers -= 1
                if exclusive:
                    self.active = False

    def previous(self, studio):
        if self.session is None:
            return None
        path = managed(self.session, "library.json")
        if path.is_file():
            record = read_object(path, limit=16384)
            if (record.get("initial") == str(self.initial) and record.get("root") == str(studio.store.root)
                    and isinstance(record.get("previous"), str)):
                return record["previous"]
        return None

    @staticmethod
    def check_idle(store):
        with store.connection() as db:
            if db.execute("SELECT 1 FROM jobs WHERE status='running' LIMIT 1").fetchone():
                raise ValueError("Приостановите активные задачи перед переносом.")
        if pipeline.busy(store):
            raise ValueError("Приостановите активную цепочку задач.")

    def start(self, studio, p, *, importing=False):
        if p.get("confirmed") is not True or type(p.get("activate")) is not bool:
            raise ValueError("Проверьте список файлов и подтвердите копирование.")
        if p["activate"] and self.session is None:
            raise ValueError("Переключение доступно в настольной студии.")
        with self.lock:
            if self.active or self.writers:
                raise ValueError("Дождитесь завершения текущей операции с файлами.")
            self.active = True
        try:
            self.check_idle(studio.store)
            source = (chosen_library(studio.store, p["source"], p["destination"], self.session)
                      if importing else studio.store)
            preview = storage.preview_move(source, p["destination"])
            if not preview["possible"] or p["digest"] != preview["digest"]:
                raise ValueError("Проверка устарела. Ещё раз проверьте назначение и список объектов.")
            self.cancel.clear()
            self.transfer = dict(status="running", stage="Подготовка", total=preview["bytes"], done=0,
                                 source=preview["source"], destination=preview["destination"])
            threading.Thread(target=self.copy, args=(studio, source, dict(p)), daemon=False,
                             name="forge-library-copy").start()
            return self.transfer
        except Exception:
            self.active = False
            raise

    def copy(self, studio, source, p):
        from .worker import safe_error

        def emit(event):
            self.transfer = self.transfer | event

        try:
            result = storage.move_library(source, p["destination"], p["digest"], confirmed=True,
                emit=emit, control=lambda: "stop" if self.cancel.is_set() else "run")
            if p["activate"]:
                switch(studio, self.session, result["destination"])
            emit(dict(status="completed", result=result, activated=p["activate"],
                      migrated=isinstance(source, ArchivedStore), stage="Копия проверена"))
        except Interrupted:
            emit(dict(status="stopped", stage="Копирование отменено"))
        except Exception as exc:
            emit(dict(status="failed", stage="Копирование прервано", error=safe_error(exc)))
        finally:
            studio.last_seen = time.monotonic()
            self.active = False

    def command(self, studio, name, p):
        if name == "storage_status":
            return self.transfer | dict(previous=self.previous(studio))
        if name == "storage_cancel":
            if self.transfer["status"] == "running":
                self.cancel.set()
            return self.transfer
        if name in ("storage_move", "storage_import"):
            return self.start(studio, p, importing=name=="storage_import")
        with self.access(exclusive=name in ("storage_cleanup", "storage_return")):
            store = studio.store
            if name == "storage_return":
                previous = self.previous(studio)
                if not previous or p.get("previous") != previous or p.get("confirmed") is not True:
                    raise ValueError("Проверьте путь и подтвердите возврат к предыдущей библиотеке.")
                self.check_idle(store)
                target = ArchivedStore(local_path(previous))
                target.snapshot()
                self.check_idle(target)
                switch(studio, self.session, target.root, returning=True)
                self.transfer = {"status": "idle"}
                return dict(root=str(target.root))
            if name == "storage_preview_import":
                source = chosen_library(store, p["source"], p["destination"], self.session)
                return storage.preview_move(source, p["destination"])
            if name == "storage_inventory":
                return storage.inventory(store)
            if name == "storage_preview":
                return storage.preview_cleanup(store, p["keys"])
            if name == "storage_cleanup":
                return storage.cleanup(store, p["keys"], p["digest"], confirmed=p.get("confirmed") is True)
            if name == "storage_preview_move":
                return storage.preview_move(store, p["destination"])
        raise ValueError("Неизвестное действие с хранилищем.")
