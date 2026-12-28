"""Общие операции с локальными артефактами. Внешние пути только для чтения."""
import hashlib
import json
import math
import os
import shutil
import sqlite3
import tempfile
import time
from contextlib import contextmanager
from pathlib import Path

from forge.paths import local_path


class Interrupted(RuntimeError):
    def __init__(self, action):
        self.action = action
        super().__init__("Задача приостановлена" if action == "pause" else "Задача остановлена")


def checkpoint(control):
    if control:
        action = control()
        if action in ("pause", "stop"):
            raise Interrupted(action)
        return action


@contextmanager
def sqlite_control(db, control):
    """Make long SQLite sorting/indexing work cancellable without polling on every row."""
    if not control:
        yield
        return
    cancelled = None
    checked = time.monotonic()

    def guard():
        nonlocal checked, cancelled
        if time.monotonic() - checked >= 0.3:
            checked = time.monotonic()
            try:
                checkpoint(control)
            except Interrupted as exc:
                cancelled = exc
                return 1
        return 0

    db.set_progress_handler(guard, 50_000)
    try:
        yield
    except sqlite3.OperationalError:
        if cancelled:
            raise cancelled from None
        raise
    finally:
        db.set_progress_handler(None, 0)


def progress(emit, stage, done, total=None, **kw):
    if emit:
        emit(dict(stage=stage, done=done, total=total, **kw))


def local(path):
    path = Path(path)
    path = local_path(path if path.anchor else path.absolute(), exists=False)
    if path.exists() and not (path.is_dir() or path.is_file()):
        raise ValueError("Нужен обычный файл или каталог")
    return path


def available(out, required=0):
    if shutil.disk_usage(out).free < required + (128 << 20):
        raise ValueError("Недостаточно места на диске с учётом резерва 128 МиБ")


def output(out):
    out = local(out)
    out.mkdir(parents=True, exist_ok=True)
    for entry in out.iterdir():
        local(entry)
        if entry.is_file() and entry.stat().st_nlink > 1:
            raise ValueError("В каталоге результата есть файл с несколькими жёсткими ссылками")
    if (out / "meta.json").exists():
        raise ValueError("Результат уже сохранён. Выберите другой каталог")
    available(out)
    return out


def sha256(path, control=None):
    with path.open("rb") as stream:
        if not control:
            return hashlib.file_digest(stream, "sha256").hexdigest()
        digest = hashlib.sha256()
        while block := stream.read(4 << 20):
            checkpoint(control)
            digest.update(block)
        return digest.hexdigest()


def check_file(path, info, control=None):
    path = local(path)
    checkpoint(control)
    if (not path.is_file() or path.stat().st_nlink != 1 or path.stat().st_size != info.get("bytes")
            or sha256(path, control) != info.get("sha256")):
        raise ValueError(f"Нарушена целостность файла {path.name}. Создайте результат заново")


def atomic(path, data):
    path = local(path)
    if path.exists() and path.stat().st_nlink != 1:
        raise ValueError("Файл результата содержит несколько жёстких ссылок")
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        tmp = Path(f.name)
        try:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        except BaseException:
            f.close()
            tmp.unlink(missing_ok=True)
            raise
    try:
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def save_json(path, data):
    atomic(path, json.dumps(data, ensure_ascii=False, allow_nan=False).encode("utf-8"))
    return data


def _unique(pairs):
    item = dict(pairs)
    if len(item) != len(pairs):
        raise ValueError("Повтор ключа в JSON")
    return item


def _finite(value):
    number = float(value)
    if not math.isfinite(number):
        raise ValueError("Число вне диапазона JSON")
    return number


def strict_loads(raw):
    return json.loads(raw, object_pairs_hook=_unique, parse_constant=_finite, parse_float=_finite)


def read_object(path, *, limit=64 << 20):
    """Read a bounded, local object from a managed metadata or restart file."""
    path = local(path)
    if not path.is_file():
        raise ValueError("Служебный файл не найден")
    info = path.stat()
    if info.st_nlink != 1 or info.st_size > limit:
        raise ValueError("Служебный файл отсутствует, слишком велик или содержит ссылку")
    try:
        with path.open("rb") as stream:
            raw = stream.read(info.st_size + 1)
        if len(raw) != info.st_size:
            raise ValueError
        value = strict_loads(raw)
        if not isinstance(value, dict):
            raise ValueError
        return value
    except (ValueError, RecursionError):
        raise ValueError("Повреждён служебный файл. Восстановите исходную версию") from None


def metadata(path):
    return read_object(Path(path) / "meta.json")


def reviewed(dataset):
    meta = metadata(dataset)
    if meta.get("review_required"):
        raise ValueError("Сначала подтвердите проверенные синтетические примеры в отдельной версии")
    return meta


def sqlite_path(path):
    """SQLite may access its own adjacent journal and WAL independently of the main file."""
    path = local(path)
    for suffix in ("", "-journal", "-wal", "-shm"):
        entry = local(path.with_name(path.name + suffix)) if suffix else path
        if entry.exists() and (not entry.is_file() or entry.stat().st_nlink != 1):
            raise ValueError("Вместо файла базы или журнала обнаружена ссылка или каталог")
    return path


def readonly(path, *, check_same_thread=True):
    db = sqlite3.connect(sqlite_path(path).as_uri() + "?mode=ro", uri=True, check_same_thread=check_same_thread)
    db.row_factory = sqlite3.Row
    db.execute("PRAGMA trusted_schema=OFF")
    db.execute("PRAGMA query_only=ON")
    return db


def bounded_int(value, lo, hi, name):
    if isinstance(value, bool) or not isinstance(value, int) or not lo <= value <= hi:
        raise ValueError(f"{name} должно быть целым числом от {lo} до {hi}")
    return value
