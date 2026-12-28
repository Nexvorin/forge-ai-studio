"""Provision pinned offline GGUF components only after an explicit local file selection."""
import hashlib
import os
import shutil
import stat
import tempfile
import threading
from pathlib import Path

import psutil

from . import runners
from .ml import install_gguf as converter
from .paths import local_path

_LOCK = threading.Lock()
_EXISTING = "Файл или папка компонента уже существует. Перезапись отключена."
_BAD = "Нужен оригинальный ZIP указанной версии с совпадающей SHA-256."
_SPACE = "Не хватает места для компонента и резерва. Проверьте свободное место и лимиты."
_MEMORY = "Недостаточно свободной памяти для безопасной проверки архива."


def describe():
    info = runners.installation()
    try:
        converter.converter()
        status, issue = "ready", None
    except (ValueError, OSError):
        if not os.path.lexists(converter.HOME / "source"):
            status, issue = "missing", converter.MISSING
        else:
            status, issue = "unverified", converter.UNVERIFIED
    runtime = dict(kind="llama", url=info["llama_url"], sha256=info["llama_sha256"],
                   license=info["llama_license"], status=info["llama_status"], reason=info["reason"],
                   size=info["llama_bytes"], filename=info["llama_archive"], reserve=128 << 20)
    export = dict(kind="converter", url=converter.SOURCE_URL, sha256=converter.ARCHIVE_SHA256,
                  license="MIT", status=status, reason=issue, size_limit=converter.MAX_SOURCE,
                  filename=f"llama.cpp-{converter.REVISION}.zip", reserve=128 << 20)
    return dict(folder=info["llama_folder"], components=[runtime, export])


def _archive(value, kind):
    path = local_path(value)
    entry = path.lstat()
    limit = converter.MAX_SOURCE if kind == "converter" else runners.LLAMA_BYTES
    expected = converter.ARCHIVE_SHA256 if kind == "converter" else runners.LLAMA_SHA256
    if (path.suffix.lower() != ".zip" or not stat.S_ISREG(entry.st_mode) or entry.st_nlink != 1
            or not 1 <= entry.st_size <= limit or (kind == "llama" and entry.st_size != limit)):
        raise ValueError(_BAD)
    if psutil.virtual_memory().available < (256 << 20) + 2 * entry.st_size:
        raise ValueError(_MEMORY)
    with path.open("rb") as f:
        blob = f.read(limit + 1)
    if len(blob) != entry.st_size or hashlib.sha256(blob).hexdigest() != expected:
        raise ValueError(_BAD)
    return blob


def install(store, p):
    if (set(p) != {"kind", "path", "confirmed"} or p.get("confirmed") is not True
            or p.get("kind") not in ("llama", "converter")):
        raise ValueError("Выберите архив и подтвердите установку компонента.")
    if os.name != "nt":
        raise ValueError(runners.LLAMA_UNSUPPORTED)
    kind = p["kind"]
    with _LOCK:
        home = local_path(runners.LLAMA_FOLDER, exists=False)
        dest = local_path(home / ("source" if kind == "converter" else runners.LLAMA_ARCHIVE), exists=False)
        if os.path.lexists(dest):
            raise ValueError(_EXISTING)
        blob = _archive(p["path"], kind)
        # No model weights, downloaded installer scripts, or executable invocation.
        data = converter._bundle(blob) if kind == "converter" else None
        home.mkdir(parents=True, exist_ok=True)
        reserve = max(128 << 20, round(store.settings()["disk_gb"] * (1 << 30)))
        if shutil.disk_usage(home).free < reserve + (128 << 20) + len(blob):
            raise ValueError(_SPACE)
        with tempfile.TemporaryDirectory(dir=local_path(home), prefix=".component-") as stage:
            item = local_path(Path(stage) / dest.name, exists=False)
            if data is not None:
                converter._materialize(item, data)
            else:
                with item.open("xb") as f:
                    f.write(blob)
                    f.flush()
                    os.fsync(f.fileno())
                if hashlib.sha256(item.read_bytes()).hexdigest() != runners.LLAMA_SHA256:
                    raise ValueError(_BAD)
            # Windows rename fails if the destination appeared after the initial check.
            if os.path.lexists(local_path(dest, exists=False)):
                raise ValueError(_EXISTING)
            local_path(item).rename(dest)
        return describe()
