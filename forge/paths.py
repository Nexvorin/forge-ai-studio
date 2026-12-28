"""Local paths and the boundary between source data and managed files."""
import os
import re
import stat
from pathlib import Path

from .modules import OUTPUTS

PROJECT = Path(__file__).resolve().parents[1]
AI = Path(os.environ.get("FORGE_AI_ROOT") or Path(os.environ.get("LOCALAPPDATA", Path.home())) / "ForgeAIStudio" / "Data")
HOME = Path(os.environ.get("FORGE_HOME") or AI / "Experiments" / "ForgeStudio")
CACHE = Path(os.environ.get("FORGE_CACHE") or AI / "Cache" / "ForgeStudio")
MYAI = AI / "Models" / "myai"
MYAI_LOG = AI / "Training" / "myai" / "train.log"
FOLDERS = {
    **OUTPUTS,
    "model": "models", "dataset": "datasets", "tokenizer": "tokenizers",
    "knowledge": "knowledge", "download": "downloads", "export": "exports",
    "recipe": "recipes", "suite": "suites", "run": "runs", "pack": "packs",
    "log": "logs", "report": "reports", "distill": "distillation",
}


def identifier(value):
    if not isinstance(value, str) or not re.fullmatch(r"[0-9a-f]{32}", value):
        raise ValueError("Некорректный идентификатор объекта.")
    return value


def is_link(path):
    try:
        info = path.lstat()
    except FileNotFoundError:
        return False
    return stat.S_ISLNK(info.st_mode) or (os.name == "nt" and bool(
        info.st_file_attributes & stat.FILE_ATTRIBUTE_REPARSE_POINT
    ))


def local_path(value, *, exists=True):
    """Reject UNC, device paths, streams, traversal and junctions before opening."""
    if not isinstance(value, (str, Path)) or not str(value).strip():
        raise ValueError("Укажите путь к локальному файлу или папке.")
    raw = str(value)
    path = Path(raw)
    if (not path.is_absolute() or raw.startswith(("\\\\", "//")) or "\0" in raw
            or ".." in path.parts or path == Path(path.anchor)
            or any(":" in part or part.endswith((" ", ".")) for part in path.parts[1:])):
        raise ValueError("Нужен полный локальный путь без переходов между каталогами.")
    if os.name == "nt":
        import ctypes
        if any(Path(part).is_reserved() for part in path.parts[1:]):
            raise ValueError("Путь содержит зарезервированное имя устройства Windows.")
        if not re.fullmatch(r"[A-Za-z]:", path.drive) or ctypes.windll.kernel32.GetDriveTypeW(path.anchor) == 4:
            raise ValueError("Сетевые диски не поддерживаются. Выберите локальный файл.")
    try:
        for part in (*reversed(path.parents), path):
            if is_link(part):
                raise ValueError("Путь содержит ссылку или точку подключения.")
        if exists and not (path.is_file() or path.is_dir()):
            raise ValueError(f"Файл или папка не найдены: {path.name}")
    except OSError as exc:
        raise ValueError("Путь недоступен. Проверьте имя и права чтения.") from exc
    return path


def managed(root, relative):
    if not isinstance(relative, (str, Path)) or Path(relative).anchor:
        raise ValueError("Объект находится вне хранилища.")
    path = root / relative
    if not path.is_relative_to(root) or path == root:
        raise ValueError("Объект находится вне хранилища.")
    return local_path(path, exists=False)


def record_path(kind, value):
    """Keep live records, 0.2 imports and maintenance on the same path rules."""
    if not isinstance(kind, str) or kind not in FOLDERS or not isinstance(value, (str, Path)):
        raise ValueError("Некорректный путь записи библиотеки.")
    relative = Path(value)
    if (relative.anchor or len(relative.parts) != 2 or not re.fullmatch(r"[0-9a-f]{32}", relative.name)
            or (relative.parts[0] != FOLDERS[kind] and
                not (kind in ("model", "vision_model", "imaging_model") and relative.parts[0] == "runs"))):
        raise ValueError("Некорректный путь записи библиотеки.")
    return relative


def safe_child(root, name):
    if not isinstance(name, str) or not re.fullmatch(r"[\w.-]{1,180}", name) or name in (".", ".."):
        raise ValueError("Недопустимое имя версии.")
    return managed(root, name)
