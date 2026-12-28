"""Opt-in llama.cpp source importer. Never run on application startup."""
import argparse
import hashlib
from io import BytesIO
import os
from pathlib import Path
import runpy
import stat
import sys
import tempfile
import urllib.request
import zipfile


# The developer command uses the same interpreter as Forge and this fixed
# module by absolute path. Isolated mode -I excludes the source checkout.
if __name__ == "__main__" and not __package__ and sys.flags.isolated:
    sys.path.insert(0, str(Path(__file__).absolute().parents[2]))

from forge.data.common import available, local
from forge.paths import AI

_PREFIX = Path(sys.prefix)
EMBEDDED = (_PREFIX / f"python{sys.version_info.major}{sys.version_info.minor}._pth").is_file()
HOME = AI / "Runtimes" / "llama.cpp"
REVISION = "4e7481175cbd4759df8bee2f1c1a0073effbebd7"
ARCHIVE_SHA256 = "a169787c44a37a9e0a9c0739971ec9ebf83940bdc12589107162e072a9d02556"
SOURCE_SHA256 = "83157b6aa04ff1ea84578e1feb4e5105e4e5bcc63ea6d75e4c7b2bb462a94463"
FILES = (
    "LICENSE", "convert_hf_to_gguf.py", "conversion/__init__.py", "conversion/base.py",
    "conversion/llama.py", "conversion/qwen.py",
    *(f"gguf-py/gguf/{name}.py" for name in ("__init__", "constants", "gguf", "gguf_reader",
                                             "gguf_writer", "lazy", "metadata", "quants",
                                             "tensor_mapping", "utility", "vocab")),
)


MAX_SOURCE = 96 << 20
UNVERIFIED = "Не удалось проверить исходные файлы конвертера GGUF. Проверьте архив и его SHA-256."
MISSING = "Для экспорта GGUF нужен отдельный конвертер llama.cpp. См. инструкции по установке."
SOURCE_URL = f"https://codeload.github.com/ggml-org/llama.cpp/zip/{REVISION}"


def _verified(data):
    if set(data) != set(FILES):
        raise ValueError(UNVERIFIED)
    digest = hashlib.sha256()
    for name in sorted(FILES):
        if len(data[name]) > 2 << 20:
            raise ValueError(UNVERIFIED)
        digest.update(name.encode("ascii") + b"\0" + hashlib.sha256(data[name]).digest())
    if digest.hexdigest() != SOURCE_SHA256:
        raise ValueError(UNVERIFIED)
    return data


def _read(file, limit):
    path = local(file)
    if not path.is_file() or path.lstat().st_nlink != 1 or path.stat().st_size > limit:
        raise ValueError(UNVERIFIED)
    with path.open("rb") as f:
        data = f.read(limit + 1)
    if len(data) > limit:
        raise ValueError(UNVERIFIED)
    return data


def _check_source(folder):
    expected = set(FILES) | {"conversion", "gguf-py", "gguf-py/gguf"}
    for parent in ("", "conversion", "gguf-py", "gguf-py/gguf"):
        for item in local(folder / parent).iterdir():
            if item.relative_to(folder).as_posix() not in expected:
                raise ValueError(UNVERIFIED)
    return _verified({name: _read(folder / name, 2 << 20) for name in FILES})


def _materialize(folder, data):
    local(folder).mkdir()
    for name in FILES:
        path = folder / name
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("xb") as f:
            f.write(data[name])
    _check_source(folder)


def converter():
    if os.name != "nt" or not EMBEDDED and sys.prefix == sys.base_prefix:
        raise ValueError("Для конвертера GGUF нужна среда Forge в Windows.")
    if not local(HOME / "source").is_dir():
        raise ValueError(MISSING)
    _check_source(HOME / "source")
    # Never use a second Python executable or a .pth from a user-controlled
    # converter directory. The working interpreter is the current Forge runtime.
    return local(sys.executable), local(HOME / "source/convert_hf_to_gguf.py")


def command():
    exe, script = converter()
    prefix = [exe, "-I", "-B", "-X", "utf8"]
    if EMBEDDED:
        return prefix + ["-m", "forge.ml.install_gguf", "--worker"]
    return prefix + [local(__file__), "--worker", script]


def _bundle(blob):
    if len(blob) > MAX_SOURCE or hashlib.sha256(blob).hexdigest() != ARCHIVE_SHA256:
        raise ValueError(UNVERIFIED)
    data = {}
    wanted = {f"llama.cpp-{REVISION}/{name}": name for name in FILES}
    with zipfile.ZipFile(BytesIO(blob)) as archive:
        entries = archive.infolist()
        if len(entries) > 80_000 or sum(item.file_size for item in entries) > 1 << 30:
            raise ValueError(UNVERIFIED)
        for item in entries:
            name = wanted.get(item.filename)
            if name is None:
                continue
            if (item.orig_filename != item.filename or name in data or item.file_size > 2 << 20
                    or item.flag_bits & 1 or item.external_attr & 0x400
                    or stat.S_IFMT(item.external_attr >> 16) not in (0, stat.S_IFREG)):
                raise ValueError(UNVERIFIED)
            data[name] = archive.read(item)
    return _verified(data)


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args):
        raise ValueError(UNVERIFIED)


def _install_source(offline):
    archive = local(HOME / f"llama.cpp-{REVISION}.zip")
    available(HOME, 128 << 20)
    if archive.exists():
        blob = _read(archive, MAX_SOURCE)
    elif offline:
        raise ValueError("Нет проверенного архива конвертера для автономной установки.")
    else:
        # Only the explicit --download command may access the one pinned public URL.
        client = urllib.request.build_opener(urllib.request.ProxyHandler({}), NoRedirect())
        with client.open(SOURCE_URL, timeout=30) as response:
            if response.url != SOURCE_URL:
                raise ValueError(UNVERIFIED)
            blob = response.read(MAX_SOURCE + 1)
    data = _bundle(blob)
    with tempfile.TemporaryDirectory(dir=HOME, prefix="install-") as temp:
        stage = Path(temp) / "source"
        _materialize(stage, data)
        if local(HOME / "source").exists():
            raise ValueError(UNVERIFIED)
        stage.rename(HOME / "source")


def install(offline=True):
    if os.name != "nt" or not EMBEDDED and sys.prefix == sys.base_prefix:
        raise ValueError("Для конвертера GGUF нужна среда Forge в Windows.")
    local(HOME).mkdir(parents=True, exist_ok=True)
    if not local(HOME / "source").exists():
        _install_source(offline)
    return converter()


def _worker():
    if not sys.flags.isolated or not sys.dont_write_bytecode:
        raise ValueError(UNVERIFIED)
    _, original = converter()
    offset = 2 if EMBEDDED else 3
    if not EMBEDDED and (len(sys.argv) < offset or Path(sys.argv[2]) != original):
        raise ValueError(UNVERIFIED)
    # Execute only a second, private snapshot of the pinned reviewed sources.
    # An additional local source, import hook or compiled cache is never copied.
    with tempfile.TemporaryDirectory(dir=local(HOME), prefix="worker-") as scratch:
        source = Path(scratch) / "source"
        _materialize(source, _check_source(original.parent))
        script = source / "convert_hf_to_gguf.py"
        sys.path.insert(0, str(source))
        sys.argv[:offset] = [str(script)]
        runpy.run_path(str(script), run_name="__main__")


if __name__ == "__main__":
    if sys.argv[1:2] == ["--worker"]:
        _worker()
        raise SystemExit
    parser = argparse.ArgumentParser(description="Подготовить проверенный конвертер GGUF для Forge AI Studio.")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--offline", action="store_true", help="Использовать локальный архив, режим по умолчанию")
    mode.add_argument("--download", action="store_true", help="Получить закреплённый архив исходников llama.cpp")
    args = parser.parse_args()
    try:
        install(offline=not args.download)
    except (OSError, ValueError, zipfile.BadZipFile):
        parser.exit(1, UNVERIFIED + "\n")
    print("GGUF converter verified.")
