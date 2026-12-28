"""Run only explicitly provisioned, verified tools. External API servers belong to their users."""
from contextlib import contextmanager
import ctypes
import hashlib
from io import BytesIO
import os
from pathlib import Path
import re
import secrets
import socket
import stat
import subprocess
import sys
import tempfile
import time
from urllib.parse import urlsplit
import zipfile

import psutil

from .data.common import checkpoint
from .local import Endpoint
from .paths import AI, CACHE, local_path
from .planning import number


# Only an explicitly provisioned upstream archive is usable. Neither an installed
# program nor a command or URL in a project can change this allowlist.
LLAMA_BUILD = "b13743"
LLAMA_ARCHIVE = f"llama-{LLAMA_BUILD}-bin-win-cpu-x64.zip"
LLAMA_BYTES = 27_795_455
LLAMA_SHA256 = "d354478ffd7e390a97d56469e6d039cb6a3f83fee4152f612cd6c8afb0f153cb"
LLAMA_URL = f"https://github.com/ggml-org/llama.cpp/releases/download/{LLAMA_BUILD}/{LLAMA_ARCHIVE}"
LLAMA_FOLDER = AI / "Runtimes" / "llama.cpp"
# No RPC module, service installer, CLI, benchmark, other launchers or web clients.
LLAMA_MEMBERS = {
    "LICENSE-LLVM-OpenMP": "fdad1758a9e1f9d5a81e18879b3406772115edc92c24bfa36b70c654f325e8e4",
    "ggml-base.dll": "4005553bb5a97f6b7a12d9c35a8a5f99e3ca51a15128b84b9a6cbfb86cd1f77f",
    "ggml-cpu-alderlake.dll": "6bd1ee39c67882260b30415be0df096c5d8ac8764d0e5283dfd80a01adce0f0f",
    "ggml-cpu-cannonlake.dll": "a83f535275ef72a0324578d9efe88783d49a381eb2f641721023fed2fb47b5c8",
    "ggml-cpu-cascadelake.dll": "ec27d0087cb250bb19b38ef6419dd5631309beabe4cb1d24558104cf0fbe21c5",
    "ggml-cpu-cooperlake.dll": "339d992bf7485e7017273cb9a13e369ca0cefa4378faefa1511f82491d1d383b",
    "ggml-cpu-haswell.dll": "1bd02c80b800355a25bc14f52b135b8900d197c065c122d7438f741b3a45bcfe",
    "ggml-cpu-icelake.dll": "9d8405aa6f9b29db68b1177765677ac36fbe25810f1fbb5ff7684461c0606be8",
    "ggml-cpu-ivybridge.dll": "655b052c283bccebc0f6a194d6d864ce61360d5a315a8acd67ec912a2ed80663",
    "ggml-cpu-piledriver.dll": "0fac2964b652ac01490b050e964a93cc0617b289af25a116cd3d68506fe5610b",
    "ggml-cpu-sandybridge.dll": "1cd3b78d4c2fd9cc4dc6f464e623ba9a078e511e93354f57c25c89859b324326",
    "ggml-cpu-sapphirerapids.dll": "f43c069b3b1a44c88930d0cb675e77065061b2cc8eec634a08ddfcfd82d94a50",
    "ggml-cpu-skylakex.dll": "a12f2c48bb9f94988dbc9de29e08046237f01d5ef40d61b76be049511da26e36",
    "ggml-cpu-sse42.dll": "cb1bdc0da4e9f1442e860677cd904ab9b42682bdc8a0b57775113e5224b6299b",
    "ggml-cpu-x64.dll": "e155a129af0432f8123742859b7e706feb149b25de439c2e153fefb39c5d49bd",
    "ggml-cpu-zen4.dll": "970949a5f1d5f01bb4e73494c361aedb5cc116d8636bc009ef0f3cbe1a620464",
    "ggml.dll": "fcf6fc9f2aaeec1e3b16d77e5be0c0c145f3d0c0100f0795a66606aa6f973496",
    "libomp.dll": "1e4222f195d84e7355109d778e751dfe3c085e42c947f7fe3d7853181329dd40",
    "llama-common.dll": "9e0eb876d683f7d93dab7abc3029c69823c26bbbbc752a83d4b878a0d1fa0240",
    "llama-quantize-impl.dll": "252214f25596d0f54af0790794fc6c551b473dbefca215c32c3294da29447550",
    "llama-quantize.exe": "cef55eea8f2f7d1782f0a8b447f4c306cc4167b12fe0351dfaef734a67f598b1",
    "llama-server-impl.dll": "02a7e8dddb6b3dd864e666e8f5a9866eba676b3287be2e261ca74a4d9e5cd323",
    "llama-server.exe": "6f7b1781e8ebcdfe3ad5af937edae9f8852396d8edb8f61bb6fdfd4742f90e79",
    "llama.dll": "aff2de7c566a3d1fa8cbe2deca3573792ad32a391ff0a6564cccf39429329c80",
    "mtmd.dll": "c487b8d0058f998ae3009d3502478308a4dbf6ddee3c2eee04491b3f59808399"
}
LLAMA_REQUIRED = ("Для GGUF нужен оригинальный архив llama.cpp b13743 для CPU в папке Runtimes/llama.cpp. "
                  "Можно подключить уже работающий локальный сервер через API.")
LLAMA_BAD = "Не удалось проверить компоненты llama.cpp. Запуск отменён. Сверьте SHA-256 исходного ZIP."
STRATA_DISABLED = ("В этой версии автозапуск Strata недоступен. "
                   "Подключите уже работающий сервер через локальный API.")
LLAMA_UNSUPPORTED = "Проверенная сборка llama.cpp предназначена для Windows x64. Используйте локальный API."


def _private_file(file):
    path = local_path(file)
    info = path.lstat()
    if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
        raise ValueError(LLAMA_BAD)
    return path


def _archive():
    if os.name != "nt":
        raise ValueError(LLAMA_UNSUPPORTED)
    file = local_path(LLAMA_FOLDER / LLAMA_ARCHIVE, exists=False)
    if not file.exists():
        raise FileNotFoundError(LLAMA_REQUIRED)
    if _private_file(file).stat().st_size != LLAMA_BYTES:
        raise ValueError(LLAMA_BAD)
    # Take a bounded, immutable snapshot. The later extraction operates on
    # these same bytes even if the user's offline archive is replaced.
    with file.open("rb") as f:
        blob = f.read(LLAMA_BYTES + 1)
    if len(blob) != LLAMA_BYTES or hashlib.sha256(blob).hexdigest() != LLAMA_SHA256:
        raise ValueError(LLAMA_BAD)
    return blob


def installation():
    """Report opt-in availability without discovering or launching any executable."""
    try:
        _archive()
        status, reason = "ready", None
    except FileNotFoundError:
        status, reason = "missing", LLAMA_REQUIRED
    except (ValueError, OSError):
        status, reason = ("unverified", LLAMA_BAD) if os.name == "nt" else ("unsupported", LLAMA_UNSUPPORTED)
    return dict(strata=False, missing=["Strata"], model=None, gguf=None, cpu_model=None,
                mtp_files=False, profile=False, reason=reason, llama_status=status,
                llama=str(LLAMA_FOLDER / LLAMA_ARCHIVE) if status == "ready" else None,
                llama_archive=LLAMA_ARCHIVE, llama_folder=str(LLAMA_FOLDER),
                llama_sha256=LLAMA_SHA256, llama_bytes=LLAMA_BYTES, llama_url=LLAMA_URL,
                llama_license="MIT / LLVM OpenMP")


def _unpack_tool(blob, dest):
    """Only copy reviewed members into a new private directory on the local volume."""
    local_path(dest, exists=False).mkdir()
    with zipfile.ZipFile(BytesIO(blob)) as archive:
        entries = archive.infolist()
        if len(entries) > 80 or sum(entry.file_size for entry in entries) > 128 << 20:
            raise ValueError(LLAMA_BAD)
        seen = set()
        for entry in entries:
            name = entry.filename
            if (not re.fullmatch(r"[a-zA-Z0-9._-]{1,96}", name) or entry.orig_filename != name
                    or name in (".", "..") or name.casefold() in seen or entry.file_size > 16 << 20
                    or stat.S_IFMT(entry.external_attr >> 16) not in (0, stat.S_IFREG)
                    or entry.flag_bits & 1 or entry.external_attr & 0x400):
                raise ValueError(LLAMA_BAD)
            seen.add(name.casefold())
            if name in LLAMA_MEMBERS:
                data = archive.read(entry)
                if hashlib.sha256(data).hexdigest() != LLAMA_MEMBERS[name]:
                    raise ValueError(LLAMA_BAD)
                with (dest / name).open("xb") as file:
                    file.write(data)
    _verify_tool(dest)


def _verify_tool(folder):
    files = list(local_path(folder).iterdir())
    if {f.name for f in files} != set(LLAMA_MEMBERS):
        raise ValueError(LLAMA_BAD)
    for file in files:
        if _private_file(file).stat().st_size > 16 << 20:
            raise ValueError(LLAMA_BAD)
        with file.open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != LLAMA_MEMBERS[file.name]:
                raise ValueError(LLAMA_BAD)


def checked_llama_archive():
    try:
        return _archive()
    except FileNotFoundError as exc:
        raise ValueError(LLAMA_REQUIRED) from exc
    except OSError as exc:
        raise ValueError(LLAMA_BAD) from exc


@contextmanager
def llama_binary(tool="server"):
    if tool not in ("server", "quantize"):
        raise ValueError(LLAMA_BAD)
    blob = checked_llama_archive()
    base = local_path(CACHE / "Temp", exists=False)
    base.mkdir(exist_ok=True, parents=True)
    if psutil.disk_usage(str(base)).free < 128 << 20:
        raise ValueError("Для запуска llama.cpp нужно 128 МиБ свободного места в кэше.")
    with tempfile.TemporaryDirectory(dir=base, prefix="forge-llama-") as scratch:
        folder = Path(scratch) / "bin"
        try:
            _unpack_tool(blob, folder)
        except (OSError, zipfile.BadZipFile) as exc:
            raise ValueError(LLAMA_BAD) from exc
        del blob
        yield folder / f"llama-{tool}.exe"


def windows_job(proc):
    """Attach our freshly created server tree to a private kill-on-close job."""
    from ctypes import wintypes as w

    class Basic(ctypes.Structure):
        _fields_ = [("times", ctypes.c_longlong * 2), ("flags", w.DWORD),
                    ("working_sets", ctypes.c_size_t * 2), ("active", w.DWORD), ("affinity", ctypes.c_size_t),
                    ("priority", w.DWORD), ("scheduling", w.DWORD)]

    class Extended(ctypes.Structure):
        _fields_ = [("basic", Basic), ("io", ctypes.c_uint64 * 6), ("memory", ctypes.c_size_t * 4)]

    dll = ctypes.WinDLL("kernel32", use_last_error=True)
    dll.CreateJobObjectW.restype = w.HANDLE
    handle = dll.CreateJobObjectW(None, None)
    if not handle:
        raise ctypes.WinError(ctypes.get_last_error())
    job = w.HANDLE(handle)
    info = Extended()
    info.basic.flags = 0x2000  # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
    if (not dll.SetInformationJobObject(job, 9, ctypes.byref(info), ctypes.sizeof(info))
            or not dll.AssignProcessToJobObject(job, w.HANDLE(int(proc._handle)))):
        error = ctypes.get_last_error()
        dll.CloseHandle(job)
        raise ctypes.WinError(error)
    return lambda: dll.CloseHandle(job)


@contextmanager
def server_process(cmd, cwd, env, *, log=None):
    executable = local_path(Path(cmd[0]))
    if executable != Path(sys.executable):
        if executable.name not in ("llama-server.exe", "llama-quantize.exe") or executable.parent != Path(cwd):
            raise ValueError(LLAMA_BAD)
        _verify_tool(executable.parent)
    proc = subprocess.Popen(cmd, cwd=cwd, env=env, stdin=subprocess.DEVNULL, stdout=log or subprocess.DEVNULL,
                            stderr=subprocess.STDOUT, shell=False, close_fds=True)
    release = None
    try:
        if os.name == "nt":
            release = windows_job(proc)
        yield proc
    finally:
        if release:
            release()
        if proc.poll() is None:
            proc.terminate()
        try:
            proc.wait(timeout=8)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=5)


def port_number():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def server_env(cpu, folder=None):
    """Build the child environment from an allowlist, without inheriting user options."""
    env = {k: os.environ[k] for k in ("SystemRoot", "WINDIR", "SystemDrive", "NUMBER_OF_PROCESSORS",
                                     "PROCESSOR_ARCHITECTURE", "ProgramFiles", "ProgramFiles(x86)")
           if k in os.environ}
    if os.name == "nt":
        system = Path(env.get("SystemRoot", r"C:\Windows"))
        env["PATH"] = os.pathsep.join(map(str, (system / "System32", system)))
    else:
        env["PATH"] = os.defpath
    if folder is not None:
        temp = str(local_path(folder))
        env.update(HOME=temp, TEMP=temp, TMP=temp, LOCALAPPDATA=temp, APPDATA=temp, USERPROFILE=temp)
    env.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1",
               PYTHONNOUSERSITE="1", PYTHONDONTWRITEBYTECODE="1", TORCH_FORCE_WEIGHTS_ONLY_LOAD="1")
    if cpu:
        env.update(CUDA_VISIBLE_DEVICES="-1", GGML_VK_VISIBLE_DEVICES="-1", HIP_VISIBLE_DEVICES="-1")
    return env


def _owns_loopback(pid, port):
    # A port chosen before process startup is not an identity. Do not send the
    # one-use credential to a listener until the child owns that exact address.
    try:
        listeners = [conn.laddr for conn in psutil.Process(pid).net_connections(kind="tcp")
                     if conn.status == psutil.CONN_LISTEN]
    except (OSError, psutil.Error) as exc:
        raise ValueError("Не удалось проверить локальное соединение с llama.cpp.") from exc
    return bool(listeners) and all(addr.ip == "127.0.0.1" and addr.port == port for addr in listeners)


@contextmanager
def ready(cmd, cwd, env, client, control, timeout):
    start = time.monotonic()
    with server_process(cmd, cwd, env) as proc:
        while time.monotonic() - start < timeout:
            checkpoint(control)
            if proc.poll() is not None:
                raise ValueError("Процесс llama.cpp завершился при загрузке. Проверьте формат модели и память.")
            if not _owns_loopback(proc.pid, urlsplit(client.url).port):
                time.sleep(.18)
                continue
            try:
                models = client.models(timeout=2)
            except ValueError:
                time.sleep(.18)
                continue
            if client.model not in models:
                raise ValueError("Загруженная модель отличается от запрошенной.")
            client.load_seconds = time.monotonic() - start
            client.pid = proc.pid
            yield client
            return
        raise ValueError("Истекло время ожидания загрузки локальной модели.")


@contextmanager
def llama_session(meta, options, control=None):
    from .gguf import read_header
    if options.get("device", "cpu") != "cpu":
        raise ValueError("Для связанного GGUF выберите CPU. Для ускорения доступен локальный сервер.")
    path = local_path(meta["source_path"])
    fresh = read_header(path)
    if any(fresh[key] != meta.get(key) for key in ("bytes", "mtime_ns", "config")):
        raise ValueError("Исходный GGUF изменился. Проверьте файл и подключите его заново.")
    max_context = min(32768, fresh["config"]["context"])
    context = number(options.get("context") or min(4096, max_context), 64, max_context, "Контекст", integer=True)
    threads = number(options.get("threads", 2), 1, 256, "Потоки", integer=True)
    if fresh["bytes"] + (768 << 20) + context * (512 << 10) > .85 * psutil.virtual_memory().available:
        raise ValueError("Недостаточно свободной RAM для GGUF на CPU. Выберите меньший файл или сервер.")
    checkpoint(control)
    with llama_binary() as exe:
        port, token = port_number(), secrets.token_hex(32)
        cmd = [str(exe), "--model", str(path), "--host", "127.0.0.1", "--port", str(port),
               "--alias", "forge-gguf", "--device", "none", "-ngl", "0", "-np", "1",
               "--ctx-size", str(context), "--threads", str(threads), "--threads-batch", str(threads),
               "--reasoning", "off", "--no-webui", "--no-warmup", "--no-slots", "--offline",
               "--no-mmproj", "--no-ui-mcp-proxy", "--no-context-shift"]
        client = Endpoint(f"http://127.0.0.1:{port}", "forge-gguf", options, token=token,
                          backend="llama.cpp", context=context, control=control)
        # Supported by the pinned server. Do not write a key file or pass a
        # credential via argv or the environment of the parent process.
        env = server_env(True, exe.parent.parent)
        env["LLAMA_API_KEY"] = token
        try:
            with ready(cmd, exe.parent, env, client, control, 120):
                yield client
        finally:
            client.token = None
            env.pop("LLAMA_API_KEY", None)
