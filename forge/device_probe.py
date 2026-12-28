"""Short opt-in compatibility checks. CUDA and torch live only in a child."""
import json
import os
import re
import subprocess
import sys
import time

import psutil

from . import monitor
from .paths import PROJECT


_TIMEOUT = 30
_MODES = ("fp32", "fp16", "bf16")
_BLOCKED = "Проверка доступна после завершения или паузы активных задач."
_UNAVAILABLE = "Видеокарта недоступна для проверки. Выберите CPU или другую карту."
_TELEMETRY = "Не удалось проверить датчики и идентификатор видеокарты."
_BUSY = "Видеокарта занята или нагрелась. Повторите проверку позже."
_MEMORY = "Для проверки оставьте свободными 2 ГиБ ОЗУ и, для CUDA, 1 ГиБ видеопамяти."
_FAILED = "Не удалось запустить проверку в текущей среде PyTorch."
_CHANGED = "Обнаружена другая видеокарта. Обновите показания и повторите проверку."


def _validate_idle(studio):
    with studio.store.connection() as db:
        if db.execute("SELECT 1 FROM jobs WHERE status='running' LIMIT 1").fetchone():
            raise ValueError(_BLOCKED)
    if studio.external and studio.external.get("status") == "running":
        raise ValueError(_BLOCKED)
    if psutil.virtual_memory().available < 2 << 30:
        raise ValueError(_MEMORY)


def _sample(index, settings, *, children=(), identity=None):
    rows = monitor.logical_cards(monitor.gpus(), os.environ.get("CUDA_VISIBLE_DEVICES"))
    card = next((row for row in rows if row["index"] == index), None)
    if not card:
        raise ValueError(_UNAVAILABLE)
    guard = {**settings, "busy_guard": not children,
             "busy_threshold": min(20, settings.get("busy_threshold", 65))}
    reason = monitor.gpu_block(card, None, guard, children)
    if reason:
        raise ValueError(reason)
    uuid, _, mig = monitor.gpu_identity(card["physical_index"])
    if (not uuid or mig or card["throttle"] is not False or card["util"] is None
            or card["temp"] is None or card["free"] is None):
        raise ValueError(_TELEMETRY)
    if identity and identity != uuid:
        raise ValueError(_CHANGED)
    if card["temp"] >= (70 if children else 60):
        raise ValueError(_BUSY)
    if card["free"] < ((256 << 20) if children else (1 << 30)):
        raise ValueError(_MEMORY)
    return uuid, card


def _check_report(value, cuda):
    keys = {"version", "cuda_build", "cuda_available", "capability", "compiled_arch",
            "native_bf16", "peak_bytes", "modes", "error"}
    if (type(value) is not dict or set(value) != keys
            or any(v is not None and (type(v) is not str or not re.fullmatch(r"[a-zA-Z0-9.+_-]{1,60}", v))
                   for v in (value["version"], value["cuda_build"], value["capability"]))
            or any(v is not None and type(v) is not bool for v in
                   (value["cuda_available"], value["native_bf16"], value["compiled_arch"]))
            or value["error"] not in (None, "no_cuda", "identity", "memory", "runtime")
            or type(value["modes"]) is not dict or set(value["modes"]) != set(_MODES)
            or any(status not in ("passed", "failed", "unsupported", "memory", "skipped")
                   for status in value["modes"].values())
            or value["peak_bytes"] is not None and
            (type(value["peak_bytes"]) is not int or value["peak_bytes"] < 0)
            or cuda and not value["error"] and value["cuda_available"] is not True):
        raise ValueError(_FAILED)
    return value


def _venv_interpreter(pid, arguments):
    """Windows venv/python.exe can be a redirector. Match only our exact child."""
    if os.name != "nt":
        return None
    try:
        launcher = psutil.Process(pid)
        if launcher.ppid() != os.getpid() or launcher.cmdline()[1:] != arguments[1:]:
            return None
        for child in launcher.children(recursive=False):
            if (child.ppid() == pid and child.create_time() >= launcher.create_time()
                    and child.name().lower() in ("python.exe", "pythonw.exe")
                    and child.cmdline()[1:] == arguments[1:]):
                return child
    except psutil.Error:
        pass
    return None


def _run(studio, index, identity, settings):
    from .queue import worker_environment

    cuda = index is not None
    target = "cuda:0" if cuda else "cpu"
    env = worker_environment(studio.store, target, 1)
    if cuda:
        # Only the selected, already visible physical GPU may enter this context.
        env["CUDA_VISIBLE_DEVICES"] = identity
    arguments = [sys.executable, "-X", "utf8", "-B", "-s", "-m", "forge.device_probe", "--measure", target]
    flags = subprocess.CREATE_NO_WINDOW | subprocess.BELOW_NORMAL_PRIORITY_CLASS if os.name == "nt" else 0
    start = time.monotonic()
    try:
        proc = subprocess.Popen(arguments, cwd=PROJECT, env=env, stdin=subprocess.DEVNULL,
                                stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                                creationflags=flags, close_fds=True)
    except OSError as exc:
        raise ValueError(_FAILED) from exc
    interpreter = None
    try:
        while True:
            if time.monotonic() - start > _TIMEOUT:
                raise ValueError("Проверка не уложилась в 30 секунд. Процесс проверки остановлен.")
            try:
                output, _ = proc.communicate(timeout=0.25)
                break
            except subprocess.TimeoutExpired:
                if psutil.virtual_memory().available < 512 << 20:
                    raise ValueError(_MEMORY)
                if cuda:
                    interpreter = interpreter or _venv_interpreter(proc.pid, arguments)
                    pids = (proc.pid, interpreter.pid) if interpreter and interpreter.is_running() else (proc.pid,)
                    _sample(index, settings, children=pids, identity=identity)
    finally:
        if proc.poll() is None:
            interpreter = interpreter or _venv_interpreter(proc.pid, arguments)
            if interpreter and interpreter.is_running():
                try:
                    interpreter.kill()
                    interpreter.wait(timeout=2)
                except psutil.Error:
                    pass
            if proc.poll() is None:
                proc.kill()
            proc.communicate(timeout=3)
    if proc.returncode != 0 or not output or len(output) > 4096:
        raise ValueError(_FAILED)
    try:
        return _check_report(json.loads(output), cuda)
    except (ValueError, TypeError, RecursionError) as exc:
        raise ValueError(_FAILED) from exc


def probe(studio, params):
    """Called under exclusive library access. No concurrent worker can start."""
    device = params.get("device")
    if (set(params) != {"device"} or type(device) is not str
            or not re.fullmatch(r"cpu|cuda:(0|[1-9][0-9]{0,2})", device)):
        raise ValueError("Выберите CPU или доступную видеокарту.")
    _validate_idle(studio)
    start = time.monotonic()
    index, identity, card = None, None, None
    settings = studio.store.settings()
    if device != "cpu":
        if monitor.cpu_build():
            raise ValueError("Встроенный PyTorch поддерживает только CPU. Для обучения на GPU подключите среду CUDA.")
        index = int(device[5:])
        for attempt in range(3):
            if attempt:
                time.sleep(0.15)
            identity, card = _sample(index, settings, identity=identity)
    result = _run(studio, index, identity, settings)
    if card and result["capability"] and card["compute_capability"] not in (None, result["capability"]):
        raise ValueError(_CHANGED)
    modes = result["modes"]
    recommendation = None
    if not result["error"] and modes["fp32"] == "passed":
        recommendation = "fp32"
        if card:
            if result["native_bf16"] and modes["bf16"] == "passed":
                recommendation = "bf16"
            elif modes["fp16"] == "passed":
                recommendation = "fp16"
    return dict(result, device=device, name=card["name"] if card else monitor.cpu_name(),
                driver=card["driver"] if card else None, recommendation=recommendation,
                duration=round(time.monotonic() - start, 3), time=time.time())


def _measure(torch, device, dtype):
    """Deterministic 32x32 matmul and gradient, with exact representable answers."""
    try:
        values = torch.arange(1024, device=device, dtype=torch.int32).remainder(7)
        left = values.to(dtype).reshape(32, 32).requires_grad_(True)
        right = torch.eye(32, device=device, dtype=torch.float32).to(dtype)
        result = left @ right
        result.float().sum().backward()
        valid = (result.dtype == dtype and left.grad is not None and left.grad.dtype == dtype
                 and torch.equal(result.detach(), left.detach()) and torch.equal(left.grad, torch.ones_like(left)))
        return "passed" if valid else "failed"
    except (MemoryError, torch.OutOfMemoryError):
        return "memory"
    except (RuntimeError, NotImplementedError):
        return "unsupported"


def _measure_child(device):
    import torch

    torch.set_num_threads(1)
    result = dict(version=str(torch.__version__), cuda_build=torch.version.cuda, cuda_available=None,
                  capability=None, compiled_arch=None, native_bf16=None, peak_bytes=None,
                  modes=dict.fromkeys(_MODES, "skipped"), error=None)
    try:
        if device == "cuda:0":
            expected = os.environ.get("CUDA_VISIBLE_DEVICES", "")
            if not monitor._UUID.fullmatch(expected):
                return dict(result, error="identity")
            if not torch.version.cuda or not torch.cuda.is_available():
                return dict(result, cuda_available=False, error="no_cuda")
            if torch.cuda.device_count() != 1:
                return dict(result, error="identity")
            properties = torch.cuda.get_device_properties(0)
            actual = str(properties.uuid).removeprefix("GPU-").lower()
            if actual != expected[4:].lower():
                return dict(result, error="identity")
            major, minor = torch.cuda.get_device_capability(0)
            result.update(cuda_available=True, capability=f"{major}.{minor}",
                          compiled_arch=f"sm_{major}{minor}" in torch.cuda.get_arch_list(),
                          native_bf16=torch.cuda.is_bf16_supported(including_emulation=False))
            fraction = min(1.0, (256 << 20) / properties.total_memory)
            torch.cuda.set_per_process_memory_fraction(fraction, 0)
            torch.cuda.reset_peak_memory_stats(0)
        for key, dtype in zip(_MODES, (torch.float32, torch.float16, torch.bfloat16)):
            status = _measure(torch, device, dtype)
            result["modes"][key] = status
            if status == "memory" or key == "fp32" and status != "passed":
                break
        if device == "cuda:0":
            torch.cuda.synchronize(0)
            result["peak_bytes"] = int(torch.cuda.max_memory_allocated(0))
    except (MemoryError, torch.OutOfMemoryError):
        result["error"] = "memory"
    except (RuntimeError, AttributeError, ValueError, AssertionError, OSError):
        result["error"] = "runtime"
    return result


if __name__ == "__main__":
    if len(sys.argv) != 3 or sys.argv[1] != "--measure" or sys.argv[2] not in ("cpu", "cuda:0"):
        raise SystemExit(2)
    print(json.dumps(_measure_child(sys.argv[2]), ensure_ascii=True, allow_nan=False))
