"""Explicitly requested educational tests. No host execution of submitted Python."""
import json
import os
from pathlib import Path
import subprocess
import sys
from threading import BoundedSemaphore

from . import _wasi

_WORKER = BoundedSemaphore(1)
_TIMEOUT = 24
_MESSAGES = {
    "unconfirmed": "Подтвердите запуск именно этого примера и выбранных тестов.",
    "unsupported": "Поддерживается одна простая функция Python и от 1 до 8 заданных тестов. Нужна ручная проверка.",
    "unavailable": "Изолированная среда WASI недоступна или не прошла проверку целостности.",
    "busy": "Другая проверка Python ещё выполняется. Повторите позже.",
    "error": "Проверка не завершена. Проверьте решение вручную.",
    "limit": "Достигнут предел вычислений, времени, памяти или вывода.",
    "failed": "Решение не прошло заданные тесты.",
    "passed": "Заданные тесты пройдены. Перед одобрением проверьте само решение.",
}

_validated = _wasi._validated


def availability():
    try:
        _wasi.verify()
    except (OSError, ValueError, KeyError, _wasi.zipfile.BadZipFile):
        return {"available":False, "message":_MESSAGES["unavailable"]}
    return {"available":True, "message":"Архивы CPython 3.15.3 и Wasmtime 51.0.0 проверены. В этой версии Wasmtime есть известные ошибки. Проверяйте недоверенный код вручную."}


def _result(status, total, cases=None, executed=False):
    cases = cases or []
    return {"status":status, "executed":executed, "review_required":status != "passed",
            "passed":sum(c["passed"] for c in cases), "total":total, "message":_MESSAGES[status], "cases":cases}


def _run_worker(request, *, probe=False):
    # -I -S keeps the worker independent of the application, the working directory and third-party site hooks.
    env = {"FORGE_WASI_ROOT":str(_wasi._ROOT), "CUDA_VISIBLE_DEVICES":"-1",
           "RAYON_NUM_THREADS":"1", "OMP_NUM_THREADS":"1"}
    if os.environ.get("SystemRoot"):
        env["SystemRoot"] = os.environ["SystemRoot"]
    command = [sys.executable, "-I", "-S", "-B", str(Path(_wasi.__file__).absolute()),
               "--probe" if probe else "--worker"]
    run = subprocess.run(command, input=json.dumps(request).encode("ascii"),
                         stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, timeout=_TIMEOUT, env=env,
                         cwd=Path(_wasi.__file__).absolute().parent, close_fds=True, shell=False)
    if run.returncode or len(run.stdout) > 4096:
        raise ValueError
    return json.loads(run.stdout)


def check_python(code: str, function: str, tests: list[dict], *, confirmed: bool = False) -> dict:
    """Check a single confirmed example. All errors fail closed and disclose no guest output."""
    total = len(tests) if type(tests) is list else 0
    if confirmed is not True:
        return _result("unconfirmed", total)
    try:
        request = _validated(code, function, tests)
    except (SyntaxError, TypeError, ValueError, RecursionError, OverflowError):
        return _result("unsupported", total)
    if not _WORKER.acquire(blocking=False):
        return _result("busy", total)
    try:
        if not availability()["available"]:
            return _result("unavailable", total)
        result = _run_worker(request)
        return _result(result["status"], total, result["cases"], result["executed"])
    except subprocess.TimeoutExpired:
        return _result("limit", total, executed=True)
    except (OSError, ValueError, KeyError, TypeError, subprocess.SubprocessError):
        return _result("error", total)
    finally:
        _WORKER.release()
