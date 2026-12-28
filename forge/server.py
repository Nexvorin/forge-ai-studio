"""Loopback-only local service. Desktop sessions own a private pipe, never a token file."""
import argparse
import json
import os
import secrets
import socket
import sqlite3
import sys
import stat
import threading
import time
from contextlib import asynccontextmanager, contextmanager
from pathlib import Path

import uvicorn
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from starlette.concurrency import run_in_threadpool

from . import __version__
from .locale import english, localized
from .library import current_home
from .paths import HOME, PROJECT, local_path
from .service import Studio
from .store import Store, dump
from .worker import safe_error

STATIC = PROJECT / "frontend" / "dist"
if __file__.endswith(".py") and os.environ.get("FORGE_TEST_UI"):
    fixture = local_path(os.environ["FORGE_TEST_UI"])
    if fixture.name != "dist" or not fixture.is_relative_to(PROJECT / "build" / "reforge"):
        raise ValueError("Invalid UI test build")
    STATIC = fixture
SESSION = Path(os.environ.get("FORGE_SESSION_DIR") or
               Path(os.environ.get("LOCALAPPDATA", Path.home())) / "ForgeAIStudio" / "service")
MAX_BODY = 8 << 20


@contextmanager
def instance_lock(folder, *, wait=0, disconnected=None):
    folder = local_path(folder, exists=False)
    folder.mkdir(parents=True, exist_ok=True)
    lock_file = local_path(folder / "service.lock", exists=False)
    if lock_file.exists() and (not lock_file.is_file() or lock_file.stat().st_nlink != 1):
        raise ValueError("Невозможно безопасно открыть файл блокировки.")
    with lock_file.open("a+b") as lock:
        if lock.tell() == 0:
            lock.write(b"0")
            lock.flush()
        lock.seek(0)
        deadline = time.monotonic() + wait
        while True:
            try:
                if os.name == "nt":
                    import msvcrt
                    msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
                else:
                    import fcntl
                    fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except OSError as exc:
                import errno
                if (exc.errno not in (errno.EACCES, errno.EAGAIN, errno.EDEADLK)
                        or time.monotonic() >= deadline or (disconnected and disconnected.is_set())):
                    yield False
                    return
                time.sleep(.075)
        yield True


def loop(studio, stop_server, stay, disconnected=None):
    while not studio.stop.is_set():
        try:
            if disconnected is not None and disconnected.is_set():
                # Once the desktop has gone away, never launch another job.
                # Active workers save at their next cooperative boundary.
                studio.release()
                if not studio.busy(running_only=True):
                    stop_server()
                    break
            else:
                studio.tick()
            studio.health = None
            idle = time.monotonic() - studio.last_seen
            marker = SESSION / f"stop-{os.getpid()}"
            stopping = disconnected is None and (marker.is_file() if stay else idle > 180 or studio.detach and idle > 5)
            if stopping and not studio.busy():
                if stay:
                    marker.unlink(missing_ok=True)
                stop_server()
                break
        except Exception as exc:
            studio.health = "Ошибка диспетчера. " + safe_error(exc)
        studio.stop.wait(.32)


def create_app(studio, port, token, nonce, *, stop_server=None, stay=True, static=STATIC, disconnected=None):
    address = f"127.0.0.1:{port}"

    @asynccontextmanager
    async def lifespan(app):
        thread = threading.Thread(target=loop, args=(studio, stop_server, stay, disconnected), daemon=True)
        if stop_server:
            thread.start()
        try:
            yield
        finally:
            studio.stop.set()
            if stop_server:
                thread.join(timeout=4)

    app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None, lifespan=lifespan)

    @app.middleware("http")
    async def protect(request, call_next):
        if (request.headers.getlist("host") != [address]
                or request.headers.getlist("origin") not in ([], ["http://" + address])):
            return JSONResponse({"detail": "Недопустимый источник запроса."}, status_code=403)
        response = await call_next(request)
        response.headers.update({
            "Content-Security-Policy": "default-src 'self'; script-src 'self'; style-src 'self' 'unsafe-inline'; "
                                       "connect-src 'self'; font-src 'self'; img-src 'self' data: blob:; media-src blob:; "
                                       "frame-ancestors 'none'; object-src 'none'; base-uri 'none'; form-action 'none'",
            "X-Content-Type-Options": "nosniff", "X-Frame-Options": "DENY",
            "Referrer-Policy": "no-referrer", "Cache-Control": "no-store",
            "Permissions-Policy": "camera=(self), microphone=(), geolocation=(), display-capture=()",
        })
        return response

    @app.get("/health")
    def health():
        return {"app": "forge-studio", "version": __version__, "nonce": nonce}

    @app.post("/api/{action}")
    async def command(action: str, request: Request):
        en = request.headers.get('x-forge-language') == "en"

        def error(text, code):
            return JSONResponse({"detail": english(text) if en else text}, status_code=code)

        credentials = request.headers.getlist("x-forge-token")
        if len(credentials) != 1 or not secrets.compare_digest(credentials[0].encode(), token.encode()):
            return error("Сеанс истёк. Откройте студию заново.", 401)
        types = request.headers.getlist("content-type")
        if len(types) != 1 or types[0].split(";")[0].strip().lower() != "application/json":
            return error("Ожидался JSON.", 415)
        try:
            raw = bytearray()
            async for chunk in request.stream():
                if len(raw) + len(chunk) > MAX_BODY:
                    return error("Слишком большой запрос. Выберите файл с диска.", 413)
                raw.extend(chunk)
            body = json.loads(raw)
            if not isinstance(body, dict):
                raise TypeError("Expected an object")
            dump(body)  # Reject non-finite numbers before dispatch, including nested options.
            if en and action in ("report", "pipeline_new"):
                body["lang"] = "en"
            result = await run_in_threadpool(studio.call, action, body)
            return JSONResponse(localized(result, action) if en else result)
        except (KeyError, TypeError, IndexError, AttributeError, OverflowError, RecursionError):
            return error("Проверьте обязательные поля, тип и диапазон значений.", 422)
        except (ValueError, OSError, RuntimeError) as exc:
            return error(safe_error(exc), 400)
        except sqlite3.Error:
            return error("Хранилище занято или повреждено. Проверьте диск и повторите.", 503)
        except Exception as exc:
            return error(safe_error(exc), 500)

    if static.is_dir():
        app.mount("/", StaticFiles(directory=str(static), html=True), name="studio")
    return app


def _owner(stream, disconnected):
    try:
        # Windows CRT locks the descriptor while read() is pending. A concurrent
        # numerical library import may need the same lock. Poll the native pipe,
        # without reading or interpreting any bytes from the desktop.
        if os.name == "nt":
            import ctypes
            import msvcrt
            from ctypes import wintypes
            peek = ctypes.WinDLL("kernel32", use_last_error=True).PeekNamedPipe
            peek.argtypes = [wintypes.HANDLE, ctypes.c_void_p, wintypes.DWORD,
                             ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
            peek.restype = wintypes.BOOL
            pipe = msvcrt.get_osfhandle(stream)
            while peek(pipe, None, 0, None, None, None):
                if disconnected.wait(.2):
                    break
        else:
            while os.read(stream, 1):
                pass
    except OSError:
        pass
    finally:
        disconnected.set()


def serve():
    if not all(stat.S_ISFIFO(os.fstat(stream.fileno()).st_mode) for stream in (sys.stdin, sys.stdout)):
        raise SystemExit("Launch Forge AI Studio from its desktop application.")
    disconnected = threading.Event()
    threading.Thread(target=_owner, args=(sys.stdin.fileno(), disconnected), daemon=True).start()
    # A previous window can have closed just before the old HTTP loop exits.
    with instance_lock(SESSION, wait=4, disconnected=disconnected) as acquired:
        if not acquired:
            return
        studio = Studio(Store(current_home(SESSION)), session=SESSION, initial=HOME)
        nonce, token = secrets.token_hex(16), secrets.token_urlsafe(40)
        with socket.socket() as listener:
            listener.bind(("127.0.0.1", 0))
            port = listener.getsockname()[1]
            app = create_app(studio, port, token, nonce, stay=False, disconnected=disconnected,
                             stop_server=lambda: setattr(server, "should_exit", True))
            config = uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning", access_log=False,
                                    proxy_headers=False, server_header=False, ws="none", limit_concurrency=48)
            server = uvicorn.Server(config)
            if disconnected.is_set():
                return
            print(dump({"port": port, "token": token, "nonce": nonce}), flush=True)
            server.run(sockets=[listener])


def _packaged_driver_available():
    """Only the optional, installed runtime needs a CUDA driver before serving."""
    if (__file__.endswith(".py") or os.name != "nt"
            or Path(sys.executable).parent != PROJECT.parent / "runtime-cuda"):
        return True
    if os.environ.get("CUDA_VISIBLE_DEVICES", None) in ("", "-1"):
        return False
    try:
        import ctypes
        driver = ctypes.WinDLL("nvcuda.dll", winmode=0x800)  # System32 only
        count = ctypes.c_int()
        return (driver.cuInit(0) == 0 and driver.cuDeviceGetCount(ctypes.byref(count)) == 0
                and count.value > 0)
    except (OSError, AttributeError):
        return False


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--desktop", required=True, action="store_true", help="Use the desktop's private pipes.")
    parser.parse_args()
    if not _packaged_driver_available():
        raise SystemExit(20)
    serve()
