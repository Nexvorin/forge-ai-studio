"""Short-lived, CPU-only preview worker. Frames are piped directly and never enter job storage."""
import base64
import io
import os
import subprocess
import sys
import threading
import time

from ..images import load_image
from ..paths import PROJECT, identifier
from ..queue import worker_environment
from ..store import Store, dump, new_id
from .schema import check, decode_json, scalar

MAX_FRAME = 2 << 20
SESSIONS = threading.Lock()


def serve():
    from PIL import Image
    from .runtime import single
    from .weights import read_model

    source = sys.stdin.buffer
    out = sys.stdout.buffer

    def send(data):
        out.write(dump(data).encode("utf-8") + b"\n")
        out.flush()

    try:
        request = decode_json(source.readline(1024))
        store = Store()
        path = store.path_for(identifier(request["model"]), "vision_model")
        model, config = read_model(path)
        send({"ready": True})
        while raw := source.readline(MAX_FRAME + 4096):
            frame = decode_json(raw)
            image = base64.b64decode(frame["jpeg"], validate=True)
            with Image.open(io.BytesIO(image), formats=["JPEG"]) as jpeg:
                check(max(jpeg.size) <= 1280 and jpeg.width * jpeg.height <= 1280 * 720)
            prediction = single(model, config, load_image(image), scalar(frame["threshold"], .01, 1))
            send(dict(prediction=prediction))
    except (Exception, KeyboardInterrupt):
        # Never log or echo the frame, input line, model path or decoder output.
        try:
            send({"error": True})
        except (BrokenPipeError, OSError):
            pass


class LiveSession:
    def __init__(self, store, model):
        store.item(model, "vision_model")
        self.key = new_id()
        self.idle = None
        self.last = 0.
        self.process = subprocess.Popen(
            [sys.executable, "-X", "utf8", "-B", "-s", "-m", "forge.vision.live"],
            cwd=PROJECT, env=worker_environment(store, "cpu", 2),
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
            creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
            close_fds=True)
        try:
            check(self.exchange(dict(model=model), 75).get("ready"),
                  "Не удалось запустить проверку видео. Проверьте модель и объём памяти.")
        except BaseException:
            self.close()
            raise

    def exchange(self, message, timeout=15):
        watcher = threading.Timer(timeout, self.process.kill)
        watcher.daemon = True
        watcher.start()
        try:
            self.process.stdin.write(dump(message).encode("utf-8") + b"\n")
            self.process.stdin.flush()
            data = self.process.stdout.readline(MAX_FRAME + 4096)
            check(data and data.endswith(b"\n"), "Процесс проверки видео завершился. Откройте видео заново.")
            response = decode_json(data)
            check(not response.get("error"), "Не удалось обработать кадр. Проверьте файл и модель.")
            self.last = time.monotonic()
            if self.idle:
                self.idle.cancel()
            self.idle = threading.Timer(45., self.expire)
            self.idle.daemon = True
            self.idle.start()
            return response
        finally:
            watcher.cancel()

    def expire(self):
        with SESSIONS:
            if time.monotonic() - self.last >= 44:
                self.close()

    def close(self):
        if self.idle:
            self.idle.cancel()
        try:
            self.process.stdin.close()
        except OSError:
            pass
        try:
            self.process.wait(timeout=2.)
        except subprocess.TimeoutExpired:
            self.process.kill()
            self.process.wait(timeout=3.)
        self.process.stdout.close()


def command(studio, action, params):
    with SESSIONS:
        session = getattr(studio, "_vision_stream", None)
        if action == "vision_session":
            if session:
                session.close()
            studio._vision_stream = LiveSession(studio.store, identifier(params["model"]))
            return {"session": studio._vision_stream.key}
        check(session is not None and session.key == identifier(params["session"]),
              "Сеанс проверки видео завершён. Откройте источник заново.")
        if action == "vision_end":
            session.close()
            studio._vision_stream = None
            return {"ended": True}
        check(session.process.poll() is None, "Сеанс проверки видео завершён. Откройте источник заново.")
        url = params["frame"]
        check(isinstance(url, str) and url.startswith("data:image/jpeg;base64,") and len(url) <= MAX_FRAME,
              "Для локальной проверки нужен JPEG-кадр до 1280 × 720.")
        threshold = scalar(params.get("threshold", .25), .01, 1)
        try:
            return session.exchange(dict(jpeg=url.partition(",")[2], threshold=threshold))
        except (OSError, ValueError):
            session.close()
            studio._vision_stream = None
            raise ValueError("Сеанс проверки видео завершён. Откройте источник заново.") from None


if __name__ == "__main__":
    serve()
