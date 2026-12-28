import json
import os
import struct
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import psutil
import pytest

from forge import queue
from forge.gguf import link_gguf, read_header
from forge.local import Endpoint, LocalError, local_url
from forge.planning import prepare_job
from forge.runners import llama_session, server_env, server_process
from forge.store import Store
from test_cycle import await_end


@pytest.mark.parametrize("address", ["https://127.0.0.1:1234", "http://localhost.:80", "http://user@localhost:12",
                                        "http://127.0.0.1.evil:8080", "http://127.0.0.1:90/v1?token=bad",
                                        "http://0.0.0.0:1234", "http://192.168.1.2:80", "http://127.0.0.1:65537"])
def test_no_remote_address(address):
    with pytest.raises(ValueError):
        local_url(address)
    assert local_url("http://LOCALHOST:8191/") == "http://127.0.0.1:8191/v1"
    assert local_url("http://[::1]:99/v1/") == "http://[::1]:99/v1"


@pytest.fixture
def adapter():
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def do_GET(self):
            assert self.path == "/v1/models"
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b'{"data":[{"id":"sample"}]}')

        def do_POST(self):
            assert self.path == "/v1/chat/completions"
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            if body["model"] == "redirect":
                self.send_response(302)
                self.send_header("Location", "http://127.0.0.1:1/blocked")
                self.end_headers()
                return
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            self.wfile.write(b'data: {"choices":[{"delta":{"content":"A"}}]}\r\n\n')
            if body["model"] != "broken":
                self.wfile.write(b'data: {"choices":[{"delta":{"content":"B"},"finish_reason":"stop"}]}\n\n')
                self.wfile.write(b'data: {"choices":[],"usage":{"completion_tokens":3}}\n\ndata: [DONE]\n\n')

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        task = threading.Thread(target=server.serve_forever, daemon=True)
        task.start()
        yield f"http://127.0.0.1:{server.server_port}/v1"
        server.shutdown()
        task.join(timeout=5)


def test_stream_and_disconnect(adapter, monkeypatch):
    monkeypatch.setenv("HTTP_PROXY", "http://127.0.0.1:1")
    model = Endpoint(adapter, "sample")
    assert model.models() == ["sample"]
    events = []
    result = model.generate("2+2?", emit=events.append)
    assert [i["text"] for i in events] == ["A", "AB"]
    assert result["output_tokens"] == 3 and result["input_tokens"] is None
    with pytest.raises(ValueError, match="оборвался"):
        Endpoint(adapter, "broken").generate("ok")
    with pytest.raises(LocalError, match="302"):
        Endpoint(adapter, "redirect").generate("ok")


def test_tampered_gguf(tmp_path):
    path = tmp_path / "bad.gguf"
    for content in (b"GGUF", b"GGUF" + struct.pack("<IQQQ", 3, 1, 1, 2**63), b"invalid"):
        path.write_bytes(content)
        with pytest.raises(ValueError):
            read_header(path)


def test_private_job_cleanup():
    import sys
    with server_process([sys.executable, "-c", "import time;time.sleep(60)"], os.getcwd(), server_env(True)) as proc:
        assert proc.poll() is None
    assert proc.poll() is not None


@pytest.mark.skipif(not os.getenv("FORGE_SMALL_GGUF"), reason="Local optional CPU GGUF fixture")
def test_actual_llama_cpu(tmp_path):
    store = Store(tmp_path / "lab").initialize()
    model = link_gguf(store, {"path": os.environ["FORGE_SMALL_GGUF"]})
    assert model["meta"]["inference_only"] and model["meta"]["config"]["vocab_size"]
    with pytest.raises(ValueError, match="GGUF"):
        prepare_job(store, "train", {"base": model["id"]})
    with pytest.raises(ValueError, match="GGUF"):
        prepare_job(store, "diagnose", {"model": model["id"], "prompt": "A"})
    opts = {"temperature": 0, "max_tokens": 32, "threads": 1, "context": 1024}
    with llama_session(model["meta"], opts) as session:
        before = session.pid
        answer = session.generate("Return a JSON object with key result and value 4.", structured=True, logprobs=True)
        assert answer["logprobs"] and json.loads(answer["text"])["result"] == 4
        assert answer["prefill_tps"] > 0 and answer["decode_tps"] > 0
    for _ in range(20):
        if before not in psutil.pids():
            break
        time.sleep(.05)
    assert before not in psutil.pids()
    job = queue.submit(store, dict(kind="generate", name="Короткий вывод", params=dict(
        model=model["id"], prompt="1+2=", options=opts | {"chat": False, "max_tokens": 5})), {}, None)
    reply = await_end(store, job)["result"]
    assert reply["input_tokens"] and reply["output_tokens"] and reply["device"] == "cpu"
