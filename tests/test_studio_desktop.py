"""Local IPC, lifecycle and storage regression tests. No real files or user profiles."""
import os
import secrets
import threading
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from forge import queue, server
from forge.service import Studio, desktop_path
from forge.store import Store


def test_http_session_isolation(tmp_path, monkeypatch):
    address = "http://127.0.0.1:49161"
    studio = Studio(Store(tmp_path/"lab"), session=tmp_path/"session")
    secret = secrets.token_urlsafe(40)
    app = server.create_app(studio, 49161, secret, "local", static=tmp_path/"no-files")
    # The ASGI test transport remains in process. There is no listening socket.
    with TestClient(app, base_url=address) as client:
        assert client.get("/health").json()["version"] == "0.3.0"
        assert client.get("/docs").status_code == 404
        assert client.get("/openapi.json").status_code == 404
        assert client.post("/api/state", json={}).status_code == 401
        headers = {"origin": address, "x-forge-token": secret}
        for change in ({"origin":"null"}, {"origin": "http://localhost:49161"}, {"host":"localhost:49161"}):
            assert client.post("/api/state", headers=headers | change, json={}).status_code == 403
        assert client.post("/api/state", headers=headers, content=b"{}").status_code == 415
        for field, value, status in (("origin", address, 403), ("host", address[7:], 403),
                                     ("x-forge-token", secret, 401), ("content-type", "application/json", 415)):
            regular = headers | {"host": address[7:], "content-type": "application/json"}
            repeated = [*regular.items(), (field, value)]
            assert client.post("/api/state", headers=repeated, json={}).status_code == status
        assert client.post("/api/state", headers=headers, json=[]).status_code == 422
        result = client.post("/api/state", headers=headers, json={})
        assert result.status_code == 200 and result.json()["root"] == str(studio.store.root)
        assert secret not in result.text
        csp = result.headers["content-security-policy"]
        assert "connect-src 'self'" in csp and "frame-ancestors 'none'" in csp
        assert "script-src 'self'" in csp and "'unsafe-eval'" not in csp
        assert result.headers["cache-control"] == "no-store"
        assert result.headers["x-frame-options"] == "DENY"
        assert "microphone=()" in result.headers["permissions-policy"]
        monkeypatch.setattr(server, "MAX_BODY", 32)
        assert client.post("/api/state", headers=headers, json={"wrong":"x"*50}).status_code == 413
        malformed = client.post("/api/settings", headers=headers | {"content-type": "application/json"},
                                content=b'{"threads":NaN}')
        assert malformed.status_code == 400
        assert studio.store.settings()["threads"] == 2


def test_session_ends_on_pipe_close():
    read, write = os.pipe()
    gone = threading.Event()
    owner = threading.Thread(target=server._owner, args=(read, gone))
    owner.start()
    try:
        try:
            assert not gone.wait(.15)
        finally:
            os.close(write)
        assert gone.wait(2)
        owner.join(2)
        assert not owner.is_alive()
    finally:
        os.close(read)


def test_quick_reopen_waits_for_previous_lock(tmp_path):
    profile = tmp_path / "session"
    answers = []
    def reopen():
        with server.instance_lock(profile, wait=2) as ready:
            answers.append(ready)
    with server.instance_lock(profile) as ready:
        assert ready
        with server.instance_lock(profile) as blocked:
            assert not blocked
        t = threading.Thread(target=reopen)
        t.start()
        time.sleep(.15)
        assert answers == []
    t.join(3)
    assert answers == [True]


def test_owner_loss_pauses_only_running_work(tmp_path, monkeypatch):
    studio = Studio(Store(tmp_path / "lab"), session=tmp_path/"session")
    path = tmp_path / "synthetic.txt"
    path.write_text("Test", encoding="utf-8")
    params = dict(kind="prepare", name="One", params={"paths":[str(path)]})
    first, second = [queue.submit(studio.store, params, {}, None) for _ in range(2)]
    with studio.store.connection(write=True) as db:
        db.execute("UPDATE jobs SET status='running',kind='train',pid=1,birth=0 WHERE id=?", (first["id"],))
    monkeypatch.setattr(queue,"process_alive",lambda *_:True)
    studio.release()
    assert studio.store.job(first["id"])["command"] == "pause"
    assert studio.store.job(second["id"])["status"] == "queued"
    monkeypatch.setattr(queue,"process_alive",lambda *_:False)
    stop, disconnected = threading.Event(), threading.Event()
    disconnected.set()
    server.loop(studio, stop.set, False, disconnected)
    assert stop.is_set() and studio.store.job(first["id"])["status"] == "interrupted"
    assert studio.store.job(second["id"])["status"] == "queued"


def test_invalid_save_and_reveal(tmp_path):
    normal = tmp_path/"output.txt"
    assert desktop_path(dict(path=str(normal),mode="save"))["exists"] is False
    normal.write_text("local", encoding="utf8")
    for mode in ("reveal","save"):
        assert desktop_path(dict(path=str(normal),mode=mode))["exists"]
        with pytest.raises(ValueError):
            desktop_path(dict(path=str(tmp_path/".."/"output.txt"), mode=mode))
        with pytest.raises(ValueError):
            desktop_path(dict(path="without/root.txt", mode=mode))
    for value in (tmp_path/"name.exe", tmp_path/"missing"/"a.csv", tmp_path/"a.txt:extra.txt"):
        with pytest.raises(ValueError):
            desktop_path(dict(path=str(value),mode="save"))
    with pytest.raises(ValueError):
        desktop_path(dict(path=str(normal),mode="overwrite"))
    try:
        os.link(normal,tmp_path/"name2.txt")
    except OSError:
        pytest.skip("No hard link support in temporary directory")
    for mode in ("reveal","save"):
        with pytest.raises(ValueError):
            desktop_path(dict(path=str(normal),mode=mode))
    assert normal.read_text("utf8") == "local"
