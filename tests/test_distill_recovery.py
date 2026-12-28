"""Fault injection over a loopback test adapter, never used as a quality experiment."""
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from forge import queue
from forge.distill.budget import totals
from forge.distill.studies import get_study
from forge.service import Studio
from forge.store import Store
from test_cycle import await_end
from test_distill import run, student, study


@pytest.fixture(scope="module")
def lab(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("offline")
    studio = Studio(Store(tmp / "forge"))
    return studio, student(studio, tmp)


@pytest.fixture
def endpoint(lab, monkeypatch, tmp_path):
    # This fixture is a tiny HTTP server doing no inference, even on a host running a separate GPU task.
    monkeypatch.setenv("FORGE_AI_ROOT", str(tmp_path))
    monkeypatch.setattr("forge.local.read_external", lambda: None)
    state = {"calls": [], "break_at": None, "wait": .02, "answer": "7"}

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def do_GET(self):
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b'{"data":[{"id":"local-test"}]}')

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            state["calls"].append(body)
            time.sleep(state["wait"])
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            if state["break_at"] == len(state["calls"]):
                self.wfile.write(b'{"choices":')
                return
            self.wfile.write(json.dumps({"choices":[{"message":{"content":state["answer"]},"finish_reason":"stop"}],
                    "usage":{"prompt_tokens":9,"completion_tokens":1}}).encode())

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        task = threading.Thread(target=server.serve_forever, daemon=True)
        task.start()
        studio, learner = lab
        teacher = studio.call("teacher_save", dict(name="Тест сети", model="local-test", backend="api",
            endpoint=f"http://127.0.0.1:{server.server_port}", options=dict(max_tokens=12)))
        state.update(teacher=teacher)
        yield state
        server.shutdown()
        task.join(timeout=3)


def config(lab, endpoint, **settings):
    studio, learner = lab
    return study(studio, learner, endpoint["teacher"]["id"], **settings)["id"]


def submit(studio, key):
    return studio.call("submit", dict(kind="distill_generate", name="Проверка прерывания", params={"study": key}))


def wait_for(store, task, status, hook=None):
    dispatcher = queue.Dispatcher(store)
    deadline = time.monotonic() + 45
    while time.monotonic() < deadline:
        dispatcher.tick({}, None)
        job = store.job(task["id"])
        if hook:
            hook(job)
        if job["status"] not in ("running", "queued"):
            assert job["status"] == status, (job["status"], job["error"])
            for child in dispatcher.children.values():
                child.wait(timeout=5)
            return job
        time.sleep(.05)
    raise AssertionError("Время ожидания истекло")


def test_resume_after_disconnect_and_duplicate_guard(lab, endpoint):
    studio, _ = lab
    endpoint["break_at"] = 2
    key = config(lab, endpoint)
    task = submit(studio, key)
    with pytest.raises(ValueError, match="задача"):
        submit(studio, key)
    assert "JSON" in wait_for(studio.store, task, "failed")["error"]
    assert totals(studio.store, key)["reserved"] == 12
    checkpoint = studio.call("distill_status", {"study": key})
    assert checkpoint["stats"]["tasks"] == 1
    new = Studio(Store(studio.store.root))
    result = await_end(new.store, new.call("control", dict(id=task["id"], action="retry")))["result"]
    assert result["reused"] == 1 and result["generated"] == 3
    assert [r["messages"][-1]["content"] for r in endpoint["calls"]].count(
        "Назови столицу России одним словом.") == 1
    assert new.call("distill_status", {"study": key})["stats"]["total"] == 4


@pytest.mark.parametrize("command", ["pause", "stop"])
def test_pause_or_stop_then_reconnect(lab, endpoint, command):
    studio, _ = lab
    endpoint["wait"] = .18
    key = config(lab, endpoint)
    task = submit(studio, key)
    fired = []

    def send(job):
        if job["latest"].get("done") and not fired:
            fired.append(True)
            studio.call("control", dict(id=job["id"], action=command))

    wait_for(studio.store, task, "paused" if command == "pause" else "stopped", send)
    assert fired
    resumed = Studio(Store(studio.store.root))
    assert await_end(resumed.store, resumed.call("control", dict(id=task["id"], action="resume")))["result"]["reused"] >= 1
    assert resumed.call("distill_status", {"study":key})["stats"]["total"] == 4


def test_token_and_time_limits(lab, endpoint):
    studio, _ = lab
    key = config(lab, endpoint, budget={"tokens": 2})
    task = wait_for(studio.store, submit(studio,key), "stopped")
    assert "токен" in task["result"]["reason"]
    assert len(endpoint["calls"]) == 2 and endpoint["calls"][-1]["max_tokens"] == 1
    key = config(lab, endpoint, budget={"seconds": .1 + 1})
    endpoint["wait"] = .6
    task = wait_for(studio.store, submit(studio,key), "stopped")
    assert "Время" in task["result"]["reason"] and totals(studio.store,key)["requests"] <= 2
    with pytest.raises(ValueError, match="энергии"):
        submit(studio,config(lab, endpoint, budget={"energy_kwh": .5}))


def test_review_and_leakage(lab, endpoint):
    studio, _ = lab
    fixed = [{"question": "Выведи цифру семь", "expected":"7"}, {"question":"Выведи цифру семь"},
             {"question":"Укажи количество точек", "expected":"5"}, {"question":"Назови число"}]
    key = config(lab, endpoint, fixed=fixed, variants=2, method="multi")
    result = run(studio, "distill_generate", study=key)
    assert result["stats"]["duplicates"] >= 1
    assert result["stats"]["invalid"] >= 2
    assert studio.call("distill_verified", {"study":key})["accepted"] == 1
    rows = studio.call("distill_rows", {"study":key, "status":"all"})["items"]
    original = next(i for i in rows if i["slot"] == 3)
    private = get_study(studio.store, key, private=True)["final"][0]["prompt"]
    for question, reason in ((private,"leakage"), ("word " * 2000, "context")):
        original = studio.call("distill_decide", dict(study=key, action="edit", id=original["id"],
            updated=original["updated"], candidate={"question":question,"answer":"7"}))
        assert original["status"] == "invalid"
        assert (original["validation"]["leakage"] if reason == "leakage" else
                not original["validation"]["checks"]["context"])
        with pytest.raises(ValueError):
            studio.call("distill_decide", dict(study=key, action="accept",id=original["id"], updated=original["updated"]))
    revised = studio.call("distill_decide", dict(study=key, action="edit", id=original["id"],
        updated=original["updated"], candidate={"question":"Какое число получается?", "answer":"Семь."}))
    assert revised["status"] == "pending"
    for action, status in [("dispute","disputed"),("defer","deferred"),("reject","rejected")]:
        revised = studio.call("distill_decide", dict(study=key, id=revised["id"], action=action,
                comment="Проверено вручную", updated=revised["updated"]))
        assert revised["status"] == status
    assert run(studio, "distill_generate", study=key, slot=3)["generated"] == 2
    assert len(studio.call("distill_rows", {"study":key, "status":"all", "slot":3})["items"]) == 4


def test_budget_rejected_no_dataset_and_malformed_json(lab, endpoint):
    studio, _ = lab
    key = config(lab, endpoint, fixed=[], count=2, budget={"disk_gb":.001})
    endpoint["answer"] = "{broken"
    assert run(studio, "distill_generate", study=key)["stats"]["error"] == 2
    p = studio.call("submit", {"kind":"distill_pack", "name":"Проверка", "params":{"study":key}})
    assert "примите" in wait_for(studio.store,p,"failed")["error"]
    endpoint["answer"] = '{"question":"Сколько будет 2+5?","answer":"7"}'
    run(studio, "distill_generate",study=key,slot=0)
    assert studio.call("distill_verified",{"study":key})["accepted"] == 1
    p = studio.call("submit", {"kind":"distill_pack", "name":"Проверка", "params":{"study":key}})
    assert "дискового" in wait_for(studio.store,p,"stopped")["result"]["reason"]


def test_local_references():
    from forge.distill.studies import fixed_tasks
    rows = fixed_tasks("Столица России? ||| Москва\n2 + 5?\t7\n\nВопрос || другой?", 3)
    assert [r["expected"] for r in rows] == ["Москва", "7", ""]
    assert [r["question"] for r in rows] == ["Столица России?", "2 + 5?", "Вопрос || другой?"]
    with pytest.raises(ValueError, match="эталон"):
        fixed_tasks("Вопрос?\t  ", 1)
    with pytest.raises(ValueError):
        fixed_tasks([78], 1)
