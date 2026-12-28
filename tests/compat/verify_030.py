"""Verify the synthetic library created by create_020.py. No personal fixture path accepted."""
import hashlib
import json
import os
import sys
import tempfile
import time
from pathlib import Path

from forge import __version__, ml, queue
from forge.library import current_home
from forge.service import Studio
from forge.store import Store

home = Path.cwd() / "build" / "reforge" / "compat"
fixture = (home / sys.argv[1]).resolve(strict=True)
assert fixture.parent == home.resolve(strict=True) and (fixture / ".forge-fixture").is_file()
assert __version__ == "0.3.0" and os.environ.get("CUDA_VISIBLE_DEVICES") == "-1"
source = fixture / "private" / "library"


def snapshot(source):
    return {str(p.relative_to(source)): (p.stat().st_mtime_ns, hashlib.sha256(p.read_bytes()).hexdigest())
            for p in source.rglob("*") if p.is_file()}


def finish(store, job):
    dispatch = queue.Dispatcher(store)
    deadline = time.monotonic() + 60
    while time.monotonic() < deadline:
        dispatch.tick({}, None)
        current = store.job(job["id"])
        if current["status"] not in ("queued", "running"):
            for proc in dispatch.children.values():
                assert proc.wait(10) == 0
            assert current["status"] == "completed", (current["error"], current["kind"])
            return current["result"]
        time.sleep(.1)
    raise AssertionError("Worker timeout")


before = snapshot(source)
run = Path(tempfile.mkdtemp(dir=fixture, prefix="verification-"))
root, session, dest = run/"Current", run/"Profile", run/"Копия"
app = Studio(Store(root), session=session)
args = dict(source=str(source), destination=str(dest))
plan = app.call("storage_preview_import", args)
assert plan["possible"] and plan["queued"] == 1 and plan["objects"] == 4 and plan["jobs"] == 5, plan["blocked"]
app.call("storage_import", dict(**args, digest=plan["digest"], confirmed=True, activate=True))
deadline = time.monotonic() + 30
while app.library.active and time.monotonic() < deadline:
    time.sleep(.1)
status = app.call("storage_status", {})
assert status["status"] == "completed" and status["result"]["verified"] and status["migrated"], status
assert snapshot(source) == before and current_home(session, root) == dest
app = Studio(Store(current_home(session, root)), session=session, initial=root)
app.tick()
state = app.call("state", {})
jobs = {job["kind"]: job for job in state["jobs"]}
assert jobs["export_model"]["status"] == "paused" and jobs["train"]["status"] == "paused"
assert jobs["train"]["result"]["step"] == 3
chat = app.call("chat", {"id": state["chats"][0]["id"]})
assert len(chat["messages"]) == 2
data = jobs["prepare"]["result"]["item_id"]
assert app.call("documents", dict(dataset=data))["total"] == 120
result = dict(files=len(before), objects=plan["objects"], jobs=plan["jobs"], rows=120,
              chat_messages=len(chat["messages"]), paused=2)
if "--inspect" not in sys.argv:
    model = jobs["train"]["result"]["item_id"]
    checkpoints = ml.list_checkpoints(app.store.path_for(model, "model"))
    assert any(point["step"] == 3 for point in checkpoints)
    for name in ("export_model", "train"):
        app.call("control", {"id": jobs[name]["id"], "action": "resume"})
        current = finish(app.store, jobs[name])
        if name == "export_model":
            assert current["verified"]
            result["export_verified"] = True
        else:
            assert current["step"] == 8 and current["tokens"] == 512
            result["step"] = current["step"]
            result["tokens"] = current["tokens"]
app.call("storage_return", {"previous": str(root), "confirmed": True})
assert current_home(session, root) == root
assert app.call("state", {})["items"] == []
app.call("storage_return", {"previous": str(dest), "confirmed": True})
assert current_home(session, root) == dest and snapshot(source) == before
assert len(app.call("state", {})["items"]) >= 4
print(json.dumps(dict(**result, unchanged=True, return_verified=True)))
