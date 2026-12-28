"""Interrupt only a dedicated test worker after it has persisted one uncommitted metric."""
import json
import subprocess
import sys
from pathlib import Path

import pytest
from safetensors.torch import load_file

from forge import ml, queue, worker
from forge.paths import PROJECT
from forge.planning import create_model
from forge.store import Store

# This runs in its own CPU-only interpreter. No signal is sent to any external PID.
_CRASH_WORKER = """
import os
import sys
from forge import worker
from forge.paths import AI, HOME, identifier
from forge.store import Store

key = identifier(sys.argv[1])
store = Store(HOME)
job = store.job(key)
if (HOME != AI / 'lab' or (AI / '.fixture').read_text('ascii') != key
        or job['attempt'] != 1 or job['device'] != 'cpu' or job['kind'] != 'train'
        or job['status'] != 'running' or job['pid'] is not None):
    raise RuntimeError('Test fixture mismatch')
emit = worker.Progress.emit

def drop(ctx, event):
    emit(ctx, event)
    if ctx.key == key and event.get('type') == 'metric' and event['step'] == 5:
        os._exit(73)

worker.Progress.emit = drop
worker.run_job(store, key, job['attempt'])
"""


def run(store, key, expected="completed"):
    current = queue.Dispatcher(store).claim({}, None)
    assert current and current["id"] == key and current["device"] == "cpu"
    worker.run_job(store, key, current["attempt"])
    job = store.job(key)
    assert job["status"] == expected, job["error"]
    return job["result"]


def submit(store, kind, params, **schedule):
    return queue.submit(store, dict(kind=kind, name=f"Reforge · {kind}", params=params,
                                    **schedule), {}, None)["id"]


@pytest.fixture
def prepared(tmp_path):
    store = Store(tmp_path / "lab").initialize()
    data = run(store, submit(store, "prepare", dict(paths=[str(PROJECT / "examples" / "routes-ru.jsonl")],
                                                   options=dict(near_dedup=False, val_pct=15))))
    vocab = run(store, submit(store, "train_tokenizer", dict(dataset=data["item_id"],
                               options=dict(algorithm="byte_bpe", vocab_size=512))))
    draft = create_model(store, dict(name="Контрольный образец", tokenizer=vocab["item_id"],
        sources=[dict(id=data["item_id"])], config=dict(ml.presets(vocab["vocab_size"])["tiny"], context=32)))
    train = dict(steps=10, seed=1902, threads=1, batch_size=2, save_interval=2, eval_interval=0,
                 log_interval=1, warmup_steps=2, device="cpu", max_seconds=40)
    return store, dict(model=draft["id"], train=train)


def events(store, key, kind):
    with store.connection() as db:
        return [json.loads(row[0]) for row in db.execute(
            "SELECT payload FROM events WHERE job=? AND kind=? ORDER BY rowid", (key, kind))]


def check_same(reference, recovered):
    assert reference["tokens"] == recovered["tokens"] == 640
    assert reference["metrics"]["loss"] == recovered["metrics"]["loss"]
    weights = [load_file(Path(r["checkpoint"]) / "model.safetensors") for r in (reference, recovered)]
    assert weights[0].keys() == weights[1].keys() and len(weights[0]) > 1
    assert all(t.equal(weights[1][name]) for name, t in weights[0].items())


def test_worker_abrupt_exit_queue_and_resume(prepared, tmp_path):
    store, params = prepared
    dispatcher = queue.Dispatcher(store)
    queue.pause_queue(store, True)
    low = submit(store, "train", params, priority=-3)
    key = submit(store, "train", params, priority=3)
    queue.schedule(store, dict(id=low, priority=8, after=[key]))
    assert dispatcher.claim({}, None) is None
    queue.pause_queue(store, False)
    active = dispatcher.claim({}, None)
    assert active["id"] == key and active["attempt"] == 1
    (tmp_path / ".fixture").write_text(key, encoding="ascii")
    env = queue.worker_environment(store, "cpu")
    env["FORGE_AI_ROOT"] = str(tmp_path)
    child = subprocess.run([sys.executable, "-X", "utf8", "-B", "-s", "-c", _CRASH_WORKER, key],
                           cwd=PROJECT, env=env, stdin=subprocess.DEVNULL, timeout=45,
                           creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    assert child.returncode == 73
    store = Store(store.root).initialize()
    old = store.job(key)
    assert old["status"] == "running" and old["pid"] and old["birth"]
    assert [r["step"] for r in events(store, key, "metric")] == list(range(1, 6))
    dispatcher = queue.Dispatcher(store)
    dispatcher.recover()
    assert store.job(key)["status"] == "interrupted" and dispatcher.claim({}, None) is None
    assert queue.control(store, key, "resume", {}, None)["status"] == "queued"
    recovered = run(store, key)
    assert store.job(key)["attempt"] == 2
    assert [r["step"] for r in events(store, key, "metric")] == list(range(1, 11))
    assert [r["step"] for r in events(store, key, "discarded_metric")] == [5]
    assert any("шаг 4" in r["message"] for r in events(store, key, "warning"))
    check_same(run(store, low), recovered)


def test_manual_save_stop_pause_and_fallback(prepared, monkeypatch):
    store, params = prepared
    key = submit(store, "train", params)
    emit = worker.Progress.emit

    def request(ctx, event):
        emit(ctx, event)
        if ctx.key == key and event.get("type") == "metric":
            action = {1: "save", 3: "pause", 7: "stop"}.get(event["step"])
            if action:
                queue.control(store, key, action, {}, None)
                ctx.last_poll = 0  # The tiny network can finish before the next 80 ms poll.

    with monkeypatch.context() as patch:
        patch.setattr(worker.Progress, "emit", request)
        paused = run(store, key, "paused")
        assert paused["step"] == 3
        assert [r["step"] for r in events(store, key, "checkpoint")] == [1, 2, 3]
        queue.control(store, key, "resume", {}, None)
        stopped = run(store, key, "stopped")
        assert stopped["step"] == 7
    # Corrupt only the synthetic latest autosave and recover from the last verified one.
    latest = Path(stopped["checkpoint"])
    assert latest.is_relative_to(store.root)
    (latest / "model.safetensors").write_bytes(b"partial fixture")
    queue.control(store, key, "resume", {}, None)
    recovered = run(store, key)
    assert any("шаг 6" in r["message"] for r in events(store, key, "warning"))
    assert [r["step"] for r in events(store, key, "discarded_metric")] == [7]
    check_same(run(store, submit(store, "train", params)), recovered)
