import os
import time
from concurrent.futures import ThreadPoolExecutor

import pytest

from forge import monitor
from forge.myai import parse_log, read_external
from forge.paths import local_path, managed, safe_child
from forge.store import Store, dump, new_id, setting, set_setting


def test_transactions_and_concurrent_writers(tmp_path):
    store = Store(tmp_path).initialize()
    with pytest.raises(RuntimeError), store.connection(write=True) as db:
        set_setting(db, "test", "не сохранять")
        raise RuntimeError()
    with store.connection() as db:
        assert setting(db, "test") is None

    def increment(_):
        with store.connection(write=True) as db:
            set_setting(db, "n", setting(db, "n", 0) + 1)
    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(increment, range(36)))
    with store.connection() as db:
        assert setting(db, "n") == 36
        assert db.execute("PRAGMA integrity_check").fetchone()[0] == "ok"
    key = new_id()
    folder = store.directory("dataset", key)
    folder.mkdir()
    store.register("dataset", "Проверка", folder, {"words": 17}, key=key)
    assert store.annotate({"id": key, "tags": ["тест", "тест"], "favorite": True})["tags"] == ["тест"]
    assert store.path_for(key, "dataset") == folder
    with pytest.raises(ValueError):
        store.item(key, "tokenizer")
    with pytest.raises(ValueError):
        dump({"loss": float("nan")})


def test_paths(tmp_path):
    for item in ["../bad", str(tmp_path / ".." / "bad"), "//server/share", r"\\?\C:\temp",
                 str(tmp_path / "file:stream"), str(tmp_path.anchor), "", "relative", "x\0y"]:
        with pytest.raises(ValueError):
            local_path(item, exists=False)
    for name in ["..", "../../a", r"C:\d", "X:/", "."]:
        with pytest.raises(ValueError):
            safe_child(tmp_path, name)
    with pytest.raises(ValueError):
        managed(tmp_path, tmp_path.parent)
    if os.name != "nt":
        (tmp_path / "link").symlink_to(tmp_path.parent)
        with pytest.raises(ValueError):
            local_path(tmp_path / "link")


def test_my_ai_midnight_checkpoints_and_stop(tmp_path):
    lines = [
        "start 2026-12-24 23:59:50 step 0 batch 24 budget_s 60",
        "23:59:52 step=10 tokens=122880 loss=4.0 grad=2.0 lr=1e-4 tps=125000 stage=base left=58s",
        "validation step=10 wiki=4.1 chat=4.2",
        "00:00:50 step=510 tokens=6266880 loss=3.0 grad=0.8 lr=0.0001 tps=127000 stage=chat left=0s",
        "Finished 2026-12-25 00:00:51",
    ]
    history, status = parse_log(lines)
    assert status == "completed" and len(history) == 2
    assert history[0]["val_loss"] == 4.2 and history[-1]["elapsed"] == 60
    assert history[1]["time"] - history[0]["time"] == 58
    log = tmp_path / "train.log"
    log.write_text("\n".join(lines), encoding="utf-16")
    assert read_external(log, tmp_path)["progress"] == 1
    assert not read_external(log, tmp_path)["available"]
    assert parse_log(lines[:-1] + ["Paused 2026-12-25 00:00:53"])[1] == "paused"


def test_gpu_safety_and_sensor_gaps(monkeypatch, tmp_path):
    card = {"processes": [], "processes_known": True, "temp": 70, "slowdown_temp": 90,
            "free": 8000, "util": 3}
    assert monitor.gpu_block(card, None, {}) is None
    assert monitor.gpu_block(card, {"status": "running"}, {"busy_guard": False})
    assert monitor.gpu_block(card | {"processes": [{"pid": 2}]}, None, {})
    assert monitor.gpu_block(card | {"temp": 91}, None, {"gpu_temp": 96})
    assert monitor.gpu_block(card | {"util": 99}, None, {})
    assert monitor.gpu_block(None, None, {})
    monkeypatch.setattr(monitor, "gpus", lambda: [])
    sampler = monitor.Monitor()
    snapshot = sampler.sample()
    assert snapshot["gpu_blocked"] and snapshot["gpus"] == []


    assert snapshot["read_bps"] is None
    store = Store(tmp_path).initialize()
    sampler.persist(store)
    with store.connection() as db:
        assert monitor.sensor_history(db, time.time() - 5) == [snapshot]
    power = monitor.Power()
    assert power.sample(0, 200) is None
    assert power.sample(2, 300) == pytest.approx(500 / 3_600_000)
    previous = power.kwh
    for t, value in ((4, None), (6, 300), (800, 300)):
        assert power.sample(t, value) == previous
    assert power.incomplete


def test_sparse_validation_survives_chart_sampling(tmp_path):
    from forge.queue import submit
    from forge.reports import history
    store = Store(tmp_path / "lab").initialize()
    job = submit(store, {"kind":"prepare", "name":"Кривая", "params":{"paths":[str(tmp_path)]}}, {}, None)
    with store.connection(write=True) as db:
        db.executemany("INSERT INTO events(job,kind,time,payload) VALUES(?, 'metric', ?, ?)",
                       ((job["id"], i, dump(dict(step=i, val_loss=1/i if i%20==0 else None))) for i in range(1,1251)))
    metrics = history(store, job["id"], 380)["metrics"]
    assert len(metrics) == 380 and metrics[0]["step"] == 1 and metrics[-1]["step"] == 1250
    assert sum(m["val_loss"] is not None for m in metrics) == 62
    assert len(history(store,job["id"],2)["metrics"]) == 2
