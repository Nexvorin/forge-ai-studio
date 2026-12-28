import os
import time
from datetime import date, datetime

import psutil
import pytest

from forge import monitor, preferences, queue
from forge.progress import Progress
from forge.service import Studio
from forge.store import Store


def test_settings_persist_and_check_boundary(tmp_path):
    lab = Studio(Store(tmp_path))
    setup = dict(device="cpu", tariff=5.75, disk_gb=3, threads=1, profile="quiet", gpu_temp=72,
                 endpoint="http://localhost:1234", local_model="local/qwen", busy_guard=False)
    saved = lab.call("settings", setup)
    assert saved["endpoint"] == "http://127.0.0.1:1234/v1"
    assert Studio(Store(tmp_path)).call("state", {})["settings"] == saved
    for changes in (dict(endpoint="https://cloud.test"), dict(tariff=-1), dict(threads=True),
                    dict(hysteresis=30, gpu_temp=30), dict(busy_guard="false"), dict(expert=1),
                    dict(disk_gb=.01), dict(unknown=2), dict(device="auto"), dict(local_model="test?key=42")):
        with pytest.raises(ValueError):
            lab.call("settings", changes)
        assert lab.store.settings() == saved
    diag = lab.call("environment", {})
    assert diag["database"] and any(v["name"] == "torch" for v in diag["versions"])
    assert all(not d["jobs"] and d["energy_kwh"] is None for d in lab.call("energy", {})["periods"])


def context(tmp_path):
    store = Store(tmp_path / "db").initialize()
    job = queue.submit(store, {"kind":"prepare", "name":"Тест", "params":{"paths":[str(tmp_path)]}}, {}, None)
    return Progress(store, job | dict(device="cuda:0", params={"tariff": 6, "limits": store.settings()}))


def test_power_and_restart_across_midnight(tmp_path, monkeypatch):
    ctx = context(tmp_path)
    midnight = datetime(2026, 6, 1).timestamp()
    monkeypatch.setattr(time, "time", lambda: midnight + 1)
    ctx.record_power(2, 100)
    ctx.record_power(4, 200)
    monkeypatch.setattr(time, "time", lambda: midnight + 7)
    ctx.record_power(5, None)
    ctx.record_power(8, 300)
    ctx.record_power(10, 300)
    day, week, month = preferences.energy(ctx.store, date(2026,6,1))["periods"]
    assert day["seconds"] == week["seconds"] == month["seconds"] == 3
    assert day["energy_kwh"] == pytest.approx(775 / 3_600_000)
    assert day["incomplete"] and day["jobs"] == 1
    assert day["cost"] == pytest.approx(day["energy_kwh"] * 6)
    yesterday = preferences.energy(ctx.store, date(2026,5,31))["periods"][0]
    assert yesterday["energy_kwh"] == pytest.approx(125 / 3_600_000)
    again = Progress(ctx.store, ctx.job)
    assert again.power.kwh == pytest.approx(900 / 3_600_000)
    assert again.power.incomplete
    again.record_power(65, 300)
    assert again.power.kwh == pytest.approx(900 / 3_600_000)


def test_heat_hysteresis_sensor_loss_and_process_memory(tmp_path, monkeypatch):
    ctx = context(tmp_path)
    readings = monitor.Monitor().sample()
    card = dict(index=0, temp=80, used=100, power=120, util=0, free=1024, slowdown_temp=90,
                processes=[], processes_known=True)
    readings["gpus"] = [card]
    monkeypatch.setattr(ctx.monitor,"sample",lambda:readings)
    ctx.limits.update(gpu_temp=80, hysteresis=6)
    ctx.safety(10)
    ctx.safety(14)
    assert ctx.pause_reason is None
    ctx.safety(15)
    assert ctx.temperature_pause and ctx.pause_reason
    paused = ctx.job | {"result": {"temperature_pause": True}}
    card["temp"] = 77
    with pytest.raises(ValueError, match="74"):
        queue.guard_resume(paused, readings, None, ctx.store.settings())
    card["temp"] = 74
    queue.guard_resume(paused, readings, None, ctx.store.settings())
    ctx.pause_reason = None
    card["temp"] = None
    ctx.safety(20)
    ctx.safety(25)
    assert "датчиками" in ctx.pause_reason
    ctx.memory_history.clear()
    for i in range(31):
        ctx.watch_memory(i*10, (500+i*20)<<20)
    with ctx.store.connection() as db:
        assert db.execute("SELECT 1 FROM events WHERE payload LIKE '%утечк%'").fetchone()


def test_worker_visibility_and_watchdog(tmp_path):
    ctx = context(tmp_path)
    pid, birth = os.getpid(), psutil.Process().create_time()
    reader = monitor.Monitor()
    assert not reader.processes([(pid, birth-99)])
    assert reader.processes([(pid,birth)])[0]["util"] is None
    assert reader.processes([(pid,birth)])[0]["util"] is not None
    with ctx.store.connection() as db:
        db.execute("UPDATE jobs SET updated=?,pid=?,birth=?,status='running'",(time.time()-700, pid,birth))
    dispatcher = queue.Dispatcher(ctx.store)
    dispatcher.recover()
    dispatcher.recover()
    with ctx.store.connection() as db:
        assert db.execute("SELECT count(*) FROM events WHERE kind='warning'").fetchone()[0] == 1
    assert ctx.store.job(ctx.key)["status"] == "running"
