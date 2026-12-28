"""Read-only telemetry on controlled samples. No CUDA context is initialized."""
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import pytest

from forge import monitor, queue
from forge.progress import Progress
from forge.store import Store, dump


def test_nonblocking_cpu_percent_needs_a_prior_sample_on_this_thread(monkeypatch):
    meter = monitor.Monitor()
    readings = iter([0, 27.1, 0, 9.3, 0, float("nan"), 0, 5.2])
    monkeypatch.setattr(monitor.psutil, "cpu_percent", lambda: next(readings))
    assert meter.cpu_utilization(0) is None
    assert meter.cpu_utilization(.02) is None  # adjacent notifications share their reading
    assert meter.cpu_utilization(.3) == 27.1
    assert meter.cpu_utilization(.31) == 27.1
    with ThreadPoolExecutor(max_workers=1) as pool:
        assert pool.submit(meter.cpu_utilization, .5).result() is None
        assert pool.submit(meter.cpu_utilization, .8).result() == 9.3
    assert meter.cpu_utilization(1) == 0  # measured idle is distinct from a missing baseline
    assert meter.cpu_utilization(2) is None
    assert meter.cpu_utilization(3) is None
    assert meter.cpu_utilization(4) == 5.2


def test_worker_cache_tracks_living_leases_and_normalizes_to_all_cpus(monkeypatch):
    meter = monitor.Monitor()
    meter.threads = 8

    def proc(pid, birth):
        return SimpleNamespace(pid=pid, create_time=lambda: birth, name=lambda: "worker",
                               memory_info=lambda: SimpleNamespace(rss=4 << 20), cpu_percent=lambda: 120.)

    root, child = proc(41, 5.), proc(42, 8.)
    root.children = lambda recursive: [child]
    child.children = lambda recursive: []
    monkeypatch.setattr(monitor.psutil, "Process", lambda pid: {41: root, 42: child}[pid])
    leases = [(41, 5.), (42, 8.)]
    assert [r["util"] for r in meter.processes(leases)] == [None, None]
    assert [r["util"] for r in meter.processes(leases)] == [15., 15.]
    root.children = lambda recursive: []
    assert len(meter.processes([(41, 5.)])) == 1
    assert set(meter.workers) == {(41, 5.)}
    assert meter.processes([(41, 2.)]) == []
    assert not meter.workers


@pytest.mark.parametrize("device", ["cpu", "cuda:1"])
def test_worker_metrics_only_attribute_gpu_to_selected_device(tmp_path, device, monkeypatch):
    store = Store(tmp_path / "session").initialize()
    job = queue.submit(store, {"kind":"prepare", "name":"Measurements",
                               "params":{"paths":[str(tmp_path)]}}, {}, None)
    worker = Progress(store, job | {"device":device, "kind":"train"})
    cards = [dict(index=0, temp=37, util=1, used=3 << 30, power=43.),
             dict(index=1, temp=56, util=72, used=6 << 30, power=181.)]
    sample = dict(cpu={"util":34.1}, ram={"used":10 << 30}, gpus=cards)
    monkeypatch.setattr(worker.monitor, "sample", lambda:sample)
    monkeypatch.setattr(worker, "process_ram", lambda:333 << 20)
    worker.safety(1., final=True)
    stats = worker.sensors
    assert stats["cpu_util"] == 34.1 and stats["ram_used"] == 10 << 30
    assert stats["process_ram"] == 333 << 20
    fields = tuple(stats[k] for k in ("temperature", "gpu_util", "vram_used", "power"))
    assert fields == ((None,)*4 if device == "cpu" else (56, 72, 6 << 30, 181.))
    assert stats["energy_kwh"] is None
    cards.clear()
    worker.safety(2., final=True)
    assert all(worker.sensors[k] is None for k in ("temperature", "gpu_util", "vram_used", "power"))
    assert worker.sensors["energy_kwh"] is None


def test_missing_nvml_fields_stay_unknown(monkeypatch):
    nv = monitor.nv
    monkeypatch.setattr(nv, "nvmlDeviceGetHandleByIndex", lambda i: i)
    monkeypatch.setattr(nv, "nvmlDeviceGetName", lambda h: "Test card")
    calls = []

    def unavailable(*args):
        calls.append(True)
        raise nv.NVMLError(nv.NVML_ERROR_NOT_SUPPORTED)

    for method in ("GetMemoryInfo", "GetUtilizationRates", "GetComputeRunningProcesses", "GetGraphicsRunningProcesses",
                   "GetCurrentClocksEventReasons", "GetTemperatureThreshold", "GetTemperatureV", "GetTemperature",
                   "GetCudaComputeCapability", "GetFieldValues", "GetPowerUsage", "GetPowerManagementLimit",
                   "GetFanSpeed", "GetClockInfo"):
        monkeypatch.setattr(nv, "nvmlDevice"+method, unavailable, raising=False)
    card = monitor.gpu_info(0, "test")
    assert len(calls) >= 13
    assert all(card[key] is None for key in ("free","total","used","util","temp","memory_temp","hotspot",
                                             "power","fan","clock","mem_clock","throttle","slowdown_temp"))
    assert not card["processes_known"]
    assert monitor.gpu_block(card, None, {})


def test_system_ram_and_monitor_history_retention(tmp_path, monkeypatch):
    meter = monitor.Monitor()
    store = Store(tmp_path / "data").initialize()
    ram = SimpleNamespace(available=17 << 30, total=32 << 30)
    monkeypatch.setattr(monitor.psutil, "virtual_memory", lambda: ram)
    monkeypatch.setattr(monitor, "gpus", lambda: [])
    monkeypatch.setattr(monitor, "disks", lambda: [])
    monkeypatch.setattr(monitor, "cpu_name", lambda: "Test CPU")
    first = meter.sample()
    assert first["cpu"]["temp"] is None and not first["gpus"]
    assert first["ram"] == dict(total=32 << 30, free=17 << 30, used=15 << 30, peak=15 << 30)
    ram.available = 22 << 30
    latest = meter.sample()
    assert latest["ram"]["used"] == 10 << 30 and latest["ram"]["peak"] == 15 << 30
    now = latest["time"]
    with store.connection(write=True) as db:
        db.executemany("INSERT INTO sensors VALUES(?,?)", [
            (now - n, dump(dict(time=now-n))) for n in range(2, 1802, 2)] + [(now-86401, "{}")])
    meter.persist(store)
    with store.connection() as db:
        assert db.execute("SELECT COUNT(*) FROM sensors").fetchone()[0] == 901
        history = monitor.sensor_history(db, now-1800, now, limit=120)
    assert history[-1] == latest
    assert all(a["time"] < b["time"] for a, b in zip(history, history[1:]))
    assert len(history) <= 120
