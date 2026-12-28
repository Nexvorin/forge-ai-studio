"""No physical CUDA context is created by these tests."""
import json
import subprocess
from contextlib import contextmanager
from types import SimpleNamespace

import pytest

from forge import device_probe as probe
from forge import monitor
from forge.locale import english
from forge.service import Studio
from forge.store import Store


def gpu(index=0):
    return dict(name="Test GPU", driver="1", index=index, processes=[], processes_known=True,
                throttle=False, temp=37, slowdown_temp=90, free=4 << 30, total=6 << 30, util=0,
                compute_capability="12.0")


def identity(index):
    return f"GPU-{index + 10:08x}-0000-0000-0000-000000000000", (0, index, 0), False


@pytest.fixture
def virtual(monkeypatch, tmp_path):
    card = gpu()
    flags = SimpleNamespace(busy=False, card=card)

    @contextmanager
    def connection():
        yield SimpleNamespace(execute=lambda sql: SimpleNamespace(fetchone=lambda: flags.busy))

    flags.external = None
    flags.store = SimpleNamespace(root=tmp_path, connection=connection, settings=lambda: {})
    monkeypatch.setattr(monitor, "gpu_identity", identity)
    monkeypatch.setattr(monitor, "gpus", lambda: [card])
    monkeypatch.setattr(monitor, "cpu_build", lambda: False)
    monkeypatch.setattr(probe.psutil, "virtual_memory", lambda: SimpleNamespace(available=8 << 30))
    monkeypatch.setattr(probe.time, "sleep", lambda _: None)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    monkeypatch.setattr(probe.subprocess, "Popen", lambda *a, **k: pytest.fail("unexpected process"))
    return flags


@pytest.mark.parametrize("only_cpu", [True, False])
def test_active_runtime_and_card_visibility_are_independent(virtual, monkeypatch, only_cpu):
    monkeypatch.setattr(monitor, "cpu_build", lambda: only_cpu)
    monkeypatch.setattr(monitor.psutil, "virtual_memory", lambda: SimpleNamespace(available=8 << 30, total=16 << 30))
    sample = monitor.Monitor().sample()
    assert sample["cpu_only"] is only_cpu
    gpu = sample["gpus"][0]
    assert gpu["cuda_index"] == 0
    assert bool(gpu["training_blocked"]) is only_cpu
    assert identity(0)[0] not in json.dumps(sample)
    monkeypatch.setattr(monitor, "gpus", lambda: [])
    assert monitor.Monitor().sample()["cpu_only"] is only_cpu


def report(**options):
    r = dict(version="2.16.0+cu132", cuda_build="13.2", cuda_available=True, capability="12.0",
             compiled_arch=True, native_bf16=True, peak_bytes=8192,
             modes=dict.fromkeys(probe._MODES, "passed"), error=None)
    r.update(options)
    return r


@pytest.mark.parametrize("mask,indices", [
    (None, [0, 1, 2]), ("2,0", [2, 0]), ("1", [1]), ("0,1,-1,2", [0, 1]),
    ("", []), ("-1", []), ("0,0", []), ("5", []), ("0,bad", []), ("0,01", []),
    ("GPU-0000000c,GPU-0000000a", [2, 0]), ("GPU-0000000", []), ("GPU-0000000c,1", []),
    ("MIG-123", []), ("3" * 5000, []),
])
def test_cuda_mask_controls_logical_ordinals_and_guard(virtual, mask, indices):
    raw = [gpu(i) for i in range(3)]
    result = monitor.logical_cards(raw, mask)
    assert len(result) == len(raw) and all("cuda_index" not in row for row in raw)
    available = [row for row in result if row["cuda_index"] is not None]
    assert [row["physical_index"] for row in available] == indices
    assert [row["index"] for row in available] == list(range(len(indices)))
    for row in result:
        reason = monitor.gpu_block(row, None, {})
        assert bool(reason) == (row["cuda_index"] is None)
        assert not reason or english(reason).isascii()
    assert "GPU-000" not in json.dumps(result)


def test_pci_order_and_uncertain_device_identity(virtual, monkeypatch):
    cards = [gpu(i) for i in range(2)]
    monkeypatch.setattr(monitor, "gpu_identity", lambda i: (identity(i)[0], (0, 1 - i, 0), False))
    assert monitor.logical_cards(cards, "0")[0]["physical_index"] == 1
    monkeypatch.setattr(monitor, "gpu_identity", lambda i: (identity(i)[0], None, False))
    assert all(x["visibility_blocked"] for x in monitor.logical_cards(cards, None))
    monkeypatch.setattr(monitor, "gpu_identity", lambda i: (identity(i)[0], (0, i, 0), True))
    assert all(x["visibility_blocked"] for x in monitor.logical_cards(cards, None))
    assert monitor.logical_cards([gpu() | {"inventory_incomplete": True}], None)[0]["visibility_blocked"]


@pytest.mark.parametrize("params", [
    {}, {"device": 0}, {"device": "cuda:01"}, {"device": "cuda:-1"}, {"device": "cuda:3"},
    {"device": "gpu"}, {"device": "cpu", "threads": 20}, {"device": ["cpu"]},
])
def test_unrecognized_requests_cannot_start_a_process(virtual, params):
    with pytest.raises(ValueError):
        probe.probe(virtual, params)


@pytest.mark.parametrize("diff", [
    {"processes": [{"pid": 77}]}, {"processes_known": False}, {"util": None}, {"util": 20},
    {"throttle": None}, {"throttle": True}, {"temp": 60}, {"temp": None}, {"free": 700 << 20},
])
def test_reject_unsafe_gpu(virtual, diff):
    virtual.card.update(diff)
    with pytest.raises(ValueError):
        probe.probe(virtual, {"device": "cuda:0"})


def test_safety_boundaries_are_independent_of_user_override(virtual, monkeypatch):
    virtual.store.settings = lambda: {"busy_guard": False, "busy_threshold": 90, "gpu_temp": 48}
    virtual.card["temp"] = 48
    with pytest.raises(ValueError):
        probe.probe(virtual, {"device": "cuda:0"})
    virtual.card.update(temp=31, util=26)
    with pytest.raises(ValueError):
        probe.probe(virtual, {"device": "cuda:0"})
    virtual.card["util"] = 0
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "-1")
    with pytest.raises(ValueError):
        probe.probe(virtual, {"device": "cuda:0"})
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    monkeypatch.setattr(monitor, "cpu_build", lambda: True)
    with pytest.raises(ValueError):
        probe.probe(virtual, {"device": "cuda:0"})
    virtual.busy = True
    with pytest.raises(ValueError):
        probe.probe(virtual, {"device": "cpu"})
    virtual.busy = False
    virtual.external = {"status": "running"}
    with pytest.raises(ValueError):
        probe.probe(virtual, {"device": "cpu"})
    virtual.external = None
    monkeypatch.setattr(probe.psutil, "virtual_memory", lambda: SimpleNamespace(available=1 << 30))
    with pytest.raises(ValueError):
        probe.probe(virtual, {"device": "cpu"})


@pytest.mark.parametrize("flags,expected", [
    ({}, "bf16"), ({"native_bf16": False}, "fp16"),
    ({"modes": {"fp32": "passed", "fp16": "unsupported", "bf16": "unsupported"}}, "fp32"),
    ({"error": "runtime"}, None), ({"error": "no_cuda", "cuda_available": False}, None),
])
def test_recommend_only_verified_modes(virtual, monkeypatch, flags, expected):
    def run(studio, index, uuid, settings):
        assert studio is virtual and index == 0 and uuid == identity(0)[0]
        return report(**flags)

    monkeypatch.setattr(probe, "_run", run)
    result = probe.probe(virtual, {"device": "cuda:0"})
    assert result["recommendation"] == expected
    assert identity(0)[0] not in json.dumps(result)


@pytest.mark.parametrize("kind", ["timeout", "new_compute", "sensor_loss", "changed"])
def test_worker_is_stopped_only_when_guard_requires_it(virtual, monkeypatch, kind):
    class Worker:
        pid = 123
        returncode = None
        stopped = False

        def communicate(self, timeout=None):
            if self.stopped:
                return b"", None
            if kind == "new_compute":
                virtual.card["processes"] = [{"pid": self.pid}, {"pid": 98}]
            if kind == "sensor_loss":
                virtual.card["temp"] = None
            if kind == "changed":
                monkeypatch.setattr(monitor, "gpu_identity", lambda i: identity(i + 1))
            raise subprocess.TimeoutExpired("probe", timeout)

        def poll(self):
            return self.returncode

        def kill(self):
            self.stopped = True
            self.returncode = 1

    proc = Worker()
    monkeypatch.setattr(probe.subprocess, "Popen", lambda *a, **kw: proc)
    if kind == "timeout":
        monkeypatch.setattr(probe, "_TIMEOUT", -1)
    with pytest.raises(ValueError):
        probe.probe(virtual, {"device": "cuda:0"})
    assert proc.stopped


def test_reordered_gpu_worker_uses_only_the_requested_uuid(virtual, monkeypatch):
    monkeypatch.setattr(monitor, "gpus", lambda: [gpu(i) for i in range(3)])
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "2,0")
    monkeypatch.setenv("FORGE_PRIVATE_TEST", "local-test")

    def launch(args, **kw):
        assert args[-1] == "cuda:0"
        env = kw["env"]
        assert env["CUDA_VISIBLE_DEVICES"] == identity(2)[0]
        assert "FORGE_PRIVATE_TEST" not in env
        assert env["HF_HUB_OFFLINE"] == "1" and env["OMP_NUM_THREADS"] == "1"
        return SimpleNamespace(returncode=0, poll=lambda: 0,
                               communicate=lambda timeout: (json.dumps(report()).encode(), None))

    monkeypatch.setattr(probe.subprocess, "Popen", launch)
    assert probe.probe(virtual, {"device": "cuda:0"})["recommendation"] == "bf16"


def test_windows_redirector_only_recognizes_its_own_probe(monkeypatch):
    args = ["python.exe", "-m", "forge.device_probe", "--measure", "cuda:0"]
    parent = SimpleNamespace(ppid=lambda: 10, cmdline=lambda: args, create_time=lambda: 1)
    interpreter = SimpleNamespace(ppid=lambda: 11, cmdline=lambda: args,
                                  name=lambda: "python.exe", create_time=lambda: 2)
    parent.children = lambda recursive: [interpreter]
    monkeypatch.setattr(probe, "os", SimpleNamespace(name="nt", getpid=lambda: 10))
    monkeypatch.setattr(probe.psutil, "Process", lambda _: parent)
    assert probe._venv_interpreter(11, args) is interpreter
    assert probe._venv_interpreter(11, args + ["extra"]) is None
    assert probe._venv_interpreter(21, args) is None
    interpreter.cmdline = lambda: ["python.exe", "other"]
    assert probe._venv_interpreter(11, args) is None
    interpreter.cmdline = lambda: args
    interpreter.create_time = lambda: 0
    assert probe._venv_interpreter(11, args) is None


def test_compute_guard_accepts_only_the_verified_pair(virtual):
    virtual.card["processes"] = [{"pid": 21}, {"pid": 22}]
    assert probe._sample(0, {}, children=(21, 22))[1]["util"] == 0
    virtual.card["processes"].append({"pid": 23})
    with pytest.raises(ValueError):
        probe._sample(0, {}, children=(21, 22))


def test_real_cpu_worker_and_api_leave_cuda_disabled(tmp_path, monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "-1")
    studio = Studio(Store(tmp_path / "lib"), session=tmp_path / "session")
    result = studio.call("device_probe", {"device": "cpu"})
    assert not result["error"] and result["duration"] > 0
    assert result["recommendation"] == "fp32" and result["modes"]["fp32"] == "passed"
    assert result["cuda_available"] is None and result["peak_bytes"] is None
    assert not studio.library.active
    with pytest.raises(ValueError):
        studio.call("device_probe", {"device": "cuda:0"})
    assert not studio.library.active
