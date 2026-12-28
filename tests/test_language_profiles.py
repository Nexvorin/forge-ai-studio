"""Arithmetic search only. The CUDA cases never touch a device."""
from copy import deepcopy
from types import SimpleNamespace

import pytest

from forge import text_profiles as profiles
from forge.store import DEFAULTS


@pytest.fixture
def scenario(monkeypatch, tmp_path):
    settings = DEFAULTS.copy()
    store = SimpleNamespace(settings=lambda: settings.copy(), root=tmp_path)
    hardware = dict(cpu={"cores": 4}, ram={"free": 8 << 30}, gpus=[])
    monkeypatch.setattr(profiles, "disk_usage", lambda _: SimpleNamespace(free=12 << 30))
    monkeypatch.setattr(profiles.psutil, "virtual_memory", lambda: SimpleNamespace(available=10 << 30))
    return store, hardware, None


@pytest.mark.parametrize("mode", ["pretrain", "sft"])
def test_profile_targets_and_no_side_effects(scenario, mode):
    store, hardware, _ = scenario
    before = deepcopy(hardware)
    result = {k: profiles.recommend(*scenario, dict(profile=k, mode=mode)) for k in profiles.PROFILES}
    assert hardware == before
    assert store.settings() == DEFAULTS
    for p in result.values():
        plan = p["plan"]
        train = plan["train"]
        assert train["precision"] == "fp32" and train["threads"] == 2 and train["mode"] == mode
        assert p["effective_batch"] == train["batch_size"] * train["accumulation"]
        assert 0 < train["max_seconds"] == p["seconds"]
        assert plan["disk_bytes"] < (10 << 30)
    assert result["memory"]["plan"]["train"]["gradient_checkpointing"]
    assert result["memory"]["plan"]["ram_bytes"] < result["quick"]["plan"]["ram_bytes"]
    assert result["quick"]["plan"]["parameters"] < result["balanced"]["plan"]["parameters"]
    assert result["balanced"]["plan"]["parameters"] < result["quality"]["plan"]["parameters"]


def test_reduces_size_and_batch_keeps_effective_batch(scenario):
    plan = profiles.recommend(*scenario, dict(profile="quality", limits={"ram_gb": .1}))
    assert plan["reduced"] and plan["preset"] in {"1M", "tiny"}
    train = plan["plan"]["train"]
    assert train["batch_size"] * train["accumulation"] == 16
    assert plan["plan"]["ram_bytes"] < (1 << 30) * .1


def test_low_ram_or_space_is_not_overridden(scenario, monkeypatch):
    scenario[1]["ram"]["free"] = 1 << 20
    with pytest.raises(ValueError, match="оперативной памяти"):
        profiles.recommend(*scenario, {})
    scenario[1]["ram"]["free"] = 8 << 30
    monkeypatch.setattr(profiles, "disk_usage", lambda _: SimpleNamespace(free=2 << 30))
    with pytest.raises(ValueError, match="диске"):
        profiles.recommend(*scenario, {})


def test_gpu_and_safety(scenario):
    settings = dict(profile="quality", device="cuda:0")
    with pytest.raises(ValueError, match="датчик"):
        profiles.recommend(*scenario, settings)
    gpu = dict(index=0, compute_capability="12.0", processes_known=True, processes=[],
               util=10, free=12 << 30, temp=43, power=40)
    scenario[1]["gpus"].append(gpu)
    result = profiles.recommend(*scenario, settings)
    assert result["plan"]["train"]["precision"] == "bf16"
    assert result["plan"]["train"]["batch_size"] == 16
    gpu["free"] = int((result["plan"]["vram_bytes"] - 1) / .85)
    narrow = profiles.recommend(*scenario, settings)
    assert narrow["plan"]["train"]["batch_size"] < 16
    assert narrow["plan"]["config"] == result["plan"]["config"]
    assert gpu["free"] == int((result["plan"]["vram_bytes"] - 1) / .85)
    gpu["compute_capability"] = "7.0"
    assert profiles.recommend(*scenario, settings)["plan"]["train"]["precision"] == "fp32"
    gpu["processes"] = [dict(pid=10)]
    with pytest.raises(ValueError, match="процесс"):
        profiles.recommend(*scenario, settings)
    gpu.update(processes=[], temp=85, slowdown_temp=80)
    with pytest.raises(ValueError, match="Температура"):
        profiles.recommend(*scenario, settings)
    gpu.update(temp=42, training_blocked="disabled")
    with pytest.raises(ValueError, match="disabled"):
        profiles.recommend(*scenario, settings)


@pytest.mark.parametrize("bad", [{"profile": []}, {"profile": "missing"}, {"mode": "lora"},
                                  {"limits": {"ram_gb": -2}}, {"train": {}}, {"vocab_size": True},
                                  {"device": "cuda:9999"}, {"vocab_size": 2 ** 100}])
def test_bad_request(scenario, bad):
    with pytest.raises(ValueError):
        profiles.recommend(*scenario, bad)
