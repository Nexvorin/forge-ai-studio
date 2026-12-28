"""Public beta safeguards, all CPU. No GPU access or actual memory exhaustion."""
import json
import sys
import zipfile
from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file

from forge import data, ml
from forge.data.common import save_json, sha256
from forge.ml import checkpoints, inference, install_gguf, interchange, runtime, storage, training
from forge.ml.model import Decoder


@pytest.fixture
def model(tmp_path):
    file = tmp_path / "fixture.txt"
    file.write_text("A short test for the local model.\n" * 24, encoding="utf8")
    dataset, tokenizer, base = [tmp_path / name for name in ("data", "tok", "base")]
    data.prepare([file], dataset, dict(val_pct=0, test_pct=0, remove_repeated_lines=False))
    info = data.train_tokenizer(dataset, tokenizer, dict(algorithm="byte_bpe", vocab_size=300))
    config = ml.presets(info["vocab_size"])["tiny"]
    storage.write_bundle(base, Decoder(config), tokenizer, {}, step=0, tokens=0,
                         metrics={}, tokenizer_hash=info["fingerprint"])
    return base, config, tokenizer


def rehash(base, file):
    meta = json.loads((base / "manifest.json").read_text("utf8"))
    meta["files"][file] = sha256(base / file)
    save_json(base / "manifest.json", meta)
    save_json(base / "manifest.sha256", dict(sha256=sha256(base / "manifest.json")))


@pytest.mark.parametrize("header", [b"{}", b'{"x":0,"x":1}', b'{"x":{"shape":[0]}}',
                                    b'{"w":{"shape":[1,1,1]}}', b'{"x":{"shape":[true]}}'])
def test_invalid_tensor_descriptions(tmp_path, header):
    path = tmp_path / "fixture.safetensors"
    path.write_bytes(len(header).to_bytes(8, "little") + header)
    with pytest.raises(ValueError, match="Safetensors"):
        checkpoints.inspect_tensor_header(path)


def test_oversized_tensor_header_stops_before_allocation(model, monkeypatch):
    base, _, _ = model
    file = base / "model.safetensors"
    file.write_bytes((2**50).to_bytes(8, "little") + b"small")
    rehash(base, file.name)
    monkeypatch.setattr(storage, "Decoder", lambda *a: pytest.fail("unexpected allocation"))
    with pytest.raises(ValueError, match="Safetensors"):
        storage.load_bundle(base)


def test_declared_precision_is_verified(model):
    base, config, _ = model
    file = base / "model.safetensors"
    save_file({k: v.half() for k, v in Decoder(config).state_dict().items()}, file)
    rehash(base, file.name)
    with pytest.raises(ValueError, match="Safetensors"):
        storage.load_bundle(base)


def test_archive_cannot_use_compressed_members(tmp_path, monkeypatch):
    with zipfile.ZipFile(tmp_path / "trainer.pt", "w", compression=zipfile.ZIP_DEFLATED) as stream:
        stream.writestr("archive/info", b"small")
    monkeypatch.setattr(torch, "load", lambda *a, **kw: pytest.fail("unexpected deserialization"))
    with pytest.raises(ValueError, match="Архив"):
        storage.read_trainer(tmp_path, dict(files={"trainer.pt": ""}, trainable=1, train={"optimizer": "adamw"}))


def test_low_ram_and_low_vram_reject_before_loading(model, monkeypatch):
    base, _, _ = model
    monkeypatch.setattr(storage, "Decoder", lambda *a: pytest.fail("unexpected allocation"))
    monkeypatch.setattr(runtime.psutil, "virtual_memory", lambda: type("Memory", (), {"available": 1}))
    with pytest.raises(runtime.CapacityError, match="ОЗУ"):
        storage.load_bundle(base)
    monkeypatch.setattr(inference, "device_for", lambda *_: torch.device("cuda:0"))
    monkeypatch.setattr(inference, "load_bundle", lambda *a: pytest.fail("unexpected model loading"))
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda *_: (512, 1024))
    with pytest.raises(runtime.CapacityError, match="видеопамяти"):
        ml.Session(base, {"device": "cuda"})


def test_oom_in_session_is_reported_without_hitting_gpu(model, monkeypatch):
    base, _, _ = model

    def fail(*a, **kw):
        raise torch.cuda.OutOfMemoryError("synthetic failure")

    monkeypatch.setattr(inference, "load_bundle", fail)
    with pytest.raises(ValueError, match="Уменьшите контекст"):
        ml.Session(base)


def test_benchmark_honors_manual_limit_before_trial(model, tmp_path, monkeypatch):
    _, config, tokenizer = model
    monkeypatch.setattr(training, "_measure", lambda *a: pytest.fail("unexpected trial"))
    with pytest.raises(runtime.CapacityError, match="15%"):
        ml.benchmark(tmp_path / "bench", config, {"threads": 1}, [], tokenizer, limits={"ram_gb": 0.001})


def test_cloud_packages_optional_for_native_adapter(model, tmp_path, monkeypatch):
    base, config, tokenizer = model
    net, codec, _ = storage.load_bundle(base)
    train = ml.estimate(config, {"mode": "lora", "rank": 4})["train"]
    net.add_adapter(train)
    tuned = tmp_path / "tuned"
    storage.write_bundle(tuned, net, tokenizer, train, step=0, tokens=0,
                         metrics={}, tokenizer_hash=codec.fingerprint)
    for name in ("peft", "transformers"):
        monkeypatch.setitem(sys.modules, name, None)
    exported = ml.export_model(tuned, tmp_path / "adapter", format="adapter")
    assert exported["verified"] and exported["peft"]["available"] is False
    assert ml.attach_adapter(base, tmp_path / "adapter", tmp_path / "attached")["verified"]
    with pytest.raises(ValueError, match="Transformers"):
        ml.export_model(base, tmp_path / "hf", format="transformers")
    assert not (tmp_path / "hf").exists()


def test_embedding_and_output_dtypes_checked(model):
    _, config, _ = model
    weights = interchange._hf_weights(Decoder(config), "fp32")
    weights["lm_head.weight"] = weights["model.embed_tokens.weight"].to(torch.int32)
    source = Path(model[0]).parent
    save_file(weights, source / "model.safetensors")
    with pytest.raises(ValueError, match="общим весам"):
        interchange._load_hf(source, config)


def test_gguf_uses_pinned_module_for_embedded_python(monkeypatch):
    exe, path = Path(sys.executable), Path("converter.py")
    monkeypatch.setattr(install_gguf, "converter", lambda: (exe, path))
    monkeypatch.setattr(install_gguf, "EMBEDDED", True)
    assert install_gguf.command() == [exe, "-I", "-B", "-X", "utf8", "-m", "forge.ml.install_gguf", "--worker"]
    monkeypatch.setattr(install_gguf, "EMBEDDED", False)
    assert install_gguf.command()[-1] == path
