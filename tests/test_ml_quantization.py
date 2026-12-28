"""Packed storage is verified independently of inference or CUDA."""
import math
import os
from pathlib import Path

import pytest
import torch
from safetensors.torch import load_file, save_file

from forge import data, ml
from forge.data.common import save_json, sha256
from forge.ml.quantization import pack, storage_bytes, unpack_into
from forge.ml.storage import load_bundle


@pytest.mark.parametrize("precision", ["int4", "int8"])
@pytest.mark.parametrize("shape", [(5, 19), (1025, 1025)])
def test_groupwise_reconstruction_and_zero_padding(precision, shape):
    generator = torch.Generator().manual_seed(11)
    raw = torch.randn(shape, generator=generator)
    raw.flatten()[:32] = 0
    source = {"weight": raw, "bias": torch.arange(shape[0]).float()}
    encoded = pack(source, precision)
    assert storage_bytes(source, precision) == sum(t.element_size() * t.numel() for t in encoded.values())
    assert encoded["weight"].shape == (math.ceil(raw.numel() / 32), 16 if precision == "int4" else 32)
    decoded = {key: torch.empty_like(value) for key, value in source.items()}
    unpack_into(decoded, encoded, precision)
    assert torch.equal(decoded["bias"], source["bias"])
    assert not decoded["weight"].flatten()[:32].count_nonzero()
    # The independent absmax formula bounds rounding for every matrix element.
    scales = encoded["weight.scale"].repeat_interleave(32)[:raw.numel()]
    assert ((decoded["weight"] - raw).abs().flatten() <= scales * 0.50001).all()
    if precision == "int4":
        codes = encoded["weight"].flatten()
        q = torch.stack((codes % 16, codes // 16), dim=1).flatten().float()[:raw.numel()] - 7
    else:
        q = encoded["weight"].flatten().float()[:raw.numel()]
    assert torch.equal(decoded["weight"].flatten(), q * scales)


@pytest.mark.parametrize("precision", ["int4", "int8"])
def test_unpack_rejects_invalid_codes_and_scales(precision):
    state = {"weight": torch.ones(3, 5)}
    encoded = pack(state, precision)
    encoded["weight"][0, 0] = 255 if precision == "int4" else -128
    with pytest.raises(ValueError, match="код"):
        unpack_into(state, encoded, precision)
    encoded = pack(state, precision)
    encoded["weight.scale"][0] = math.inf
    with pytest.raises(ValueError, match="Масштаб"):
        unpack_into(state, encoded, precision)
    encoded = pack(state, precision)
    encoded["weight"][0, -1] = 1
    with pytest.raises(ValueError, match="дополнении"):
        unpack_into(state, encoded, precision)


def test_real_packed_export_import_and_branch(tmp_path):
    docs, tok, pack_dir = tmp_path / "docs", tmp_path / "tok", tmp_path / "pack"
    path = tmp_path / "input.txt"
    path.write_text("Проверка переноса весов модели. " * 30, encoding="utf-8")
    data.prepare([path], docs, {"val_pct": 0, "test_pct": 0})
    meta = data.train_tokenizer(docs, tok, {"algorithm": "byte_bpe", "vocab_size": 320})
    data.tokenize(docs, tok, pack_dir)
    config = ml.presets(meta["vocab_size"])["tiny"]
    settings = dict(steps=2, threads=1, eval_interval=0)
    sources = [{"path": pack_dir}]
    model = Path(ml.train(tmp_path / "base", config, settings, sources, tok)["checkpoint"])
    original = sha256(model / "model.safetensors")
    for precision in ("int4", "int8"):
        target = tmp_path / precision
        result = ml.export_model(model, target, precision=precision)
        assert result["verified"] and result["relative_error"] <= result["tolerance"]
        assert result["quantization"]["load_dtype"] == "fp32"
        assert result["packed_bytes"] == (target / "model.safetensors").stat().st_size
        assert result["compression_ratio"] > 2
        assert not (target / "trainer.pt").exists() and not (target / "trainer.safetensors").exists()
        net, _, _ = load_bundle(target)
        assert all(p.dtype == torch.float32 for p in net.parameters())
        imported = ml.import_model(target, tmp_path / ("restored-" + precision))
        opts = {"max_tokens": 4, "device": "cpu", "threads": 1}
        assert ml.generate(imported["path"], "Перенос", opts)["probabilities"] == ml.generate(
            target, "Перенос", opts)["probabilities"]
    assert sha256(model / "model.safetensors") == original
    adapter = ml.train(tmp_path / "branch", config, {**settings, "mode": "lora", "rank": 4},
                       sources, tok, base=target)["checkpoint"]
    with pytest.raises(ValueError, match="объедините"):
        ml.export_model(adapter, tmp_path / "fail", precision="int4")
    assert ml.export_model(adapter, tmp_path / "merged", precision="int8", merge=True)["verified"]
    with pytest.raises(ValueError, match="Forge"):
        ml.export_model(model, tmp_path / "fail", format="pytorch", precision="int8")
    manifest = ml.describe(target)
    path = target / "model.safetensors"
    weights = {k: v.clone() for k, v in load_file(path).items()}
    weights["embed.weight.scale"][0] = -0.1
    save_file(weights, path)
    manifest["files"][path.name] = sha256(path)
    save_json(target / "manifest.json", manifest)
    save_json(target / "manifest.sha256", {"sha256": sha256(target / "manifest.json")})
    with pytest.raises(ValueError, match="повреждены"):
        load_bundle(target)


@pytest.mark.skipif(not os.environ.get("FORGE_LLAMA_SNAPSHOT"), reason="Нужна открытая копия Aurelius")
def test_pretrained_packed_export(tmp_path):
    source = Path(os.environ["FORGE_LLAMA_SNAPSHOT"])
    imported = ml.import_model(source, tmp_path / "model")
    sizes = []
    for precision in ("int8", "int4"):
        out = tmp_path / precision
        result = ml.export_model(imported["path"], out, precision=precision)
        assert result["probes"] == 3 and result["relative_error"] <= result["tolerance"]
        assert ml.generate(out, "Once upon a time", {"chat": False, "temperature": 0, "max_tokens": 10})["text"]
        sizes.append(result["packed_bytes"])
    assert sizes[1] < sizes[0] < (source / "model.safetensors").stat().st_size
