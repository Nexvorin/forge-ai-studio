"""CPU-only NF4 geometry, autograd, memory, checkpoint and adapter checks."""
import copy
import json
from pathlib import Path

import pytest
import torch
from safetensors.torch import load_file

from forge import data, ml
from forge.data.common import sha256
from forge.ml import nf4
from forge.ml.model import Decoder
from forge.ml.storage import load_bundle, write_bundle


def test_nf4_codes_match_normalfloat_and_roundtrip_padded_groups(monkeypatch):
    monkeypatch.setattr(nf4, "NF4_CHUNK", 2)
    values = torch.zeros(1, 199)
    values[0, :5] = torch.tensor([-1.0, 1.0, 0.0, -0.2, 0.31])
    values[0, 128:144] = 7 * torch.tensor(nf4.LEVELS)
    values[0, 195] = -3
    original = values.clone()
    codes, scales, book = nf4.encode(values)
    assert torch.equal(values, original)
    assert scales.tolist() == [1, 0, 7, 3]
    assert codes.dtype == torch.uint8 and codes.shape == (4, 32)
    assert codes[0, :3].tolist() == [0x0F, 0x75, 0xB7]
    assert codes[1].tolist() == [0x77] * 32
    assert codes[2, :8].tolist() == [1, 35, 69, 103, 137, 171, 205, 239]
    restored = nf4.decode(codes, scales, book, values.shape)
    assert restored.shape == original.shape
    assert torch.equal(restored[0, 64:], values[0, 64:])
    assert restored[0, 3].item() == pytest.approx(-0.18477343)
    assert restored[0, 4].item() == pytest.approx(0.33791524)
    assert all(torch.equal(a, b) for a, b in zip(nf4.encode(restored), (codes, scales, book)))
    values[0, 10] = torch.inf
    with pytest.raises(ValueError, match="нечисловые"):
        nf4.encode(values)


@pytest.mark.parametrize("mode,qlora", [("sft", True), ("pretrain", True), ("lora", "yes")])
def test_nf4_requires_lora_and_explicit_boolean(mode, qlora):
    with pytest.raises(ValueError):
        ml.estimate({}, dict(mode=mode, qlora=qlora))


def _plan():
    config = dict(vocab_size=283, layers=2, width=48, heads=3, kv_heads=1, ffn=147, context=64,
                  bias=True, dropout=0, tie_weights=False)
    return ml.estimate(config, dict(mode="lora_sft", qlora=True, rank=4, train_layers=[1, 2]))


def _size(tensor):
    return tensor.numel() * tensor.element_size()


@pytest.mark.parametrize("gradient_checkpointing", [True, False])
def test_all_projections_are_packed_and_gradients_match_rounded_reference(gradient_checkpointing):
    plan = _plan()
    torch.manual_seed(731)
    model = Decoder(plan["config"])
    with pytest.raises(ValueError, match="замороженные"):
        nf4.convert(model, packed=True)
    model.add_adapter(plan["train"])
    model.gradient_checkpointing = gradient_checkpointing
    for name, weight in model.named_parameters():
        if name.endswith("lora_b"):
            torch.nn.init.normal_(weight, std=0.03)
    dense = copy.deepcopy(model)
    nf4.convert(dense, packed=False)
    nf4.convert(model, packed=True)
    measured = sum(_size(t) for t in model.parameters())
    buffers = sum(_size(t) for k, t in model.named_buffers() if k.startswith("layers."))
    assert buffers == plan["nf4"]["packed_bytes"]
    assert measured + buffers == plan["weights_bytes"] < sum(_size(t) for t in dense.parameters())
    assert plan["nf4"]["matrices"] == 14
    assert all(name.endswith((".lora_a", ".lora_b")) for name, w in model.named_parameters() if w.requires_grad)
    saved = model.state_dict()
    assert set(saved) == set(dense.state_dict())
    assert all(torch.equal(w, saved[k]) for k, w in dense.state_dict().items())
    tokens = torch.randint(plan["config"]["vocab_size"], (2, 19))
    expected, result = dense(tokens), model(tokens)
    assert torch.equal(expected, result)
    for scores in (expected, result):
        scores.square().mean().backward()
    reference = dict(dense.named_parameters())
    for name, value in model.named_parameters():
        if value.requires_grad:
            assert torch.equal(value.grad, reference[name].grad)
            assert value.grad.abs().sum() > 0


@pytest.mark.parametrize("amp", [False, True])
def test_backward_does_not_keep_dense_weights(amp):
    plan = _plan()
    model = Decoder(plan["config"])
    model.add_adapter(plan["train"])
    nf4.convert(model, packed=True)
    projection = model.layers[0].k  # Not a LoRA target, but must propagate dX.
    x = torch.randn(3, 5, 48, requires_grad=True)
    saved = []

    def record(tensor):
        saved.append(tensor.data_ptr())
        return tensor.detach()

    with torch.autograd.graph.saved_tensors_hooks(record, lambda t: t):
        with torch.autocast("cpu", dtype=torch.bfloat16, enabled=amp):
            output = projection(x)
    assert saved == [projection.codes.data_ptr(), projection.scales.data_ptr(), projection.book.data_ptr()]
    weight = projection.state_dict()["weight"]
    output.sum().backward()
    expected = torch.ones_like(output) @ weight.to(output.dtype)
    torch.testing.assert_close(x.grad, expected.float())


def test_nf4_training_resume_export_and_attach(tmp_path):
    raw = tmp_path / "messages.jsonl"
    rows = [dict(question=f"Какое число идёт после {i}?", answer=f"После него идёт число {i+1}.")
            for i in range(48)]
    raw.write_text("\n".join(map(json.dumps, rows)), encoding="utf8")
    docs, tok, pack = [tmp_path / name for name in ("docs", "tokenizer", "pack")]
    data.prepare([raw], docs, dict(near_dedup=False, val_pct=15, test_pct=0))
    info = data.train_tokenizer(docs, tok, dict(algorithm="byte_bpe", vocab_size=400))
    data.tokenize(docs, tok, pack)
    sources = [dict(path=pack, id="sft")]
    config = dict(_plan()["config"], vocab_size=info["vocab_size"])
    base, other = tmp_path / "base", tmp_path / "other"
    for path in (base, other):
        write_bundle(path, Decoder(config), tok, {}, step=0, tokens=0, metrics={}, tokenizer_hash=info["fingerprint"])
    original = sha256(base / "model.safetensors")
    train = dict(mode="lora_sft", whole_examples=True, qlora=True, rank=4, lora_dropout=0.1,
                 train_layers=[2], targets=["q", "v", "gate"], steps=5, batch_size=2, threads=1, seed=33,
                 gradient_checkpointing=True, eval_interval=2, save_interval=2, prompts=["Подскажите."],
                 sample_tokens=3, sample_interval=5)
    events = []
    run = tmp_path / "run"
    pause = lambda: "pause" if any(e.get("step") == 2 for e in events) else "run"
    first = ml.train(run, config, train, sources, tok, events.append, pause, base=base)
    assert first["status"] == "paused" and first["step"] == 2
    path = Path(first["checkpoint"])
    with pytest.raises(ValueError, match="продолжения"):
        ml.train(run, config, {**train, "qlora": False}, sources, tok, resume=path)
    resumed = ml.train(run, config, train, sources, tok, resume=path)
    direct = ml.train(tmp_path / "direct", config, train, sources, tok, base=base)
    checkpoint = Path(resumed["checkpoint"])
    assert resumed["step"] == 5 and resumed["metrics"]["loss"] == direct["metrics"]["loss"]
    for file in ("model.safetensors", "adapter.safetensors"):
        assert sha256(checkpoint / file) == sha256(Path(direct["checkpoint"]) / file)
    assert sha256(path / "model.safetensors") == sha256(checkpoint / "model.safetensors") != original
    adapter = load_file(checkpoint / "adapter.safetensors")
    assert all(k.startswith("layers.1.") for k in adapter)
    assert all(v.abs().sum() > 0 for v in adapter.values())
    assert ml.export_model(checkpoint, tmp_path / "lora", format="adapter")["verified"]
    with pytest.raises(ValueError, match="других весах"):
        ml.attach_adapter(other, tmp_path / "lora", tmp_path / "bad")
    ids = torch.tensor([[3, 9, 2, 4]])
    expected = load_bundle(checkpoint)[0].eval()(ids)
    for merge in (False, True):
        attach, export = tmp_path / f"attach-{merge}", tmp_path / f"export-{merge}"
        a = ml.attach_adapter(base, tmp_path / "lora", attach, merge=merge)
        b = ml.export_model(checkpoint, export, merge=merge)
        for item in (a, b):
            assert item["verified"] and item["train"]["qlora"] is (not merge)
            result = load_bundle(item["path"])[0].eval()(ids)
            torch.testing.assert_close(result, expected, atol=2e-6, rtol=1e-5)
    assert ml.benchmark(tmp_path / "test", config, train, sources, tok, base=base)["steps"] == 6
    assert sha256(base / "model.safetensors") == original
