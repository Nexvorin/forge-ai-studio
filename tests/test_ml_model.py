import itertools
import math

import pytest
import torch

from forge.ml import estimate, presets
from forge.ml.config import MYAI, architecture, training
from forge.ml.model import Decoder


def test_preset_sizes_and_known_model():
    assert estimate(MYAI, {})["parameters"] == 69_827_840
    targets = presets()
    assert len(targets) == 13
    for name, config in targets.items():
        total = estimate(config, {})["parameters"]
        if name != "tiny":
            size = 1e9 if name == "1B" else int(name[:-1]) * 1e6
            assert abs(total - size) < 0.1 * size


@pytest.mark.parametrize("config", [
    {"width": 7, "heads": 2}, {"width": 12, "heads": 4}, {"heads": 4, "kv_heads": 3},
    {"width": True}, {"ffn": -1}, {"rope_theta": math.nan}, {"dropout": math.inf},
    {"activation": "unsupported"}, {"tie_weights": 1}, {"added": 1},
])
def test_wrong_architecture(config):
    with pytest.raises(ValueError):
        estimate(config, {})


@pytest.mark.parametrize("settings", [
    {"lr": math.nan}, {"threads": 0}, {"device": "cuda:A"}, {"precision": "fp16"},
    {"targets": ["v", "v"]}, {"mode": "lora", "rank": 1000}, {"max_tokens": 1},
    {"warmup_steps": 101}, {"patience": -1}, {"prompts": [""]},
])
def test_wrong_train_config(settings):
    with pytest.raises(ValueError):
        estimate({}, settings)


@pytest.mark.parametrize("kv,position,activation,adapt", list(itertools.product(
    (1, 2, 4), ("rope", "learned"), ("swiglu", "gelu"), (False, True))))
def test_cache_causality_counts_and_adapter(kv, position, activation, adapt):
    torch.manual_seed(110)
    c = architecture({"vocab_size": 40, "width": 16, "layers": 2, "heads": 4,
                      "kv_heads": kv, "context": 8, "activation": activation,
                      "norm": "rmsnorm" if position == "rope" else "layernorm",
                      "position": position, "tie_weights": activation == "swiglu",
                      "bias": position == "rope"})
    t = training({"mode": "lora" if adapt else "pretrain", "rank": 4})
    model = Decoder(c).eval()
    ids = torch.randint(0, 40, (2, 6))
    before = model(ids)
    if adapt:
        model.add_adapter(t)
        torch.testing.assert_close(model(ids), before)
        model(ids, ids).backward()
        assert model.layers[0].v.lora_b.grad.abs().sum().item() > 0
        assert model.layers[0].q.weight.grad is None
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        with torch.no_grad():
            model.layers[0].v.lora_b.add_(model.layers[0].v.lora_b.grad)
    info = estimate(c, t)
    assert sum(p.numel() for p in model.parameters()) == info["parameters"] == sum(info["breakdown"].values())
    assert sum(p.numel() for p in model.parameters() if p.requires_grad) == info["trainable"]
    y = model(ids)
    torch.testing.assert_close(model(ids[:, :3]), y[:, :3])
    cache = []
    model(ids[:, :4], cache=cache)
    for i in (4, 5):
        torch.testing.assert_close(model(ids[:, i:i+1], cache=cache, last=True), y[:, i])
    if adapt:
        assert not torch.allclose(y, before)
        model.merge_adapter()
        torch.testing.assert_close(model(ids), y, rtol=0.0001, atol=1e-6)


def test_checkpoint_gradients_agree():
    model = Decoder(architecture({"vocab_size": 51, "layers": 2, "heads": 2, "width": 16}))
    ids = torch.randint(0, 51, (2, 8))
    model(ids, ids).backward()
    grads = [x.grad.clone() for x in model.parameters()]
    model.zero_grad(set_to_none=True)
    model.gradient_checkpointing = True
    model(ids, ids).backward()
    for param, reference in zip(model.parameters(), grads):
        torch.testing.assert_close(param.grad, reference)


@pytest.mark.parametrize("kv_heads,window", [(4, 0), (1, 0), (2, 17), (1, 79)])
def test_chunked_cpu_attention_keeps_context_and_reports_hidden_mass(monkeypatch, kv_heads, window):
    from forge.ml import model as backend

    torch.manual_seed(7)
    model = Decoder(architecture(dict(vocab_size=58, layers=1, heads=4, width=32, kv_heads=kv_heads,
                                      context=128, window=window))).eval()
    ids = torch.randint(0, 58, (1, 113))
    with torch.inference_mode():
        reference = model(ids)
        monkeypatch.setattr(backend, "CPU_SCORE_LIMIT", 4 * 113 * 7)
        traces = []
        outputs = model(ids, traces=traces)
    torch.testing.assert_close(outputs, reference, rtol=1e-5, atol=1e-6)
    attention = torch.tensor(traces[0]["attention"])
    mass = torch.tensor(traces[0]["prefix_mass"])
    assert attention.shape == (64, 64) and not attention.triu(1).count_nonzero()
    torch.testing.assert_close(attention.sum(-1) + mass, torch.ones(64))
    assert mass[0] > 0
    if window and window <= 64:
        assert mass[-1] == 0
