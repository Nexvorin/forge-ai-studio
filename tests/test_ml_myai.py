"""Optional parity check using an isolated copy of the user's exported .pt and ru.model."""
import os
from pathlib import Path

import pytest
import torch
from torch.nn import functional as F

from forge.ml import import_myai
from forge.ml.legacy_state import read_legacy
from forge.ml.storage import _validate_myai, load_bundle


@pytest.mark.skipif(not os.environ.get("FORGE_MYAI_SNAPSHOT"), reason="Нужна отдельная копия MyAI")
@torch.inference_mode()
def test_snapshot_packed_qkv_matches_forge(tmp_path):
    src = Path(os.environ["FORGE_MYAI_SNAPSHOT"])
    dest = tmp_path / "forge"
    m = import_myai(src, dest)
    assert m["parameters"] == 69_827_840 and m["verified"]
    assert m["tokens"] is None
    net, tok, _ = load_bundle(dest)
    net.eval()
    weights = read_legacy(src / "best.pt", 300_000_000, _validate_myai, maximum=256)["net"]

    def f(name):
        return weights[name].float()

    for text in ("Почему идёт дождь?", "Что такое тензор?", "Привет!"):
        ids = torch.tensor([[3, *tok.encode(text), 4]])
        x = F.embedding(ids, f("embed.weight")) + f("position")[:ids.size(1)]
        for i in range(12):
            prefix = f"layers.{i}."
            y = F.layer_norm(x, (640,), f(prefix + "norm.weight"), f(prefix + "norm.bias"))
            packed = F.linear(y, f(prefix + "qkv.weight")).view(1, ids.size(1), 3, 10, 64)
            q, k, v = packed.transpose(1, 3).unbind(2)
            attn = F.scaled_dot_product_attention(q, k, v, is_causal=True)
            x = x + F.linear(attn.transpose(1, 2).reshape_as(x), f(prefix + "out.weight"))
            h = F.layer_norm(x, (640,), f(prefix + "ff.0.weight"), f(prefix + "ff.0.bias"))
            g = F.gelu(F.linear(h, f(prefix + "ff.1.weight")), approximate="tanh")
            x = x + F.linear(g, f(prefix + "ff.3.weight"))
        final = F.layer_norm(x, (640,), f("layers.12.weight"), f("layers.12.bias"))
        expected = F.linear(final[:, -1], f("embed.weight"))
        actual = net(ids, last=True)
        assert expected.argmax().item() == actual.argmax().item()
        torch.testing.assert_close(actual, expected, atol=1e-4, rtol=1e-4)
