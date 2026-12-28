"""Offline checks for token-level visual cross-attention and the legacy v1 contract."""
from pathlib import Path

import pytest
import torch

from forge import imaging
from forge.imaging import designer, bundle
from forge.imaging.architecture import TokenAttention
from forge.imaging.network import network
from forge.imaging.settings import estimate
from forge.reports import history
from test_imaging import lab, query, task
from test_imaging_designer import options, pictures


@pytest.mark.parametrize("spatial", (False, True))
def test_spatial_queries_padding_mask_and_gradients(spatial, monkeypatch):
    torch.manual_seed(34)
    layer = TokenAttention(8, 10, 12, 3)
    image = torch.randn((2, 8, 3, 5) if spatial else (2, 15, 8), requires_grad=True)
    words = torch.randn((2, 7, 10), requires_grad=True)
    mask = torch.tensor([[True, True, True, False, False, False, False],
                         [True, True, True, True, True, True, False]])
    called = []
    function = torch.nn.functional
    original = function.scaled_dot_product_attention

    def inspect(q, k, v, *, attn_mask):
        called.append((tuple(q.shape), tuple(k.shape), tuple(v.shape)))
        assert torch.equal(attn_mask, mask[:, None, None, :])
        return original(q, k, v, attn_mask=attn_mask)

    monkeypatch.setattr(function, "scaled_dot_product_attention", inspect)
    assert torch.equal(layer(image, words, mask), image)
    assert called == [((2, 3, 15, 4), (2, 3, 7, 4), (2, 3, 7, 4))]
    torch.nn.init.normal_(layer.out.weight, std=.1)
    output = layer(image, words, mask)
    changed = words.detach().clone()
    changed[~mask] = torch.randn_like(changed[~mask])*100
    assert torch.equal(layer(image, changed, mask), output)
    changed[0, 0, 0] += 2
    assert not torch.equal(layer(image, changed, mask), output)
    delta = (output-image).flatten(2).transpose(1, 2) if spatial else output-image
    assert not torch.equal(delta[:, 0], delta[:, -1])
    output.square().mean().backward()
    assert torch.count_nonzero(words.grad[~mask]) == 0
    assert torch.count_nonzero(words.grad[mask]) > 0
    for tensor in layer.parameters():
        assert tensor.grad is not None and torch.isfinite(tensor.grad).all() and torch.count_nonzero(tensor.grad)


@pytest.mark.parametrize(("arch", "full", "locations"), (
    (designer.UNET, True, {"down0", "down1", "middle", "up1", "up0"}),
    (designer.UNET, False, {"down1", "middle", "up1"}),
    (designer.DIT, True, {"block0", "block1"}),
))
def test_new_token_bridge_preserves_visual_version_and_roundtrips(lab, tmp_path, arch, full, locations):
    images = pictures(lab, tmp_path / "images")
    texts = pictures(lab, tmp_path / "texts", captions=True)
    settings = options(images, arch, text_encoder="none", objective="flow", depth=2, heads=2, steps=2)
    base = task(lab, "train", **settings)
    original, info = bundle.from_library(lab, base["id"])
    assert not (set(designer.TOKEN_DEFAULTS) & set(info["config"]))
    start = dict(settings, dataset=texts["id"], text_encoder="transformer", bridge="tokens", bridge_width=12,
                 cross_heads=3, cross_full=full, mode="condition", base=base["id"], backbone_mode="frozen",
                 freeze_text=True, lr_bridge=.003, steps=4, accumulation=2, caption_dropout=0)
    p, _ = imaging.prepare(lab, "imaging_train", start)
    plan = estimate(lab, p)
    torch.manual_seed(p["seed"])
    joined, digest = bundle.new_model(lab, p, designer.design(p))
    assert digest == info["sha256"]
    assert set(joined.bridge) == locations
    assert sum(v.numel() for v in joined.bridge.parameters()) == plan["trainable"] == plan["components"]["bridge"]["total"]
    batch = torch.randn((2, 3, 16, 16))
    step = torch.tensor([.15, .81])
    text = ["red circle", "other"]
    assert torch.equal(original(batch, step, None), joined(batch, step, joined.condition(text, "cpu")))
    tuned = task(lab, "train", **start)
    record = tuned["meta"]["training"]
    assert record["frozen_before"] == record["frozen_after"]
    assert history(lab, tuned["meta"]["job_id"])["metrics"][0]["rates"] == {"bridge":.003}
    learned, _ = bundle.from_library(lab, tuned["id"])
    for key, tensor in joined.state_dict().items():
        if not key.startswith("bridge."):
            assert torch.equal(tensor, learned.state_dict()[key])
    for name in locations:
        assert torch.count_nonzero(learned.bridge[name].out.weight) > 0
        assert not torch.equal(joined.bridge[name].query.weight, learned.bridge[name].query.weight)
    learned.set_checkpointing(True)
    learned(batch, step, learned.condition(text, "cpu")).square().mean().backward()
    for module in learned.bridge.values():
        for param in (module.query.weight, module.key_value.weight, module.out.weight):
            assert param.grad is not None and torch.count_nonzero(param.grad) and torch.isfinite(param.grad).all()
    args = dict(prompt="red circle", steps=3, seed=3, width=32, height=32)
    image = task(lab, "generate", model=tuned["id"], **args)
    exported = task(lab, "export", item=tuned["id"])
    preview = query(lab, "model_preview", path=exported["path"])
    assert preview["parameters"] == plan["parameters"]
    copy = task(lab, "import", source="model", path=exported["path"])
    assert copy["meta"]["config"] == tuned["meta"]["config"]
    assert image["meta"]["digest"] == task(lab, "generate", model=copy["id"], **args)["meta"]["digest"]


def test_token_bridge_external_encoder_and_vae(lab, tmp_path):
    from test_encoder_bridge import load_external

    pairs = pictures(lab, tmp_path / "pairs", captions=True)
    item, _ = load_external(lab, tmp_path / "bert", "bert")
    spec = query(lab, "encoder_info", id=item["id"])
    p = options(pairs, designer.DIT, objective="diffusion", vae=True, steps=3, patch=2,
                text_encoder="external", encoder_id=item["id"], encoder_sha256=spec["sha256"],
                bridge="tokens", bridge_width=12, cross_heads=3)
    version = task(lab, "train", **p)
    assert version["meta"]["config"]["encoder"]["kind"] == "bert"
    assert version["meta"]["training"]["frozen_before"] is None
    exported = task(lab, "export", item=version["id"])
    assert (Path(exported["path"]) / "encoder" / "tokenizer.json").exists()
    restored = task(lab, "import", source="model", path=exported["path"])
    assert restored["meta"]["sha256"] == version["meta"]["sha256"]
    frozen = task(lab, "train", **(p | dict(base=restored["id"], mode="finetune", freeze_bridge=True)))
    assert frozen["meta"]["training"]["frozen_before"] == frozen["meta"]["training"]["frozen_after"]
    assert frozen["meta"]["training"]["components"]["bridge"]["trainable"] == 0
    adapter = task(lab, "train", **(p | dict(base=restored["id"], mode="lora", rank=2, steps=1)))
    assert adapter["meta"]["rank"] == 2


def test_attention_fallback_estimate_includes_heads_context_and_full_resolution():
    c = dict(designer.MODEL_DEFAULTS, architecture=designer.UNET, width=128, height=128, hidden=32, heads=0,
             bridge="tokens", bridge_width=48, cross_heads=4, cross_full=True, context=512)
    plan = designer.geometry(designer.validate(c))
    reduced = designer.geometry(designer.validate(c | {"cross_full": False}))
    fewer = designer.geometry(designer.validate(c | {"cross_heads": 2}))
    assert plan.activation_bytes(True) > reduced.activation_bytes(True)
    assert plan.activation_bytes() - fewer.activation_bytes() >= 4 * (2 * 2 * 128**2 * 512)
    assert plan.parameters == fewer.parameters > reduced.parameters and plan.tokens == 128**2
    with torch.device("meta"):
        model = network(c, rank=7)
    assert sum(p.numel() for p in model.parameters() if not p.requires_grad) == plan.parameters
    assert sum(p.numel() for p in model.parameters() if p.requires_grad) == plan.rank_unit*7
    for invalid in [dict(cross_heads=0), dict(cross_heads=5), dict(text_encoder="hash"),
                    dict(cross_full=1), dict(levels=1, cross_full=False), dict(text_encoder="none"),
                    dict(bridge="projection"), dict(extra_token_flag=1)]:
        with pytest.raises(ValueError):
            designer.validate(c | invalid)
