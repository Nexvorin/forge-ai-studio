"""Small offline CPU runs through the production worker and analytical large-shape checks."""
from pathlib import Path
import json

import pytest
import torch
from PIL import Image, ImageDraw

from forge import imaging, queue
from forge.imaging import bundle, designer
from forge.imaging.network import network
from forge.imaging.settings import estimate
from forge.progress import Progress
from forge.reports import history
from test_imaging import claim, lab, query, task


def pictures(lab, folder, *, captions=False):
    folder.mkdir()
    for i in range(12):
        image = Image.new("RGB", (20, 20), (5+i, 23, 31))
        ImageDraw.Draw(image).ellipse((3, 3, 15, 16), fill=(222, i*4, 17))
        image.save(folder / f"{i}.png")
        if captions:
            (folder / f"{i}.txt").write_text("red circle", encoding="utf-8")
    return task(lab, "import", source="files", paths=[str(folder)], sidecars=captions)


def options(dataset, architecture, **overrides):
    return dict(dataset=dataset["id"], architecture=architecture, width=16, height=16, hidden=16,
                depth=1, levels=2, heads=2, text_width=16, text_heads=2, text_depth=1, context=24,
                vae_width=4, vae_levels=1, latent_channels=4, bridge_width=16,
                steps=4, threads=1, batch_size=2, preview_every=2, save_every=3, sample_steps=3,
                validation_percent=25, validation_examples=2, checkpointing=True) | overrides


@pytest.mark.parametrize(("arch", "hidden", "heads", "expected"), (
    (designer.UNET, 192, 16, 625_949_583),
    (designer.DIT, 1152, 16, 797_642_075),
    (designer.DIT, 1536, 24, 1_322_245_595),
))
def test_large_blueprint_without_allocating_or_training(arch, hidden, heads, expected):
    config = designer.validate(dict(designer.MODEL_DEFAULTS, architecture=arch, width=1024, height=1024, vae=True,
                                   hidden=hidden, heads=heads, patch=2,
                                   depth=28 if arch == designer.DIT else 3, levels=4, text_width=768,
                                   text_heads=12, text_depth=12, context=512, bridge="attention",
                                   vae_levels=3, vae_width=128, vae_depth=2))
    shape = designer.geometry(config)
    with torch.device("meta"):
        model = network(config, rank=128)
    assert all(t.device.type == "meta" for t in model.parameters())
    assert shape.parameters == sum(t.numel() for t in model.parameters() if not t.requires_grad)
    assert shape.rank_unit * 128 == sum(t.numel() for t in model.parameters() if t.requires_grad)
    assert shape.parameters == expected and shape.tokens > 0
    assert shape.activation_bytes(True) < shape.activation_bytes(False)
    assert designer.grid(config) == (128, 128, 4)


@pytest.mark.parametrize(("arch", "objective"), ((designer.UNET, "diffusion"), (designer.DIT, "flow")))
def test_unconditional_stage_attachment_and_immutable_visual_weights(lab, tmp_path, arch, objective):
    plain = pictures(lab, tmp_path / "plain")
    pairs = pictures(lab, tmp_path / "paired", captions=True)
    start = options(plain, arch, objective=objective, text_encoder="none", snapshot_step=2)
    assert plain["meta"]["captioned"] == 0
    base = task(lab, "train", **start)
    with lab.connection() as db:
        snap = db.execute("SELECT id FROM items WHERE json_extract(meta,'$.snapshot')=1").fetchone()[0]
    assert lab.item(snap)["meta"]["steps"] == 2
    assert lab.item(snap)["meta"]["sha256"] != base["meta"]["sha256"]
    assert lab.job(base["meta"]["job_id"])["result"]["held_out"] == 3
    assert lab.job(base["meta"]["job_id"])["result"]["validation"] == 2
    with pytest.raises(ValueError):
        imaging.prepare(lab, "imaging_generate", {"model": snap, "prompt": "circle"})
    params = options(pairs, arch, mode="condition", base=snap, text_encoder="transformer", bridge="attention",
                     backbone_mode="frozen", freeze_text=True, lr_bridge=.003, freeze_vae=True)
    spec, _ = imaging.prepare(lab, "imaging_train", params)
    plan = estimate(lab, spec)
    assert plan["trainable"] == plan["components"]["bridge"]["total"] > 0
    original, info = bundle.from_library(lab, snap)
    attached, source_hash = bundle.new_model(lab, spec, {k: spec[k] for k in designer.DESIGN_KEYS})
    assert source_hash == info["sha256"]
    fixed = torch.randn(2, 3, 16, 16, generator=torch.Generator().manual_seed(44))
    time = torch.tensor([.1, .9])
    cond = attached.condition(["red circle", "other shape"], "cpu")
    assert torch.equal(original(fixed, time, None), attached(fixed, time, cond))
    conditioned = task(lab, "train", **params)
    report = conditioned["meta"]["training"]
    assert report["frozen_before"] == report["frozen_after"]
    after, _ = bundle.from_library(lab, conditioned["id"])
    assert all(torch.equal(value, after.state_dict()[key]) for key, value in original.state_dict().items())
    assert torch.count_nonzero(after.bridge.out.weight) > 0
    assert history(lab, conditioned["meta"]["job_id"])["metrics"][0]["rates"] == {"bridge":.003}
    sample = dict(prompt="red circle", steps=4, seed=18, width=32, height=32,
                  algorithm="heun" if objective == "flow" else "ancestral")
    result = task(lab, "generate", model=conditioned["id"], **sample)
    exported = task(lab, "export", item=conditioned["id"])
    loaded = task(lab, "import", source="model", path=exported["path"])
    repeat = task(lab, "generate", model=loaded["id"], **sample)
    assert result["meta"]["digest"] == repeat["meta"]["digest"]
    assert query(lab, "recipe", id=result["id"])["seed"] == 18
    assert bundle.from_library(lab, snap)[1]["sha256"] == source_hash


@pytest.mark.parametrize(("arch", "objective"), ((designer.UNET, "flow"), (designer.DIT, "diffusion")))
def test_latent_conditional_and_partial_finetuning(lab, tmp_path, arch, objective):
    pairs = pictures(lab, tmp_path / "pairs", captions=True)
    params = options(pairs, arch, vae=True, objective=objective, vae_steps=1, lr_vae=.0008,
                     lr_text=.001, lr_bridge=.003)
    base = task(lab, "train", **params)
    metrics = history(lab, base["meta"]["job_id"])["metrics"]
    assert metrics[0]["phase"] == "vae" and metrics[0]["reconstruction_loss"] > 0 and metrics[0]["kl_loss"] > 0
    assert metrics[1]["generator_loss"] > 0 and metrics[1]["phase"] == "generator"
    assert metrics[1]["rates"] == {"backbone":.002, "text":.001, "bridge":.003, "vae":.0008}
    before, _ = bundle.from_library(lab, base["id"])
    tuned = task(lab, "train", **(params | dict(mode="finetune", base=base["id"], steps=2,
                                                backbone_mode="head", freeze_text=True, freeze_vae=True)))
    after, _ = bundle.from_library(lab, tuned["id"])
    first, last = before.state_dict(), after.state_dict()
    assert any(not torch.equal(last[k], first[k]) for k in first if k.startswith("body.head."))
    assert all(torch.equal(last[k], first[k]) for k in first if not k.startswith(("body.head.", "bridge.")))
    lora = task(lab, "train", **(params | dict(mode="lora", base=tuned["id"], steps=1)))
    item = task(lab, "generate", model=tuned["id"], adapter=lora["id"], prompt="red circle",
                width=32, height=32, steps=3)
    assert (Path(item["path"]) / "result.png").is_file()
    exported = task(lab, "export", item=tuned["id"])
    restored = task(lab, "import", source="model", path=exported["path"])
    assert restored["meta"]["sha256"] == tuned["meta"]["sha256"]


def test_resume_at_vae_phase_boundary(lab, tmp_path):
    pairs = pictures(lab, tmp_path / "pairs", captions=True)
    params = options(pairs, designer.DIT, vae=True, vae_steps=2, objective="flow", accumulation=2)
    expected = task(lab, "train", **params)
    start = claim(lab, "train", **params)
    ctx = Progress(lab, start)
    ctx.control = lambda: "pause" if ctx.last_metric.get("step") == 2 else "run"
    result = imaging.run(ctx)
    assert result["status"] == "paused"
    queue.finish(lab, start, "paused", result)
    queue.control(lab, start["id"], "resume", {}, None)
    resumed = queue.Dispatcher(lab).claim({}, None)
    final = imaging.run(Progress(lab, resumed))
    queue.finish(lab, resumed, final["status"], final)
    assert final["sha256"] == expected["meta"]["sha256"]


def test_guard_scalable_geometry_and_resource_plans(lab, tmp_path):
    pairs = pictures(lab, tmp_path / "pairs", captions=True)
    params = options(pairs, designer.DIT)
    for invalid in [dict(depth=0), dict(hidden=15), dict(patch=3), dict(heads=3),
                    dict(vae=True, vae_levels=100000), dict(architecture=designer.UNET, levels=100000),
                    dict(text_encoder="external", encoder_id=None), dict(encoder={"unknown":1}, text_encoder="external"),
                    dict(architecture="torch.load"), dict(vae=True, vae_steps=5), dict(lr_vae=float("inf"))]:
        with pytest.raises(ValueError):
            imaging.prepare(lab, "imaging_train", params | invalid)
    plan = query(lab, "estimate", **(params | dict(hidden=3072, depth=36, heads=24)))
    smaller_batch = query(lab, "estimate", **(params | dict(hidden=3072, depth=36, heads=24, batch_size=1)))
    assert plan["parameters"] == smaller_batch["parameters"] > 1_000_000_000
    assert plan["ram_bytes"] > 32 << 30
    start = claim(lab, "train", **(params | dict(hidden=3072, depth=36, heads=24, limits={"ram_gb": 1.0})))
    with pytest.raises(ValueError, match="памяти|диске"):
        imaging.run(Progress(lab, start))


@pytest.mark.parametrize("interrupt", ("microbatch", "preview"))
def test_cooperative_pause_preserves_completed_update(lab, tmp_path, monkeypatch, interrupt):
    from forge.imaging import engine

    pairs = pictures(lab, tmp_path / "pairs", captions=True)
    params = options(pairs, designer.DIT, accumulation=3, steps=3, preview_every=2, sample_steps=4)
    expected = task(lab, "train", **params)
    job = claim(lab, "train", **params)
    ctx = Progress(lab, job)
    calls = []
    signal = "run"
    original_loss, original_sample = engine._loss, engine.sample

    def measure(*args, **kwargs):
        nonlocal signal
        if kwargs.get("training", True):
            calls.append("batch")
            if interrupt == "microbatch" and len(calls) == 4:
                signal = "pause"
        return original_loss(*args, **kwargs)

    def sample(*args, **kwargs):
        previous = kwargs["on_step"]

        def watch(*position):
            nonlocal signal
            calls.append("image")
            if interrupt == "preview":
                signal = "pause"
            previous(*position)

        return original_sample(*args, **(kwargs | {"on_step": watch}))

    with monkeypatch.context() as patch:
        patch.setattr(engine, "_loss", measure)
        patch.setattr(engine, "sample", sample)
        ctx.control = lambda: signal
        result = imaging.run(ctx)
    assert result["status"] == "paused"
    assert result["step"] == (1 if interrupt == "microbatch" else 2)
    assert calls == (["batch"]*4 if interrupt == "microbatch" else ["batch"]*6 + ["image"])
    queue.finish(lab, job, "paused", result)
    queue.control(lab, job["id"], "resume", {}, None)
    resumed = queue.Dispatcher(lab).claim({}, None)
    final = imaging.run(Progress(lab, resumed))
    queue.finish(lab, resumed, final["status"], final)
    assert final["sha256"] == expected["meta"]["sha256"]


@pytest.mark.parametrize("kind", ("bert", "clip", "t5", "forge"))
def test_full_finetuning_of_external_conditioner(lab, tmp_path, kind):
    from test_encoder_bridge import load_external

    pairs = pictures(lab, tmp_path / "pairs", captions=True)
    item, _ = load_external(lab, tmp_path / "text", kind)
    spec = query(lab, "encoder_info", id=item["id"])
    start = options(pairs, designer.UNET, steps=2, text_encoder="external", encoder_id=item["id"],
                    encoder_sha256=spec["sha256"], bridge="attention", vae=True,
                    lr_vae=.0005, lr_bridge=.003, lr_text=.001, freeze_text=True)
    base = task(lab, "train", **start)
    model, _ = bundle.from_library(lab, base["id"])
    tuned = task(lab, "train", **(start | dict(mode="finetune", base=base["id"], freeze_text=False)))
    assert tuned["meta"]["training"]["frozen_after"] is None
    change, _ = bundle.from_library(lab, tuned["id"])
    initial = model.state_dict()
    updated = change.state_dict()
    for prefix in ("text.encoder.", "bridge.", "body.", "vae."):
        assert any(not torch.equal(updated[k], initial[k]) for k in initial if k.startswith(prefix))
    exported = task(lab, "export", item=tuned["id"])
    restored = task(lab, "import", source="model", path=exported["path"])
    assert restored["meta"]["sha256"] == tuned["meta"]["sha256"]


def test_foreign_rank_never_applied_to_an_unrelated_network(lab, tmp_path, monkeypatch):
    from forge.imaging.settings import BAD_BASE

    pairs = pictures(lab, tmp_path / "pairs", captions=True)
    params = options(pairs, designer.UNET, steps=1)
    model = task(lab, "train", **params)
    adapter = task(lab, "train", **(params | dict(mode="lora", base=model["id"])))
    export = task(lab, "export", item=adapter["id"])
    path = Path(export["path"]) / "manifest.json"
    foreign = json.loads(path.read_text(encoding="utf-8"))
    foreign["config"]["hidden"] = 8
    path.write_text(json.dumps(foreign), encoding="utf-8")
    job = claim(lab, "import", source="model", path=export["path"], base=model["id"])
    monkeypatch.setattr(bundle, "network", lambda *a, **k: pytest.fail("Allocated a mismatched model"))
    with pytest.raises(ValueError, match=BAD_BASE):
        imaging.run(Progress(lab, job))
