"""Small offline CPU runs through real queue, checked artifacts and resume paths."""
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from PIL import Image, ImageChops
from safetensors.torch import save_file

from forge import imaging, queue
from forge.images import image_digest, load_image
from forge.imaging import bundle
from forge.imaging.dataset import paint_mask, resize_image
from forge.imaging.network import is_adapter, network
from forge.imaging.settings import DATA, MODEL, RESULT
from forge.imaging.unet_config import DDPM, SCHEDULE, UNET, count_unet
from forge.progress import Progress
from forge.reports import history
from forge.store import Store
from forge.worker import run_job


@pytest.fixture()
def lab(tmp_path):
    return Store(tmp_path / "Image lab").initialize()


def claim(store, name, **params):
    spec = dict(kind="imaging_" + name, name="Test – " + name, params=params)
    job = queue.submit(store, spec, {}, None)
    current = queue.Dispatcher(store).claim({}, None)
    assert job["id"] == current["id"]
    return current


def task(store, name, **params):
    job = claim(store, name, **params)
    run_job(store, job["id"], job["attempt"])
    record = store.job(job["id"])
    assert record["status"] == "completed", (record["error"], record["stage"])
    return store.item(record["result"]["item_id"])


def query(store, action, **params):
    return imaging.action(SimpleNamespace(store=store), "imaging_" + action, params)


def train(store, **kw):
    demo = task(store, "import", source="demo", language="en")
    options = dict(dataset=demo["id"], steps=4, hidden=64, width=16, height=16, threads=1,
                   preview_every=2, save_every=2, seed=18, prompt="turquoise waves")
    return task(store, "train", **(options | kw))


def test_edit_dataset_keeps_originals_and_reports_bad_files(lab, tmp_path):
    narrow = Image.new("RGB", (1, 1200))
    assert resize_image(narrow, {"resize": [8, 8]}).size == (1, 8)
    sources = tmp_path / "small"
    sources.mkdir()
    original = Image.new("RGB", (96, 64), "teal")
    original.save(sources / "first.png")
    original.save(sources / "same.bmp")
    (sources / "first.txt").write_text("source caption", encoding="utf-8")
    (sources / "bad.png").write_bytes(b"broken")
    (sources / "ignored.bin").write_bytes(b"unrelated")
    Image.new("RGB", (64, 64), "red").save(sources / "second.png")
    (sources / "second.txt").write_bytes(b"\xff")
    data = task(lab, "import", source="files", paths=[str(sources)], sidecars=True)
    assert data["kind"] == DATA
    m = data["meta"]
    assert m["count"] == 2 and m["duplicates"] == 1 and m["corrupt"] == 1
    assert m["bad_captions"] == 1 and m["captioned"] == 1 and m["quality"] == 2
    before = query(lab, "dataset", id=data["id"])
    assert before["rows"][0]["caption"] == "source caption"
    assert before["rows"][1]["caption"] == ""
    assert query(lab, "thumbnail", id=data["id"], index=1, size=48)["image"].startswith("data:image/jpeg;")
    change = dict(index=0, crop=[0, 0, .5, 1], resize=[32, 32], caption="teal", tags=["soft", "soft", "fade"])
    preview = query(lab, "edit_preview", id=data["id"], change=change)
    assert (preview["width"], preview["height"]) == (24, 32)
    version = task(lab, "import", source="edit", dataset=data["id"],
                   changes=[change, dict(index=1, exclude=True)])
    changed = query(lab, "dataset", id=version["id"])
    assert changed["groups"] == {"24×32": 1}
    assert changed["rows"][0]["tags"] == ["soft", "fade"]
    assert version["meta"]["parent"] == data["id"] and version["meta"]["revision"] == 2
    assert query(lab, "dataset", id=data["id"]) == before
    assert image_digest(load_image(sources / "first.png")) == image_digest(original)
    exported = Path(task(lab, "export", item=version["id"])["path"])
    assert sorted(p.name for p in exported.iterdir()) == ["0000.png", "0000.txt", "dataset.json"]
    assert (exported / "0000.txt").read_text(encoding="utf-8") == "teal soft fade"
    assert not query(lab, "dataset", id=task(lab, "import", source="files",
                                             paths=[str(sources)])["id"])["rows"][0]["caption"]


def test_training_history_and_transfer(lab):
    model = train(lab, checkpointing=True, accumulation=2)
    assert model["kind"] == MODEL and not model["meta"]["adapter"]
    m = model["meta"]
    series = history(lab, m["job_id"])
    assert [r["step"] for r in series["metrics"]] == [1, 2, 3, 4]
    assert all(r["loss"] >= 0 and r["samples_per_sec"] > 0 for r in series["metrics"])
    assert [r["step"] for r in series["samples"]] == [2, 4]
    assert [r["step"] for r in series["checkpoints"]] == [2, 4]
    assert query(lab, "sample", id=m["job_id"], step=4)["image"].startswith("data:image/jpeg;")
    assert query(lab, "thumbnail", id=model["id"])["image"]
    assert not any(p.suffix in {".pkl", ".bin", ".pt"} for p in lab.root.rglob("*"))
    advanced = task(lab, "train", dataset=m["dataset"], mode="finetune", base=model["id"],
                    optimizer="sgd", schedule="linear", steps=2, threads=1)
    assert m["sha256"] != advanced["meta"]["sha256"]
    assert bundle.manifest(Path(model["path"]))["sha256"] == m["sha256"]
    reloaded = task(lab, "import", source="model",
                    path=task(lab, "export", item=advanced["id"])["path"])
    assert advanced["meta"]["sha256"] == reloaded["meta"]["sha256"]


def test_seeded_generation_lora_export_and_repeat(lab):
    model = train(lab)
    args = dict(model=model["id"], prompt="turquoise waves", negative="violet", width=80,
                height=64, steps=4, algorithm="ancestral", seed=21)
    first = task(lab, "generate", **args)
    assert first["kind"] == RESULT
    repeated = task(lab, "generate", **query(lab, "recipe", id=first["id"]))
    assert first["meta"]["digest"] == repeated["meta"]["digest"]
    assert first["meta"]["digest"] != task(lab, "generate", **(args | {"seed": 22}))["meta"]["digest"]
    assert first["meta"]["digest"] != task(lab, "generate", **(args | {"algorithm": "ddim"}))["meta"]["digest"]
    assert first["meta"]["digest"] != task(lab, "generate", **(args | {"negative": ""}))["meta"]["digest"]
    adapter = task(lab, "train", dataset=model["meta"]["dataset"], mode="lora", base=model["id"],
                   rank=2, steps=4, checkpointing=True)
    delta = adapter["meta"]
    assert delta["adapter"] and delta["base_hash"] == model["meta"]["sha256"]
    assert 0 < delta["parameters"] < model["meta"]["parameters"]
    assert (Path(adapter["path"]) / "adapter.safetensors").is_file()
    assert not (Path(adapter["path"]) / "model.safetensors").exists()
    applied = task(lab, "generate", **args, adapter=adapter["id"])
    without = task(lab, "generate", **args, adapter=adapter["id"], adapter_scale=0)
    assert applied["meta"]["digest"] != first["meta"]["digest"] == without["meta"]["digest"]
    exported = task(lab, "export", item=adapter["id"])
    linked = task(lab, "import", source="model", path=exported["path"], base=model["id"])
    assert linked["meta"]["sha256"] == delta["sha256"]
    combined = task(lab, "export", item=linked["id"], merge=True)
    reloaded = task(lab, "import", source="model", path=combined["path"])
    equivalent = task(lab, "generate", **(args | {"model": reloaded["id"]}))
    difference = ImageChops.difference(load_image(Path(equivalent["path"])/"result.png"),
                                       load_image(Path(applied["path"])/"result.png"))
    assert max(t[1] for t in difference.getextrema()) <= 1
    with pytest.raises(ValueError):
        imaging.prepare(lab, "imaging_generate", args | {"model": reloaded["id"], "adapter":linked["id"]})


def test_image_transfer_inpaint_and_private_export(lab, tmp_path):
    model = train(lab)
    original = Image.new("RGB", (96, 64), "teal")
    location = tmp_path / "input.png"
    original.save(location)
    args = dict(model=model["id"], prompt="coral valley", width=96, height=64,
                source={"path":str(location)}, steps=6, strength=.4)
    transfer = task(lab, "generate", **args, mode="image")
    assert transfer["meta"]["input_digest"] == image_digest(original) != transfer["meta"]["digest"]
    gentle = task(lab, "generate", **(args | {"strength": .01}), mode="image")
    delta = ImageChops.difference(load_image(Path(gentle["path"])/"result.png"), original)
    assert max(t[1] for t in delta.getextrema()) <= 6
    mask = [dict(size=.15, points=[[.5, .25], [.5, .75]])]
    paint = task(lab, "generate", **args, mode="inpaint", mask=mask)
    result = load_image(Path(paint["path"]) / "result.png")
    assert result.getpixel((0, 0)) == original.getpixel((0, 0))
    assert result.getpixel((48, 32)) != original.getpixel((48, 32))
    protected = Image.composite(original, result, paint_mask(mask, 96, 64))
    assert image_digest(protected) == image_digest(original)
    recipe = query(lab, "recipe", id=paint["id"])
    assert str(location) not in json.dumps(recipe)
    location.rename(tmp_path/"moved.png")
    replay = task(lab, "generate", **recipe)
    assert replay["meta"]["digest"] == paint["meta"]["digest"]
    out = Path(task(lab, "export", item=paint["id"])["path"])
    assert sorted(p.name for p in out.iterdir()) == ["result.png", "settings.json"]
    assert str(tmp_path) not in (out/"settings.json").read_text(encoding="utf-8")
    assert query(lab, "source", source=recipe["source"], width=96, height=64)["image"]


@pytest.mark.parametrize("damage", (True, False))
def test_continue_from_journal_with_deterministic_optimizer(lab, damage):
    data = task(lab, "import", source="demo")
    params = dict(dataset=data["id"], steps=6, hidden=64, width=16, height=16, threads=1,
                  preview_every=2, save_every=2, seed=22)
    reference = task(lab, "train", **params)
    first = claim(lab, "train", **params)
    ctx = Progress(lab, first)
    ctx.control = lambda: "pause" if ctx.last_metric.get("step") == 3 else "run"
    result = imaging.run(ctx)
    assert result["status"] == "paused" and result["step"] == 3
    assert "item_id" not in result
    queue.finish(lab, first, "interrupted" if damage else "paused", result)
    if damage:
        (ctx.run_dir / "state-1.safetensors").write_bytes(b"interrupted")
    queue.control(lab, first["id"], "resume", {}, None)
    resumed = queue.Dispatcher(lab).claim({}, None)
    recovered = imaging.run(Progress(lab, resumed))
    queue.finish(lab, resumed, recovered["status"], recovered)
    assert recovered["sha256"] == reference["meta"]["sha256"]
    series = history(lab, first["id"])
    assert [v["step"] for v in series["metrics"]] == list(range(1,7))
    assert [v["step"] for v in series["checkpoints"]] == [4,6]
    assert series["warnings"]


@pytest.mark.parametrize("when", ("first_step", "after_rename"))
def test_recover_before_first_save_and_after_rename(lab, monkeypatch, when):
    data = task(lab, "import", source="demo")
    params = dict(dataset=data["id"], steps=3, hidden=64, width=16, height=16, threads=1,
                  preview_every=1, save_every=3, seed=41)
    reference = task(lab, "train", **params)
    first = claim(lab, "train", **params)
    ctx = Progress(lab, first)
    destination = lab.directory(MODEL, first["params"]["output_id"])

    def interrupt(*args, **kw):
        raise InterruptedError("test interruption")

    with monkeypatch.context() as patch:
        if when == "first_step":
            patch.setattr(ctx, "control", lambda: interrupt() if ctx.last_metric.get("step") else "run")
        else:
            patch.setattr(lab, "register", interrupt)
        with pytest.raises(InterruptedError):
            imaging.run(ctx)
    assert destination.exists() == (when == "after_rename")
    queue.finish(lab, first, "interrupted", {})
    queue.control(lab, first["id"], "resume", {}, None)
    resumed = queue.Dispatcher(lab).claim({}, None)
    result = imaging.run(Progress(lab, resumed))
    queue.finish(lab, resumed, result["status"], result)
    assert result["sha256"] == reference["meta"]["sha256"]
    if when == "after_rename":
        assert Path(lab.item(result["item_id"])["path"]) != destination and destination.is_dir()
    series = history(lab, first["id"])
    assert [v["step"] for v in series["metrics"]] == [1, 2, 3]
    assert [v["step"] for v in series["samples"]] == [1, 2, 3]


def test_published_unet_header_shape_profile():
    # Digest over the public tensor names and shapes, no model files required.
    cfg = dict(architecture=DDPM, channels=128, groups=32, width=32, height=32)
    with torch.device("meta"):
        unet = network(cfg)
        adapted = network(cfg, 4)
    shapes = {k:list(v.shape) for k,v in unet.state_dict().items()}
    digest = hashlib.sha256(json.dumps(shapes, sort_keys=True, separators=(",",":")).encode()).hexdigest()
    assert len(shapes) == 328 and digest == "801b950503654612193ec94011d0824733e550ad99100bf125e49fb0e802d288"
    assert count_unet(cfg,4) == (35746307, sum(t.numel() for k,t in adapted.named_parameters() if is_adapter(k)))


def test_local_diffusers_synthetic_roundtrip(lab, tmp_path):
    torch.set_num_threads(1)
    source = tmp_path / "synthetic DDPM"
    source.mkdir()
    cfg = dict(architecture=DDPM, channels=8, groups=8, width=32, height=32)
    model = network(cfg)
    (source / "config.json").write_text(json.dumps(UNET | {"block_out_channels":[8,16,16,16],"norm_num_groups":8}))
    (source / "scheduler_config.json").write_text(json.dumps(SCHEDULE))
    save_file(model.state_dict(), source / "diffusion_pytorch_model.safetensors")
    (source / "modeling_ddpm.py").write_text("Unrelated text, ignored.",encoding="utf-8")
    summary = query(lab, "model_preview", path=str(source))
    assert summary["architecture"] == DDPM and summary["parameters"] == sum(t.numel() for t in model.parameters())
    assert not summary["native"]
    assert summary["source_bytes"] == sum(p.stat().st_size for p in source.iterdir() if p.suffix != ".py")
    model_item = task(lab, "import", source="model", path=str(source))
    imported, _ = bundle.from_library(lab, model_item["id"])
    sample = torch.rand(1, 3, 32, 32)
    t = torch.tensor([42])
    with torch.no_grad():
        assert torch.equal(model(sample,t), imported(sample,t))
    with pytest.raises(ValueError):
        imaging.prepare(lab, "imaging_generate", {"model":model_item["id"],"prompt":"ignored"})
    generated = task(lab, "generate", model=model_item["id"], steps=3, width=64, height=64)
    assert load_image(Path(generated["path"]) / "result.png").size == (64,64)
    data = task(lab, "import", source="files", paths=[generated["path"]])
    adapter = task(lab, "train", mode="lora", dataset=data["id"], base=model_item["id"],
                   steps=1, batch_size=1, threads=1)
    assert adapter["meta"]["base_hash"] == model_item["meta"]["sha256"]
    config = source / "config.json"
    config.write_text(json.dumps(UNET | {"block_out_channels":[9999]*4,"norm_num_groups":8}))
    with pytest.raises(ValueError):
        imaging.run(Progress(lab, claim(lab,"import",source="model",path=str(source))))


def test_local_preview_reads_only_metadata(lab, monkeypatch):
    base = train(lab)
    adapter = task(lab, "train", dataset=base["meta"]["dataset"], base=base["id"], mode="lora", steps=1)
    original = Path.open

    def metadata_only(file, *args, **kwargs):
        assert file.suffix != ".safetensors", "The controller must not load weights"
        return original(file, *args, **kwargs)

    monkeypatch.setattr(Path, "open", metadata_only)
    for model in (base, adapter):
        result = query(lab, "model_preview", path=model["path"])
        assert result["native"] and result["source_bytes"] == result["size"] + (
            Path(model["path"]) / "manifest.json").stat().st_size
        assert result["parameters"] == model["meta"]["parameters"]
        assert result["base_hash"] == model["meta"]["base_hash"]
        assert result["size"] > 4 * result["parameters"]
        assert result["ram_bytes"] > result["disk_bytes"] > result["size"]
        assert result["free"] and result["reserve"] >= 0
    with pytest.raises(ValueError):
        query(lab, "model_preview", path=base["path"], unsupported=True)


def test_reject_corruption_invalid_control_and_oom(lab):
    model = train(lab)
    valid = dict(model=model["id"], prompt="coral waves", seed=17, width=128)
    for change in (dict(width=136.0), dict(width=30), dict(seed=-1), dict(seed=True), dict(steps=0),
                   dict(guidance=float("nan")), dict(device="cuda;"), dict(algorithm="unsupported"),
                   dict(mode="inpaint", source={"path":"../fake.png"}), dict(extra="unknown")):
        with pytest.raises(ValueError):
            imaging.prepare(lab,"imaging_generate",valid | change)
    too_little = claim(lab, "train",dataset=model["meta"]["dataset"],steps=1,limits={"ram_gb":.1})
    run_job(lab, too_little["id"], too_little["attempt"])
    assert lab.job(too_little["id"])["status"] == "failed"
    assert "памяти" in lab.job(too_little["id"])["error"]
    file = Path(model["path"]) / "model.safetensors"
    file.write_bytes(b"truncated")
    with pytest.raises(ValueError):
        bundle.from_library(lab, model["id"])
    dataset = lab.path_for(model["meta"]["dataset"], DATA)
    (dataset / "0000.png").write_bytes(b"bad")
    with pytest.raises(ValueError):
        imaging.run(Progress(lab, claim(lab, "train",dataset=model["meta"]["dataset"],steps=1)))
