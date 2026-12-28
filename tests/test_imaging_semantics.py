"""A reproducible, optional two-stage CPU experiment. Run this file directly from the project root.

The only pytest case here checks the independent score. The full experiment is intentionally
explicit, with a new isolated library every time. No real photos, model downloads or services.
"""
import json
import os
import random
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

LABELS = ("red square", "red triangle", "blue square", "blue triangle")
SEEDS = tuple(range(1001, 1021))
GUIDANCE = 3.0
STEPS = 16


def scene(label, number):
    rng = random.Random(137*label + number)
    bg = rng.randrange(12, 23)
    image = Image.new("RGB", (64, 64), (bg, bg, bg))
    draw = ImageDraw.Draw(image)
    x, y = rng.randint(29, 35), rng.randint(29, 35)
    r = rng.randint(19, 23)
    color = (rng.randrange(222, 255), rng.randrange(33, 50), rng.randrange(34, 55))
    if label >= 2:
        color = color[::-1]
    if label % 2:
        draw.polygon([(x, y-r), (x-r, y+r), (x+r, y+r)], fill=color)
    else:
        draw.rectangle([(x-r, y-r), (x+r, y+r)], fill=color)
    return image.resize((16, 16), Image.Resampling.LANCZOS)


def foreground(image):
    red, green, blue = np.moveaxis(np.asarray(image, dtype=np.int16), 2, 0)
    return np.maximum(red, blue) - green >= 80


def iou(a, b):
    return float((a & b).sum() / max(1, (a | b).sum()))


def score(image, label, reference, shapes):
    red, _, blue = np.moveaxis(np.asarray(image, dtype=np.int16), 2, 0)
    mask = foreground(image)
    hue = (red > blue + 40) if label < 2 else (blue > red + 40)
    color = int(mask.sum()) >= 8 and int((mask & hue).sum()) >= .75 * int(mask.sum())
    similarity = [sum(iou(mask, m) for m in bank) / len(bank) for bank in shapes]
    target = label % 2
    exact = iou(mask, foreground(reference))
    shape = similarity[target] > similarity[1-target] and exact >= .50
    return dict(color=color, shape=shape, both=color and shape, paired_iou=exact)


def prototypes():
    # Only training silhouettes are used to classify shapes. References stay out of training.
    return [[foreground(scene(index, n)) for index in (shape, shape+2) for n in range(16)] for shape in (0, 1)]


def test_semantic_score_rejects_empty_wrong_color_or_wrong_shape():
    masks = prototypes()
    expected = scene(0, 40)
    assert score(expected, 0, expected, masks)["both"]
    for value in (Image.new("RGB", (16, 16)), scene(1, 40), scene(2, 40)):
        assert not score(value, 0, expected, masks)["both"]


def fit(folder, classes, training, examples, render, bridge="attention", *, deadline=None, encoder_factory=None):
    import torch

    from forge import imaging, queue
    from forge.images import image_digest
    from forge.imaging import designer, bundle
    from forge.progress import Progress
    from forge.store import Store

    store = Store(folder / "library").initialize()
    torch.set_num_threads(2)
    source = folder / "training"
    source.mkdir()
    report = dict(architecture="DiT", objective="flow", resolution=16, seed=15, guidance=GUIDANCE,
                  algorithm="euler", sampling_steps=STEPS, classes=list(classes), runs=[])
    training_ids = set()
    for label in training:
        for number in range(examples):
            image = render(label, number)
            image.save(source / f"{label}-{number:02d}.png")
            (source / f"{label}-{number:02d}.txt").write_text(classes[label], encoding="utf-8")
            training_ids.add(image_digest(image))
    expected_count = len(training) * examples
    assert len(training_ids) == expected_count

    def execute(kind, **params):
        job = queue.submit(store, dict(name="Shapes", kind="imaging_"+kind, params=params), {}, None)
        first = queue.Dispatcher(store).claim({}, None)
        assert job["id"] == first["id"]
        started = time.monotonic()
        ctx = Progress(store, first)
        if deadline is not None:
            control = ctx.control
            ctx.control = lambda: "stop" if time.monotonic() >= deadline else control()
        result = imaging.run(ctx)
        queue.finish(store, first, result.get("status", "completed"), result)
        assert result.get("status", "completed") == "completed"
        elapsed = time.monotonic()-started
        report["runs"].append(dict(id=job["id"], kind=kind, item=result["item_id"], elapsed=elapsed,
                                   loss=result.get("final_loss"), steps=params.get("steps")))
        return store.item(result["item_id"])

    images = execute("import", source="files", paths=[str(source)], sidecars=False)
    pairs = execute("import", source="files", paths=[str(source)], sidecars=True)
    assert images["meta"]["captioned"] == 0 and pairs["meta"]["captioned"] == expected_count
    options = dict(architecture=designer.DIT, width=16, height=16, depth=2, heads=4, hidden=48, patch=2,
                   mlp_ratio=2, objective="flow", threads=2, seed=15, steps=480, batch_size=8, lr=.003,
                   preview_every=100, save_every=150, sample_steps=12, validation_percent=0)
    original = execute("train", **options, dataset=images["id"], text_encoder="none")
    prior, base_info = bundle.from_library(store, original["id"])
    prior.eval()
    report["source_sha256"] = base_info["sha256"]
    report["unconditional_parameters"] = original["meta"]["parameters"]
    attachment = options | dict(mode="condition", dataset=pairs["id"], base=original["id"], steps=300,
                                text_encoder="transformer", text_width=32, text_heads=4, text_depth=1, context=32,
                                bridge=bridge, bridge_width=64, bridge_grid=8, backbone_mode="frozen",
                                freeze_text=True, lr_bridge=.004, caption_dropout=.10)
    if encoder_factory is not None:
        local = folder / "encoder"
        encoder_factory(local, [classes[k] for k in training])
        encoder = execute("encoder_import", path=str(local))
        attachment.update(text_encoder="external", encoder_id=encoder["id"],
                          encoder_sha256=encoder["meta"]["spec"]["sha256"])
    spec, _ = imaging.prepare(store, "imaging_train", attachment)
    torch.manual_seed(spec["seed"])
    zero, source_hash = bundle.new_model(store, spec, designer.design(spec))
    assert source_hash == report["source_sha256"]
    images_in = torch.randn(4, 3, 16, 16, generator=torch.Generator().manual_seed(887))
    times = torch.tensor([.1, .2, .5, .8])
    with torch.inference_mode():
        baseline = prior(images_in, times, None)
        after_attachment = zero.eval()(images_in, times, zero.condition([classes[k] for k in training[:4]], "cpu"))
        report["max_difference_at_attachment"] = float((baseline - after_attachment).abs().max())
        assert torch.equal(baseline, after_attachment)
    adapted = execute("train", **attachment)
    info = adapted["meta"]["training"]
    assert info["frozen_before"] == info["frozen_after"]
    report["training"] = info
    report["adapted_parameters"] = adapted["meta"]["parameters"]
    report["adapted_sha256"] = adapted["meta"]["sha256"]
    exported = execute("export", item=adapted["id"])
    loaded = execute("import", source="model", path=exported["path"])
    model, model_info = bundle.from_library(store, loaded["id"])
    model.eval()
    assert model_info["sha256"] == report["adapted_sha256"]
    assert bundle.from_library(store, original["id"])[1]["sha256"] == report["source_sha256"]
    report["frozen_tensors"] = 0
    for name, value in zero.state_dict().items():
        if not name.startswith("bridge."):
            tensor = model.state_dict()[name]
            assert value.dtype == tensor.dtype and value.shape == tensor.shape
            assert value.contiguous().numpy().tobytes() == tensor.contiguous().numpy().tobytes()
            report["frozen_tensors"] += 1
    assert all(torch.equal(value, model.state_dict()[key]) for key, value in prior.state_dict().items())
    if bridge == designer.TOKEN_BRIDGE:
        report.update(device="cpu", threads=torch.get_num_threads(), torch=str(torch.__version__), precision="fp32",
                      configuration=model_info["config"], examples=examples, optimizer="adamw", schedule="cosine",
                      learning_rates=[.003, .004], batch=8, caption_dropout=.1)
        assert all(torch.count_nonzero(layer.out.weight).item() > 0 for layer in model.bridge.values())
    else:
        assert torch.count_nonzero(model.bridge.spatial.weight).item() > 0
        assert torch.count_nonzero(model.bridge.out.weight).item() > 0
    return prior, base_info, model, model_info, training_ids, report


def run(folder, bridge="attention"):
    from forge.images import image_digest
    from forge.imaging.network import sample
    from forge.imaging.settings import SAMPLE_DEFAULTS

    prior, base_info, model, model_info, training_ids, report = fit(folder, LABELS, range(4), 16, scene, bridge)
    output = folder / "evaluation"
    output.mkdir()
    masks = prototypes()
    scores = []
    held_out = set()
    for order, seed in enumerate(SEEDS):
        controls = SAMPLE_DEFAULTS | dict(seed=seed, width=16, height=16, steps=STEPS, guidance=GUIDANCE, algorithm="euler")
        uncond = sample(prior, base_info["config"], controls)
        uncond.save(output / f"{seed}-unconditional.png")
        for label, name in enumerate(LABELS):
            target = scene(label, 40+order)
            identity = image_digest(target)
            assert identity not in training_ids and identity not in held_out
            held_out.add(identity)
            target.save(output / f"{seed}-{label}-reference.png")
            result = sample(model, model_info["config"], controls | {"prompt":name})
            result.save(output / f"{seed}-{label}-generated.png")
            scores.append(dict(seed=seed, prompt=name, reference=identity, generated=image_digest(result),
                               before=score(uncond, label, target, masks), after=score(result, label, target, masks)))
    report["pairs"] = len(scores)
    for version in ("before", "after"):
        report[version] = {key:sum(row[version][key] for row in scores) for key in ("color", "shape", "both")}
        report[version]["mean_iou"] = sum(row[version]["paired_iou"] for row in scores)/len(scores)
    summary = json.dumps(report, indent=2, allow_nan=False)
    (folder / "report.json").write_text(summary, encoding="utf-8")
    (folder / "measurements.json").write_text(json.dumps(scores, allow_nan=False, indent=2), encoding="utf-8")
    print(summary)
    return report


def launch(experiment, prefix):
    root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(root))
    base = root / "build" / "reforge" / "imaging-test"
    base.mkdir(exist_ok=True, parents=True)
    dest = Path(tempfile.mkdtemp(prefix=prefix+"-", dir=base))
    (dest / "tmp").mkdir()
    os.environ.update(FORGE_HOME=str(dest / "library"), FORGE_AI_ROOT=str(dest), FORGE_SESSION_DIR=str(dest / "session"),
                      FORGE_CACHE=str(dest / "cache"), HF_HOME=str(dest / "cache" / "hf"),
                      TEMP=str(dest / "tmp"), TMP=str(dest / "tmp"),
                      HF_HUB_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1", CUDA_VISIBLE_DEVICES="-1")
    tempfile.tempdir = str(dest / "tmp")
    print("Output", dest.relative_to(root))
    experiment(dest)


if __name__ == "__main__":
    if sys.argv[1:] == ["--token-attention"]:
        launch(lambda folder: run(folder, "tokens"), "token-attention")
    elif len(sys.argv) == 1:
        launch(run, "semantics")
    else:
        raise SystemExit("Use --token-attention for the optional token-level comparison.")
