"""Small, offline CPU test of unseen combinations. Run explicitly, no pretrained weights.

The held-out labels are excluded from both the visual pretraining and the paired stage.
The sampler runs each prompt at the same twenty seeds as the four-label experiment.
"""
from itertools import product
import json
import random
import sys

import numpy as np
from PIL import Image, ImageDraw

from test_imaging_semantics import fit, launch, SEEDS, GUIDANCE, STEPS

COLORS = ("red", "green", "blue")
SHAPES = ("square", "triangle")
POSITIONS = ("left", "right")
COMBINATIONS = tuple(product(range(3), range(2), range(2)))
LABELS = tuple(" ".join((COLORS[c], SHAPES[s], POSITIONS[p])) for c, s, p in COMBINATIONS)
UNSEEN = (0, 1, 4, 11)
KNOWN = tuple(i for i in range(len(LABELS)) if i not in UNSEEN)
EXAMPLES = 8


def scene(label, number):
    rng = random.Random(137*label + number)
    channel, shape, side = COMBINATIONS[label]
    bg = rng.randrange(12, 23)
    image = Image.new("RGB", (64, 64), (bg, bg, bg))
    draw = ImageDraw.Draw(image)
    x, y = 19 + 26*side + rng.randint(-2, 2), 31 + rng.randint(-2, 2)
    r = rng.randint(14, 16)
    color = [rng.randrange(33, 50) for _ in range(3)]
    color[channel] = rng.randrange(222, 255)
    if shape:
        draw.polygon([(x, y-r), (x-r, y+r), (x+r, y+r)], fill=tuple(color))
    else:
        draw.rectangle([(x-r, y-r), (x+r, y+r)], fill=tuple(color))
    return image.resize((16, 16), Image.Resampling.LANCZOS)


def foreground(image):
    rgb = np.asarray(image, dtype=np.int16)
    sorted_rgb = np.sort(rgb, axis=-1)
    return sorted_rgb[..., 2] - sorted_rgb[..., 1] >= 80, rgb.argmax(axis=-1)


def center(mask):
    """Shift the silhouette into a larger empty frame without rescaling or wrapping."""
    result = np.zeros((32, 32), dtype=np.bool_)
    y, x = np.where(mask)
    if len(x):
        result[y + 15 - round(float(y.mean())), x + 15 - round(float(x.mean()))] = True
    return result


def prototypes():
    return [np.stack([center(foreground(scene(i, k))[0])
                      for i in KNOWN if COMBINATIONS[i][1] == shape for k in range(EXAMPLES)])
            for shape in range(2)]


def score(image, label, reference, shapes):
    channel, target_shape, position = COMBINATIONS[label]
    mask, color_map = foreground(image)
    count = int(mask.sum())
    hist = np.bincount(color_map[mask], minlength=3)
    color = int(hist.argmax()) if count >= 8 and int(hist.max()) >= .75*count else None
    center_x = float(np.where(mask)[1].mean()) if count >= 8 else 7.5
    side = 0 if center_x < 7 else 1 if center_x > 8 else None
    shifted = center(mask)
    similarity = [float(((bank & shifted).sum((1, 2)) / (bank | shifted).sum((1, 2))).mean()) for bank in shapes]
    shape = int(np.argmax(similarity)) if count >= 8 and max(similarity) >= .5 and similarity[0] != similarity[1] else None
    target = foreground(reference)[0]
    overlap = float((target & mask).sum() / max(1, (target | mask).sum()))
    result = dict(color=color == channel, shape=shape == target_shape, position=side == position)
    predicted = [words[k] if k is not None else "?" for words, k in
                 ((COLORS, color), (SHAPES, shape), (POSITIONS, side))]
    return dict(**result, color_shape=result["color"] and result["shape"],
                joint=all(result.values()) and overlap >= .5, paired_iou=overlap,
                prediction=" ".join(predicted))


def test_composition_split_and_score():
    assert len(KNOWN)*EXAMPLES == 64
    assert {LABELS[k] for k in UNSEEN} == {
        "red square left", "red square right", "green square left", "blue triangle right"}
    for index in range(3):
        assert {COMBINATIONS[k][index] for k in KNOWN} == {entry[index] for entry in COMBINATIONS}
    shapes = prototypes()
    for label in range(len(LABELS)):
        for number in range(40, 40+len(SEEDS)):
            image = scene(label, number)
            assert score(image, label, image, shapes)["joint"]
    target = scene(0, 44)
    assert not score(scene(4, 44), 0, target, shapes)["color"]
    assert not score(scene(1, 44), 0, target, shapes)["position"]
    assert not score(scene(2, 44), 0, target, shapes)["shape"]
    assert not score(Image.new("RGB", (16, 16)), 0, target, shapes)["joint"]


def summarize(rows, labels):
    chosen = [r for r in rows if r["index"] in labels]
    result = {"total": len(chosen)}
    for stage in ("before", "after"):
        group = [r[stage] for r in chosen]
        result[stage] = {key:sum(row[key] for row in group) for key in ("color", "shape", "position", "color_shape", "joint")}
        result[stage]["mean_iou"] = sum(row["paired_iou"] for row in group)/len(group)
    return result


def run(folder, bridge="attention"):
    import torch

    from forge.images import image_digest
    from forge.imaging.network import sample
    from forge.imaging.settings import SAMPLE_DEFAULTS

    test_composition_split_and_score()
    prior, base_info, model, model_info, training_ids, report = fit(folder, LABELS, KNOWN, EXAMPLES, scene, bridge)
    assert all(p.device.type == "cpu" and p.dtype == torch.float32 for p in model.parameters())
    report.update(device="cpu", threads=torch.get_num_threads(), torch=str(torch.__version__), precision="fp32",
                  configuration=model_info["config"], examples=EXAMPLES, known_labels=KNOWN, unseen_labels=UNSEEN,
                  optimizer="adamw", schedule="cosine", learning_rates=[.003, .004], batch=8, caption_dropout=.1)
    masks = prototypes()
    held_out, rows = set(), []
    output = folder / "evaluation"
    output.mkdir()
    for order, seed in enumerate(SEEDS):
        controls = SAMPLE_DEFAULTS | dict(seed=seed, width=16, height=16, steps=STEPS, guidance=GUIDANCE, algorithm="euler")
        unconditional = sample(prior, base_info["config"], controls)
        unconditional.save(output / f"{seed}-unconditional.png")
        for label, name in enumerate(LABELS):
            reference = scene(label, 40+order)
            identity = image_digest(reference)
            assert identity not in training_ids and identity not in held_out
            held_out.add(identity)
            reference.save(output / f"{seed}-{label}-reference.png")
            image = sample(model, model_info["config"], controls | {"prompt":name})
            image.save(output / f"{seed}-{label}-generated.png")
            rows.append(dict(index=label, prompt=name, known=label in KNOWN, seed=seed, reference=identity,
                             generated=image_digest(image), before=score(unconditional, label, reference, masks),
                             after=score(image, label, reference, masks)))
    report.update(known=summarize(rows, KNOWN), unseen=summarize(rows, UNSEEN), red_square=summarize(rows, (0, 1)),
                  by_label={name:summarize(rows, (i,)) for i, name in enumerate(LABELS)})
    (folder / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    (folder / "measurements.json").write_text(json.dumps(rows, indent=2, allow_nan=False), encoding="utf-8")
    print(json.dumps({key:report[key] for key in ("known", "unseen", "red_square")}, indent=2, allow_nan=False))
    return report


if __name__ == "__main__":
    if sys.argv[1:] == ["--token-attention"]:
        launch(lambda folder: run(folder, "tokens"), "composition-tokens")
    elif len(sys.argv) == 1:
        launch(run, "composition")
    else:
        raise SystemExit("Use --token-attention for the optional token-level comparison.")
