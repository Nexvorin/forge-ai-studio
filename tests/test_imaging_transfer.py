"""One fixed CPU trial on an unseen diagonal in a balanced colour × position grid.

Run directly for the timed experiment. Under pytest only exercise the data split,
independent image reader and scoring logic. Training is the ordinary Forge worker.
"""
from itertools import combinations, product
import json
import random
import time

import numpy as np
from PIL import Image, ImageDraw

from test_imaging_semantics import fit, launch, GUIDANCE, STEPS

COLORS = ("red", "green", "blue")
LOCATIONS = ("left", "center", "right")
GRID = tuple(product(range(3), repeat=2))
LABELS = tuple(f"{COLORS[c]} circle {LOCATIONS[p]}" for c, p in GRID)
WITHHELD = tuple(i for i, (c, p) in enumerate(GRID) if c == p)
TRAIN = tuple(i for i in range(len(GRID)) if i not in WITHHELD)
EXAMPLES = 10
SEEDS = tuple(range(1001, 1013))
LIMIT = 55


def reference(index, variation):
    """Only for the dataset and evaluator. All nine cells share the nuisance factors."""
    channel, location = GRID[index]
    rng = random.Random(741 + variation)
    x, y = 14 + 18*location + rng.randint(-1, 1), 32 + rng.randint(-3, 3)
    r = rng.randint(10, 12)
    color = [rng.randint(32, 48)] * 3
    color[channel] = rng.randint(220, 251)
    image = Image.new("RGB", (64, 64), (16, 16, 16))
    ImageDraw.Draw(image).ellipse((x-r, y-r, x+r, y+r), fill=tuple(color))
    return image.resize((16, 16), Image.Resampling.LANCZOS)


def read_image(image):
    """Predict the two attributes without knowing a prompt, target, seed or split."""
    values = np.asarray(image, dtype=np.int16)
    rgb = np.sort(values, axis=-1)
    mask = (rgb[..., 2] - rgb[..., 1]) >= 80
    n = int(mask.sum())
    if n < 8:
        return mask, None, None
    votes = np.bincount(values.argmax(axis=-1)[mask], minlength=3)
    channel = int(votes.argmax()) if int(votes.max()) >= .75*n else None
    x = float(np.where(mask)[1].mean()) + .5
    return mask, channel, int(3*x/image.width)


def score(image, target, index):
    mask, color, location = read_image(image)
    target_mask, _, _ = read_image(target)
    overlap = float((mask & target_mask).sum() / max(1, (mask | target_mask).sum()))
    expected_color, expected_location = GRID[index]
    pair = color == expected_color and location == expected_location
    return dict(predicted_color=COLORS[color] if color is not None else "?",
                predicted_location=LOCATIONS[location] if location is not None else "?",
                color=color == expected_color, position=location == expected_location,
                pair=pair, paired_iou=overlap, joint=pair and overlap >= .5)


def summarize(rows, labels):
    chosen = [r for r in rows if r["index"] in labels]
    result = {"total": len(chosen)}
    for stage in ("before", "after"):
        group = [r[stage] for r in chosen]
        result[stage] = {key:sum(row[key] for row in group) for key in ("color", "position", "pair", "joint")}
        result[stage]["mean_iou"] = sum(row["paired_iou"] for row in group)/len(group)
    return result


def controlled_pairs(rows, seeds=SEEDS):
    # A pass requires BOTH outputs to meet the full criterion at the same seed.
    by_key = {(r["seed"], r["index"]): r for r in rows}
    pairs = {}
    for move, name in enumerate(("change_color", "change_position")):
        groups = {}
        for a, b in combinations(range(len(GRID)), 2):
            if GRID[a][1-move] != GRID[b][1-move]:
                continue
            key = "both_known" if a in TRAIN and b in TRAIN else "includes_held_out"
            group = groups.setdefault(key, dict(total=0, before=0, after=0))
            for seed in seeds:
                group["total"] += 1
                for phase in ("before", "after"):
                    group[phase] += int(by_key[seed, a][phase]["joint"] and by_key[seed, b][phase]["joint"])
        pairs[name] = groups
    return pairs


def test_transfer_protocol_and_independent_measurements():
    assert [LABELS[k] for k in WITHHELD] == ["red circle left", "green circle center", "blue circle right"]
    assert len(TRAIN) * EXAMPLES == 60 and len(SEEDS) * len(WITHHELD) == 36
    for axis in (0, 1):
        for v in range(3):
            assert sum(GRID[i][axis] == v for i in TRAIN) == 2
    raw = set()
    for i, (color, location) in enumerate(GRID):
        for n in (*range(EXAMPLES), *range(40, 40+len(SEEDS))):
            image = reference(i, n)
            assert image.tobytes() not in raw
            raw.add(image.tobytes())
            assert read_image(image)[1:] == (color, location)
    expected = reference(0, 40)
    assert score(expected, expected, 0)["joint"]
    assert not score(reference(1, 40), expected, 0)["position"]
    assert not score(reference(3, 40), expected, 0)["color"]
    assert not score(Image.new("RGB", (16, 16)), expected, 0)["joint"]
    test = controlled_pairs([dict(seed=s, index=i, before={"joint": False}, after={"joint": True})
                             for s in SEEDS for i in range(len(GRID))])
    for move in test.values():
        assert move == {"both_known": dict(before=0, after=36, total=36),
                        "includes_held_out": dict(before=0, after=72, total=72)}


def run(folder):
    started = time.monotonic()
    deadline = started + LIMIT
    from forge.images import image_digest
    from forge.imaging.network import sample
    from forge.imaging.settings import SAMPLE_DEFAULTS

    test_transfer_protocol_and_independent_measurements()
    plan = dict(known_labels=TRAIN, unseen_labels=WITHHELD, classes=list(LABELS), seeds=SEEDS,
                criterion="colour and centroid third and paired foreground IoU >= 0.50",
                minimum_pixels=8, min_channel_margin=80, minimum_color_fraction=.75,
                augmentation=False, targets=list(range(40, 40+len(SEEDS))), training=list(range(EXAMPLES)),
                training_steps=[480, 300], training_seeds=[15, 15], time_limit_seconds=LIMIT,
                only_changed_component="token-level bridge", algorithm="euler", sampling_steps=STEPS,
                guidance=GUIDANCE, batch=8, learning_rates=[.003, .004])
    (folder / "protocol.json").write_text(json.dumps(plan, indent=2), encoding="utf-8")
    prior, base_info, model, model_info, training_ids, report = fit(
        folder, LABELS, TRAIN, EXAMPLES, reference, "tokens", deadline=deadline)
    assert all(str(t.device) == "cpu" for t in model.parameters())
    assert all(report[k] == plan[k] for k in ("classes", "algorithm", "guidance", "sampling_steps", "batch",
                                             "learning_rates"))
    output = folder / "evaluation"
    output.mkdir()
    rows, seen = [], set()
    for k, seed in enumerate(SEEDS):
        controls = SAMPLE_DEFAULTS | dict(seed=seed, width=16, height=16, steps=STEPS,
                                          guidance=GUIDANCE, algorithm="euler")
        original = sample(prior, base_info["config"], controls)
        original.save(output / f"{seed}-unconditional.png")
        for index, caption in enumerate(LABELS):
            if time.monotonic() >= deadline:
                raise TimeoutError("Fixed CPU budget exhausted")
            # Evaluate only after ordinary text-to-image inference has returned.
            generated = sample(model, model_info["config"], controls | {"prompt": caption})
            target = reference(index, 40+k)
            target_id = image_digest(target)
            assert target_id not in seen and target_id not in training_ids
            seen.add(target_id)
            generated.save(output / f"{seed}-{index}-generated.png")
            target.save(output / f"{seed}-{index}-reference.png")
            rows.append(dict(index=index, prompt=caption, seed=seed, withheld=index in WITHHELD,
                             reference=target_id, generated=image_digest(generated), original=image_digest(original),
                             before=score(original, target, index), after=score(generated, target, index)))
    report.update(protocol=plan, known=summarize(rows, TRAIN), unseen=summarize(rows, WITHHELD),
                  by_caption={name:summarize(rows, [i]) for i, name in enumerate(LABELS)},
                  controls=controlled_pairs(rows), elapsed_seconds=time.monotonic()-started)
    for name, value in (("report", report), ("measurements", rows)):
        (output / (name+".json")).write_text(json.dumps(value, indent=2), encoding="utf-8")
    print(json.dumps({k:report[k] for k in ("known", "unseen", "controls", "elapsed_seconds")}, indent=2))


if __name__ == "__main__":
    launch(run, "transfer")
