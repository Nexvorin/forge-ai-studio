"""One fixed alternative to the byte-Transformer transfer trial, CPU only.

The vocabulary comes entirely from the unmodified training captions. No class
or position identifiers are supplied to the model. The same text reader sees
all three evaluations after the frozen visual state and bridge are exported.
"""
import json
from pathlib import Path
import time

from test_imaging_semantics import fit, launch, GUIDANCE, STEPS
from test_imaging_transfer import (EXAMPLES, LABELS, LIMIT, SEEDS, TRAIN, WITHHELD,
                                   controlled_pairs, reference, score, summarize)

FRESH = tuple(range(2001, 2013))
ENCODER_SEED = 321


def reordered(phrase):
    first, middle, last = phrase.split()
    return " ".join((last, first, middle))


def word_encoder(folder, captions):
    """Build a random local BERT from text alone, excluding all test sentences."""
    import torch
    from safetensors.torch import save_file
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import BertConfig, BertModel

    words = sorted({word for text in captions for word in text.split()})
    special = ["[PAD]", "[UNK]", "[CLS]", "[SEP]"]
    vocabulary = {word:k for k, word in enumerate(special + words)}
    tokenizer = Tokenizer(models.WordPiece(vocabulary, unk_token="[UNK]"))
    tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
    tokenizer.add_special_tokens(special)
    folder.mkdir()
    tokenizer.save(str(folder / "tokenizer.json"))
    torch.manual_seed(ENCODER_SEED)
    config = BertConfig(vocab_size=len(vocabulary), hidden_size=32, num_hidden_layers=1,
                        num_attention_heads=4, intermediate_size=128,
                        max_position_embeddings=32, pad_token_id=0)
    model = BertModel(config, add_pooling_layer=False).eval()
    metadata = json.loads(config.to_json_string(use_diff=False))
    metadata["architectures"] = ["BertModel"]
    (folder / "config.json").write_text(json.dumps(metadata), encoding="utf-8")
    save_file(model.state_dict(), str(folder / "model.safetensors"))


def test_training_only_vocabulary_and_permutations(tmp_path):
    from tokenizers import Tokenizer
    from forge.imaging.encoders import build_encoder, inspect_source
    from forge.store import Store
    from test_imaging import task

    captions = [LABELS[k] for k in TRAIN]
    destination = tmp_path / "word-encoder"
    word_encoder(destination, captions)
    summary = inspect_source(destination)
    assert summary["kind"] == "bert" and summary["width"] == 32
    store = Store(tmp_path / "word lab").initialize()
    item = task(store, "encoder_import", path=str(destination))
    reader = build_encoder(item["meta"]["spec"], destination, pretrained=True)
    tokens, mask = reader.tokenize(captions)
    assert tuple(tokens.shape) == (6, 32) and mask.sum(1).tolist() == [5]*6
    tokenizer = Tokenizer.from_file(str(destination / "tokenizer.json"))
    assert len(tokenizer.get_vocab()) == 11
    for phrase in LABELS:
        changed = reordered(phrase)
        assert changed not in LABELS
        ids = tokenizer.encode(phrase).ids
        assert len(ids) == 3 and min(ids) >= 4
        assert tokenizer.encode(changed).ids == ids[-1:] + ids[:-1]


def comparisons(ordinary, permuted, labels):
    first = {(r["index"], r["seed"]): r for r in ordinary if r["index"] in labels}
    result = dict(total=0, both_pass=0, both_attributes=0, same_prediction=0)
    for row in permuted:
        if row["index"] not in labels:
            continue
        baseline = first[row["index"], row["seed"]]
        assert baseline["original"] == row["original"] and baseline["reference"] == row["reference"]
        a, b = baseline["after"], row["after"]
        result["total"] += 1
        result["both_pass"] += int(a["joint"] and b["joint"])
        result["both_attributes"] += int(a["pair"] and b["pair"])
        result["same_prediction"] += int(all(a[k] == b[k] for k in ("predicted_color", "predicted_location")))
    return result


def test_archived_transfer_measurements_and_originals():
    """Audit the published scores and exact PNG examples without repeating model selection."""
    from forge.images import image_digest, load_image

    evidence = Path(__file__).resolve().parents[1] / "docs" / "screenshots" / "imaging"
    first, second = evidence / "transfer", evidence / "transfer-bert"

    def read(root, name):
        return json.loads((root / (name+".json")).read_text(encoding="utf-8"))

    baseline, alternate = read(first, "report"), read(second, "report")
    byte_rows, groups = read(first, "measurements"), read(second, "measurements")
    assert baseline["source_sha256"] == alternate["source_sha256"]
    for left, right in zip(byte_rows, groups["matched"], strict=True):
        for key in ("seed", "prompt", "original", "reference", "before"):
            assert left[key] == right[key]
    for report in (baseline, alternate):
        assert report["max_difference_at_attachment"] == 0
        training = report["training"]
        assert training["frozen_before"] == training["frozen_after"]
        assert training["components"]["bridge"]["trainable"] == 21_280
        assert [x["steps"] for x in report["runs"] if x["kind"] == "train"] == [480, 300]

    def check(root, rows, report, seeds, start, mode=""):
        assert len(rows) == len(seeds) * len(LABELS)
        assert report["known"] == summarize(rows, TRAIN)
        assert report["unseen"] == summarize(rows, WITHHELD)
        assert report["controls"] == controlled_pairs(rows, seeds)
        for row in rows:
            i, seed = row["index"], row["seed"]
            phrase = reordered(LABELS[i]) if mode == "reordered" else LABELS[i]
            assert row["prompt"] == phrase and row["withheld"] == (i in WITHHELD)
            target = reference(i, start + seeds.index(seed))
            assert image_digest(target) == row["reference"]
            for phase in ("before", "after"):
                value = row[phase]
                assert value["pair"] == (value["color"] and value["position"])
                assert value["joint"] == (value["pair"] and value["paired_iou"] >= .5)
            prefix = mode+"-" if mode else ""
            for name, attr, phase in ((f"{seed}-unconditional", "original", "before"),
                                      (f"{prefix}{seed}-{i}-generated", "generated", "after"),
                                      (f"{seed}-{i}-reference", "reference", None)):
                png = root / (name+".png")
                if png.is_file():
                    image = load_image(png)
                    assert image_digest(image) == row[attr]
                    if phase:
                        assert score(image, target, i) == row[phase]

    check(first, byte_rows, baseline, SEEDS, 40)
    for mode in ("matched", "fresh", "reordered"):
        seeds, start = (SEEDS, 40) if mode == "matched" else (FRESH, 70)
        check(second, groups[mode], alternate[mode], seeds, start, mode)
    for key, labels in (("known", TRAIN), ("unseen", WITHHELD)):
        assert alternate["order_comparison"][key] == comparisons(groups["fresh"], groups["reordered"], labels)


def run(folder):
    started = time.monotonic()
    deadline = started + LIMIT
    from forge.images import image_digest
    from forge.imaging.network import sample
    from forge.imaging.settings import SAMPLE_DEFAULTS

    plan = dict(known_labels=TRAIN, unseen_labels=WITHHELD, classes=list(LABELS),
                protocol="same fixed split, independent blind reader, new word-level encoder only",
                schedule={"matched": [SEEDS, 40], "fresh": [FRESH, 70], "reordered": [FRESH, 70]},
                alternate_phrases=[reordered(x) for x in LABELS],
                criterion="colour and centroid third and paired foreground IoU >= 0.50",
                minimum_pixels=8, min_channel_margin=80, minimum_color_fraction=.75,
                augmentation=False, training=list(range(EXAMPLES)),
                training_steps=[480, 300], training_seeds=[15, 15], time_limit_seconds=LIMIT,
                wordpiece_seed=ENCODER_SEED, vocabulary_source="training captions only",
                only_changed_component="token-level bridge", algorithm="euler", sampling_steps=STEPS,
                guidance=GUIDANCE, batch=8, learning_rates=[.003, .004])
    (folder / "protocol.json").write_text(json.dumps(plan, indent=2), encoding="utf-8")
    prior, base_info, model, model_info, training_ids, report = fit(
        folder, LABELS, TRAIN, EXAMPLES, reference, "tokens", deadline=deadline, encoder_factory=word_encoder)
    assert all(str(t.device) == "cpu" for t in model.parameters())
    assert all(report[k] == plan[k] for k in ("classes", "algorithm", "guidance", "sampling_steps", "batch",
                                             "learning_rates"))
    output = folder / "evaluation"
    output.mkdir()
    seen, groups = set(), {}
    for mode, (seeds, start) in plan["schedule"].items():
        rows = groups[mode] = []
        captions = plan["alternate_phrases"] if mode == "reordered" else LABELS
        for k, seed in enumerate(seeds):
            controls = SAMPLE_DEFAULTS | dict(seed=seed, width=16, height=16, steps=STEPS,
                                              guidance=GUIDANCE, algorithm="euler")
            original = sample(prior, base_info["config"], controls)
            original.save(output / f"{seed}-unconditional.png")
            for index, caption in enumerate(captions):
                if time.monotonic() >= deadline:
                    raise TimeoutError("Fixed CPU budget exhausted")
                generated = sample(model, model_info["config"], controls | {"prompt": caption})
                target = reference(index, start+k)
                identity = image_digest(target)
                assert identity not in training_ids and (identity in seen) == (mode == "reordered")
                seen.add(identity)
                generated.save(output / f"{mode}-{seed}-{index}-generated.png")
                target.save(output / f"{seed}-{index}-reference.png")
                rows.append(dict(index=index, prompt=caption, seed=seed, withheld=index in WITHHELD,
                                 reference=identity, generated=image_digest(generated), original=image_digest(original),
                                 before=score(original, target, index), after=score(generated, target, index)))
        report[mode] = dict(known=summarize(rows, TRAIN), unseen=summarize(rows, WITHHELD),
                            by_caption={name:summarize(rows, [i]) for i, name in enumerate(captions)},
                            controls=controlled_pairs(rows, seeds))
    report.update(protocol=plan, elapsed_seconds=time.monotonic()-started,
                  order_comparison={key:comparisons(groups["fresh"], groups["reordered"], labels)
                                    for key, labels in (("known", TRAIN), ("unseen", WITHHELD))})
    for name, value in (("report", report), ("measurements", groups)):
        (output / (name+".json")).write_text(json.dumps(value, indent=2), encoding="utf-8")
    for mode in groups:
        print(mode, report[mode]["known"]["after"], report[mode]["unseen"]["after"])
    print(report["order_comparison"], report["elapsed_seconds"])


if __name__ == "__main__":
    launch(run, "transfer-bert")
