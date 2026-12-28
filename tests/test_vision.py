"""Small, isolated CPU tests. All inputs are generated here or bundled CC0 thumbnails."""
from pathlib import Path
import hashlib
import json
import random

import numpy as np
from PIL import Image, ImageDraw
import pytest

from forge import queue
from forge.images import image_digest, load_image
from forge.locale import english
from forge.planning import check_resources
from forge.progress import Progress
from forge.reports import history
from forge.service import Studio
from forge.store import Store, new_id
from forge.vision import action, prepare
from forge.vision.config import estimate
from forge.vision.dataset import assign_splits, edit, pet_sources, read_index, revision_path, show
from forge.vision.exchange import file_key, parse_yolo
from forge.vision.metrics import DetectionScores, summary, suppression
from forge.vision.schema import decode_json, geometry, image_path, mask_object, raster
from forge.worker import run_job


@pytest.fixture
def store(tmp_path):
    return Store(tmp_path / "Локальная библиотека").initialize()


def submit(store, kind, **params):
    return queue.submit(store, dict(kind="vision_" + kind, name="Снимки · " + kind, params=params), {}, None)


def execute(store, key, expected="completed"):
    claimed = queue.Dispatcher(store).claim({}, None)
    assert claimed and claimed["id"] == key
    run_job(store, key, claimed["attempt"])
    record = store.job(key)
    assert record["status"] == expected, record["error"]
    return record


def job(store, kind, **params):
    return execute(store, submit(store, kind, **params)["id"])


def item(store, kind, **params):
    return store.item(job(store, kind, **params)["result"]["item_id"])


def generated(root, sizes=(5, 5, 5)):
    for i, size in enumerate(sizes):
        source = root / ("Класс " + str(i+1))
        source.mkdir(parents=True)
        for k in range(size):
            image = Image.new("RGB", (48, 48), (40 + 50*i, 20 + k * 11, 100 + 10*i))
            ImageDraw.Draw(image).ellipse((2+k, 3+i, 23+k, 23+i), fill=(200-20*i, 22*k, 44))
            image.save(source / f"case-{i}-{k}.png")
    return root


def color_dataset(root):
    """Public synthetic fixture shared by CPU tests and the isolated desktop scenario."""
    formats = ("png", "jpg", "webp", "bmp", "gif", "jpeg", "jfif")
    for label, color, size in (("Бирюзовый", (23, 164, 162), 17),
                               ("Коралловый", (210, 78, 71), 8),
                               ("Лиловый", (147, 90, 201), 5)):
        source = root / label
        source.mkdir(parents=True)
        for i in range(size):
            image = Image.new("RGB", (64, 48), tuple(channel + 2 * i for channel in color))
            x, y = 2 + i * 7 % 45, 3 + i * 11 % 31
            ImageDraw.Draw(image).ellipse((x, y, x + 12, y + 12), fill=(240, 240, 248))
            ext = formats[i % len(formats)]
            dest = source / f"{i:02}.{ext}"
            image.save(dest, format="JPEG" if ext == "jfif" else None, lossless=True)
    original = load_image(root / "Бирюзовый" / "00.png")
    (root / "Явный дубликат").mkdir()
    original.save(root / "Явный дубликат" / "копия.bmp")
    original.putpixel((63, 47), (24, 164, 162))
    original.save(root / "Бирюзовый" / "похожий.png")
    bad = root / "Ошибки"
    bad.mkdir()
    (bad / "битый.jpg").write_bytes(b"not an image")
    original.save(bad / "анимация.gif", save_all=True, append_images=[Image.new("RGB", original.size)])
    return root


def manifest(data, revision=None):
    return read_index(Path(data["path"]), revision or data["meta"]["revision"])


def test_mixed_formats_auto_classes_split_augment_and_multiclass_metrics(store, tmp_path):
    root = color_dataset(tmp_path / "Набор")

    def sources():
        return {file: hashlib.sha256(file.read_bytes()).digest() for file in root.glob("*/*")}

    before = sources()
    data = item(store, "import", paths=[str(root)], validation=.2, test=.2, seed=42)
    meta = data["meta"]
    assert meta["classes"] == ["Бирюзовый", "Коралловый", "Лиловый"]
    assert meta["counts"] == [18, 8, 5] and meta["imbalance"]
    assert meta["corrupt"] == 2 and sorted(meta["issues"]) == ["анимация.gif", "битый.jpg"]
    assert meta["duplicates"] == meta["conflicts"] == meta["similar"] == 1
    assert meta["represented"] == dict(train=3, validation=3, test=3)
    rows = manifest(data)["rows"]
    assert len({r["hash"] for r in rows}) == len(rows) == 31
    assert {Path(r["name"]).suffix for r in rows} == {".jpg", ".jpeg", ".jfif", ".png", ".bmp", ".webp", ".gif"}
    by_hash = {row["hash"]: row for row in rows}
    similar, = [r for r in rows if "group" in r]
    original = by_hash[similar["group"]]
    assert similar["name"] == "похожий.png" and original["name"] == "00.png"
    assert similar["split"] == original["split"]
    for split, expected in (("test", 6), ("validation", 6), ("train", 18)):
        groups = {r.get("group", r["hash"]) for r in rows if r["split"] == split}
        assert len(groups) == expected

    preview = dict(id=data["id"], index=0, size=288, flip=True, brightness=.4, contrast=.2, color=.3)
    a = show(store, "vision_augment", dict(preview, seed=42))
    b = show(store, "vision_augment", dict(preview, seed=43))
    assert a == show(store, "vision_augment", dict(preview, seed=42))
    assert a["image"] != b["image"] and a["flip"] != b["flip"]
    assert a["image"] != show(store, "vision_thumbnail", preview)["image"]
    model = item(store, "train", dataset=data["id"], epochs=3, size=32, batch_size=4, threads=1)
    test = [r for r in rows if r["split"] == "test"]
    results = job(store, "predict", model=model["id"], split="test")["result"]["metrics"]
    images = [str(image_path(data["path"], row)) for row in test]
    direct = job(store, "predict", model=model["id"], paths=images)["result"]["predictions"]
    matrix = np.zeros((3, 3), dtype=int)
    for entry in direct:
        prediction = entry["prediction"]
        assert prediction["classes"] == meta["classes"]
        probabilities = prediction["probabilities"]
        assert len(probabilities) == 3 and sum(probabilities) == pytest.approx(1)
        matrix[by_hash[entry["hash"]]["label"], np.argmax(probabilities)] += 1
    assert matrix.tolist() == results["confusion"]
    assert matrix.sum() == results["evaluated"] == len(test)
    assert results["accuracy"] == pytest.approx(matrix.trace() / len(test))
    for key in ("precision", "recall", "f1"):
        assert results[key] == pytest.approx(summary(matrix, "classification")[key])
    assert sources() == before and manifest(data)["rows"] == rows


def test_image_orientation_transparency_and_metadata(tmp_path):
    source = tmp_path / "portrait.jpg"
    photo = Image.new("RGB", (64, 48), (177, 14, 26))
    metadata = Image.Exif()
    metadata[274] = 6
    metadata[315] = "Example"
    photo.save(source, exif=metadata)
    clean = load_image(source)
    assert clean.size == (48, 64) and clean.mode == "RGB" and not clean.info
    alpha = tmp_path / "transparent.png"
    image = Image.new("RGBA", (18, 24), (10, 23, 123, 0))
    image.putpixel((0, 0), (12, 14, 16, 255))
    image.save(alpha)
    clean = load_image(alpha)
    assert clean.getpixel((0, 0)) == (12, 14, 16)
    assert clean.getpixel((1, 0)) == (255, 255, 255)


def test_macro_classification_scores_include_never_predicted_class():
    matrix = np.array([[4, 2, 0], [1, 3, 0], [0, 3, 0]])
    scores = summary(matrix, "classification")
    assert scores["confusion"] == matrix.tolist() and scores["support"] == [6, 4, 3]
    assert scores["accuracy"] == pytest.approx(7/13)
    assert scores["precision"] == pytest.approx((4/5 + 3/8 + 0)/3)
    assert scores["recall"] == pytest.approx((4/6 + 3/4 + 0)/3)
    assert scores["f1"] == pytest.approx((8/11 + 6/12 + 0)/3)


def test_cc0_licenses_english_and_splits(store):
    paths = pet_sources()
    assert len({image_digest(load_image(path)) for path in paths}) == 48
    data = item(store, "import", demo=True, language="en")
    assert data["meta"]["classes"] == ["Cat", "Dog"]
    assert data["meta"]["splits"] == dict(train=34, validation=10, test=4)
    assert data["meta"]["counts"] == [24, 24] and not data["meta"]["imbalance"]
    result = show(store, "vision_thumbnail", {"id": data["id"], "size": 160})
    assert result["image"].startswith("data:image/jpeg;base64,")
    assert english("Проверка изображений") == "Checking images"


def test_corrupt_duplicate_cross_class_and_immutable_copy(store, tmp_path):
    root = generated(tmp_path / "sources", (7, 2, 3))
    original = next((root / "Класс 1").glob("*.png"))
    before = original.read_bytes()
    with Image.open(original) as image:
        image.save(root / "Класс 2" / "same.bmp")
    (root / "Класс 2" / "broken.jpg").write_bytes(b"not-an-image")
    ds = item(store, "import", paths=[str(root)])
    meta, data = ds["meta"], manifest(ds)
    assert meta["count"] == 12 and meta["corrupt"] == 1
    assert meta["duplicates"] == meta["conflicts"] == 1 and meta["imbalance"]
    assert meta["counts"] == [7, 2, 3]
    assert len(set(row["hash"] for row in data["rows"])) == 12
    assert original.read_bytes() == before
    for row in data["rows"]:
        assert image_digest(load_image(image_path(ds["path"], row))) == row["hash"]


def test_split_order_independence_and_grouping():
    rows = [dict(hash=f"{i:064x}", label=i%3) for i in range(30)]
    rows[17]["group"] = rows[3]["hash"]
    assign_splits(rows, 7, .2, .2)
    assert rows[17]["split"] == rows[3]["split"]
    before = {row["hash"]: row["split"] for row in rows}
    random.Random(18).shuffle(rows)
    assign_splits(rows, 7, .2, .2)
    assert before == {row["hash"]: row["split"] for row in rows}


def test_annotation_version_conflict_preview_and_snapshot(store, tmp_path):
    pictures = generated(tmp_path / "source")
    ds = item(store, "import", paths=[str(pictures)])
    inputs = submit(store, "train", dataset=ds["id"], size=32, epochs=1, threads=1)
    first = ds["meta"]["revision"]
    p = dict(dataset=ds["id"], index=0, revision=first, classes=["one", "two", "three"], label=1)
    change = edit(store, p)
    assert change["meta"]["revision"] != first and change["row"]["label"] == 1
    with pytest.raises(ValueError, match="окне"):
        edit(store, p)
    current = store.item(ds["id"])
    assert manifest(current)["classes"] == p["classes"]
    assert manifest(current, first)["classes"] != p["classes"]
    params = dict(id=ds["id"], index=1, seed=3, brightness=.4)
    first_image = show(store, "vision_augment", params)
    assert first_image == show(store, "vision_augment", params)
    assert first_image["image"] != show(store, "vision_thumbnail", params)["image"]
    run = execute(store, inputs["id"])
    version = store.item(run["result"]["item_id"])
    assert version["meta"]["revision"] == first
    assert version["meta"]["classes"] == ds["meta"]["classes"]


def test_annotation_can_mark_empty_frame_and_annotate_mask(store, tmp_path):
    ds = item(store, "import", paths=[str(generated(tmp_path / "data"))], task="segmentation")
    with pytest.raises(ValueError):
        prepare(store, "vision_train", {"dataset": ds["id"]})
    mask = np.zeros((48, 48), dtype=np.uint8)
    mask[9:15, 2:5] = 1
    arr = mask_object(mask, 0)
    assert np.array_equal(np.asarray(raster([arr], (48, 48))), mask)
    for i, row in enumerate(manifest(ds)["rows"]):
        meta = edit(store, dict(dataset=ds["id"], revision=store.item(ds["id"])["meta"]["revision"], index=i,
                                annotations=[arr] if row["split"] != "test" else []))["meta"]
    assert meta["ready"] == meta["splits"]
    assert meta["annotated"] == meta["count"] - meta["test"]


@pytest.mark.parametrize("fmt", ["coco", "yolo", "masks", "forge"])
def test_label_interchange(store, tmp_path, fmt):
    ds = item(store, "import", task="segmentation", paths=[str(generated(tmp_path / "set", (4,)))])
    for i in range(4):
        if i % 2:
            shapes = [dict(kind="box", label=0, points=[[.25, .25], [.75, .75]])]
        elif fmt == "yolo":
            shapes = [dict(kind="polygon", label=0, points=[[.25, .25], [.75, .25], [.5, .75]])]
        else:
            mask = np.zeros((48, 48), dtype=np.uint8)
            mask[3:12, 4:8] = 1
            mask[5:8, 4:7] = 0
            shapes = [mask_object(mask, 0)]
        edit(store, dict(dataset=ds["id"], revision=store.item(ds["id"])["meta"]["revision"], index=i, annotations=shapes))
    out = Path(item(store, "export", dataset=ds["id"], format=fmt)["path"])
    labels = "annotations.json" if fmt == "coco" else "labels"
    imported = item(store, "import", task="segmentation", paths=[str(out if fmt == "forge" else out / "images")],
                    annotations=str(out / labels), format=fmt)
    old = manifest(store.item(ds["id"]))
    new = manifest(imported)
    assert old["classes"] == new["classes"] and imported["meta"]["count"] == 4
    old_masks = {r["hash"]: raster(r["annotations"], (48, 48)).tobytes() for r in old["rows"]}
    assert old_masks == {r["hash"]: raster(r["annotations"], (48, 48)).tobytes() for r in new["rows"]}


@pytest.mark.parametrize("fmt", ["coco", "yolo"])
def test_detection_boxes_and_reviewed_negative_round_trip(store, tmp_path, fmt):
    source = item(store, "import", task="detection", paths=[str(generated(tmp_path / "set", (4,)))])
    meta = source["meta"]
    classes = ["Квадрат", "Круг"]
    shapes = [dict(kind="box", label=0, points=[[0., 0.], [.375, .25]]),
              dict(kind="box", label=1, points=[[.5, .125], [1., 1.]])]
    for i in range(4):
        response = edit(store, dict(dataset=source["id"], revision=meta["revision"], index=i,
                                    classes=classes, annotations=shapes if i else []))
        meta = response["meta"]
    old = manifest(store.item(source["id"]))
    folder = Path(item(store, "export", dataset=source["id"], format=fmt)["path"])
    labels = "annotations.json" if fmt == "coco" else "labels"
    copy = item(store, "import", task="detection", format=fmt, paths=[str(folder / "images")],
                annotations=str(folder / labels))
    assert copy["meta"]["classes"] == classes
    assert copy["meta"]["counts"] == [3, 3] and copy["meta"]["reviewed"] == 4
    assert {r["hash"]: r["annotations"] for r in old["rows"]} == {
        r["hash"]: r["annotations"] for r in manifest(copy)["rows"]}


@pytest.mark.parametrize("text", [b"0 1 1 1 1", b"2 .4 .4 .2 .2", b"0 nan .4 .2 .3", b"0 .4 .3 0 .1",
                                 b"0 .2 .4", b"0 .2 .3 .2 .4 .2 .5"])
def test_bad_yolo(text):
    with pytest.raises(ValueError):
        parse_yolo(text, 1)


@pytest.mark.parametrize("filename", ["..\\outside.jpg", "//server/share/foo.jpg", "C:\\class.png",
                                     "image.png:secret", "/abs/frame.jpg", "file://local/a.jpg"])
def test_annotation_lookup_rejects_nonlocal_names(filename):
    with pytest.raises(ValueError):
        file_key(filename)


def test_schema_limits_and_index_tamper(store, tmp_path):
    with pytest.raises(ValueError):
        geometry(dict(kind="mask", label=0, width=10000, height=8000, runs=[1, 5]), 1)
    with pytest.raises(ValueError):
        geometry(dict(kind="mask", label=0, width=5, height=5, runs=[1, 5, 4, 8]), 1)
    with pytest.raises(ValueError):
        geometry(dict(kind="box", label=0, points=[[.3, .1], [.2, float("nan")]]), 1)
    with pytest.raises(ValueError):
        decode_json(b'{"x":0,"x":1}')
    source = generated(tmp_path / "original")
    ds = item(store, "import", paths=[str(source)])
    path = revision_path(Path(ds["path"]), ds["meta"]["revision"])
    path.write_text("{}")
    with pytest.raises(ValueError, match="Повреждена"):
        manifest(ds)


def test_detection_metrics_wrong_label_misses_and_suppression():
    one = dict(box=[.1, .1, .4, .4], label=0)
    two = dict(box=[.6, .6, .9, .9], label=1)
    metrics = DetectionScores(2)
    metrics.add([dict(one, score=.91), dict(two, score=.84)], [one, two])
    result = metrics.finish()
    assert result["map50"] == result["map"] == result["iou"] == result["f1"] == 1
    errors = DetectionScores(2)
    errors.add([dict(one, score=.95, label=1)], [one, two])
    errors.add([dict(two, score=.83)], [])
    scores = errors.finish()
    assert scores["map"] == 0
    assert scores["confusion"] == [[0, 1, 0], [0, 0, 1], [0, 1, 0]]
    boxes = np.array([one["box"], one["box"], one["box"]])
    assert suppression(boxes, np.array([.88, .91, .7]), np.array([0, 0, 1])) == [1, 2]


@pytest.mark.parametrize("task,metric", [("classification", "accuracy"), ("detection", "map50"), ("segmentation", "iou")])
def test_cpu_learning_validation_export_local_import_and_prediction(store, tmp_path, task, metric):
    data = item(store, "import", **({"paths": [str(generated(tmp_path / "set"))]} if task == "classification"
                                    else {"task": task, "demo": True}))
    run = job(store, "train", dataset=data["id"], epochs=2, size=32, batch_size=4, accumulation=2, threads=1)
    result = run["result"]
    model = store.item(result["item_id"], "vision_model")
    record = history(store, run["id"])
    assert len(record["samples"]) == 2 and len(record["checkpoints"]) == 2
    assert 0 <= model["meta"]["score"] <= 1 and model["meta"]["metric"] == metric
    assert record["metrics"][-1]["step"] == result["step"]
    assert all(0 <= record["metrics"][-1][k] <= 1 for k in ("precision", "recall", "f1", metric))
    test = job(store, "predict", model=model["id"], split="test")
    assert test["result"]["metrics"]["evaluated"] == data["meta"]["test"]
    out = Path(item(store, "export", model=model["id"])["path"])
    assert {p.name for p in out.iterdir()} == {"model.safetensors", "model.json"}
    imported = item(store, "import", model_path=str(out))
    image = str(image_path(data["path"], manifest(data)["rows"][0]))
    old = job(store, "predict", model=model["id"], paths=[image])
    new = job(store, "predict", model=imported["id"], paths=[image])
    assert old["result"]["predictions"] == new["result"]["predictions"]
    assert action(Studio(store), "vision_picture", {"id": new["id"]})["image"].startswith("data:image/jpeg;base64,")
    assert action(Studio(store), "vision_sample", {"id": run["id"]})["sample"]["prediction"]["task"] == task


def test_pause_and_stop_resume_equal_uninterrupted(store, tmp_path, monkeypatch):
    import torch
    from forge.vision.weights import read_model
    ds = item(store, "import", paths=[str(generated(tmp_path / "set"))])
    settings = dict(dataset=ds["id"], epochs=3, size=32, batch_size=2, threads=1, checkpointing=True)
    reference = item(store, "train", **settings)
    base_emit = Progress.emit
    signals = {1: "save", 3: "pause", 7: "stop"}

    def hook(ctx, event):
        base_emit(ctx, event)
        if event.get("type") == "metric" and event["step"] in signals:
            queue.control(ctx.store, ctx.key, signals.pop(event["step"]), {}, None)
            ctx.last_poll = 0

    monkeypatch.setattr(Progress, "emit", hook)
    key = submit(store, "train", **settings)["id"]
    paused = execute(store, key, "paused")
    assert paused["result"]["step"] == 3
    assert len(history(store, key)["checkpoints"]) >= 2
    queue.control(store, key, "resume", {}, None)
    stopped = execute(store, key, "stopped")
    assert stopped["result"]["step"] == 7
    queue.control(store, key, "resume", {}, None)
    complete = execute(store, key)
    assert not signals and complete["attempt"] == 3
    actual, _ = read_model(store.path_for(complete["result"]["item_id"], "vision_model"))
    expected, _ = read_model(Path(reference["path"]))
    assert all(torch.equal(value, actual.state_dict()[name]) for name, value in expected.state_dict().items())


def test_interrupt_after_checkpoint_then_resume(store, tmp_path, monkeypatch):
    ds = item(store, "import", paths=[str(generated(tmp_path / "set"))])
    key = submit(store, "train", dataset=ds["id"], size=32, epochs=2, save_every=2, batch_size=2, threads=1)["id"]
    base_emit = Progress.emit

    def crash(ctx, event):
        base_emit(ctx, event)
        if event.get("type") == "checkpoint" and event["step"] == 4:
            raise SystemExit

    with monkeypatch.context() as mod:
        mod.setattr(Progress, "emit", crash)
        with pytest.raises(SystemExit):
            execute(store, key)
    with store.connection(write=True) as db:
        db.execute("UPDATE jobs SET pid=NULL,updated=0 WHERE id=?", (key,))
    queue.Dispatcher(store).recover()
    assert store.job(key)["status"] == "interrupted"
    # The second slot was damaged. The previous fully verified slot remains usable.
    location = store.directory("run", key)
    (location / "recovery-1.safetensors").write_bytes(b"broken")
    queue.control(store, key, "resume", {}, None)
    done = execute(store, key)
    assert done["attempt"] == 2
    events = history(store, key)
    assert any("повреждена" in w for w in events["warnings"])
    assert [e["step"] for e in events["metrics"]] == list(range(1, done["result"]["step"] + 1))


def test_transfer_and_model_integrity(store, tmp_path):
    import torch
    from forge.vision.weights import read_model
    ds = item(store, "import", paths=[str(generated(tmp_path / "set"))])
    cfg = dict(size=32, epochs=1, threads=1, optimizer="sgd", scheduler="constant")
    model = item(store, "train", dataset=ds["id"], **cfg)
    other = item(store, "import", task="detection", demo=True)
    adapted = item(store, "train", dataset=other["id"], base=model["id"], freeze=True, **cfg)
    before, _ = read_model(Path(model["path"]))
    after, _ = read_model(Path(adapted["path"]))
    assert all(torch.equal(value, after.encoder.state_dict()[key]) for key, value in before.encoder.state_dict().items())
    assert after.task == "detection"
    out = Path(item(store, "export", model=model["id"])["path"])
    (out / "model.safetensors").write_bytes(b"not a checkpoint")
    with pytest.raises(ValueError, match="сумма"):
        read_model(out)
    cfg = json.loads((out / "model.json").read_text(encoding="utf-8"))
    cfg.update(sha256=hashlib.sha256(b"not a checkpoint").hexdigest())
    (out / "model.json").write_text(json.dumps(cfg))
    with pytest.raises(ValueError, match="Safetensors"):
        read_model(out)


def test_bounded_options_cpu_and_memory_recovery(store, tmp_path, monkeypatch):
    import torch
    from forge.vision.train import precision_for

    ds = item(store, "import", paths=[str(generated(tmp_path / "set"))])
    for invalid in [dict(batch_size=0), dict(batch_size=True), dict(epochs=1001), dict(architecture="http://bad"),
                    dict(optimizer="unknown"), dict(size=2048), dict(learning_rate=float("nan")),
                    dict(precision="fp16"), dict(freeze=True), dict(device="cuda:-3"), dict(seed=-1)]:
        with pytest.raises(ValueError):
            prepare(store, "vision_train", {"dataset": ds["id"], **invalid})
    params, device = prepare(store, "vision_train", dict(dataset=ds["id"], epochs=1))
    assert device == "cpu"
    plan = estimate(params, {"ram": {"free": 1 << 20}})
    assert plan["recommended_batch"] == 0
    with pytest.raises(ValueError, match="оперативной памяти"):
        check_resources(store, plan, store.settings(), available=1 << 20)
    with pytest.raises(ValueError, match="места"):
        check_resources(store, plan, store.settings(), disk_free=1)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(ValueError, match="CUDA"):
        precision_for("cuda:0", "auto")
    failed = submit(store, "train", dataset=ds["id"], limits={"ram_gb": .1})
    assert "памяти" in execute(store, failed["id"], "failed")["error"]


def test_optional_source_never_replaces_dataset_and_file_is_hashed(store, tmp_path):
    from forge.vision.config import source_card
    data = item(store, "import", paths=[str(generated(tmp_path / "set"))])
    key = new_id()
    root = store.directory("download", key)
    root.mkdir()
    (root / "model.safetensors").write_bytes(b"damaged")
    store.register("download", "ResNet", root, source_card(store)["source"], key=key)
    request = dict(dataset=data["id"], download=key, architecture="resnet18",
                   size=64, batch_size=1, threads=1, epochs=1, freeze=True)
    settings, _ = prepare(store, "vision_train", request)
    assert settings["dataset"] == data["id"] and settings["download"] == key
    bad = submit(store, "train", **request)
    assert "сумма" in execute(store, bad["id"], "failed")["error"]


def test_tutorial_first_image_requires_annotation_and_rechecks_values(store):
    data = item(store, "import", demo=True, task="detection", tutorial=True)
    row = manifest(data)["rows"][0]
    assert not row["reviewed"] and not row["annotations"]
    assert data["meta"]["reviewed"] == data["meta"]["count"] - 1
    job = submit(store, "train", dataset=data["id"], epochs=1, size=32)
    with store.connection(write=True) as db:
        db.execute("UPDATE jobs SET params=json_set(params, '$.train.size', 16384) WHERE id=?", (job["id"],))
    assert "разрешение" in execute(store, job["id"], "failed")["error"]


def test_best_model_can_be_repaired_from_same_epoch(store, tmp_path, monkeypatch):
    ds = item(store, "import", paths=[str(generated(tmp_path / "source"))])
    key = submit(store, "train", dataset=ds["id"], epochs=2, size=32, threads=1)["id"]
    original = Progress.emit
    requested = []

    def pause(ctx, event):
        original(ctx, event)
        if event.get("type") == "checkpoint" and event["epoch"] == 1 and not requested:
            requested.append(True)
            queue.control(ctx.store, key, "pause", {}, None)
            ctx.last_poll = 0

    monkeypatch.setattr(Progress, "emit", pause)
    held = execute(store, key, "paused")
    assert held["result"]["epoch"] == 1
    root = store.directory("run", key)
    selected = root / "best-0.safetensors"
    expected = hashlib.sha256(selected.read_bytes()).hexdigest()
    selected.write_bytes(b"damaged")
    queue.control(store, key, "resume", {}, None)
    execute(store, key)
    assert hashlib.sha256(selected.read_bytes()).hexdigest() == expected


def test_resnet_checkpointing_keeps_gradients_and_updates_batch_stats_once():
    import torch
    from forge.vision.net import VisionNet
    torch.manual_seed(27)
    torch.set_num_threads(1)
    cfg = dict(architecture="resnet18", task="classification", size=64, classes=["a", "b"])
    net = VisionNet(cfg).train()
    sample = torch.randn(1, 3, 64, 64)
    net(sample).square().mean().backward()
    bn = net.encoder.bn1
    expected = net.encoder.conv1.weight.grad.detach().clone()
    net.zero_grad()
    net.use_checkpoint = True
    net(sample).square().mean().backward()
    assert bn.num_batches_tracked.item() == 2
    assert torch.equal(net.encoder.conv1.weight.grad, expected)
