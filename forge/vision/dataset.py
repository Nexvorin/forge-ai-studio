"""Content-addressed image copies and immutable label revisions shared by the editor and workers."""
from collections import Counter, defaultdict
import hashlib
import io
import math
from pathlib import Path
import random
import shutil
import time

from ..data.common import checkpoint
from ..images import atomic_bytes, image_digest, image_files, load_image, preview
from ..paths import PROJECT, identifier, local_path, managed
from ..store import dump, get
from .exchange import import_labels
from .schema import (MAX_INDEX, SPLITS, TASKS, check, choice, code, decode_json, encoded, flag,
                     image_path, integer, names, read_file, scalar, shapes)


def options(params):
    check(isinstance(params, dict))
    demo = flag(params.get("demo", False))
    task = choice(params.get("task", "classification"), TASKS)
    fmt = choice(params.get("format", "folders"), ("folders", "coco", "yolo", "masks", "forge"))
    paths, annotations = [], None
    if not demo:
        values = params.get("paths")
        check(isinstance(values, list) and 1 <= len(values) <= 5000,
              "Выберите папку с изображениями или перетащите до 5000 файлов.")
        paths = [str(local_path(value)) for value in values]
        if fmt == "forge":
            check(len(paths) == 1 and Path(paths[0]).is_dir(), "Выберите папку экспорта Forge.")
        elif fmt != "folders":
            check(task != "classification", "Для классификации выберите папки с названиями классов.")
            path = local_path(params.get("annotations"))
            check(path.is_dir() if fmt != "coco" else path.is_file() and path.suffix.lower() == ".json",
                  "Укажите файл COCO JSON или папку с разметкой YOLO или PNG.")
            annotations = str(path)
    else:
        fmt = "folders"
    tutorial = demo and task == "detection" and flag(params.get("tutorial", False))
    return dict(task=task, demo=demo, tutorial=tutorial, format=fmt, paths=paths, annotations=annotations,
                seed=integer(params.get("seed", 42)), validation=scalar(params.get("validation", .2), 0, .45),
                test=scalar(params.get("test", .1), 0, .45), language=choice(params.get("language", "ru"), ("ru", "en")))


def assign_splits(rows, seed, validation, test):
    """Split after deduplication. Never distribute members of a visually similar group."""
    groups = defaultdict(list)
    for row in rows:
        groups[row.get("group", row["hash"])].append(row)
    strata = defaultdict(list)
    for key, group in sorted(groups.items()):
        representative = min(group, key=lambda member: member["hash"])
        strata[representative["label"]].append(key)
    rng = random.Random(seed)
    for category in strata.values():
        rng.shuffle(category)
        n = len(category)
        n_val = min(n - 1, max(int(validation > 0), round(n * validation)))
        n_test = min(n - n_val - 1, max(int(test > 0), round(n * test)))
        for index, key in enumerate(category):
            split = "validation" if index < n_val else "test" if index < n_val + n_test else "train"
            for row in groups[key]:
                row["split"] = split


def _similar(image, lookup, sha):
    # A match is advisory only. Preserve the images, group near-identical resizes in one split.
    from PIL import Image
    small = image.resize((9, 8), Image.Resampling.BILINEAR)
    rgb = small.tobytes()
    gray = small.convert("L").tobytes()
    key = bytes(gray[i] > gray[i - 1] for i in range(len(gray)) if i % 9)
    for pixels, first in lookup[key]:
        if sum(abs(a - b) for a, b in zip(rgb, pixels)) <= 1.5 * len(rgb):
            return first
    if len(lookup[key]) < 8:
        lookup[key].append((rgb, sha))
    return sha


class OversizedImage(ValueError):
    """A valid image that cannot fit the managed PNG size limit."""


def image_row(root, image, name, sha, label, annotations, reviewed):
    out = io.BytesIO()
    image.save(out, format="PNG", compress_level=2)
    if out.tell() > 32 << 20:
        raise OversizedImage("После преобразования в PNG файл превышает 32 МиБ. Уменьшите разрешение.")
    row = dict(name=name, hash=sha, width=image.width, height=image.height, label=label,
               reviewed=reviewed, annotations=annotations)
    path = image_path(root, row)
    if path.exists():
        check(image_digest(load_image(path)) == sha, "Копия изображения повреждена. Повторите импорт отдельно.")
    else:
        atomic_bytes(path, out.getbuffer())
    return row


def verify_row(root, row):
    image = load_image(image_path(root, row))
    check((image.width, image.height) == (row["width"], row["height"]) and image_digest(image) == row["hash"],
          "Изображение изменилось после импорта. Импортируйте новую версию.")
    return image


def validate_index(index):
    check(isinstance(index, dict) and index.get("version") == 1, "Неизвестный формат набора Forge Vision.")
    classes, task = names(index["classes"]), choice(index["task"], TASKS)
    check(isinstance(index["rows"], list) and 0 < len(index["rows"]) <= 50_000)
    seen, groups, rows = set(), {}, []
    for raw in index["rows"]:
        sha = code(raw["hash"])
        group = code(raw.get("group", sha))
        split = choice(raw["split"], SPLITS)
        check(sha[:32] not in seen and groups.setdefault(group, split) == split,
              "В наборе Forge повторяется изображение или группа попала в разные выборки.")
        seen.add(sha[:32])
        width, height = integer(raw["width"], 1, 16_384), integer(raw["height"], 1, 16_384)
        check(width * height <= 24_000_000)
        name = raw["name"]
        check(isinstance(name, str) and 1 <= len(name) <= 255 and name.isprintable()
              and not {":", "\\", "/"}.intersection(name) and name not in (".", ".."))
        review = flag(raw["reviewed"])
        label = integer(raw["label"], 0, len(classes)-1) if task == "classification" else None
        row = dict(name=name, hash=sha, width=width, height=height, label=label, reviewed=review,
                   annotations=shapes(raw.get("annotations", []), len(classes)), split=split)
        if group != sha:
            row["group"] = group
        rows.append(row)
    return dict(version=1, classes=classes, task=task, rows=rows)


def revision_path(root, revision):
    return managed(root, "versions/" + code(revision)[:32] + ".json")


def read_index(root, revision):
    data = read_file(revision_path(root, revision), MAX_INDEX)
    check(hashlib.sha256(data).hexdigest() == revision, "Повреждена версия разметки. Импортируйте сохранённую копию.")
    return validate_index(decode_json(data))


def write_index(root, data):
    rev, raw = encoded(data)
    path = revision_path(root, rev)
    if path.exists():
        check(read_file(path, MAX_INDEX) == raw, "Повреждена версия разметки. Импортируйте сохранённую копию.")
    else:
        atomic_bytes(path, raw)
    return rev


def summarize(index, revision):
    rows, classes = index["rows"], index["classes"]
    cls = index["task"] == "classification"
    counts = [0] * len(classes)
    splits, reviewed = Counter(), Counter()
    present = {s: set() for s in SPLITS}
    for row in rows:
        if cls:
            counts[row["label"]] += 1
        else:
            for obj in row["annotations"]:
                counts[obj["label"]] += 1
        splits[row["split"]] += 1
        if row["reviewed"]:
            reviewed[row["split"]] += 1
            labels = [row["label"]] if cls else [obj["label"] for obj in row["annotations"]]
            present[row["split"]].update(labels)
    return dict(count=len(rows), classes=classes, task=index["task"], revision=revision,
                counts=counts, imbalance=max(counts) > max(1, min(counts)) * 2 or 0 in counts,
                reviewed=sum(reviewed.values()), ready={s: reviewed[s] for s in SPLITS},
                represented={s: len(present[s]) for s in SPLITS},
                splits={s: splits[s] for s in SPLITS}, annotated=sum(bool(r["annotations"]) for r in rows),
                **{s: splits[s] for s in SPLITS})


def edit(store, params):
    """Compare-and-swap on the revision prevents one window from discarding another edit."""
    item = store.item(params["dataset"], "vision_dataset")
    root, revision = Path(item["path"]), code(params["revision"])
    check(item["meta"]["revision"] == revision, "Разметка уже изменилась в другом окне. Обновите набор.")
    index = read_index(root, revision)
    rows = index["rows"]
    row = rows[integer(params["index"], 0, len(rows) - 1)]
    classes = names(params.get("classes", index["classes"]))
    if index["task"] == "classification":
        row["label"] = integer(params["label"], 0, len(classes) - 1)
    else:
        row["annotations"] = shapes(params["annotations"], len(classes))
    row["reviewed"] = True
    if len(classes) < len(index["classes"]):
        check(all((r["label"] is None or r["label"] < len(classes)) and
                  all(obj["label"] < len(classes) for obj in r["annotations"]) for r in rows),
              "Удаляемый класс ещё используется. Сначала измените разметку.")
    index["classes"] = classes
    new_revision = write_index(root, index)
    with store.connection(write=True) as db:
        current = get(db, "items", item["id"])
        check(current["meta"]["revision"] == revision, "Разметка уже изменилась в другом окне. Обновите набор.")
        meta = {**current["meta"], **summarize(index, new_revision)}
        db.execute("UPDATE items SET meta=?,updated=? WHERE id=?", (dump(meta), time.time(), item["id"]))
    return dict(row=row, meta=meta)


def shapes_demo(seed, index):
    """Reproducible, generated training images with exact object labels and no accompanying weights."""
    from PIL import Image, ImageDraw

    rng = random.Random(seed * 1000 + index)
    size = 160
    image = Image.new("RGB", (size, size), tuple(rng.randint(9, 52) for _ in range(3)))
    draw = ImageDraw.Draw(image)
    objects = []
    for j, (x, y) in enumerate(rng.sample([(0, 0), (0, 80), (80, 0), (80, 80)], 1 + index % 3)):
        x += 8 + rng.randrange(14)
        y += 8 + rng.randrange(14)
        w, h = rng.randint(32, 54), rng.randint(32, 54)
        label = (index + j) % 2
        if label:
            points = [(x, y), (x+w, y), (x+w, y+h), (x, y+h)]
            color = (rng.randint(38, 90), rng.randint(190, 245), rng.randint(141, 200))
        else:
            points = [(x + w/2 + w/2 * math.cos(k * math.pi/16),
                       y + h/2 + h/2 * math.sin(k * math.pi/16)) for k in range(32)]
            color = (rng.randint(182, 230), rng.randint(88, 125), rng.randint(211, 255))
        draw.polygon(points, fill=color)
        objects.append(dict(kind="polygon", label=label, points=[[u/size, v/size] for u, v in points]))
    return image, objects


def pet_sources():
    base = managed(PROJECT, "examples/pets")
    sources = decode_json(read_file(managed(base, "sources.json"), 256 << 10))
    check(isinstance(sources, list) and len(sources) == 48, "Неполный учебный набор. Проверьте установку.")
    entries = []
    for i, record in enumerate(sources):
        name = ("dogs/" if i >= 24 else "cats/") + f"{i % 24 + 1:02}.jpg"
        check(record["file"] == name and record["license"] == "CC0-1.0")
        path = managed(base, name)
        check(hashlib.sha256(read_file(path, 1 << 20)).hexdigest() == code(record["sha256"]),
              "Проверка фотографии учебного набора не пройдена. Восстановите установку.")
        entries.append(path)
    return entries


def folder_labels(paths, files):
    root = Path(paths[0]) if len(paths) == 1 and Path(paths[0]).is_dir() else None
    labels = []
    for file in files:
        if root and file.parent != root:
            labels.append(file.relative_to(root).parts[0])
        else:
            labels.append(file.parent.name or "Class 1")
    return labels


def import_dataset(ctx):
    store = ctx.store
    p, job = ctx.job["params"], ctx.job
    root = store.directory("vision_dataset", p["output_id"])
    root.mkdir(exist_ok=True)
    for folder in ("images", "versions"):
        managed(root, folder).mkdir(exist_ok=True)
    ctx.stage("Проверка изображений")
    demo, task = p["demo"], p["task"]
    cls = task == "classification"
    en = p["language"] == "en"
    duplicates = conflicts = similar = bad = 0
    issues = []
    if p["format"] == "forge":
        origin = local_path(p["paths"][0])
        data = validate_index(decode_json(read_file(managed(origin, "dataset.json"), MAX_INDEX)))
        for i, row in enumerate(data["rows"]):
            checkpoint(ctx.control)
            image = verify_row(origin, row)
            image_row(root, image, row["name"], row["hash"], row["label"], row["annotations"], row["reviewed"])
            ctx.emit(dict(stage="Проверка изображений", done=i+1, total=len(data["rows"])))
    else:
        if demo and cls:
            files = pet_sources()
            categories = ["Cat", "Dog"] if en else ["Кошка", "Собака"]
            labels = [categories[int(file.parent.name == "dogs")] for file in files]
        elif demo:
            files = [None] * 48
            categories = ["Ellipse", "Rectangle"] if en else ["Эллипс", "Прямоугольник"]
        else:
            files = image_files(p["paths"])
            if cls:
                labels = folder_labels(p["paths"], files)
            else:
                categories = ["Object" if en else "Объект"]
        rows, seen, similarity = [], {}, defaultdict(list)
        for i, file in enumerate(files):
            checkpoint(ctx.control)
            ctx.emit(dict(stage="Проверка изображений", done=i, total=len(files)))
            if file is None:
                image, annotations = shapes_demo(p["seed"], i)
                if p.get("tutorial") and i == 0:
                    annotations = []
                name = f"shape-{i+1:03}.png"
            else:
                try:
                    image = load_image(file)
                except (ValueError, OSError):
                    if demo:
                        raise
                    bad += 1
                    if len(issues) < 20:
                        issues.append(file.name)
                    continue
                name = file.parent.name + "-" + file.name if demo else file.name
                annotations = []
            sha = image_digest(image)
            label = labels[i].strip() if cls else None
            if sha in seen:
                duplicates += 1
                conflicts += int(seen[sha] != label)
                continue
            if i % 32 == 0:
                check(shutil.disk_usage(root).free > (ctx.limits["disk_gb"] * (1 << 30)) + (64 << 20),
                      "Не хватает места для импорта с сохранением резерва.")
            try:
                reviewed = (cls or demo) and not (p.get("tutorial") and i == 0)
                row = image_row(root, image, name, sha, label, annotations, reviewed)
            except OversizedImage:
                if demo:
                    raise
                bad += 1
                if len(issues) < 20:
                    issues.append(name)
                continue
            seen[sha] = label
            group = _similar(image, similarity, sha)
            if group != sha:
                row["group"] = group
                similar += 1
            rows.append(row)
        check(rows, "В наборе нет пригодных изображений. Проверьте формат, размеры и целостность файлов.")
        if cls:
            # Derive classes only from accepted frames. A corrupt-only folder or a
            # second copy under another label must not create an untrainable class.
            if not demo:
                categories = names(sorted({r["label"] for r in rows}, key=str.casefold))
            label_ids = {name: index for index, name in enumerate(categories)}
            for row in rows:
                row["label"] = label_ids[row["label"]]
        if p["annotations"]:
            categories = import_labels(local_path(p["annotations"]), p["format"], rows, task)
        assign_splits(rows, p["seed"], p["validation"], p["test"])
        data = validate_index(dict(version=1, task=task, classes=categories, rows=rows))
    checkpoint(ctx.control)
    revision = write_index(root, data)
    meta = summarize(data, revision)
    meta.update(duplicates=duplicates, conflicts=conflicts, similar=similar, corrupt=bad, issues=issues,
                seed=p["seed"], demo=demo, pets=demo and cls, tutorial=p.get("tutorial", False))
    key = store.register("vision_dataset", job["name"], root, meta, key=p["output_id"], replace=True)
    return dict(item_id=key, count=meta["count"], revision=revision, task=data["task"])


def augment(image, params, rng):
    from PIL import ImageEnhance, ImageOps

    flip = params["flip"] and rng.random() < .5
    if flip:
        image = ImageOps.mirror(image)
    for key, transform in [("brightness", ImageEnhance.Brightness), ("contrast", ImageEnhance.Contrast),
                           ("color", ImageEnhance.Color)]:
        amount = params[key]
        if amount:
            image = transform(image).enhance(1 + rng.uniform(-amount, amount))
    return image, flip


def augment_params(params):
    return dict(flip=flag(params.get("flip", True)), brightness=scalar(params.get("brightness", .1), 0, .5),
                contrast=scalar(params.get("contrast", .1), 0, .5), color=scalar(params.get("color", .05), 0, .5))


def show(store, action, params):
    item = store.item(identifier(params["id"]))
    if item["kind"] == "vision_model":
        if not item["meta"].get("dataset"):
            return {"image": None}
        item = store.item(item["meta"]["dataset"], "vision_dataset")
    check(item["kind"] == "vision_dataset")
    root, meta = Path(item["path"]), item["meta"]
    data = read_index(root, meta["revision"])
    rows = data["rows"]
    index = integer(params.get("index", 0), 0, len(rows) - 1)
    size = integer(params.get("size", 640), 32, 1536)
    if action == "vision_page":
        offset = integer(params.get("offset", 0), 0, len(rows) - 1)
        limit = integer(params.get("limit", 8), 1, 16)
        page = []
        for i in range(offset, min(offset + limit, len(rows))):
            row = rows[i]
            page.append(dict(index=i, image=preview(verify_row(root, row), min(size, 240)), name=row["name"],
                             label=row["label"], split=row["split"], reviewed=row["reviewed"],
                             objects=len(row["annotations"])))
        return dict(rows=page, revision=meta["revision"])
    row = rows[index]
    image = verify_row(root, row)
    if action == "vision_augment":
        image, flip = augment(image, augment_params(params), random.Random(integer(params.get("seed", 42))))
        return dict(image=preview(image, size), flip=flip)
    if action == "vision_thumbnail":
        return dict(image=preview(image, size))
    return dict(row=row, image=preview(image, size), meta=meta, index=index)
