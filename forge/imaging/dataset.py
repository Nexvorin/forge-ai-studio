"""Immutable image sets. Input names never become output paths."""
import io
import tempfile
from contextlib import contextmanager
from pathlib import Path

from forge.data.common import available, checkpoint, progress, sha256
from forge.images import atomic_bytes, atomic_json, image_digest, load_image, preview
from forge.ml.checkpoints import read_json
from forge.paths import local_path, managed
from forge.store import new_id

from . import index
from .settings import (BAD_DATA, DATA, MAX_RECORDS, MODEL, RESULT,
                       bounded, require, text, validate_source)


@contextmanager
def publish(destination):
    """Expose the directory as one unit. Never overwrite an existing version."""
    dest = local_path(destination, exists=False)
    require(not dest.exists(), "Такая версия уже сохранена. Создайте новый запуск.")
    available(dest.parent)
    with tempfile.TemporaryDirectory(dir=dest.parent, prefix=".image-") as stage:
        yield Path(stage)
        Path(stage).rename(dest)


def output_directory(ctx, kind, key):
    dest = ctx.store.directory(kind, key)
    if ctx.job["attempt"] > 1 and dest.exists():
        # A previous attempt can exit between rename and the SQLite transaction.
        # Never reuse, trust or delete an unregistered directory.
        ctx.warn("Найдена незарегистрированная версия. Результат сохранится в отдельной папке.")
        return ctx.store.directory(kind, new_id())
    return dest


def png_bytes(image):
    buf = io.BytesIO()
    clean = image.copy()
    clean.info.clear()
    clean.save(buf, "PNG", compress_level=3)
    return buf.getvalue()


def resize_image(image, change):
    from PIL import Image

    if "crop" in change:
        w, h = image.size
        left, top, right, bottom = change["crop"]
        box = round(w * left), round(h * top), round(w * right), round(h * bottom)
        require(box[2] > box[0] and box[3] > box[1], "Пустая область кадрирования. Расширьте рамку.")
        image = image.crop(box)
    if "resize" in change:
        size = tuple(change["resize"])
        if change.get("keep_ratio", True):
            scale = min(size[0] / image.width, size[1] / image.height)
            size = tuple(max(1, round(length * scale)) for length in image.size)
        image = image.resize(size, Image.Resampling.LANCZOS)
    return image


def quality(image):
    from PIL import ImageStat

    miniature = image.copy()
    miniature.thumbnail((128, 128))
    flags = []
    if min(image.size) < 32:
        flags.append("tiny")
    if max(image.size) > min(image.size) * 4:
        flags.append("aspect")
    if max(ImageStat.Stat(miniature).stddev) < 4:
        flags.append("flat")
    return flags


def demo_picture(index, english):
    """An original, synthetic training corpus. Never used as an inference shortcut."""
    import numpy as np
    from PIL import Image

    # Six deterministic views of each of the nine atmosphere/landscape combinations.
    scene, palette = (index // 3) % 3, index % 3
    rng = np.random.default_rng(20261228 + index)
    colors = np.array([
        [[54, 25, 125], [194, 110, 228], [255, 202, 170], [180, 95, 190], [28, 17, 74]],
        [[14, 63, 135], [37, 177, 195], [237, 253, 202], [19, 151, 148], [6, 25, 64]],
        [[162, 34, 96], [255, 102, 80], [255, 222, 130], [230, 87, 67], [62, 16, 62]],
    ], dtype=np.float32)[palette]
    x, y = np.linspace(0, 1, 192)[None, :], np.linspace(0, 1, 144)[:, None]
    tone = np.clip(y * 3.65 - x * 0.18 + rng.uniform(-0.06, 0.06), 0, 2)
    sky = np.stack([np.interp(tone, (0, 1, 2), colors[:3, c]) for c in range(3)], axis=-1)
    center = (0.25, 0.7, 0.5)[scene] + rng.uniform(-0.04, 0.04)
    radius = np.hypot((x - center) * 4/3, y - 0.33 + rng.uniform(-0.025, 0.025))
    sky += (55 * np.exp(-5 * radius))[:, :, None]
    sky[radius < 0.087] = (255, 246, 202)
    for layer in range(5):
        phase = rng.uniform(-0.03, 0.03)
        if scene == 0:
            height = 0.54 - (0.25 - layer * 0.025) * np.abs(np.sin((x + phase) * 5 + layer))
            height += np.interp(x, np.linspace(0, 1, 31), rng.normal(0, 0.022, 31))
        elif scene == 1:
            height = 0.47 + 0.085 * np.sin(x * 7 + phase * 7 + layer * 1.65)
            height += 0.045 * np.sin(12 * x - layer)
        else:
            height = 0.55 - 0.38 * np.power(2 * np.abs(x - center), 1.5)
            height += 0.026 * np.sin((x + phase) * 21 - layer)
        silhouette = y > (height + layer * 0.098)
        mix = layer / 4
        sky[silhouette] = colors[3] * (1-mix) + colors[4] * mix
    rus = ("фиолетовая", "бирюзовая", "коралловая") if scene == 2 else ("фиолетовые", "бирюзовые", "коралловые")
    caption = (("violet", "turquoise", "coral") if english else rus)[palette]
    caption += " " + (("mountains", "waves", "valley") if english else ("горы", "волны", "долина"))[scene]
    return Image.fromarray(np.uint8(np.clip(sky, 0, 255))), caption


def read_entry(store, dataset):
    item = store.item(dataset, DATA)
    folder = Path(item["path"])
    file = managed(folder, "dataset.json")
    require(file.is_file() and file.stat().st_size <= 16 << 20 and
            sha256(file) == item["meta"]["dataset_hash"], BAD_DATA)
    data = read_json(file, 16 << 20)
    rows = data.get("rows")
    require(data.get("format") == "forge-images-v1" and isinstance(rows, list) and
            len(rows) == item["meta"]["count"] and 1 <= len(rows) <= MAX_RECORDS, BAD_DATA)
    return folder, data


def read_picture(folder, rows, index):
    bounded(index, 0, len(rows) - 1)
    image = load_image(managed(folder, f"{index:04d}.png"))
    require(image_digest(image) == rows[index]["digest"], BAD_DATA)
    return image


def _sidecar(path):
    side = local_path(path.with_suffix(".txt"), exists=False)
    if not side.is_file():
        return ""
    require(side.stat().st_size <= 8192, "Ожидается короткая подпись UTF-8 в соседнем файле TXT.")
    with side.open("rb") as stream:
        return text(stream.read(8193).decode("utf-8-sig"))


def _combined(row, rules, direct):
    if direct.get("exclude"):
        return direct
    merged = {}
    shape = f"{row['width']}×{row['height']}"
    for rule in rules:
        if rule["group"] and rule["group"] != shape:
            continue
        if "tags" in rule and "tags" not in direct:
            prior = [] if rule["replace_tags"] else merged.get("tags", row["tags"])
            merged["tags"] = list(dict.fromkeys([*prior, *rule["tags"]]))
        for key in ("caption", "resize", "keep_ratio"):
            if key in rule:
                merged[key] = rule[key]
    result = merged | direct
    require(len(result.get("tags", [])) <= 24, "Оставьте до 24 тегов на изображение.")
    return result


def _inputs(ctx, p, counts, stage):
    if p["source"] == "demo":
        for i in range(54):
            checkpoint(ctx.control)
            image, caption = demo_picture(i, p["language"] == "en")
            yield image, caption, [], f"{i+1:02d}", i, 54
    elif p["source"] == "files":
        with index.input_list(stage, ctx, p["paths"], p["max_images"]) as (total, paths):
            for i, path in enumerate(paths):
                checkpoint(ctx.control)
                progress(ctx.emit, "Подготовка изображений", i, total)
                try:
                    image = load_image(path)
                except (OSError, ValueError):
                    counts["corrupt"] += 1
                    continue
                try:
                    caption = _sidecar(path) if p["sidecars"] else ""
                except (OSError, ValueError, UnicodeError):
                    counts["bad_captions"] += 1
                    caption = ""
                yield image, caption, [], path.name[:180], i, total
    else:
        with index.catalog(ctx.store, p["dataset"], ctx.control) as rows:
            if p["source"] == "caption":
                from .captions import iter_captions

                def pairs():
                    for row in rows:
                        checkpoint(ctx.control)
                        yield row, rows.picture(row["index"], row)

                for row, image, caption in iter_captions(ctx, p, pairs()):
                    yield image, text(caption), row["tags"], row["name"], row["index"], len(rows)
                return
            changes = {r["index"]: r for r in p["changes"]}
            for i, row in enumerate(rows):
                checkpoint(ctx.control)
                change = _combined(row, p.get("groups", []), changes.get(i, {}))
                if change.get("exclude"):
                    counts["excluded"] += 1
                    continue
                new_image = resize_image(rows.picture(i, row), change)
                yield (new_image, change.get("caption", row["caption"]), change.get("tags", row["tags"]),
                       row["name"], i, len(rows))


def import_data(ctx, p):
    out = output_directory(ctx, DATA, p["output_id"])
    counts = dict(corrupt=0, duplicates=0, excluded=0, bad_captions=0, quality=0, captioned=0)
    count = pixels = 0
    reserve = max(0, int((getattr(ctx, "limits", {}).get("disk_gb") or 0) * (1 << 30)) - (128 << 20))
    with publish(out) as stage:
        with index.writer(stage, ctx.control) as insert:
            for image, caption, tags, name, i, total in _inputs(ctx, p, counts, stage):
                progress(ctx.emit, "Подготовка изображений", i + 1, total)
                w, h = image.size
                flags = quality(image)
                row = dict(index=count, width=w, height=h, digest=image_digest(image), issues=flags,
                           caption=caption, tags=tags, name=name)
                if not insert(row):
                    counts["duplicates"] += 1
                    continue
                available(stage, reserve + w*h*4 + (1 << 20))
                raw = png_bytes(image)
                require(len(raw) <= 32 << 20, "После преобразования PNG больше 32 МиБ. Сначала уменьшите изображение.")
                file = managed(stage, index.frame_name(count))
                file.parent.mkdir(exist_ok=True)
                atomic_bytes(file, raw)
                count += 1
                pixels += w*h
                counts["quality"] += bool(flags)
                counts["captioned"] += bool(caption or tags)
        digest = sha256(stage / "dataset.json")
    previous = ctx.store.item(p["dataset"], DATA)["meta"].get("revision", 1) if p.get("dataset") else 0
    meta = dict(count=count, parent=p.get("dataset"), revision=previous+1, job_id=ctx.key, dataset_hash=digest,
                indexed=count > index.INLINE_ROWS, pixels=pixels, demo=p["source"] == "demo", **counts)
    ctx.store.register(DATA, ctx.job["name"], out, meta, key=p["output_id"])
    return dict(item_id=p["output_id"], **meta)


def page(store, p):
    with index.catalog(store, p["id"]) as rows:
        return rows.page(p.get("offset", 0), p.get("limit", 54), p.get("group", ""))


def original(store, key, change):
    from .settings import edit_record
    with index.catalog(store, key) as rows:
        change = edit_record(change, len(rows))
        return resize_image(rows.picture(change["index"]), change)


def thumbnail(store, p):
    item = store.item(p["id"])
    folder = Path(item["path"])
    size = bounded(p.get("size", 320), 32, 1024)
    if item["kind"] == DATA:
        index = bounded(p.get("index", 0), 0, item["meta"]["count"] - 1)
        from .index import frame_name
        file = managed(folder, frame_name(index) if item["meta"].get("indexed") else f"{index:04d}.png")
    elif item["kind"] == RESULT:
        require(p.get("part", "result") in ("result", "input", "mask"))
        file = managed(folder, p.get("part", "result") + ".png")
    else:
        require(item["kind"] == MODEL)
        file = managed(folder, "cover.png")
        if not file.exists():
            return {"image": None}
    return {"image": preview(load_image(file), size)}


def input_image(store, source, width, height):
    from PIL import Image, ImageOps

    src = validate_source(source)
    if "path" in src:
        path = local_path(src["path"])
    else:
        entry = store.item(src["item"], RESULT)
        path = managed(Path(entry["path"]), "input.png" if src["input"] else "result.png")
        image = load_image(path)
        require(image_digest(image) == entry["meta"]["input_digest" if src["input"] else "digest"], BAD_DATA)
        return ImageOps.fit(image, (width, height), method=Image.Resampling.LANCZOS)
    return ImageOps.fit(load_image(path), (width, height), method=Image.Resampling.LANCZOS)


def paint_mask(strokes, width, height):
    from PIL import Image, ImageDraw

    image = Image.new("L", (width, height))
    draw = ImageDraw.Draw(image)
    for stroke in strokes:
        coords = [(round(x * (width-1)), round(y * (height-1))) for x, y in stroke["points"]]
        fill = 0 if stroke.get("erase") else 255
        diameter = max(1, round(stroke["size"] * min(width, height)))
        radius = diameter // 2
        if len(coords) > 1:
            draw.line(coords, fill, diameter, joint="curve")
        for x, y in (coords[0], coords[-1]):
            draw.ellipse((x-radius, y-radius, x+radius, y+radius), fill)
    require(image.getbbox() is not None, "Закрасьте кистью область замены.")
    return image


def export_data(ctx, item, stage):
    with index.catalog(ctx.store, item["id"], ctx.control) as rows:
        for i, row in enumerate(rows):
            checkpoint(ctx.control)
            image = rows.picture(i, row)
            available(stage, image.width * image.height * 4)
            file = managed(stage, index.frame_name(i) if rows.db is not None else f"{i:04d}.png")
            file.parent.mkdir(exist_ok=True)
            atomic_bytes(file, png_bytes(image))
            caption = " ".join((row["caption"], *row["tags"])).strip()
            atomic_bytes(file.with_suffix(".txt"), caption.encode("utf-8"))
            progress(ctx.emit, "Экспорт изображений", i + 1, len(rows))
        if rows.db is not None:
            import shutil
            with managed(rows.folder, "frames.sqlite").open("rb") as src, managed(stage, "frames.sqlite").open("xb") as dst:
                shutil.copyfileobj(src, dst, length=1 << 20)
            require(sha256(stage / "frames.sqlite", ctx.control) == rows.spec["index_hash"], BAD_DATA)
        atomic_json(stage / "dataset.json", rows.spec)
