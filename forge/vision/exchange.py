"""Read bounded COCO, YOLO and indexed PNG labels. External image names are lookup keys only."""
import io
import math
from pathlib import Path, PureWindowsPath

from ..images import atomic_bytes, atomic_json
from ..paths import managed
from .schema import (MAX_MASK_PIXELS, MAX_MASK_RUNS, MAX_SHAPES, bounds, check, decode_json,
                     encoded, integer, mask_object, names, raster, read_file, scalar, shapes)


def _units(annotations):
    return sum(len(obj.get("runs", [])) + 2 * len(obj.get("points", [])) for obj in annotations)


def _limit(total):
    check(total <= 2_500_000, "Слишком много разметки в одном наборе. Разделите его на части.")


def file_key(raw):
    check(isinstance(raw, str) and 0 < len(raw) <= 1024 and "\0" not in raw)
    path = PureWindowsPath(raw)
    check(not path.anchor and ".." not in path.parts and path.name and ":" not in raw,
          "В разметке разрешены только относительные имена изображений.")
    return path.name.casefold()


def classes_file(folder):
    file = managed(folder, "classes.txt")
    check(file.is_file(), "Поместите classes.txt с одним классом в строке рядом с файлами разметки.")
    return names(read_file(file, 64 << 10).decode("utf-8-sig").splitlines())


def unit(value):
    check(math.isfinite(value) and -1e-5 <= value <= 1.00001,
          "Координата выходит за пределы изображения. Исправьте разметку.")
    return max(0., min(1., value))


def parse_yolo(data, count):
    result = []
    for line in data.decode("utf-8-sig").splitlines():
        if not line.strip():
            continue
        tokens = line.split()
        check(len(tokens) == 5 or 7 <= len(tokens) <= 8193 and len(tokens) % 2,
              "Для YOLO укажите класс и четыре координаты рамки или точки полигона.")
        label, values = int(tokens[0]), [scalar(float(v)) for v in tokens[1:]]
        if len(values) == 4:
            cx, cy, w, h = values
            points = [[unit(cx-w/2), unit(cy-h/2)], [unit(cx+w/2), unit(cy+h/2)]]
            kind = "box"
        else:
            points = list(map(list, zip(values[::2], values[1::2])))
            kind = "polygon"
        result.append(dict(kind=kind, points=points, label=label))
        check(len(result) <= MAX_SHAPES, "На один кадр можно добавить до 256 объектов.")
    return shapes(result, count)


def parse_mask(path, row, count):
    from PIL import Image
    import numpy as np

    data = read_file(path, 8 << 20)
    with Image.open(io.BytesIO(data), formats=["PNG"]) as image:
        check(image.mode in ("L", "P") and image.size == (row["width"], row["height"])
              and image.width * image.height <= MAX_MASK_PIXELS and not image.is_animated,
              "Для маски нужен одноканальный или индексный PNG размера фотографии до 4 мегапикселей.")
        image.verify()
    with Image.open(io.BytesIO(data), formats=["PNG"]) as image:
        a = np.asarray(image)
        check(a.max() <= count, "В PNG 0 означает фон, номер класса начинается с 1.")
        annotations = []
        for value in np.unique(a):
            if value:
                annotations.append(mask_object(a == value, int(value) - 1))
                check(_units(annotations) <= 400_000,
                      "Слишком подробная разметка кадра. Уменьшите число объектов или точек.")
        return shapes(annotations, count)


def _coco_mask(segmentation, width, height, label):
    import numpy as np
    # COCO uses a column-first run-length encoding starting with a zero-value run.
    spans = segmentation.get("counts")
    check(segmentation.get("size") == [height, width] and width * height <= MAX_MASK_PIXELS
          and isinstance(spans, list) and 0 < len(spans) <= MAX_MASK_RUNS * 2 + 1,
          "Для COCO нужны полигоны или несжатая маска RLE до 4 мегапикселей.")
    flat = np.zeros(width * height, dtype=np.uint8)
    at = 0
    for i, span in enumerate(spans):
        end = at + integer(span, 0, len(flat) - at)
        if i % 2:
            flat[at:end] = 1
        at = end
    check(at == len(flat), "Длина маски RLE не совпадает с размерами файла.")
    return mask_object(flat.reshape((height, width), order="F"), label)


def _coco_shapes(obj, row, label, task):
    width, height = row["width"], row["height"]
    seg = obj.get("segmentation")
    if task == "segmentation" and seg:
        if isinstance(seg, dict):
            return [_coco_mask(seg, width, height, label)]
        check(isinstance(seg, list) and len(seg) <= MAX_SHAPES)
        polygons = []
        for coords in seg:
            check(isinstance(coords, list) and 6 <= len(coords) <= 8192 and len(coords) % 2 == 0)
            points = [[unit(x / width), unit(y / height)] for x, y in zip(coords[::2], coords[1::2])]
            polygons.append(dict(kind="polygon", points=points, label=label))
        return polygons
    rect = obj.get("bbox")
    check(isinstance(rect, list) and len(rect) == 4, "Для каждого объекта COCO укажите bbox.")
    x, y, w, h = rect
    for value in rect:
        scalar(value, 0, 16384)
    return [dict(kind="box", label=label,
                 points=[[unit(x/width), unit(y/height)], [unit((x+w)/width), unit((y+h)/height)]])]


def import_coco(path, rows, task):
    raw = decode_json(read_file(path, 32 << 20))
    check(isinstance(raw, dict) and all(isinstance(raw.get(k), list) for k in ("images", "categories", "annotations")),
          "В COCO JSON нужны массивы images, categories и annotations.")
    categories = names([cat["name"] for cat in raw["categories"]])
    category_map = {integer(cat["id"]): i for i, cat in enumerate(raw["categories"])}
    check(len(category_map) == len(categories), "В COCO повторяется номер категории.")
    by_name = {r["name"].casefold(): r for r in rows}
    check(len(by_name) == len(rows), "При импорте разметки дайте изображениям разные имена.")
    by_id, used = {}, set()
    for entry in raw["images"]:
        key, name = integer(entry["id"]), file_key(entry["file_name"])
        check(name not in used and key not in by_id, "В COCO повторяется номер или имя файла.")
        row = by_name.get(name)
        if row:
            check(integer(entry["width"]) == row["width"] and integer(entry["height"]) == row["height"],
                  "Размеры в COCO и у изображения не совпадают.")
            row["reviewed"] = True
        used.add(name)
        by_id[key] = row
    check(all(r["reviewed"] for r in rows), "Части изображений нет в COCO. Проверьте имена и папку.")
    total = 0
    for obj in raw["annotations"]:
        image_id = integer(obj["image_id"])
        check(image_id in by_id, "В COCO указан неизвестный номер изображения.")
        row = by_id[image_id]
        if not row:
            continue
        cat = integer(obj["category_id"])
        check(cat in category_map, "В COCO указан неизвестный класс.")
        extra = _coco_shapes(obj, row, category_map[cat], task)
        total += _units(extra)
        _limit(total)
        row["annotations"].extend(extra)
        check(_units(row["annotations"]) <= 400_000,
              "Слишком подробная разметка кадра. Уменьшите число объектов или точек.")
        check(len(row["annotations"]) <= MAX_SHAPES, "На один кадр можно добавить до 256 объектов.")
    for row in rows:
        row["annotations"] = shapes(row["annotations"], len(categories))
    return categories


def import_labels(path, fmt, rows, task):
    try:
        if fmt == "coco":
            return import_coco(path, rows, task)
        categories = classes_file(path)
        keys = [Path(row["name"]).stem for row in rows]
        check(len(set(k.casefold() for k in keys)) == len(keys),
              "При импорте разметки дайте изображениям разные имена.")
        extension = ".txt" if fmt == "yolo" else ".png"
        check(fmt != "yolo" or "classes" not in {k.casefold() for k in keys},
              "Переименуйте файл classes, чтобы не спутать его со списком классов YOLO.")
        total = 0
        for row, key in zip(rows, keys):
            file = managed(path, key + extension)
            if not file.is_file():
                continue
            row["annotations"] = (parse_yolo(read_file(file, 2 << 20), len(categories)) if fmt == "yolo"
                                  else parse_mask(file, row, len(categories)))
            total += _units(row["annotations"])
            _limit(total)
            row["reviewed"] = True
        check(any(r["reviewed"] for r in rows), "Не найдено разметки с соответствующими именами файлов.")
        return categories
    except (UnicodeError, RecursionError, AttributeError, KeyError, TypeError, ArithmeticError, IndexError, OSError) as exc:
        raise ValueError("Разметка не соответствует формату. Проверьте размеры, имена файлов и номера классов.") from exc
    except ValueError as exc:
        if not any("\u0400" <= c <= "\u04ff" for c in str(exc)):
            raise ValueError("В разметке некорректное число или строка.") from exc
        raise


def yolo_line(obj):
    if obj["kind"] == "polygon":
        values = [coordinate for pair in obj["points"] for coordinate in pair]
    else:
        check(obj["kind"] == "box", "Для растровых масок выберите COCO или PNG.")
        x1, y1, x2, y2 = bounds(obj)
        values = [(x1+x2)/2, (y1+y2)/2, x2-x1, y2-y1]
    return " ".join([str(obj["label"])] + [format(x, ".12g") for x in values]) + "\n"


def annotation(obj, row, image_id, key):
    w, h = row["width"], row["height"]
    left, top, right, bottom = bounds(obj)
    bbox = [left*w, top*h, (right-left)*w, (bottom-top)*h]
    area = bbox[2] * bbox[3]
    segmentation = []
    if obj["kind"] == "polygon":
        points = [(x*w, y*h) for x, y in obj["points"]]
        segmentation = [[v for pair in points for v in pair]]
        area = abs(sum(x*v - y*u for (x, y), (u, v) in zip(points, points[1:] + points[:1]))) / 2
    elif obj["kind"] == "mask":
        import numpy as np
        check(w*h <= MAX_MASK_PIXELS, "Для экспорта маски COCO уменьшите изображение до 4 мегапикселей.")
        mask = np.asarray(raster([obj], (w, h))) != 0
        flat = mask.ravel(order="F")
        changes = np.flatnonzero(flat[1:] != flat[:-1]) + 1
        check(len(changes) <= MAX_MASK_RUNS * 2, "Маска слишком сложна для COCO. Выберите PNG.")
        counts = np.diff(changes, prepend=0, append=flat.size).tolist()
        if flat[0]:
            counts.insert(0, 0)
        check(len(counts) <= MAX_MASK_RUNS * 2 + 1, "Маска слишком сложна для COCO. Выберите PNG.")
        segmentation = dict(size=[h, w], counts=counts)
        area = int(flat.sum())
    return dict(id=key, image_id=image_id, category_id=obj["label"] + 1, bbox=bbox, area=area,
                iscrowd=0, segmentation=segmentation)


def export_labels(ctx, root, data, target, fmt):
    from ..data.common import checkpoint
    from .dataset import verify_row

    labels = managed(target, "labels")
    labels.mkdir(exist_ok=True)
    pictures = managed(target, "images")
    pictures.mkdir(exist_ok=True)
    classes, rows = data["classes"], data["rows"]
    check(fmt == "forge" or data["task"] != "classification", "Для классификации выберите набор Forge.")
    check(fmt == "forge" or all(row["reviewed"] for row in rows),
          "Проверьте все кадры перед экспортом. Для черновика выберите формат Forge.")
    atomic_bytes(managed(labels, "classes.txt"), ("\n".join(classes) + "\n").encode())
    coco = dict(images=[], annotations=[], categories=[dict(id=i+1, name=name) for i, name in enumerate(classes)])
    manifest, units = [], 0
    for i, row in enumerate(rows):
        checkpoint(ctx.control)
        key = row["hash"][:32]
        filename = key + ".png"
        clean = io.BytesIO()
        verify_row(root, row).save(clean, format="PNG", compress_level=2)
        atomic_bytes(managed(pictures, filename), clean.getbuffer())
        manifest.append(dict(file="images/" + filename, split=row["split"], label=row["label"]))
        if fmt == "coco":
            coco["images"].append(dict(id=i+1, file_name=filename, width=row["width"], height=row["height"]))
            for obj in row["annotations"]:
                entry = annotation(obj, row, i+1, len(coco["annotations"]) + 1)
                seg = entry["segmentation"]
                units += len(seg["counts"]) if isinstance(seg, dict) else _units([obj])
                _limit(units)
                coco["annotations"].append(entry)
        elif fmt == "yolo":
            text = "".join(yolo_line(obj) for obj in row["annotations"])
            atomic_bytes(managed(labels, key + ".txt"), text.encode())
        elif fmt == "masks":
            check(row["width"] * row["height"] <= MAX_MASK_PIXELS,
                  "Уменьшите изображения до 4 мегапикселей для экспорта масок.")
            buffer = io.BytesIO()
            raster(row["annotations"], (row["width"], row["height"])).save(buffer, format="PNG")
            atomic_bytes(managed(labels, filename), buffer.getvalue())
        ctx.emit(dict(stage="Экспорт разметки", done=i+1, total=len(rows)))
    if fmt == "coco":
        raw = encoded(coco)[1]
        check(len(raw) <= 32 << 20, "Слишком много разметки в одном наборе. Разделите его на части.")
        atomic_bytes(managed(target, "annotations.json"), raw)
    if fmt == "forge":
        atomic_json(managed(target, "dataset.json"), data)
    atomic_json(managed(target, "splits.json"), manifest)
