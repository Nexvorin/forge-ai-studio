"""Bounds and data contracts for Forge Vision. No training runtime is loaded here."""
import hashlib
import json
import math
import os
import re
import stat
from pathlib import Path

from ..paths import local_path, managed
from ..store import dump

TASKS = ("classification", "detection", "segmentation")
SPLITS = ("train", "validation", "test")
MAX_CLASSES = 128
MAX_SHAPES = 256
MAX_POINTS = 4096
MAX_INDEX = 48 << 20
MAX_MASK_RUNS = 100_000
MAX_MASK_PIXELS = 4_194_304


def check(ok, error="Проверьте параметры проекта распознавания."):
    if not ok:
        raise ValueError(error)


def integer(value, low=0, high=2**31 - 1):
    check(type(value) is int and low <= value <= high)
    return value


def scalar(value, low=0, high=1):
    check(type(value) in (float, int) and low <= value <= high)
    return value


def flag(value):
    check(type(value) is bool)
    return value


def choice(value, options):
    check(isinstance(value, str) and value in options)
    return value


def names(items):
    check(isinstance(items, list) and 1 <= len(items) <= MAX_CLASSES,
          "Укажите от 1 до 128 классов.")
    result = []
    for item in items:
        check(isinstance(item, str) and 0 < len(item.strip()) <= 80 and item.isprintable(),
              "Дайте каждому классу короткое имя без переноса строк.")
        result.append(item.strip())
    check(len({item.casefold() for item in result}) == len(result),
          "Названия классов должны отличаться.")
    return result


def code(value):
    check(isinstance(value, str) and re.fullmatch(r"[a-f0-9]{64}", value),
          "Контрольная сумма версии некорректна.")
    return value


def read_file(source, limit):
    path = local_path(source)
    with path.open("rb") as stream:
        info = os.fstat(stream.fileno())
        check(stat.S_ISREG(info.st_mode) and info.st_size <= limit,
              "Размер файла превышает лимит этого формата.")
        data = stream.read(limit + 1)
        check(len(data) == info.st_size, "При чтении изменился размер файла. Повторите импорт.")
    return data


def unique_pairs(items):
    pairs = dict(items)
    check(len(pairs) == len(items), "В JSON повторяется ключ.")
    return pairs


def decode_json(data):
    try:
        # Millions of short JSON values can occupy far more RAM than their
        # source bytes. Limit structure before creating Python containers.
        check(data.count(b",") + data.count(b"[") + data.count(b"{") <= 4_000_000)
        return json.loads(data.decode("utf-8-sig"), object_pairs_hook=unique_pairs,
                          parse_constant=lambda _: check(False))
    except (ValueError, RecursionError, OverflowError) as exc:
        raise ValueError("Ожидается корректный JSON в кодировке UTF-8 без повторов ключей.") from exc


def encoded(values):
    data = dump(values).encode("utf-8")
    check(len(data) <= MAX_INDEX and data.count(b",") + data.count(b"[") + data.count(b"{") <= 4_000_000,
          "Слишком много разметки в одном наборе. Разделите его на части.")
    return hashlib.sha256(data).hexdigest(), data


def geometry(shape, count):
    """Normalized corners and polygons, or a sparse binary bitmap in row-major order."""
    check(isinstance(shape, dict), "Проверьте объект разметки.")
    kind = choice(shape.get("kind"), ("box", "polygon", "mask"))
    label = integer(shape.get("label"), 0, count - 1)
    if kind == "mask":
        width = integer(shape.get("width"), 1, 16_384)
        height = integer(shape.get("height"), 1, 16_384)
        check(width * height <= MAX_MASK_PIXELS,
              "Маска должна содержать не более 4 194 304 пикселей.")
        runs = shape.get("runs")
        check(isinstance(runs, list) and 2 <= len(runs) <= 2 * MAX_MASK_RUNS and len(runs) % 2 == 0,
              "Маска пустая или слишком сложная. Используйте более крупную кисть.")
        end = 0
        for start, length in zip(runs[::2], runs[1::2]):
            integer(start, end, width * height - 1)
            end = start + integer(length, 1, width * height - start)
        return dict(kind=kind, label=label, width=width, height=height, runs=runs)
    points = shape.get("points")
    check(isinstance(points, list) and (len(points) == 2 if kind == "box" else 3 <= len(points) <= MAX_POINTS),
          "Для рамки нужны два угла, для полигона от 3 до 4096 точек.")
    for point in points:
        check(isinstance(point, (list, tuple)) and len(point) == 2)
        scalar(point[0])
        scalar(point[1])
    if kind == "box":
        (x, y), (x2, y2) = points
        check(x < x2 and y < y2, "У рамки должна быть положительная площадь.")
    else:
        area = sum(p[0] * q[1] - p[1] * q[0] for p, q in zip(points, points[1:] + points[:1]))
        check(abs(area) > 1e-10, "Проверьте площадь полигона.")
    return dict(kind=kind, label=label, points=points)


def shapes(annotations, count):
    check(isinstance(annotations, list) and len(annotations) <= MAX_SHAPES,
          "На один кадр можно добавить до 256 объектов.")
    result = [geometry(obj, count) for obj in annotations]
    check(sum(len(obj.get("runs", [])) + 2 * len(obj.get("points", [])) for obj in result) <= 400_000,
          "Слишком подробная разметка кадра. Уменьшите число объектов или точек.")
    return result


def mask_array(shape):
    import numpy as np
    flat = np.zeros(shape["height"] * shape["width"], dtype=np.uint8)
    runs = shape["runs"]
    for start, length in zip(runs[::2], runs[1::2]):
        flat[start:start + length] = 1
    return flat.reshape(shape["height"], shape["width"])


def mask_object(array, label):
    import numpy as np
    h, w = array.shape
    flat = np.asarray(array, dtype=np.uint8).ravel()
    changes = np.flatnonzero(np.diff(flat, prepend=np.uint8(0), append=np.uint8(0)))
    check(0 < len(changes) <= 2 * MAX_MASK_RUNS, "Маска пустая или слишком подробная.")
    changes[1::2] -= changes[::2]
    return dict(kind="mask", label=label, width=w, height=h, runs=changes.tolist())


def bounds(shape):
    if shape["kind"] == "mask":
        # Traverse runs directly. A run crossing a row boundary spans both x extremes.
        width, height, runs = shape["width"], shape["height"], shape["runs"]
        left, right = width, 0
        for start, length in zip(runs[::2], runs[1::2]):
            end = start + length - 1
            if end // width != start // width:
                left, right = 0, width
                break
            left, right = min(left, start % width), max(right, end % width + 1)
        return [left / width, (runs[0] // width) / height, right / width,
                ((runs[-2] + runs[-1] - 1) // width + 1) / height]
    xs, ys = zip(*shape["points"])
    return [min(xs), min(ys), max(xs), max(ys)]


def raster(annotations, size):
    """Zero denotes background. The last painted object wins at overlaps."""
    from PIL import Image, ImageDraw

    out = Image.new("L", size)
    draw = ImageDraw.Draw(out)
    w, h = size
    for shape in annotations:
        fill = shape["label"] + 1
        if shape["kind"] == "mask":
            mask = Image.fromarray(mask_array(shape) * 255).resize(size, Image.Resampling.NEAREST)
            out.paste(fill, (0, 0, w, h), mask)
        elif shape["kind"] == "box":
            (x0, y0), (x1, y1) = shape["points"]
            draw.rectangle((int(x0*w), int(y0*h), math.ceil(x1*w)-1, math.ceil(y1*h)-1), fill=fill)
        else:
            draw.polygon([(min(w-1, int(x*w)), min(h-1, int(y*h))) for x, y in shape["points"]], fill=fill)
    return out


def image_path(directory, row):
    # Keep Windows paths short. All content checks still use the full SHA-256.
    return managed(Path(directory), "images/" + code(row["hash"])[:32] + ".png")
