"""Shared, bounded image I/O. Importing Forge's service does not import PIL or torch."""
import base64
import hashlib
import io
import os
import stat
from pathlib import Path

from .paths import is_link, local_path
from .store import dump, new_id

FORMATS = ("JPEG", "PNG", "WEBP", "BMP", "GIF")
EXTENSIONS = {".jpg", ".jpeg", ".jfif", ".png", ".webp", ".bmp", ".gif"}
MAX_FILE = 32 << 20
MAX_PIXELS = 24_000_000
MAX_FILES = 50_000
MAX_ENTRIES = 100_000


def image_files(paths):
    """Enumerate local images deterministically, without descending into reparse points."""
    if not isinstance(paths, (tuple, list)) or not 1 <= len(paths) <= MAX_FILES:
        raise ValueError("Выберите от 1 до 50 000 файлов или папок.")
    result, seen, pending = [], set(), [(local_path(p), 0) for p in paths]
    scanned = len(pending)
    while pending:
        path, depth = pending.pop()
        if path in seen:
            continue
        seen.add(path)
        if depth > 32:
            raise ValueError("Слишком глубокое дерево папок. Выберите вложенную папку.")
        if is_link(path):
            raise ValueError("В папке изображений обнаружена ссылка. Выберите папку без ссылок.")
        if path.is_dir():
            with os.scandir(path) as files:
                for entry in files:
                    scanned += 1
                    if scanned > MAX_ENTRIES:
                        raise ValueError("Слишком много объектов. Разделите дерево папок на части.")
                    child = Path(entry.path)
                    if is_link(child):
                        raise ValueError("В папке изображений обнаружена ссылка. Выберите папку без ссылок.")
                    if entry.is_dir(follow_symlinks=False) or child.suffix.lower() in EXTENSIONS:
                        pending.append((child, depth + 1))
        elif path.suffix.lower() in EXTENSIONS and path.is_file():
            if len(result) >= MAX_FILES:
                raise ValueError("За один раз можно добавить до 50 000 изображений.")
            result.append(local_path(path))
    if not result:
        raise ValueError("Нет изображений. Выберите JPEG, PNG, WebP, BMP или статический GIF.")
    return sorted(result, key=lambda p: str(p).casefold())


def load_image(source):
    """Use only the named raster codecs. Strip metadata, including GPS, on the RGB copy."""
    from PIL import Image, ImageOps

    if isinstance(source, bytes):
        data = source
    else:
        path = local_path(source)
        if not path.is_file():
            raise ValueError("Выберите файл изображения.")
        with path.open("rb") as f:
            if os.fstat(f.fileno()).st_size > MAX_FILE:
                raise ValueError("Размер изображения превышает 32 МиБ.")
            data = f.read(MAX_FILE + 1)
    if not data or len(data) > MAX_FILE:
        raise ValueError("Файл изображения пуст или превышает 32 МиБ.")
    try:
        with Image.open(io.BytesIO(data), formats=FORMATS) as image:
            if (max(image.size) > 16_384 or image.width * image.height > MAX_PIXELS
                    or min(image.size) <= 0):
                raise ValueError("Допустимо до 24 мегапикселей и 16 384 пикселей на сторону.")
            if getattr(image, "is_animated", False):
                raise ValueError("Для обучения выберите отдельный кадр анимации.")
            if image.format == "PNG":
                image.verify()
        with Image.open(io.BytesIO(data), formats=FORMATS) as image:
            image.load()
            oriented = ImageOps.exif_transpose(image)
            if "transparency" in oriented.info or "A" in oriented.getbands():
                oriented = oriented.convert("RGBA")
                color = Image.new("RGB", oriented.size, "white")
                color.paste(oriented, mask=oriented.getchannel("A"))
            else:
                color = oriented.convert("RGB")
            color.info.clear()
            return color
    except (OSError, EOFError, SyntaxError, Image.DecompressionBombError, IndexError, OverflowError) as exc:
        raise ValueError("Не удалось прочитать изображение. Проверьте формат, размер и целостность файла.") from exc


def image_digest(image):
    """Fingerprint decoded pixels so metadata and container changes cannot leak across splits."""
    rgb = image if image.mode == "RGB" else image.convert("RGB")
    fingerprint = hashlib.sha256(f"{rgb.width}x{rgb.height}:RGB:".encode("ascii"))
    for y in range(0, rgb.height, 256):
        fingerprint.update(rgb.crop((0, y, rgb.width, min(rgb.height, y + 256))).tobytes())
    return fingerprint.hexdigest()


def preview(image, size=512):
    from PIL import Image

    if type(size) is not int or not 1 <= size <= 2048:
        raise ValueError("Размер предпросмотра должен быть от 1 до 2048 пикселей.")
    thumb = image.copy()
    thumb.thumbnail((size, size), Image.Resampling.LANCZOS)
    thumb.info.clear()
    out = io.BytesIO()
    thumb.convert("RGB").save(out, format="JPEG", quality=89, subsampling=0)
    return "data:image/jpeg;base64," + base64.b64encode(out.getvalue()).decode("ascii")


def atomic_bytes(path, data):
    """Only for files inside a caller-owned managed directory, never for import originals."""
    path = local_path(path, exists=False)
    if path.exists():
        info = path.lstat()
        if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
            raise ValueError("Нельзя заменить связанный файл или каталог.")
    temp = path.with_name(new_id() + ".partial")
    with temp.open("xb") as f:
        try:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        except BaseException:
            f.close()
            temp.unlink(missing_ok=True)
            raise
    try:
        local_path(path, exists=False)
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


def atomic_json(path, data):
    atomic_bytes(path, dump(data).encode("utf-8"))
