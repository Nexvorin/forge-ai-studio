"""Потоковое извлечение записей. Архивы читаются без распаковки на диск."""
import bz2
import codecs
import csv
import gzip
import hashlib
import io
import os
import re
import stat
import struct
import zipfile
from contextlib import contextmanager
from html.parser import HTMLParser
from pathlib import Path, PurePosixPath
from typing import NamedTuple
from urllib.parse import unquote

from defusedxml import ElementTree as ET

from .common import local, strict_loads

CODE = set("py pyw js jsx ts tsx css java sh bash ps1 rb rs go c cpp cc h hpp cs php swift kt sql lua toml yaml yml r scala m dart vue".split())
TEXT = set("txt text md mdx markdown rst log srt vtt".split()) | CODE
HTML = {"htm", "html", "xhtml"}
TABULAR = {"json", "jsonl", "ndjson", "csv", "tsv", "parquet", "arrow", "ipc", "feather"}
SUPPORTED = TEXT | HTML | TABULAR | {"xml", "pdf", "zip", "docx", "epub", "gz", "bz2"}
MAX_RECORD = 2_000_000
BLOCK = 131_072
_ZIP_ENTRIES = 10_000
_ZIP_DIRECTORY = 64 << 20
_ZIP_BYTES = 8 << 30
_ZIP_LIMIT = "Архив зашифрован или превышает безопасный объём распаковки"
_XML_DEPTH = 256


class Record(NamedTuple):
    source: str
    position: int
    group: str | None
    value: object
    origin: dict | None = None
    split: str | None = None
    cursor: dict | None = None


_SPLITS = {"train":"train", "val":"val", "validation":"val", "dev":"val", "test":"test"}
_HELDOUT = re.compile(r"(test|validation|val)-\d{5}-of-\d{5}\.(?:parquet|arrow|jsonl|csv)$", re.I)


def assigned_split(record):
    if record.split:
        return record.split
    value = record.value.get("split") if isinstance(record.value, dict) else None
    explicit = _SPLITS.get(value.casefold()) if isinstance(value, str) else None
    shard = _HELDOUT.fullmatch(Path(record.source.rsplit("!", 1)[-1]).name)
    if shard:
        heldout = _SPLITS[shard[1].casefold()]
        if explicit and explicit != heldout:
            raise ValueError("Метка выборки в записи противоречит имени проверочной части")
        return heldout
    return explicit


def suffix(path):
    return Path(path).suffix[1:].lower()


def discover(paths):
    found = {}

    def unavailable(_):
        raise ValueError("Часть каталога недоступна. Проверьте права на чтение и повторите импорт.")

    def add(path):
        if suffix(path) not in SUPPORTED:
            raise ValueError(f"Неподдерживаемый формат файла {path.name}")
        s = path.stat()
        found[path] = (s.st_size, s.st_mtime_ns)
        if len(found) > 50_000:
            raise ValueError("Разделите набор на части до 50 000 файлов")

    for item in paths:
        if not str(item).strip():
            raise ValueError("Укажите локальный путь")
        path = local(item)
        if path.is_file():
            add(path)
        elif path.is_dir():
            for root, dirs, files in os.walk(path, onerror=unavailable):
                dirs[:] = sorted(d for d in dirs if not d.startswith(".") and d not in
                                 {"node_modules", "__pycache__", "venv", "graphify-out"})
                for d in dirs:
                    local(Path(root, d))
                for f in sorted(files):
                    if not f.startswith(".") and suffix(f) in SUPPORTED:
                        add(local(Path(root, f)))
        else:
            raise ValueError(f"Файл или каталог не найден: {path.name}")
    if not found:
        raise ValueError("Не найдено файлов поддерживаемых форматов")
    return found


class _HTML(HTMLParser):
    ignore = {"head", "style", "script", "noscript", "iframe", "svg", "template"}
    blocks = {"p", "br", "h1", "h2", "h3", "h4", "pre", "div", "li", "tr", "section", "article"}

    def __init__(self):
        super().__init__()
        self.parts = []
        self.hidden = 0

    def handle_starttag(self, tag, attrs):
        if tag in self.ignore:
            self.hidden += 1
        elif not self.hidden and tag in self.blocks:
            self.parts.append("\n")

    def handle_endtag(self, tag):
        if tag in self.ignore:
            self.hidden = max(0, self.hidden - 1)
        elif not self.hidden and tag in self.blocks:
            self.parts.append("\n")

    def handle_data(self, data):
        if not self.hidden:
            self.parts.append(data)


def strip_html(text):
    parser = _HTML()
    parser.feed(text)
    parser.close()
    return "".join(parser.parts)


def _encoding(sample, encoding):
    if encoding != "auto":
        if encoding.lower() not in {"utf-8", "utf-8-sig", "utf-16", "utf-16-le", "utf-16-be",
                                    "windows-1251", "cp1251", "cp866", "koi8-r", "latin-1", "cp1252"}:
            raise ValueError("Укажите кодировку UTF-8, UTF-16, Windows-1251, KOI8-R или auto")
        return encoding
    if sample.startswith((codecs.BOM_UTF32_LE, codecs.BOM_UTF32_BE)):
        return "utf-32"
    if sample.startswith((codecs.BOM_UTF16_LE, codecs.BOM_UTF16_BE)):
        return "utf-16"
    if b"\0" in sample:
        raise ValueError("Похоже на двоичный файл. Проверьте формат или укажите кодировку")
    try:
        codecs.getincrementaldecoder("utf-8")(errors="strict").decode(sample)
        return "utf-8-sig"
    except UnicodeDecodeError:
        from charset_normalizer import from_bytes

        match = from_bytes(sample).best()
        if match:
            return match.encoding
        raise ValueError("Не удалось определить кодировку. Выберите её вручную") from None


def _text(stream, encoding):
    sample = stream.peek(8192)[:8192]
    return io.TextIOWrapper(stream, encoding=_encoding(sample, encoding), errors="strict", newline="")


def _lines(reader, maximum=MAX_RECORD):
    while line := reader.readline(maximum + 1):
        if len(line) > maximum:
            raise ValueError(f"Строка длиннее {maximum:,} символов. Разделите её перед импортом")
        yield line


def _plain(stream, source, opts, html=False):
    reader = _text(stream, opts["encoding"])
    if html and opts["html"]:
        parser = _HTML()
        while part := reader.read(65536):
            parser.feed(part)
            if len(parser.rawdata) > MAX_RECORD:
                raise ValueError("Повреждённый или слишком большой тег HTML")
            if parser.parts:
                yield "".join(parser.parts), source
                parser.parts.clear()
        parser.close()
        if parser.parts:
            yield "".join(parser.parts), source
        return
    yield from _text_blocks(reader, source, opts["split"])


def _text_blocks(reader, source, split):
    if split == "document":
        while part := reader.read(BLOCK):
            yield part, source
    elif split == "line":
        for line in _lines(reader):
            if line.strip():
                yield line.rstrip("\r\n"), None
    else:
        paragraph, size, group = [], 0, 0
        for line in _lines(reader):
            if line.strip():
                paragraph.append(line)
                size += len(line)
            if paragraph and (not line.strip() or size >= BLOCK):
                yield "".join(paragraph), f"{source}#{group}"
                paragraph, size = [], 0
            if not line.strip():
                group += 1
        if paragraph:
            yield "".join(paragraph), f"{source}#{group}"


def _json_records(stream, opts):
    import ijson

    sample = stream.peek(8192)[:8192]
    encoding = _encoding(sample, opts["encoding"])
    if encoding not in ("utf-8", "utf-8-sig"):
        raw = io.TextIOWrapper(stream, encoding=encoding)
        stream = ijson.from_iter(chunk.encode("utf-8") for chunk in iter(lambda: raw.read(65536), ""))
    elif sample.startswith(codecs.BOM_UTF8):
        stream.read(3)
    events = ijson.basic_parse(stream)

    def read_value(first):
        builder = ijson.ObjectBuilder()
        size = count = depth = 0
        keys = []
        event, value = first
        while True:
            size += len(value) if isinstance(value, str) else 1
            count += 1
            depth += int(event in ("start_map", "start_array")) - int(event in ("end_map", "end_array"))
            if size > MAX_RECORD or count > 100_000 or depth > 64:
                raise ValueError("Слишком большая или сложная запись JSON. Разделите данные перед импортом")
            if event == "start_map":
                keys.append(set())
            elif event == "map_key":
                if value in keys[-1]:
                    raise ValueError("Повтор ключа в JSON")
                keys[-1].add(value)
            elif event == "end_map":
                keys.pop()
            builder.event(event, value)
            if not depth:
                return builder.value, size
            event, value = next(events)

    def array(split=None):
        for entry in events:
            if entry[0] == "end_array":
                return
            item, _ = read_value(entry)
            if split:
                if isinstance(item, str):
                    item = {"text":item}
                elif isinstance(item, list):
                    item = {"messages":item}
                if not isinstance(item, dict):
                    raise ValueError("В выборке JSON ожидаются документы или диалоги")
                if (explicit := item.get("split")) and _SPLITS.get(str(explicit).casefold()) != split:
                    raise ValueError("Метка выборки в записи противоречит разделу JSON")
                item["split"] = split
            yield item

    first = next(events, None)
    if not first:
        return
    if first[0] == "start_array":
        yield from array()
    elif first[0] == "start_map":
        record = {}
        seen = set()
        wrapped = False
        size = 0
        for event, key in events:
            if event == "end_map":
                break
            if key in seen:
                raise ValueError("Повтор ключа в JSON")
            seen.add(key)
            entry = next(events)
            if entry[0] == "start_array" and (key in _SPLITS or key in ("data", "rows", "examples",
                                                                         "records", "documents")):
                wrapped = True
                yield from array(_SPLITS.get(key))
                continue
            record[key], length = read_value(entry)
            size += len(key) + length
            if size > MAX_RECORD or len(record) > 16_384:
                raise ValueError("Слишком большой JSON-объект. Используйте JSONL или массив документов")
        if not wrapped:
            yield record
    elif first[0] == "string":
        yield first[1]
    else:
        raise ValueError("Ожидается массив документов или объект JSON")
    if next(events, None) is not None:
        raise ValueError("В файле больше одного объекта. Для потока записей используйте JSONL")


def _table_lines(reader, ext, cookie=None):
    lines = _lines(reader)
    if ext in {"csv", "tsv"}:
        first = next(lines, "")
        if not first:
            return
        delimiter = "\t" if ext == "tsv" else max(",;\t", key=first.count)
        fields = next(csv.reader([first], delimiter=delimiter))
        if len(set(fields)) < len(fields):
            raise ValueError("Заголовки CSV должны быть уникальны")
        if cookie is not None:
            reader.seek(cookie)
        yield from csv.DictReader(lines, fieldnames=fields, delimiter=delimiter, strict=True)
    else:
        if cookie is not None:
            reader.seek(cookie)
        for line in lines:
            if line.strip():
                yield strict_loads(line)


def _parquet(stream, skip=0):
    import pyarrow.parquet as pq

    pf = pq.ParquetFile(stream, thrift_string_size_limit=32 << 20, thrift_container_size_limit=1 << 20)
    for group in range(pf.num_row_groups):
        length = pf.metadata.row_group(group).num_rows
        if skip >= length:
            skip -= length
            continue
        for part in pf.iter_batches(128, row_groups=[group], use_threads=False):
            if skip >= part.num_rows:
                skip -= part.num_rows
                continue
            yield from part.slice(skip).to_pylist()
            skip = 0
    if skip:
        raise ValueError("Позиция продолжения выходит за границы Parquet")


def _table(stream, ext, opts):
    if ext in {"csv", "tsv", "ndjson", "jsonl"}:
        yield from _table_lines(_text(stream, opts["encoding"]), ext)
    elif ext == "json":
        yield from _json_records(stream, opts)
    elif ext == "parquet":
        yield from _parquet(stream)
    else:
        import pyarrow as pa

        if stream.peek(6)[:6] == b"ARROW1":
            reader = pa.ipc.open_file(stream)
            batches = (reader.get_batch(i) for i in range(reader.num_record_batches))
        else:
            batches = pa.ipc.open_stream(stream)
        for batch in batches:
            for i in range(0, batch.num_rows, 128):
                yield from batch.slice(i, 128).to_pylist()


class _ZipBudget:
    """One expanded-byte budget per source, including its embedded documents."""
    def __init__(self):
        self.remaining = _ZIP_BYTES

    def charge(self, size):
        self.remaining -= size
        if self.remaining < 0:
            raise ValueError(_ZIP_LIMIT)


@contextmanager
def _checked_zip(stream, budget):
    """Bound ZIP metadata before ZipFile reads it all and creates one object per entry."""
    # Match CPython's bounded trailer scan, including ZIP64 and archive comments.
    end = zipfile._EndRecData(stream)
    if not end:
        raise zipfile.BadZipFile()
    count, size = end[zipfile._ECD_ENTRIES_TOTAL], end[zipfile._ECD_SIZE]
    stop = end[zipfile._ECD_LOCATION]
    if end[zipfile._ECD_SIGNATURE] == zipfile.stringEndArchive64:
        stop -= zipfile.sizeEndCentDir64 + zipfile.sizeEndCentDir64Locator
    if count > _ZIP_ENTRIES or size > _ZIP_DIRECTORY:
        raise ValueError(_ZIP_LIMIT)
    if not 46 * count <= size <= stop:
        raise zipfile.BadZipFile()
    # ZipFile follows the directory length, not the advertised number of entries.
    # Check the physical records as well, without decoding names or allocating a table.
    stream.seek(stop - size)
    for _ in range(count):
        header = stream.read(46)
        if len(header) != 46 or header[:4] != zipfile.stringCentralDir:
            raise zipfile.BadZipFile()
        span = sum(struct.unpack_from("<3H", header, 28))
        if stream.tell() + span > stop:
            raise zipfile.BadZipFile()
        stream.seek(span, os.SEEK_CUR)
    if stream.tell() != stop:
        raise zipfile.BadZipFile()
    with zipfile.ZipFile(stream) as zf:
        _check_zip(zf, budget)
        yield zf


def _check_zip(zf, budget):
    names = set()
    for part in zf.infolist():
        name = part.filename
        normalized = PurePosixPath(name)
        key = normalized.as_posix().casefold()
        if (part.orig_filename != name or "\\" in name or ":" in name or name.startswith("/")
                or ".." in normalized.parts or not normalized.parts or len(name) > 4096
                or re.search(r"[\x00-\x1f\x7f]", name)
                or stat.S_ISLNK(part.external_attr >> 16) or key in names):
            raise ValueError("Небезопасный путь, ссылка или повтор имени внутри архива")
        names.add(key)
        budget.charge(part.file_size)
        if (len(names) > _ZIP_ENTRIES or part.file_size > (2 << 30)
                or part.file_size > 300 * max(1, part.compress_size) or part.flag_bits & 1):
            raise ValueError(_ZIP_LIMIT)


def _docx(zf):
    with zf.open("word/document.xml") as xml:
        paragraphs, size, depth = [], 0, -1
        for event, node in ET.iterparse(xml, events=("start", "end"), forbid_dtd=True):
            if event == "start":
                depth += 1
                if depth > _XML_DEPTH:
                    raise ValueError("Слишком глубокая вложенность XML")
                continue
            depth -= 1
            if node.tag.endswith("}p"):
                text = "".join(n.text or "" for n in node.iter() if n.tag.endswith("}t"))
                paragraphs.append(text)
                size += len(text) + 1
                node.clear()
                if size >= BLOCK:
                    yield "\n".join(paragraphs)
                    paragraphs, size = [], 0
        if paragraphs:
            yield "\n".join(paragraphs)


def _epub(zf, source, opts, budget):
    seen = set()

    def member(name):
        # The directory accounts for the first visit to each chapter. EPUB's
        # reading order may legitimately refer to one chapter more than once.
        info = zf.getinfo(name)
        if name in seen:
            budget.charge(info.file_size)
        seen.add(name)
        return info

    def read_xml(name):
        info = member(name)
        if info.file_size > 4 << 20:
            raise ValueError("Слишком большой манифест EPUB")
        return ET.fromstring(zf.read(info), forbid_dtd=True)

    root = read_xml("META-INF/container.xml")
    opf = next(n.attrib["full-path"] for n in root.iter() if n.tag.endswith("rootfile"))
    package = read_xml(opf)
    files = {e.attrib["id"]: e.attrib["href"] for e in package.iter()
             if e.tag.endswith("item") and "id" in e.attrib and "href" in e.attrib}
    for chapter in package.iter():
        if chapter.tag.endswith("itemref"):
            href = unquote(files[chapter.attrib["idref"]]).split("#")[0]
            entry = PurePosixPath(opf).parent / href
            if suffix(entry) in HTML:
                with zf.open(member(str(entry))) as stream:
                    for part, _ in _plain(stream, source, opts, html=True):
                        yield part


def _xml(stream, source):
    iterator = ET.iterparse(stream, events=("start", "end"), forbid_dtd=True)
    _, root = next(iterator)
    depth, is_wiki = 0, root.tag.endswith("mediawiki")
    for event, node in iterator:
        if event == "start":
            depth += 1
            if depth > _XML_DEPTH:
                raise ValueError("Слишком глубокая вложенность XML")
        else:
            if depth == 1:
                if is_wiki and node.tag.endswith("page"):
                    yield "\n".join(n.text or "" for n in node.iter()
                                    if n.tag.rsplit("}", 1)[-1] in ("title", "text")), None
                elif not is_wiki:
                    yield " ".join(node.itertext()), None
                root.clear()
            elif depth == 0 and node.text and node.text.strip():
                yield node.text, source
            depth -= 1


def _pdf(stream):
    from pypdf import PdfReader

    reader = PdfReader(stream)
    if reader.is_encrypted:
        raise ValueError("Защищённый PDF не поддерживается")
    for page in reader.pages:
        data = page.get_contents()
        if data and len(data.get_data()) > 8 << 20:
            raise ValueError("Содержимое страницы PDF превышает ограничение в 8 МиБ")
        yield page.extract_text()


def _records(stream, source, ext, opts, budget=None):
    if ext in TEXT | HTML:
        yield from _plain(stream, source, opts, ext in HTML)
    elif ext in TABULAR:
        for value in _table(stream, ext, opts):
            yield value, None
    elif ext == "xml":
        yield from _xml(stream, source)
    elif ext == "pdf":
        for page in _pdf(stream):
            yield page, source
    elif ext in {"docx", "epub"}:
        if budget is None:
            budget = _ZipBudget()
        with _checked_zip(stream, budget) as zf:
            parts = _docx(zf) if ext == "docx" else _epub(zf, source, opts, budget)
            for part in parts:
                yield part, source
    else:
        raise ValueError("Формат вложенного файла не поддерживается")


class _Limited(io.RawIOBase):
    def __init__(self, src, size):
        self.raw = src
        self.limit = min(size * 300, 32 << 30)

    def readable(self):
        return True

    def readinto(self, b):
        n = self.raw.readinto(b)
        self.limit -= n
        if self.limit < 0:
            raise ValueError("Превышен предел распаковки сжатых данных")
        return n


def _stamp(path):
    """Small guard against accidental same-length replacement between checkpoints."""
    size = path.stat().st_size
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for offset in sorted({0, max(0, size // 2 - 4096), max(0, size - 8192)}):
            stream.seek(offset)
            digest.update(stream.read(8192))
    return digest.hexdigest()


def _seekable(path, ext, opts, cursor):
    source = str(path)
    stamp = cursor.get("stamp")
    if stamp and stamp != _stamp(path):
        raise ValueError("Исходный файл изменился после паузы. Создайте новую версию")
    start = cursor.get("position", 0)
    with path.open("rb") as stream:
        reader = None
        if ext == "parquet":
            rows = ((value, None) for value in _parquet(stream, start))
        else:
            reader = _text(stream, opts["encoding"])
            if ext in TEXT:
                if start:
                    reader.seek(cursor["cookie"])
                rows = _text_blocks(reader, source, opts["split"])
            else:
                rows = ((value, None) for value in _table_lines(reader, ext, cursor.get("cookie")))
        for position, (value, group) in enumerate(rows, start + 1):
            resume = None
            if position % 64 == 0:
                stamp = stamp or _stamp(path)
                resume = {"position":position, "stamp":stamp}
                if reader is not None:
                    # TextIOWrapper cookies preserve decoder state and multiline CSV boundaries.
                    resume["cookie"] = reader.tell()
            yield Record(source, position, group, value, cursor=resume)


def extract(path, opts, cursor=None):
    ext = suffix(path)
    name = str(path)
    position = 0
    try:
        if ext in {"parquet", "csv", "tsv", "jsonl", "ndjson"} or ext in TEXT and opts["split"] != "paragraph":
            yield from _seekable(path, ext, opts, cursor or {})
        elif ext == "zip":
            budget = _ZipBudget()
            with path.open("rb") as raw, _checked_zip(raw, budget) as zf:
                for part in zf.infolist():
                    member = suffix(part.filename)
                    if member not in SUPPORTED or part.is_dir():
                        continue
                    source = f"{name}!{part.filename}"
                    with zf.open(part) as stream:
                        for position, (value, group) in enumerate(_records(stream, source, member, opts, budget), 1):
                            yield Record(source, position, group, value)
        elif ext in {"gz", "bz2"}:
            member = suffix(path.stem)
            if member not in TEXT | HTML | {"csv", "tsv", "json", "jsonl", "ndjson", "xml"}:
                raise ValueError("Укажите расширение сжатых данных перед .gz или .bz2")
            unpack = gzip.open if ext == "gz" else bz2.open
            with unpack(path, "rb") as raw:
                stream = io.BufferedReader(_Limited(raw, path.stat().st_size))
                for position, (value, group) in enumerate(_records(stream, name, member, opts), 1):
                    yield Record(name, position, group, value)
        else:
            with path.open("rb") as stream:
                for position, (value, group) in enumerate(_records(stream, name, ext, opts), 1):
                    yield Record(name, position, group, value)
    except UnicodeError:
        raise ValueError(f"Ошибка кодировки в файле {path.name}. Укажите её вручную") from None
    except (zipfile.BadZipFile, zipfile.LargeZipFile, EOFError, gzip.BadGzipFile):
        raise ValueError(f"Архив {path.name} повреждён") from None
    except Exception as exc:
        if type(exc) is ValueError:
            raise
        raise ValueError(f"Не удалось прочитать {path.name} около записи {position + 1}. Проверьте формат и целостность") from None
