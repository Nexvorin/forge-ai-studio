"""Проверка источника, дозагрузка диапазонами и публикация только проверенных файлов."""
import hashlib
import os
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path, PureWindowsPath

from .common import (available, bounded_int, check_file, checkpoint, local, metadata, output,
                     progress, read_object, save_json, sha256)
from .extract import SUPPORTED, suffix
from .web import public_url, request

PROVIDERS = {"hf", "models", "github", "wikipedia", "wikibooks", "dumps", "url"}
MODEL_FILES = {"safetensors", "json", "txt", "vocab", "gguf", "model", "tiktoken"}


def acceptable(path, provider):
    if not isinstance(path, str) or not path or len(path) > 220:
        return False
    parts = path.split("/")
    if len(parts) > 12 or parts[0].casefold() == "meta.json":
        return False
    if any(not p or p.startswith(".") or p.endswith((" ", ".")) or len(p) > 180
           or PureWindowsPath(p).is_reserved() or re.search(r'[\\:*?"<>|\x00-\x1f]', p) for p in parts):
        return False
    return suffix(path) in (MODEL_FILES if provider == "models" else
                            SUPPORTED | MODEL_FILES if provider == "url" else SUPPORTED)


def validate_download(source, options):
    if (not isinstance(source, dict) or not isinstance(source.get("provider"), str)
            or source["provider"] not in PROVIDERS or not isinstance(source.get("files"), list)
            or not isinstance(options, dict)):
        raise ValueError("Неизвестный источник данных")
    if options.get("license_confirmed") is not True or source.get("gated") or source.get("private"):
        raise ValueError("Проверьте доступ и подтвердите условия использования материалов")
    selected = options.get("files")
    if (not isinstance(selected, list) or not 1 <= len(selected) <= 2048
            or any(not acceptable(name, source["provider"]) for name in selected)
            or len(selected) != len({name.casefold() for name in selected})):
        raise ValueError("Выберите от 1 до 2048 допустимых файлов без повторов и небезопасных путей")
    names = set(selected)
    folded = {name.casefold() for name in names}
    if any(parent.as_posix().casefold() in folded for name in names for parent in Path(name).parents):
        raise ValueError("Один путь выбран одновременно как файл и папка")
    limit = bounded_int(options.get("max_bytes"), 1, 100 * 1024**4, "Ограничение объёма")
    bounded_int(options.get("rate_kbps", 0), 0, 1_000_000, "Ограничение скорости")
    bounded_int(options.get("parallel", 2), 1, 3, "Число соединений")
    supplied = options.get("checksums", {})
    if not isinstance(supplied, dict) or not supplied.keys() <= names:
        raise ValueError("Укажите SHA-256 только для выбранных файлов")
    files = {}
    for item in source.get("files", []):
        if not isinstance(item, dict) or not isinstance(item.get("path"), str):
            raise ValueError("Некорректная запись в списке файлов")
        name = item.get("path")
        if name not in names:
            continue
        if name in files:
            raise ValueError("Источник вернул повторяющиеся имена файлов")
        size = item.get("bytes")
        if size is not None:
            bounded_int(size, 0, limit, "Размер файла")
        # A digest computed after transfer only detects later local changes. Pin
        # the reference here, before enqueuing, and re-check in the worker.
        digest = item.get("sha256")
        if digest is None:
            digest = supplied.get(name)
        if digest is None:
            raise ValueError("Нет контрольной суммы. Укажите SHA-256 из доверенного источника до загрузки")
        if not isinstance(digest, str) or not re.fullmatch(r"[0-9a-fA-F]{64}", digest):
            raise ValueError("Неверный формат контрольной суммы SHA-256")
        if name in supplied and (not isinstance(supplied[name], str)
                                 or supplied[name].lower() != digest.lower()):
            raise ValueError("Введённый SHA-256 расходится с контрольной суммой поставщика")
        files[name] = dict(path=name, url=public_url(item.get("url")), bytes=size,
                           sha256=digest.lower())
    if set(files) != names:
        raise ValueError("Выбранные файлы отсутствуют в карточке источника")
    if sum(item["bytes"] or 0 for item in files.values()) > limit:
        raise ValueError("Выбранные файлы превышают лимит загрузки")
    source_url = public_url(source.get("url"))
    origin = source_url if source["provider"] == "url" else str(source.get("id") or "")[:300]
    return dict(provider=source["provider"], id=origin, url=source_url,
                name=str(source.get("name") or source["provider"])[:200],
                license=str(source["license"])[:256] if source.get("license") else None,
                files=list(files.values()))


class _Meter:
    def __init__(self, files, options, emit, control):
        self.start = time.monotonic()
        self.previous = 0
        self.done = self.wire = 0
        self.total = sum(f["bytes"] for f in files) if all(f["bytes"] is not None for f in files) else None
        self.limit = options["max_bytes"]
        self.rate = options.get("rate_kbps", 0) * 1024
        self.block = min(256 << 10, max(1024, self.rate // 4)) if self.rate else 256 << 10
        self.emit, self.control = emit, control
        self.lock = threading.Lock()
        self.abort = threading.Event()

    def check(self):
        if self.abort.is_set():
            raise ValueError("Загрузка прервана")
        checkpoint(self.control)

    def advance(self, size, *, received=False, force=False):
        with self.lock:
            self.done += size
            if self.done > self.limit:
                raise ValueError("Достигнут предельный объём загрузки")
            if received:
                self.wire += size
            now = time.monotonic()
            elapsed = max(0.001, now - self.start)
            if force or now - self.previous >= 0.3:
                self.check()
                speed = self.wire / elapsed if self.wire else None
                eta = max(0, self.total - self.done) / speed if self.total and speed else None
                progress(self.emit, "Загрузка", self.done, self.total, bytes_per_sec=speed, eta=eta)
                self.previous = now
            target = self.start + self.wire / self.rate if self.rate else 0
        while target > (now := time.monotonic()):
            self.check()
            self.abort.wait(min(0.25, target - now))


def _saved_download(item, info, dest, control):
    if (not isinstance(info, dict) or info.get("path") != item["path"]
            or item["sha256"] != info.get("sha256")
            or item["bytes"] is not None and item["bytes"] != info.get("bytes")):
        raise ValueError("Сведения о загруженных файлах отличаются от источника")
    check_file(dest, info, control)
    return dict(path=item["path"], bytes=info["bytes"], sha256=info["sha256"], verified=True)


def _validator(response):
    etag = response.getheader("ETag", "")
    if re.fullmatch(r'"[\x21\x23-\x7e]{1,510}"', etag):
        return etag
    modified = response.getheader("Last-Modified", "")
    if re.fullmatch(r"[A-Za-z]{3}, \d{2} [A-Za-z]{3} \d{4} \d{2}:\d{2}:\d{2} GMT", modified):
        return modified
    return None


def _one(item, out, stage, meter):
    meter.check()
    dest = local(out / item["path"])
    dest.parent.mkdir(parents=True, exist_ok=True)
    tag = hashlib.sha256(item["path"].encode()).hexdigest()
    part = local(stage / f"{tag}.partial")
    marker = local(stage / f"{tag}.json")
    if any(p.exists() and (not p.is_file() or p.stat().st_nlink != 1) for p in (dest, part, marker)):
        raise ValueError("Недопустимый тип файла или жёсткая ссылка в каталоге загрузки")
    state = read_object(marker, limit=1 << 20) if marker.exists() else {}
    if not isinstance(state, dict) or state and state.get("source") != item:
        raise ValueError("Нельзя продолжать загрузку другой версии файла")
    if dest.exists():
        if state.get("result"):
            result = _saved_download(item, state["result"], dest, meter.control)
            meter.advance(result["bytes"])
            return result
        raise ValueError("Файл назначения уже существует. Создайте новую загрузку")
    offset = part.stat().st_size if part.exists() else 0
    if offset and not state:
        raise ValueError("Неизвестный частичный файл. Начните загрузку в новой папке")
    expected = item.get("bytes")
    validator = state.get("validator")
    if offset and state.get("result"):
        result = _saved_download(item, state["result"], part, meter.control)
        meter.advance(result["bytes"])
        part.rename(dest)
        return result
    if state.get("invalid"):
        offset = 0
    if offset > meter.limit or (expected is not None and offset > expected):
        raise ValueError("Размер частичного файла превышает ожидаемый")
    if not offset or offset != expected:
        headers = {"Range": f"bytes={offset}-"} if offset else {}
        if offset and validator:
            headers["If-Range"] = validator
        with request(item["url"], headers, timeout=25) as response:
            length = response.getheader("Content-Length")
            if length is not None and not re.fullmatch(r"[0-9]{1,20}", length):
                raise ValueError("Сервер вернул некорректный размер файла")
            if response.status == 206:
                match = re.fullmatch(r"bytes ([0-9]{1,20})-([0-9]{1,20})/([0-9]{1,20})",
                                     response.getheader("Content-Range", ""))
                if (not match or int(match[1]) != offset or int(match[2]) + 1 != int(match[3])
                        or int(match[2]) < offset or length and int(length) != int(match[3]) - offset):
                    raise ValueError("Сервер не подтвердил диапазон дозагрузки")
                advertised = int(match[3])
            else:
                offset = 0
                advertised = int(length) if length else None
            if advertised is not None:
                if expected is not None and advertised != expected:
                    raise ValueError("Размер файла изменился. Обновите карточку источника")
                expected = advertised
            if expected and expected > meter.limit:
                raise ValueError("Размер файла превышает лимит загрузки")
            current = _validator(response)
            if offset and validator and current and validator != current:
                raise ValueError("Содержимое файла изменилось. Начните новую загрузку")
            meter.advance(offset)
            with part.open("ab" if offset else "wb") as stream:
                save_json(marker, dict(source=item, validator=current))
                checked = offset
                while chunk := response.read(meter.block):
                    meter.advance(len(chunk), received=True)
                    if expected is not None and stream.tell() + len(chunk) > expected:
                        raise ValueError("Источник вернул больше данных, чем обещал")
                    if stream.tell() - checked >= (8 << 20):
                        available(out)
                        checked = stream.tell()
                    stream.write(chunk)
                stream.flush()
                os.fsync(stream.fileno())
    else:
        meter.advance(offset)
    meter.check()
    size = part.stat().st_size
    if expected is not None and size != expected:
        raise ValueError("Загрузка неполная. Повторите задачу для продолжения")
    digest = sha256(part, meter.control)
    if digest != item["sha256"]:
        save_json(marker, dict(source=item, invalid=True))
        raise ValueError("Контрольная сумма файла не совпала. Повторите загрузку")
    result = dict(path=item["path"], bytes=size, sha256=digest, verified=True)
    save_json(marker, dict(source=item, result=result))
    part.rename(dest)
    return result


def download(source, out: Path, options, emit=None, control=None):
    clean = validate_download(source, options)
    files = clean["files"]
    out = local(out)
    stage = local(out / ".forge-download")
    manifest = local(stage / "source.json")
    if manifest.exists() and read_object(manifest) != clean:
        raise ValueError("Источник или список файлов изменились. Создайте новую загрузку")
    if local(out / "meta.json").is_file():
        result = metadata(out)
        if not manifest.exists() or len(result.get("files", [])) != len(files):
            raise ValueError("Состав загрузки изменился. Создайте новую задачу")
        size = 0
        for i, (entry, info) in enumerate(zip(files, result["files"])):
            progress(emit, "Проверка сохранённых файлов", i, len(files))
            result["files"][i] = _saved_download(entry, info, out / entry["path"], control)
            size += info["bytes"]
        if size != result.get("bytes") or size > options["max_bytes"]:
            raise ValueError("Размер сохранённых файлов не совпадает с данными загрузки")
        return result
    output(out)
    stage.mkdir(exist_ok=True)
    save_json(manifest, clean)
    meter = _Meter(files, options, emit, control)
    meter.check()
    # Existing partial bytes already occupy space, even if the server restarts the transfer.
    remaining = 0
    for item in files:
        if item["bytes"] and not local(out / item["path"]).exists():
            tag = hashlib.sha256(item["path"].encode()).hexdigest()
            part = local(stage / f"{tag}.partial")
            remaining += max(0, item["bytes"] - (part.stat().st_size if part.is_file() else 0))
    available(out, remaining)
    parallel = 1 if clean["provider"] in {"dumps", "wikipedia", "wikibooks"} else options.get("parallel", 2)
    with ThreadPoolExecutor(max_workers=min(parallel, len(files))) as pool:
        jobs = [pool.submit(_one, file, out, stage, meter) for file in files]
        try:
            for job in as_completed(jobs):
                job.result()
        except BaseException:
            meter.abort.set()
            for pending in jobs:
                pending.cancel()
            raise
    results = [job.result() for job in jobs]
    meter.advance(0, force=True)
    return save_json(out / "meta.json", dict(files=results, bytes=meter.done, url=clean["url"],
                                             license=clean["license"], provider=clean["provider"]))
