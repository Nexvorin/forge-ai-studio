"""Plan and materialize immutable teacher targets before allocating the student."""
import hashlib
import json
import os
import re
import struct
import time
from contextlib import contextmanager, nullcontext

import numpy as np

from forge.data import load_tokenizer
from forge.data.common import available, checkpoint, local, progress, save_json, sha256

from .checkpoints import describe, read_json
from .config import _defaults, _ranges, context_for, head_size, validate_device
from .corpus import BLOCK, Corpus


FORMAT = "forge-targets-v1"
COMMON = {"sequence_length": 0, "device": "cpu", "threads": 1, "max_cache_bytes": 0}
SETTINGS = {**COMMON, "method": "logits", "temperature": 2.0, "k": 32}
PROJECTION_LIMIT = 1 << 20


def digest(value):
    raw = json.dumps(value, ensure_ascii=False, allow_nan=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(raw.encode("utf8")).hexdigest()


def model_id(manifest):
    return digest({"config": manifest["config"], "tokenizer": manifest["tokenizer_hash"],
                   "adapter": manifest.get("adapter"),
                   "weights": {n: h for n, h in manifest["files"].items() if n.endswith(".safetensors")}})


def inspect(path):
    manifest = describe(path)
    codec = load_tokenizer(local(path) / "tokenizer")
    if codec.fingerprint != manifest["tokenizer_hash"] or codec.vocab_size != manifest["config"]["vocab_size"]:
        raise ValueError("Токенизатор модели отличается от сохранённой версии.")
    return manifest, codec


def _signature(codec, config):
    return (codec.fingerprint, codec.vocab_size, codec.bos_id, codec.eos_id, codec.text_eos_id,
            codec.user_id, codec.bot_id, codec.nl_id, codec.im_start_id, config["vocab_padding"])


def options(settings, *, pairs=False):
    values = _defaults({} if settings is None else settings, COMMON if pairs else SETTINGS)
    validate_device(values["device"])
    _ranges(values, {"sequence_length": (0, 131072), "threads": (1, 256), "max_cache_bytes": (0, 2**53 - 1)})
    if not pairs:
        if values["method"] not in ("logits", "topk"):
            raise ValueError("Выберите полные логиты или Top-K с остаточной массой.")
        _ranges(values, {"temperature": (0.01, 100)}, (int, float))
        _ranges(values, {"k": (1, 1_048_576)})
    return values


def memory_needed(manifest, length, device):
    c = manifest["config"]
    weights = 4 * manifest["parameters"]
    heads = c["heads"] * head_size(c)
    rotary = 12 * c["context"] * head_size(c) if c["position"] == "rope" else 0
    working = 4 * length * (8 * c["width"] + 4 * c["ffn"] + 4 * heads)
    working += 32 * max(PROJECTION_LIMIT, c["vocab_size"]) + (96 << 20)
    ram = weights * 2 + rotary
    if device == "cpu":
        return max(ram, weights + working + rotary), 0
    return ram, weights + working + rotary + (512 << 20)


def sizes(meta):
    rows, n = meta["documents"], meta["supervised_tokens"]
    if meta["method"] == "dpo":
        return {"pairs.bin": rows * 32, "tokens.bin": meta["tokens"] * 4, "reference.bin": rows * 16}
    layout = {"rows.bin": rows * 24}
    if meta["method"] == "logits":
        layout["logits.bin"] = n * meta["vocab_size"] * 4
    elif meta["method"] == "topk":
        layout["indices.bin"] = n * meta["k"] * 4
        layout["log_probs.bin"] = n * (meta["k"] + 1) * 4
    else:
        raise ValueError("Неизвестный метод построения кэша.")
    return layout


def budget(meta, settings, manifest):
    required = sum(sizes(meta).values())
    peak_ram, peak_vram = memory_needed(manifest, meta["sequence_length"], settings["device"])
    limit = settings["max_cache_bytes"]
    total = required + (64 << 10)
    ok = not limit or total <= limit
    return {**meta, "compatible": ok, "reason": None if ok else "Расчётный объём кэша превышает лимит.",
            "cache_data_bytes": required, "cache_bytes": total, "peak_ram_bytes": peak_ram,
            "peak_vram_bytes": peak_vram}


def _documents(data):
    """Rows use the same per-source offsets as the reproducible whole-example sampler."""
    for index, split in data.splits["train"]:
        for first in range(0, len(split.ends), BLOCK):
            for row in split._eligible(first):
                start = int(split.ends[row - 1]) if row else 0
                end = int(split.ends[row])
                yield (data.row_offsets[index] + int(row), split.tokens[start:end], split.mask[start:end])


def _plan(teacher, student, sources, settings):
    teacher_meta, teacher_codec = inspect(teacher)
    student_meta, codec = inspect(student)
    a, b = teacher_meta["config"], student_meta["config"]
    method = settings["method"]
    vocab = codec.vocab_size
    length = settings["sequence_length"] or min(a["context"], context_for(b, settings))
    plan = dict(method=method, teacher_hash=model_id(teacher_meta), student_hash=model_id(student_meta),
                tokenizer_hash=codec.fingerprint, vocab_size=vocab, sequence_length=length,
                temperature=settings["temperature"], k=settings["k"] if method == "topk" else None)
    reason = None
    if _signature(teacher_codec, a) != _signature(codec, b):
        reason = ("Различаются словари, специальные токены или размер выходного слоя. "
                  "Используйте дистилляцию по текстам ответов.")
    elif not 2 <= length <= min(a["context"], b["context"]):
        reason = "Для полных диалогов окно должно помещаться в контекст обеих моделей."
    elif method == "topk" and settings["k"] >= vocab:
        reason = "Для Top-K выберите K меньше словаря. Для всех токенов используйте полные логиты."
    if reason:
        return dict(**plan, compatible=False, reason=reason, documents=0, supervised_tokens=0,
                    cache_bytes=0, cache_data_bytes=0, excluded=0, peak_ram_bytes=0, peak_vram_bytes=0), None
    data = Corpus(sources, codec, b, dict(seed=0, mode="sft", whole_examples=True, sequence_length=length))
    if data.excluded["train"]:
        targets = sum(int(mask[1:].sum()) for _, _, mask in _documents(data))
    else:
        targets = sum(int(split.answers[-1]) for _, split in data.splits["train"])
    plan.update(documents=data.documents, supervised_tokens=targets, excluded=data.excluded["train"],
                sources_hash=digest(data.sources))
    return budget(plan, settings, teacher_meta), data


def estimate_distillation(teacher, student, sources, settings=None):
    """Inspect manifests, tokenizer bytes and data masks. No torch or model allocation."""
    return _plan(teacher, student, sources, options(settings))[0]


def _hash_file(path, control):
    digestor = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(8 << 20):
            checkpoint(control)
            digestor.update(chunk)
    return digestor.hexdigest()


def _validated_sizes(meta):
    """Check scalar fields before using external metadata in size calculations."""
    method = meta["method"]
    if method not in ("logits", "topk", "dpo") or not isinstance(meta["files"], dict):
        raise ValueError("Неизвестный метод или неверное описание файлов кэша.")
    _ranges(meta, {"vocab_size": (2, 1_048_576), "sequence_length": (2, 131072),
                   "documents": (1, 2**53 - 1), "excluded": (0, 2**53 - 1),
                   "cache_bytes": (1, 2**63 - 1), "cache_data_bytes": (1, 2**63 - 1)})
    rows, width = meta["documents"], meta["sequence_length"]
    _ranges(meta, {"supervised_tokens": (rows, rows * width * (2 if method == "dpo" else 1))})
    checksums = [meta["teacher_hash"], meta["student_hash"], meta["tokenizer_hash"],
                 meta["pairs_hash" if method == "dpo" else "sources_hash"], *meta["files"].values()]
    if any(not isinstance(s, str) or not re.fullmatch("[0-9a-f]{64}", s) for s in checksums):
        raise ValueError("Неверная контрольная сумма в кэше.")
    if method == "dpo":
        _ranges(meta, {"tokens": (meta["supervised_tokens"] + 2 * rows, rows * width * 2)})
        if meta["teacher_hash"] != meta["student_hash"] or meta["temperature"] is not None:
            raise ValueError("Кэш DPO рассчитан для другой исходной модели.")
    else:
        _ranges(meta, {"temperature": (0.01, 100)}, (int, float))
    if method == "topk":
        _ranges(meta, {"k": (1, meta["vocab_size"] - 1)})
        _ranges(meta, {"tail_mass": (0, 1)}, (int, float))
    elif meta["k"] is not None:
        raise ValueError("Параметр K допустим только в кэше Top-K.")
    shape = sizes(meta)
    if (set(shape) != set(meta["files"]) or sum(shape.values()) != meta["cache_data_bytes"]
            or meta["cache_bytes"] != meta["cache_data_bytes"] + (64 << 10)):
        raise ValueError("Неверная структура кэша.")
    return shape


def cache_metadata(folder, *, verify=False, control=None):
    root = local(folder)
    meta = read_json(root / "meta.json", 64 << 10)
    key = sha256(root / "meta.json")
    if (meta.get("format") != FORMAT or meta.get("compatible") is not True
            or read_json(root / "meta.sha256", 256).get("sha256") != key):
        raise ValueError("Нарушена целостность манифеста кэша. Подготовьте его заново.")
    try:
        for name, size in _validated_sizes(meta).items():
            path = local(root / name)
            if (not path.is_file() or path.stat().st_size != size
                    or verify and _hash_file(path, control) != meta["files"][name]):
                raise ValueError(f"Нарушена целостность {name}. Подготовьте кэш заново.")
    except (KeyError, TypeError, OverflowError) as exc:
        raise ValueError("Неверное описание кэша дистилляции.") from exc
    return {**meta, "cache_hash": key}


def publish_cache(folder, plan, control):
    files = {}
    for name, expected in sizes(plan).items():
        path = folder / name
        if path.stat().st_size != expected:
            raise ValueError("Число сохранённых целей не совпало с расчётом. Проверьте исходные наборы.")
        with path.open("r+b") as stream:
            os.fsync(stream.fileno())
        files[name] = _hash_file(path, control)
    save_json(folder / "meta.json", {**plan, "format": FORMAT, "files": files})
    save_json(folder / "meta.sha256", {"sha256": sha256(folder / "meta.json")})
    result = cache_metadata(folder, verify=True, control=control)
    checkpoint(control)
    return result


@contextmanager
def writer(cache_dir, plan, settings, emit, control):
    from .runtime import check_vram, device_for, require_ram
    from .storage import staged

    if not plan["compatible"]:
        raise ValueError(plan["reason"])
    checkpoint(control)
    progress(emit, "Проверка объёма кэша до загрузки модели", 0, plan["documents"], cache_bytes=plan["cache_bytes"])
    require_ram(plan["peak_ram_bytes"])
    check_vram(device_for(settings), plan["peak_vram_bytes"])
    with staged(cache_dir, plan["cache_bytes"]) as folder:
        yield folder


def frozen_model(path, plan, settings):
    from .inference import Session

    session = Session(path, {"device": settings["device"], "threads": settings["threads"]})
    if model_id(session.manifest) != plan["teacher_hash"]:
        raise ValueError("Модель изменилась после расчёта. Подготовьте кэш для текущей версии.")
    session.net.requires_grad_(False)
    return session.net


def _write_teacher(folder, net, plan, data, emit, control):
    import torch

    from .inference import check_decode_memory
    from .targets import grouped_log_probs

    device = net.embed.weight.device
    check_decode_memory(net, plan["sequence_length"])
    vocab, k = plan["vocab_size"], plan["k"]
    offset, tail = 0, 0.0
    values_name = "log_probs.bin" if k else "logits.bin"
    with (torch.inference_mode(), (folder / "rows.bin").open("xb") as rows,
          (folder / values_name).open("xb") as stream,
          ((folder / "indices.bin").open("xb") if k else nullcontext()) as indices):
        for done, (row, tokens, mask) in enumerate(_documents(data), 1):
            checkpoint(control)
            if tokens.max() >= vocab:
                raise ValueError("Диалог содержит ID за пределами общего словаря.")
            x = torch.from_numpy(tokens[:-1].astype(np.int64)).unsqueeze(0).to(device)
            active = torch.from_numpy(mask[1:].astype(bool)).to(device)
            hidden = net.features(x)[0, active]
            if not hidden.size(0):
                raise ValueError("В диалоге нет целевых позиций ассистента.")
            rows.write(struct.pack("<QQQ", row, offset, offset + hidden.size(0)))
            for part in hidden.split(max(1, PROJECTION_LIMIT // vocab)):
                checkpoint(control)
                logits = net.project(part)[:, :vocab].float()
                if not logits.isfinite().all():
                    raise ValueError("Некорректные логиты учителя. Кэш не сохранён.")
                if k:
                    ids = logits.topk(k, sorted=True).indices
                    values = grouped_log_probs(logits, ids, plan["temperature"])
                    if not values.isfinite().all():
                        raise ValueError("Проверьте температуру и значения логитов учителя.")
                    tail += values[:, -1].double().exp().sum().item()
                    indices.write(ids.cpu().numpy().astype("<u4").tobytes())
                else:
                    values = logits
                stream.write(values.cpu().numpy().astype("<f4", copy=False).tobytes())
                offset += len(part)
            if done % 64 == 0:
                available(folder)
            progress(emit, "Сохранение целей учителя", done, plan["documents"], supervised_tokens=offset)
    if offset != plan["supervised_tokens"]:
        raise ValueError("Размер кэша расходится с маской целей.")
    if k:
        plan["tail_mass"] = tail / offset


def prepare_distillation(cache_dir, teacher, student, sources, settings=None, emit=None, control=None):
    started = time.perf_counter()
    settings = options(settings)
    checkpoint(control)
    plan, data = _plan(teacher, student, sources, settings)
    with writer(cache_dir, plan, settings, emit, control) as folder:
        # The student has never been allocated. Release the only model before reading the cache back.
        net = frozen_model(teacher, plan, settings)
        _write_teacher(folder, net, plan, data, emit, control)
        del net
        result = publish_cache(folder, plan, control)
    return dict(**result, path=str(cache_dir), verified=True, elapsed=time.perf_counter() - started)
