"""Checked model interchange and write-then-publish checkpoints."""
import math
import os
import platform
import tempfile
from contextlib import contextmanager
from importlib import metadata
from pathlib import Path

import numpy as np
import torch
from safetensors import SafetensorError
from safetensors.torch import load_file, save_file

from forge.data import import_tokenizer, load_tokenizer
from forge.data.common import available, checkpoint as check_control, local, progress, save_json, sha256

from .checkpoints import FORMAT, LEGACY_TRAINER, PACKED, TRAINER, TRAINERS, optimizer_file_limit, verify_files
from .config import MYAI, estimate, head_size
from .legacy_state import read_legacy
from .model import Decoder, load_myai_state
from .quantization import pack, storage_bytes, unpack_into
from .runtime import DTYPES, require_ram
from .trainer_state import TensorSpec, load_trainer, save_trainer


def versions():
    return {"python": platform.python_version(), "torch": str(torch.__version__),
            "cuda": torch.version.cuda, "numpy": np.__version__,
            **{key: metadata.version(key) for key in ("sentencepiece", "tokenizers", "safetensors")}}


def _require_finite(weights):
    for name, tensor in weights.items():
        if (not isinstance(tensor, torch.Tensor) or tensor.layout != torch.strided
                or tensor.device.type != "cpu" or tensor.dtype not in DTYPES.values() or not tensor.is_contiguous()):
            raise ValueError(f"Неподдерживаемый тензор весов · {name}")
        for part in tensor.flatten().split(4_000_000):
            if not torch.isfinite(part).all():
                raise ValueError(f"В весах обнаружены NaN или Inf · {name}")


def load_bundle(checkpoint, *, resume=False):
    root = local(checkpoint)
    m = verify_files(root, trainer=resume)
    tok = load_tokenizer(root / "tokenizer")
    c = m["config"]
    if tok.fingerprint != m["tokenizer_hash"] or tok.vocab_size != c["vocab_size"]:
        raise ValueError("Токенизатор отличается от исходного словаря этой модели.")
    need = m["parameters"] * 4
    rotary = 12 * c["context"] * head_size(c) if c["position"] == "rope" else 0
    require_ram(need * 2 + rotary)
    paths = [root / "model.safetensors"]
    if m.get("adapter"):
        paths.append(root / "adapter.safetensors")
    total = sum(p.stat().st_size for p in paths)
    minimum = m["parameters"] * m["quantization"]["bits"] // 8 if m.get("quantization") else need // 2
    if not minimum <= total <= need + (16 << 20):
        raise ValueError("Размер весов не соответствует указанному числу параметров.")
    net = Decoder(c)
    if m.get("adapter"):
        net.add_adapter(m["adapter"])
    try:
        weights = load_file(paths[0])
        if any(k.endswith((".lora_a", ".lora_b")) for k in weights):
            raise ValueError("Параметры адаптера должны храниться отдельно от основных весов.")
        if len(paths) == 2:
            adapter = load_file(paths[1])
            if any(not k.endswith((".lora_a", ".lora_b")) for k in adapter):
                raise ValueError("Адаптер пытается заменить основные веса.")
            weights.update(adapter)
        if m.get("quantization"):
            unpack_into(net.state_dict(), weights, m["precision"])
            _require_finite(net.state_dict())
        else:
            _require_finite(weights)
            net.load_state_dict(weights, strict=True)
    except (ValueError, RuntimeError, OSError, SafetensorError) as exc:
        raise ValueError("Веса не соответствуют архитектуре или повреждены.") from exc
    return net, tok, m


def read_trainer(folder, manifest):
    """A manifest selects exactly one format. Never fall back after failure."""
    names = TRAINERS.intersection(manifest.get("files", ()))
    if len(names) != 1:
        raise ValueError("Для продолжения нужна полная контрольная точка с оптимизатором.")
    name = next(iter(names))
    path = local(folder / name)
    if path.stat().st_size > optimizer_file_limit(manifest):
        raise ValueError("Размер файла оптимизатора превышает ожидаемый.")
    try:
        return load_trainer(path, manifest, legacy=name == LEGACY_TRAINER)
    except (KeyError, TypeError, RecursionError, OverflowError) as exc:
        raise ValueError("Не найдено состояние оптимизатора Forge.") from exc


@torch.inference_mode()
def verify_roundtrip(net, reloaded, precision, *, transformers=False):
    seq = torch.arange(min(16, net.config["context"]))
    ids = torch.stack((seq, seq * 277 + 803, -1 - seq * 823)) % net.config["vocab_size"]
    reference = net.eval()(ids, last=True)
    actual = reloaded.eval()(ids).logits[:, -1] if transformers else reloaded.eval()(ids, last=True)
    abs_err = (actual - reference).abs().max().item()
    relative = ((actual - reference).norm(dim=-1) / reference.norm(dim=-1).clamp_min(1e-6)).max().item()
    tolerance = {"fp32": 1e-5, "fp16": 0.02, "bf16": 0.1, "int8": 0.08, "int4": 0.4}[precision]
    if not math.isfinite(relative) or (relative > tolerance and abs_err > 1e-5):
        raise ValueError(f"Погрешность логитов выше допуска. Выберите более высокую точность. · {relative:.4g} > {tolerance}")
    matches = (actual.argmax(-1) == reference.argmax(-1)).sum().item()
    return {"max_abs_error": abs_err, "relative_error": relative, "tolerance": tolerance,
            "probes": ids.size(0), "argmax_matches": matches}


@contextmanager
def staged(dest, required):
    """A sibling staging directory is published only after a readback check."""
    dest = local(dest)
    occupied = "Копия не записана. Выберите новый каталог назначения."
    if os.path.lexists(dest):
        raise ValueError(occupied)
    dest.parent.mkdir(parents=True, exist_ok=True)
    available(dest.parent, required)
    with tempfile.TemporaryDirectory(dir=dest.parent, prefix=".forge-part-") as tmp:
        stage = Path(tmp)
        yield stage
        if os.path.lexists(local(dest)):
            raise ValueError(occupied)
        try:
            local(stage).rename(dest)
        except FileExistsError:
            raise ValueError(occupied) from None


def write_bundle(dest, net, tokenizer_dir, train, *, step, tokens, metrics, tokenizer_hash, trainer=None,
                 precision="fp32", sources=None, manual=False, origin="forge", control=None):
    if precision not in (*DTYPES, *PACKED):
        raise ValueError("Выберите FP32, FP16, BF16, INT8 или INT4.")
    packed = PACKED.get(precision)
    if packed and (net.adapter or trainer is not None):
        raise ValueError("Квантование доступно для экспорта весов. Сначала объедините LoRA в копии.")
    plan = estimate(net.config, train)
    required = plan["checkpoint_bytes"] if trainer is not None else 4 * plan["parameters"]
    if packed:
        required = storage_bytes(net.state_dict(), precision) + (2 << 20)
    with staged(dest, required) as stage:
        tok = import_tokenizer(tokenizer_dir, stage / "tokenizer")
        if tok["fingerprint"] != tokenizer_hash or tok["vocab_size"] != net.config["vocab_size"]:
            raise ValueError("Токенизатор изменился, сохранение с другим словарём отменено.")
        weights = {k: w.detach().to(device="cpu", dtype=DTYPES.get(precision, torch.float32)).contiguous()
                   for k, w in net.state_dict().items()}
        _require_finite(weights)
        if packed:
            weights = pack(weights, precision, control=control)
        if net.adapter:
            adapter = {k: weights.pop(k) for k in list(weights) if k.endswith((".lora_a", ".lora_b"))}
            save_file(adapter, stage / "adapter.safetensors")
            del adapter
        save_file(weights, stage / "model.safetensors")
        del weights
        if trainer is not None:
            save_trainer(stage / TRAINER, trainer)
        files = {}
        for path in stage.rglob("*"):
            if path.is_file():
                with path.open("r+b") as stream:
                    os.fsync(stream.fileno())
                files[path.relative_to(stage).as_posix()] = sha256(path)
        m = {
            "format": FORMAT, "origin": origin, "config": net.config, "train": plan["train"],
            "parameters": plan["parameters"], "trainable": plan["trainable"],
            "adapter": net.adapter, "precision": precision, "step": step, "tokens": tokens,
            "tokenizer_hash": tok["fingerprint"], "metrics": metrics, "files": files,
            "versions": versions(), "sources": sources or [], "manual": manual,
        }
        if packed:
            m["quantization"] = dict(packed)
            m["packed_bytes"] = (stage / "model.safetensors").stat().st_size
            m["compression_ratio"] = plan["weights_bytes"] / m["packed_bytes"]
        save_json(stage / "manifest.json", m)
        save_json(stage / "manifest.sha256", {"sha256": sha256(stage / "manifest.json")})
        if trainer is not None:
            verify_files(stage, trainer=True)
            validation = {}
        else:
            validation = verify_roundtrip(net, load_bundle(stage)[0], precision)
        check_control(control)
    return {**m, "path": str(dest), "verified": True, **validation}


def _validate_myai(state):
    """Validate packed QKV names, shapes and metric types before materialization."""
    width, hidden = MYAI["width"], MYAI["ffn"]
    expected = {"embed.weight": (MYAI["vocab_size"], width), "position": (MYAI["context"], width),
                "layers.12.weight": (width,), "layers.12.bias": (width,)}
    for i in range(MYAI["layers"]):
        prefix = f"layers.{i}."
        for key in ("norm.weight", "norm.bias", "ff.0.weight", "ff.0.bias"):
            expected[prefix + key] = (width,)
        expected[prefix + "qkv.weight"] = (3 * width, width)
        expected[prefix + "out.weight"] = (width, width)
        expected[prefix + "ff.1.weight"] = (hidden, width)
        expected[prefix + "ff.3.weight"] = (width, hidden)
    weights = state.get("net")
    if (type(weights) is not dict or set(weights) != expected.keys()
            or any(not isinstance(spec, TensorSpec) or spec.shape != expected[k]
                   or spec.dtype not in ("F32", "F16", "BF16") for k, spec in weights.items())):
        raise ValueError("Число параметров в копии отличается от MyAI.")
    if (type(state.get("step")) is not int or not 0 <= state["step"] < 2**63
            or any(type(state.get(k)) not in (int, float) or not math.isfinite(state[k]) for k in ("wiki", "chat"))
            or any(type(k) is not str or k != "net" and v is not None and type(v) not in (bool, int, float, str)
                   for k, v in state.items())):
        raise ValueError("Некорректный шаг или метрики MyAI.")


def import_myai(source, dest):
    """Accept only the known 69.8M MyAI inference schema, never execute external modules."""
    src = local(source)
    file = local(src / "best.pt") if src.is_dir() else src
    if not file.is_file() or file.suffix.lower() != ".pt" or not 130_000_000 <= file.stat().st_size <= 300_000_000:
        raise ValueError("Выберите best.pt или last.pt модели MyAI, без состояния оптимизатора.")
    token_file = local(file.parent / "ru.model")
    codec = load_tokenizer(token_file)
    if (codec.vocab_size, codec.eos_id, codec.user_id, codec.bot_id, codec.nl_id) != (16384, 2, 3, 4, 5):
        raise ValueError("Ожидался исходный ru.model со словарём и маркерами MyAI.")
    require_ram(1 << 30)
    try:
        state = read_legacy(file, 300_000_000, _validate_myai, maximum=256)
        weights = state["net"]
        if len(weights) != 100 or sum(v.numel() for v in weights.values()) != 69_827_840:
            raise ValueError("Число параметров в копии отличается от MyAI.")
        _require_finite(weights)
        net = Decoder(MYAI)
        load_myai_state(net, weights)
        metrics = {"wiki": float(state["wiki"]), "chat": float(state["chat"])}
        step = state["step"]
    except Exception as exc:
        raise ValueError("Нужен неповреждённый экспорт MyAI из 69 827 840 параметров, без стороннего кода.") from exc
    # MyAI exports have a step index but no measured token counter.
    return write_bundle(dest, net, token_file, {}, step=step, tokens=None, metrics=metrics, origin="myai",
                        tokenizer_hash=codec.fingerprint)


def export_model(checkpoint, dest, format="forge", precision="fp32", merge=False, *, emit=None, control=None):
    if format not in ("forge", "transformers", "pytorch", "adapter", "gguf"):
        raise ValueError("Формат экспорта не поддерживается для этой архитектуры.")
    if precision not in (*DTYPES, *PACKED):
        raise ValueError("Выберите FP32, FP16, BF16, INT8 или INT4.")
    if precision in PACKED and format not in ("forge", "gguf"):
        raise ValueError("Для архива INT8 или INT4 выберите формат Forge или совместимый GGUF.")
    if type(merge) is not bool:
        raise ValueError("Выберите, нужно ли объединить адаптер.")
    check_control(control)
    progress(emit, "Проверка исходной модели и словаря", 0, 4)
    net, codec, m = load_bundle(checkpoint)
    check_control(control)
    train = {**m["train"], "prompts": []}
    if merge and net.adapter:
        net.merge_adapter()
        train["qlora"] = False
        train["mode"] = "sft" if train["mode"] == "lora_sft" else "pretrain"
    progress(emit, "Преобразование весов и проверка повторной загрузки", 1, 4)
    if format == "gguf":
        from .gguf_export import export_gguf
        return export_gguf(local(checkpoint), dest, precision, net, codec, emit, control)
    if format != "forge":
        from .interchange import export_external
        return export_external(checkpoint, dest, format, precision, net, codec, m, control=control)
    return write_bundle(dest, net, local(checkpoint) / "tokenizer", train, step=m["step"],
                        tokens=m["tokens"], metrics=m["metrics"], precision=precision, origin=m["origin"],
                        tokenizer_hash=m["tokenizer_hash"], control=control)


def import_model(source, dest):
    source = local(source)
    if source.is_file() and source.name in ("config.json", "model.safetensors"):
        source = source.parent
    if source.suffix.lower() == ".gguf":
        raise ValueError("GGUF служит для инференса. Для дообучения нужны исходные веса Safetensors.")
    if not (source / "manifest.json").is_file():
        from .interchange import import_transformers
        return import_transformers(source, dest)
    return export_model(source, dest)
