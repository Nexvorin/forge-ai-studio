"""Local text encoders: a data-only exchange format and a fixed class registry.

No AutoModel, Python plugins or foreign pickle. The controller validates bounded
metadata and counts parameters arithmetically. A worker opens checked tensors.
"""
import hashlib
import json
import math
import os
import re
import shutil
import stat

from forge.data.common import available, checkpoint, progress
from forge.images import atomic_json
from forge.ml import config as language
from forge.ml.checkpoints import describe, read_json
from forge.paths import identifier, local_path, managed
from forge.planning import checkpoint_for
from .settings import accepted, bounded, require

KIND = "imaging_encoder"
MESSAGE = "Выберите локальный текстовый CLIP, T5 Encoder или BERT с config.json и model.safetensors."
INPUT = "Проверьте конфигурацию текстового энкодера и совместимость его слоёв."
VOCAB = "Токенизатор несовместим с выбранным энкодером. Проверьте словарь, тип и специальные токены."
WEIGHTS = "Веса текстового энкодера повреждены или не соответствуют указанной архитектуре."
FORGE = "Нужна полная версия языковой модели Forge без квантования. Для LoRA сначала экспортируйте объединённую модель."
SPACE = "Недостаточно места для копии энкодера или оперативной памяти для безопасной проверки."
CHANGED = "Файлы энкодера изменились. Обновите предварительную проверку и выберите модель ещё раз."
TOKENIZERS = ("tokenizer.json", "tokenizer.model")
DIGEST = re.compile(r"[0-9a-f]{64}")
MIB = 1 << 20


def _file(folder, name, limit):
    path = managed(folder, name)
    require(path.is_file(), MESSAGE)
    info = path.stat()
    require(stat.S_ISREG(info.st_mode) and info.st_nlink == 1 and 0 < info.st_size <= limit, INPUT)
    return path


def _hash(spec):
    return hashlib.sha256(json.dumps(spec, sort_keys=True, ensure_ascii=True,
                                     separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def _config(kind, values):
    """Project only supported, validated scalar fields. Never forward a user config."""
    require(isinstance(values, dict) and not values.get("auto_map") and not values.get("trust_remote_code")
            and not values.get("quantization_config") and not values.get("is_decoder")
            and not values.get("add_cross_attention") and not values.get("pruned_heads"), INPUT)
    if kind == "forge":
        return language.architecture(values)
    require(kind in ("clip", "bert", "t5"), INPUT)
    c = {}

    def integer(name, low=1, high=1 << 17, default=None):
        value = values.get(name, default)
        require(type(value) is int and low <= value <= high, INPUT)
        c[name] = value
        return value

    def real(name, default, low=0, high=1):
        value = values.get(name, default)
        require(type(value) in (float, int) and low <= value <= high and math.isfinite(value), INPUT)
        c[name] = float(value)

    def option(name, default, allowed):
        c[name] = values.get(name, default)
        require(c[name] in allowed, INPUT)

    vocab = integer("vocab_size", 4, 1_048_576)
    integer("pad_token_id", 0, vocab-1, 1 if kind == "clip" else 0)
    if kind == "t5":
        integer("d_model", 4, 65536)
        integer("d_kv", 1, 4096)
        integer("d_ff", 4, 262144)
        integer("num_layers", 1, 1024)
        integer("num_heads", 1, 2048)
        buckets = integer("relative_attention_num_buckets", 4, 4096, 32)
        integer("relative_attention_max_distance", buckets//2+1, 1 << 20, 128)
        integer("eos_token_id", 0, vocab-1, 1)
        require(c["eos_token_id"] != c["pad_token_id"], INPUT)
        option("feed_forward_proj", "relu", ("relu", "gated-gelu", "gated-silu", "gelu"))
        real("dropout_rate", .1, 0, .95)
        real("layer_norm_epsilon", 1e-6, 1e-12, 1)
    else:
        d = integer("hidden_size", 4, 65536)
        integer("num_hidden_layers", 1, 1024)
        heads = integer("num_attention_heads", 1, 2048)
        require(d % heads == 0, INPUT)
        integer("intermediate_size", 4, 262144)
        # A prompt must have room for a word as well as the two boundary tokens.
        integer("max_position_embeddings", 3, 131072)
        real("layer_norm_eps", 1e-5 if kind == "clip" else 1e-12, 1e-12)
        option("hidden_act", "quick_gelu" if kind == "clip" else "gelu",
               ("gelu", "quick_gelu", "gelu_new", "relu", "silu"))
        if kind == "bert":
            integer("type_vocab_size", 1, 4096, 2)
            require(values.get("position_embedding_type", "absolute") == "absolute", INPUT)
            real("hidden_dropout_prob", .1, 0, .95)
            real("attention_probs_dropout_prob", .1, 0, .95)
        else:
            integer("bos_token_id", 0, vocab-1, 49406)
            integer("eos_token_id", 0, vocab-1, 49407)
            require(c["bos_token_id"] != c["eos_token_id"], INPUT)
            real("attention_dropout", 0., 0, .95)
    return c


def _dimensions(kind, c):
    v = c["vocab_size"]
    if kind == "forge":
        parts = language._breakdown(c)
        d, n, context = c["width"], c["layers"], c["context"]
        norm = 2 if c["norm"] == "layernorm" else 1
        matrices = sum(1+int(language.projection_bias(c, key)) for key in language.projections(c))
        tensors = 1+int(c["position"] == "learned") + norm + n*(2*norm + matrices + 2*(c["family"] == "qwen3"))
        count = sum(parts.values())-parts["output"]
    elif kind == "t5":
        d, n, h, f = c["d_model"], c["num_layers"], c["num_heads"], c["d_ff"]
        gated = int(c["feed_forward_proj"].startswith("gated-"))
        count = d*v + h*c["relative_attention_num_buckets"] + d
        count += n*(4*d*h*c["d_kv"]+(2+gated)*d*f+2*d)
        tensors, context = 3+n*(8+gated), 512
    else:
        d, f = c["hidden_size"], c["intermediate_size"]
        n, context = c["num_hidden_layers"], c["max_position_embeddings"]
        count = d*(v+context+c.get("type_vocab_size", 0))+2*d
        count += n*(4*d*d+2*d*f+9*d+f)
        tensors = n*16 + (4 if kind=="clip" else 5)
    require(0 < count <= 2**48, INPUT)
    return dict(width=d, context=min(context, 512), parameters=count, tensors=tensors,
                name={"clip":"CLIP", "bert":"BERT", "t5":"T5", "forge":"Forge"}[kind] + f" · {n} × {d}")


def _spec(kind, config, tokenizer, tokenizer_hash, weight_hash, tokenizer_bytes=None):
    cfg = _config(kind, config)
    require(tokenizer in TOKENIZERS and (tokenizer == "tokenizer.json" or kind in ("forge","t5")), VOCAB)
    require(all(isinstance(h, str) and DIGEST.fullmatch(h) for h in (tokenizer_hash, weight_hash)), INPUT)
    result = dict(kind=kind, config=cfg, tokenizer=tokenizer, tokenizer_hash=tokenizer_hash,
                  weight_hash=weight_hash, **_dimensions(kind, cfg))
    if tokenizer_bytes is not None:
        result["tokenizer_bytes"] = bounded(tokenizer_bytes, 1, 64*MIB)
    return dict(result, sha256=_hash(result))


def validate_encoder(spec):
    try:
        require(isinstance(spec, dict), INPUT)
        expected = _spec(spec["kind"], spec["config"], spec["tokenizer"], spec["tokenizer_hash"],
                         spec["weight_hash"], spec.get("tokenizer_bytes"))
        require(_hash(expected) == _hash(spec), INPUT)
        return expected
    except (AttributeError, KeyError, TypeError, RecursionError, OverflowError) as exc:
        raise ValueError(INPUT) from exc


def _source(path):
    folder = local_path(path)
    require(folder.is_dir(), MESSAGE)
    config = read_json(_file(folder, "config.json", 256 << 10), 256 << 10)
    require(isinstance(config.get("model_type"), str), MESSAGE)
    kind = {"clip_text_model": "clip", "bert": "bert", "t5": "t5"}.get(config["model_type"])
    supported = {"clip": ["CLIPTextModel"], "bert": ["BertModel"], "t5": ["T5EncoderModel"]}
    require(kind and config.get("architectures") in (None, [], supported[kind]), MESSAGE)
    cfg = _config(kind, config)
    summary = _dimensions(kind, cfg)
    name = "tokenizer.json"
    if kind == "t5" and not managed(folder, name).exists():
        name = "spiece.model" if managed(folder, "spiece.model").exists() else "tokenizer.model"
    dictionary = _file(folder, name, 64*MIB)
    projection = cfg.get("hidden_size", 0)
    maximum = summary["parameters"] + ((projection+1)*projection if kind == "bert" else 0)
    weights = _file(folder, "model.safetensors", maximum*4 + 16*MIB)
    require(weights.stat().st_size >= summary["parameters"]*2, WEIGHTS)
    return kind, cfg, dictionary, weights


def _snapshot(path):
    info = path.stat()
    return [path.name, info.st_size, info.st_mtime_ns]


def _stats(kind, cfg, tok, weights):
    # Pin a bounded preview to the selected source. Full content hashes are
    # computed by the worker after copying, never by the UI controller.
    stamps = [_snapshot(tok), _snapshot(weights)]
    source_key = _hash([kind, cfg, stamps])
    dimensions = _dimensions(kind, cfg)
    tok_bytes, weight_bytes = stamps[0][1], stamps[1][1]
    return dict(kind=kind, **dimensions, bytes=weight_bytes + tok_bytes,
                source_bytes=weight_bytes+tok_bytes+managed(tok.parent,"config.json").stat().st_size,
                tokenizer=tok.name, tokenizer_bytes=tok_bytes, source_key=source_key,
                ram=dimensions["parameters"]*4 + weight_bytes + 384*MIB + tok_bytes*24)


def _resources(stats, root, limits):
    import psutil

    ram_limit = int(min(psutil.virtual_memory().available*.9,
                        (limits.get("ram_gb") or math.inf)*(1 << 30)))
    free = shutil.disk_usage(root).free
    reserve = int((limits.get("disk_gb") or 0)*(1 << 30)) + 128*MIB
    disk = stats["bytes"] + MIB  # metadata, filesystem allocation and temporary JSON
    return dict(free=free, reserve=reserve, disk=disk, ram_limit=ram_limit,
                fits=stats["ram"] < ram_limit and disk+reserve <= free)


def inspect_source(path, store=None):
    stats = _stats(*_source(path))
    if store is not None:
        stats.update(_resources(stats, store.root, store.settings()))
    return stats


def validate_import(raw):
    accepted(raw, ("path", "source_key"))
    folder = local_path(raw.get("path"))
    key = inspect_source(folder)["source_key"]
    require(raw.get("source_key", key) == key, CHANGED)
    return {"path": str(folder), "source_key":key}


def describe_encoder(store, key):
    item = store.item(identifier(key))
    if item["kind"] == KIND:
        return validate_encoder(item["meta"]["spec"])
    require(item["kind"] == "model" and not item["meta"].get("draft") and not item["meta"].get("inference_only"), FORGE)
    folder = checkpoint_for(store, key, "last", verify=False)
    m = describe(folder)
    require(not m.get("adapter") and not m.get("quantization"), FORGE)
    token_file = "tokenizer.json" if "tokenizer/tokenizer.json" in m["files"] else "tokenizer.model"
    require(m["files"]["tokenizer/" + token_file] == m["tokenizer_hash"], VOCAB)
    size = _file(managed(folder, "tokenizer"), token_file, 64*MIB).stat().st_size
    return _spec("forge", m["config"], token_file, m["tokenizer_hash"], m["files"]["model.safetensors"], size)


def _copy(path, out, total, control, emit=None):
    _file(path.parent, path.name, total)
    require(path.stat().st_size == total, CHANGED)
    texture = hashlib.sha256()
    written = 0
    with path.open("rb") as f, out.open("xb") as target:
        while chunk := f.read(4*MIB):
            checkpoint(control)
            written += len(chunk)
            require(written <= total, WEIGHTS)
            texture.update(chunk)
            target.write(chunk)
            progress(emit, "Копирование энкодера", written, total)
        target.flush()
        os.fsync(target.fileno())
    require(written == total, WEIGHTS)
    return texture.hexdigest()


def import_encoder(ctx, p):
    from .dataset import output_directory, publish

    kind, cfg, dictionary, weights = _source(p["path"])
    stats = _stats(kind, cfg, dictionary, weights)
    require(stats["source_key"] == p["source_key"], CHANGED)
    budget = _resources(stats, ctx.store.root, ctx.limits)
    require(budget["fits"], SPACE)
    ctx.stage("Проверка текстового энкодера")
    token_file = "tokenizer.json" if dictionary.suffix == ".json" else "tokenizer.model"
    destination = output_directory(ctx, KIND, p["output_id"])
    available(destination.parent, budget["disk"] + int((ctx.limits.get("disk_gb") or 0) * (1 << 30)))
    with publish(destination) as stage:
        # Validate a stable private copy. Nothing else from the source directory is retained.
        tok_bytes = stats["tokenizer_bytes"]
        token_hash = _copy(dictionary, stage / token_file, tok_bytes, ctx.control)
        weight_hash = _copy(weights, stage / "model.safetensors", stats["bytes"]-tok_bytes, ctx.control, ctx.emit)
        require(inspect_source(p["path"])["source_key"] == stats["source_key"], CHANGED)
        spec = _spec(kind, cfg, token_file, token_hash, weight_hash, tok_bytes)
        ctx.stage("Проверка словаря и весов")
        build_encoder(spec, stage, pretrained=True, control=ctx.control)
        checkpoint(ctx.control)
        atomic_json(stage / "encoder.json", spec)
    meta = dict(job_id=ctx.key, spec=spec, parameters=spec["parameters"], architecture=spec["name"])
    ctx.store.register(KIND, ctx.job["name"], destination, meta, key=p["output_id"])
    return dict(item_id=p["output_id"], **meta)


def build_encoder(spec, folder, *, pretrained, store=None, encoder_id=None, control=None):
    # No torch, transformers or tokenizers import in the controller.
    from .text_runtime import TextFeatures

    spec = validate_encoder(spec)
    folder = local_path(folder)
    if pretrained and spec["kind"] == "forge":
        require(store is not None and encoder_id and describe_encoder(store, encoder_id) == spec, FORGE)
        folder = checkpoint_for(store, encoder_id, "last", verify=False)
    return TextFeatures(spec, folder, pretrained=pretrained, control=control)
