"""Controller-side validation and tensor planning. No numerical engine imports."""
import re
import shutil
from math import ceil

from forge.ml.checkpoints import read_json
from forge.ml.config import validate_device
from forge.paths import identifier, local_path, managed
from . import designer

MODEL = "imaging_model"
DATA = "imaging_dataset"
RESULT = "imaging_result"
FORGE = "forge-pixel-v1"
DDPM = "unet2d-ddpm-v1"
FEATURES = 1024
FORMAT = "forge-image-v1"
MAX_HEADER_BYTES = 96_000_000
DIGEST = re.compile("[0-9a-f]{64}")
# On-disk index keys, independent of this machine's RAM. The operator sets
# a much smaller safety limit for each directory walk (100,000 by default).
MAX_RECORDS = (1 << 31) - 1
MAX_SIZE = designer.IMAGE_SIDE
TRAIN_DEFAULTS = {
    **designer.MODEL_DEFAULTS, **designer.OPT_DEFAULTS, **designer.TOKEN_DEFAULTS, "architecture": FORGE,
    "mode": "scratch", "dataset": "", "base": None, "device": "cpu",
    "width": 32, "height": 24, "hidden": 128, "seed": 42, "steps": 180, "batch_size": 8,
    "accumulation": 1, "lr": 0.002, "precision": "fp32", "optimizer": "adamw", "schedule": "cosine",
    "rank": 4, "checkpointing": False, "preview_every": 30, "save_every": 50,
    "prompt": "", "threads": 2,
}
SAMPLE_DEFAULTS = {
    "model": "", "adapter": None, "adapter_scale": 1, "device": "cpu", "seed": 42, "steps": 24,
    "mode": "text", "prompt": "", "negative": "", "guidance": 1.15, "strength": 0.55,
    "width": 512, "height": 384, "algorithm": "ddim", "source": None, "mask": [],
}
INVALID = "Проверьте тип и диапазон параметров генерации."
BAD_DATA = "Версия набора повреждена. Создайте её заново из исходных изображений."
BAD_MODEL = "Веса повреждены или несовместимы. Выберите проверенную модель в формате Safetensors."
BAD_BASE = "Адаптер подходит только к своей исходной модели. Проверьте контрольную сумму основы."


def require(condition, message=INVALID):
    if not condition:
        raise ValueError(message)


def accepted(data, fields):
    require(isinstance(data, dict) and not data.keys() - set(fields))
    return data


def bounded(value, low, high, *, real=False):
    require(type(value) in ((int, float) if real else (int,)) and low <= value <= high)
    return value


def text(value, limit=512):
    require(isinstance(value, str) and len(value) <= limit and "\x00" not in value)
    try:
        value.encode("utf-8")
    except UnicodeError:
        raise ValueError(INVALID) from None
    return value.strip()


def validate_config(config):
    if isinstance(config, dict) and config.get("architecture") in designer.CUSTOM:
        return designer.validate(config)
    if isinstance(config, dict) and config.get("architecture") == DDPM:
        from .unet_config import validate_unet
        return validate_unet(config)
    accepted(config, ("architecture", "width", "height", "hidden"))
    require(config.get("architecture") == FORGE, BAD_MODEL)
    for k in ("width", "height"):
        require(bounded(config[k], 16, 48) % 8 == 0)
    require(bounded(config["hidden"], 64, 256) % 32 == 0)
    return dict(config)


def config_for(store, model):
    item = store.item(identifier(model), MODEL)
    require(not item["meta"].get("adapter"), "Выберите базовую модель, затем подключите адаптер отдельно.")
    return validate_config(item["meta"]["config"])


def manifest(folder):
    m = read_json(managed(folder, "manifest.json"), 1 << 20)
    require(set(m) == {"format", "config", "rank", "base_hash", "sha256", "steps"}
            and m["format"] == FORMAT, BAD_MODEL)
    cfg = validate_config(m["config"])
    bounded(m["steps"], 0, designer.INT)
    rank = bounded(m["rank"], 0, designer.INT)
    require(isinstance(m["sha256"], str) and DIGEST.fullmatch(m["sha256"]), BAD_MODEL)
    require((rank == 0 and m["base_hash"] is None) or
            (rank and isinstance(m["base_hash"], str) and DIGEST.fullmatch(m["base_hash"])), BAD_BASE)
    return m | {"config": cfg}


def _pixel_weights(cfg, rank):
    d, pixels = cfg["hidden"], cfg["width"]*cfg["height"]*3
    dims = [(pixels // 16, d), (FEATURES, d), (16, d), (d, d), (d, pixels)]
    return (sum((x + 1) * y for x, y in dims) + d * 4,
            sum((x + y) * rank for x, y in dims))


def _assets_budget(cfg):
    """Tokenizer parsing and non-persistent rotary tables are outside state_dict."""
    if cfg.get("text_encoder") != "external":
        return 0, 0, 0
    spec = cfg["encoder"]
    size = spec.get("tokenizer_bytes", 64 << 20)
    rotary = 0
    if spec["kind"] == "forge" and spec["config"]["position"] == "rope":
        from forge.ml.config import head_size
        rotary = spec["context"] * head_size(spec["config"]) * 4
    return size * 24 + rotary * 3, rotary, size


def copy_plan(cfg, rank):
    if cfg["architecture"] in designer.CUSTOM:
        shape = designer.geometry(cfg)
        base, adapter = shape.parameters, shape.rank_unit * rank
    elif cfg["architecture"] == DDPM:
        from .unet_config import count_unet
        base, adapter = count_unet(cfg, rank)
    else:
        base, adapter = _pixel_weights(cfg, rank)
    count = base + adapter
    require(count < (1 << 61), BAD_MODEL)
    ram, _, disk = _assets_budget(cfg)
    return dict(parameters=adapter if rank else base, checkpoint_bytes=0, disk_bytes=(64 << 20)+4*count+disk,
                ram_bytes=(384 << 20)+24*count+ram, vram_bytes=0)


def encoder_asset(folder, cfg):
    """Return exactly one local tokenizer, checked before the tensor backend starts."""
    directory = local_path(managed(folder, "encoder"))
    require(directory.is_dir(), BAD_MODEL)
    expected = cfg["encoder"]["tokenizer"]
    require(expected in ("tokenizer.json", "tokenizer.model"), BAD_MODEL)
    found = None
    for path in directory.iterdir():
        require(found is None and path.name == expected and local_path(path).is_file()
                and path.stat().st_nlink == 1 and 0 < path.stat().st_size <= 64 << 20, BAD_MODEL)
        require(path.stat().st_size == cfg["encoder"].get("tokenizer_bytes", path.stat().st_size), BAD_MODEL)
        found = path
    require(found is not None, BAD_MODEL)
    return found


def preview_model(store, raw):
    """Read strictly bounded configuration files only. The worker rechecks them and the tensor payload."""
    accepted(raw, ("path",))
    folder = local_path(raw["path"])
    require(folder.is_dir(), "Выберите папку модели с файлом Safetensors.")
    native = managed(folder, "manifest.json").exists()
    if native:
        m = manifest(folder)
        cfg, rank, base_hash = m["config"], m["rank"], m["base_hash"]
        filename = "adapter.safetensors" if rank else "model.safetensors"
        other = managed(folder, "manifest.json").stat().st_size
        if not rank and cfg.get("text_encoder") == "external":
            other += encoder_asset(folder, cfg).stat().st_size
    else:
        from .unet_config import from_diffusers
        cfg, rank, base_hash = from_diffusers(folder), 0, None
        filename = "diffusion_pytorch_model.safetensors"
        other = sum(managed(folder, f).stat().st_size for f in ("config.json","scheduler_config.json"))
    plan = copy_plan(cfg, rank)
    weights = managed(folder, filename)
    require(weights.is_file() and weights.stat().st_nlink == 1, BAD_MODEL)
    size = weights.stat().st_size
    count = plan["parameters"]
    require(count * (4 if native else 2) + 8 < size <= count*4 + MAX_HEADER_BYTES + 8, BAD_MODEL)
    free = shutil.disk_usage(store.root).free
    reserve = store.settings()["disk_gb"] * 2**30
    return dict(**plan, architecture=cfg["architecture"], width=cfg["width"], height=cfg["height"],
                rank=rank, base_hash=base_hash, size=size, free=free, reserve=reserve,
                native=native, source_bytes=size+other)


def validate_train(store, raw):
    p = TRAIN_DEFAULTS | accepted(raw, TRAIN_DEFAULTS)
    validate_device(p["device"])
    ds = store.item(identifier(p["dataset"]), DATA)
    require(bounded(ds["meta"]["count"], 1, MAX_RECORDS) >= 1, BAD_DATA)
    require(p["mode"] in ("scratch", "finetune", "lora", "condition"))
    require(p["precision"] in ("fp32", "bf16", "fp16"))
    require(p["precision"] == "fp32" or p["device"] != "cpu", "Для обучения на CPU выберите FP32.")
    require(p["optimizer"] in ("adamw", "sgd") and p["schedule"] in ("cosine", "constant", "linear"))
    require(type(p["checkpointing"]) is bool)
    for k, low, high in [
        ("seed", 0, 2**32-1), ("steps", 1, designer.INT), ("batch_size", 1, designer.INT),
        ("accumulation", 1, designer.INT), ("rank", 1, designer.INT), ("save_every", 1, designer.INT),
        ("preview_every", 1, designer.INT), ("threads", 1, 256),
    ]:
        bounded(p[k], low, high)
    bounded(p["lr"], 1e-10, 1, real=True)
    p["prompt"] = text(p["prompt"])
    if p["mode"] == "scratch":
        require(not p["base"])
        require(p["architecture"] in (FORGE, *designer.CUSTOM))
        config = designer.training_config(store, p, None) if p["architecture"] in designer.CUSTOM else (
            validate_config({k: p[k] for k in ("architecture", "width", "height", "hidden")}))
        p["base"] = None
    else:
        config = config_for(store, p["base"])
        if config["architecture"] in designer.CUSTOM:
            config = designer.training_config(store, p, config)
        else:
            require(p["mode"] != "condition", "Для добавления текста выберите безусловную модель U-Net или DiT.")
        p.update(width=config["width"], height=config["height"], hidden=config.get("hidden", 0),
                 architecture=config["architecture"])
        if config["architecture"] == DDPM:
            p["prompt"] = ""
    if config["architecture"] not in designer.CUSTOM:
        p.update(designer.MODEL_DEFAULTS, encoder_id=None, encoder_sha256=None)
    else:
        p.update(config)
    if not designer.extra_keys(config):
        for key in designer.TOKEN_DEFAULTS:
            p.pop(key, None)
    designer.validate_options(p, config)
    if config["architecture"] != DDPM and config.get("text_encoder") != "none":
        require(ds["meta"]["captioned"] >= 1,
                "Добавьте хотя бы одну подпись или тег и сохраните версию набора.")
    return p


def validate_source(value):
    src = accepted(value, ("path", "item", "input"))
    if "path" in src:
        require(len(src) == 1 and isinstance(src["path"], str))
        path = local_path(src["path"])
        require(path.is_file() and path.suffix.casefold() in
                (".bmp", ".jpeg", ".jpg", ".jfif", ".png", ".webp", ".gif"),
                "Укажите локальное изображение PNG, JPEG, BMP, GIF или WebP.")
        return {"path": str(path)}
    require(type(src.get("input", False)) is bool)
    return {"item": identifier(src["item"]), "input": src.get("input", False)}


def validate_strokes(strokes):
    require(isinstance(strokes, list) and 1 <= len(strokes) <= 256, "Закрасьте кистью область замены.")
    count = 0
    for stroke in strokes:
        accepted(stroke, ("size", "points", "erase"))
        require(type(stroke.get("erase", False)) is bool)
        bounded(stroke["size"], 0.001, 1, real=True)
        points = stroke["points"]
        require(isinstance(points, list) and points)
        count += len(points)
        require(count <= 16384, "Слишком много штрихов. Упростите маску или выберите кисть крупнее.")
        for point in points:
            require(isinstance(point, list) and len(point) == 2)
            for coordinate in point:
                bounded(coordinate, 0, 1, real=True)
    return strokes


def validate_sample(store, raw):
    p = SAMPLE_DEFAULTS | accepted(raw, SAMPLE_DEFAULTS)
    validate_device(p["device"])
    config = config_for(store, p["model"])
    require(p["mode"] in ("text", "image", "inpaint"))
    if config.get("objective") == "flow":
        if "algorithm" not in raw:
            p["algorithm"] = "euler"
        require(p["algorithm"] in ("euler", "heun"), "Для Flow Matching выберите метод Эйлера или Хойна.")
    else:
        require(p["algorithm"] in ("ddim", "ancestral"))
    p["prompt"], p["negative"] = text(p["prompt"]), text(p["negative"])
    if config["architecture"] == DDPM or config.get("text_encoder") == "none":
        require(not (p["prompt"] or p["negative"]), "Безусловный генератор не использует текст.")
    else:
        require(p["prompt"], "Введите описание. Начните со слов из подписей набора.")
    for k in ("width", "height"):
        side = bounded(p[k], 8, MAX_SIZE)
        require(config["architecture"] in designer.CUSTOM or side % 8 == 0)
    require(p["width"] * p["height"] <= designer.IMAGE_PIXELS,
            "Размер превышает 24 мегапикселя. Уменьшите одну из сторон.")
    bounded(p["seed"], 0, 2**32-1)
    bounded(p["steps"], 1, 1000)
    bounded(p["guidance"], 0, 8, real=True)
    bounded(p["strength"], 0.01, 1, real=True)
    bounded(p["adapter_scale"], 0, 2, real=True)
    if p["mode"] != "text":
        p["source"] = validate_source(p["source"])
        if "item" in p["source"]:
            store.item(p["source"]["item"], RESULT)
    else:
        p["source"] = None
    p["mask"] = validate_strokes(p["mask"]) if p["mode"] == "inpaint" else []
    if p["adapter"] is not None:
        adapter = store.item(identifier(p["adapter"]), MODEL)["meta"]
        require(adapter.get("adapter") and adapter["base_hash"] == store.item(p["model"], MODEL)["meta"]["sha256"],
                BAD_BASE)
    return p


def edit_record(raw, count):
    r = dict(accepted(raw, ("index", "caption", "tags", "crop", "resize", "keep_ratio", "exclude")))
    bounded(r["index"], 0, count - 1)
    if "caption" in r:
        r["caption"] = text(r["caption"])
    if "tags" in r:
        require(isinstance(r["tags"], list) and len(r["tags"]) <= 24)
        r["tags"] = list(dict.fromkeys(t for name in r["tags"] if (t := text(name, 48))))
    for k in ("exclude", "keep_ratio"):
        require(type(r.get(k, False)) is bool)
    if "resize" in r:
        require(isinstance(r["resize"], list) and len(r["resize"]) == 2)
        for v in r["resize"]:
            bounded(v, 8, 4096)
    if "crop" in r:
        require(isinstance(r["crop"], list) and len(r["crop"]) == 4)
        l, t, right, bottom = r["crop"]
        for v in r["crop"]:
            bounded(v, 0, 1, real=True)
        require(l < right and t < bottom, "Выберите непустую область кадрирования.")
    return r


def validate_import(store, raw):
    source = raw.get("source") if isinstance(raw, dict) else None
    if source == "caption":
        from .captions import validate_caption
        return validate_caption(store, raw)
    if source == "demo":
        accepted(raw, ("source", "language"))
        return {"source": source, "language": "en" if raw.get("language") == "en" else "ru"}
    if source == "files":
        accepted(raw, ("source", "paths", "sidecars", "max_images"))
        require(type(raw.get("sidecars", False)) is bool)
        limit = bounded(raw.get("max_images", 100_000), 1, MAX_RECORDS)
        require(isinstance(raw["paths"], list) and 1 <= len(raw["paths"]) <= 50_000,
                "Выберите от 1 до 50 000 файлов или папок.")
        paths = [str(local_path(path)) for path in raw["paths"]]
        return dict(source=source, paths=paths, sidecars=raw.get("sidecars", False), max_images=limit)
    if source == "edit":
        from .index import GROUP_SHAPE
        accepted(raw, ("source", "dataset", "changes", "groups"))
        count = bounded(store.item(raw["dataset"], DATA)["meta"]["count"], 1, MAX_RECORDS)
        rules = raw.get("groups", [])
        require(isinstance(rules, list) and len(rules) <= 256)
        require(isinstance(raw["changes"], list) and len(raw["changes"]) <= count and (raw["changes"] or rules))
        changes = [edit_record(c, count) for c in raw["changes"]]
        require(len(set(c["index"] for c in changes)) == len(changes))
        groups = []
        for rule in rules:
            accepted(rule, ("group", "caption", "tags", "resize", "keep_ratio", "replace_tags"))
            shape = rule["group"]
            require(isinstance(shape, str) and (not shape or GROUP_SHAPE.fullmatch(shape)))
            replace = rule.get("replace_tags", False)
            require(type(replace) is bool)
            row = edit_record({k: v for k, v in rule.items() if k not in ("group", "replace_tags")} | {"index": 0}, count)
            del row["index"]
            groups.append(dict(row, group=shape, replace_tags=replace))
        return dict(source=source, dataset=raw["dataset"], changes=changes, groups=groups)
    require(source == "model")
    accepted(raw, ("source", "path", "base"))
    path = local_path(raw["path"])
    require(path.is_dir(), "Выберите папку модели с файлом Safetensors.")
    if raw.get("base"):
        config_for(store, raw["base"])
    return dict(source=source, path=str(path), base=raw.get("base") or None)


def validate_export(store, raw):
    accepted(raw, ("item", "merge", "adapter_scale"))
    item = store.item(identifier(raw["item"]))
    require(item["kind"] in (DATA, MODEL, RESULT))
    require(type(raw.get("merge", False)) is bool)
    if raw.get("merge"):
        require(item["kind"] == MODEL and item["meta"].get("adapter"), BAD_BASE)
    scale = bounded(raw.get("adapter_scale", 1), 0, 2, real=True)
    return dict(item=raw["item"], merge=raw.get("merge", False), adapter_scale=scale)


VALIDATORS = {"imaging_train": validate_train, "imaging_generate": validate_sample,
              "imaging_import": validate_import, "imaging_export": validate_export}


def prepare(store, kind, params):
    if kind == "imaging_encoder_import":
        from .encoders import validate_import as validate_encoder_import
        return validate_encoder_import({k: v for k, v in params.items() if k != "limits"}), "cpu"
    require(kind in VALIDATORS and isinstance(params, dict))
    values = VALIDATORS[kind](store, {k: v for k, v in params.items() if k != "limits"})
    return values, values.get("device", "cpu")


def estimate(store, p, *, generate=False):
    """Memory budget for weights, optimizer state, activations and worker overhead."""
    cfg = config_for(store, p["model"]) if generate else p
    if not generate and p.get("base") and p["architecture"] == DDPM:
        cfg = config_for(store, p["base"])
    pixels = cfg["width"] * cfg["height"] * 3
    report = {}
    if cfg.get("architecture") in designer.CUSTOM:
        shape = designer.geometry(cfg)
        parts = designer.components(shape, p, generate=generate)
        params = sum(item["total"] for item in parts.values())
        trainable = sum(item["trainable"] for item in parts.values())
        per_image = shape.activation_bytes(p.get("checkpointing"), generate) + pixels*20
        report = dict(components=parts, tokens=shape.tokens, frozen=params-trainable,
                      grid=list(designer.grid(cfg)), activation_per_image=per_image)
    elif cfg.get("architecture") == DDPM:
        from .unet_config import count_unet
        params, low_rank = count_unet(cfg, p.get("rank", 4))
        per_image = 128 << 20
    else:
        params, low_rank = _pixel_weights(cfg, p.get("rank", 4))
        per_image = (pixels + cfg["hidden"] * 8 + FEATURES) * 128
    if not report:
        trainable = 0 if generate else low_rank if p["mode"] == "lora" else params
        if not generate and p["mode"] == "lora":
            params += trainable
    if generate and p.get("adapter"):
        params += store.item(p["adapter"], MODEL)["meta"]["parameters"]
    checkpoint = (params if generate else trainable) * (8 if p.get("optimizer") == "sgd" else 12) + (2 << 20)
    batch = 2 if generate else p["batch_size"]
    activation = per_image * batch
    if report and not generate:
        preview_batch = 1 if cfg["text_encoder"] == "none" else 2
        activation = max(activation, (shape.activation_bytes(inference=True) + pixels*20) * preview_batch)
    if not report and p.get("checkpointing"):
        activation //= 2
    working = params * 4 + trainable * 16 + activation
    cpu = p["device"] == "cpu"
    io = 192 << 20
    if generate:
        io += p["width"]*p["height"]*20
    else:
        # Two compact split arrays share N entries. The shuffled training order
        # uses at most N more. Include array growth, bounded copy chunks and
        # the in-memory caption/token lists even for batches resident on GPU.
        count = bounded(store.item(p["dataset"], DATA)["meta"]["count"], 1, MAX_RECORDS)
        index_bytes = count * 12
        token_bytes = 8 << 10
        if cfg["architecture"] in designer.CUSTOM:
            if cfg["text_encoder"] == "transformer":
                token_bytes = cfg["context"] * 64
            elif cfg["text_encoder"] == "external":
                token_bytes = cfg["encoder"]["context"] * 64
            elif cfg["text_encoder"] == "none":
                token_bytes = 0
        input_batch_bytes = (pixels*8 + (8 << 10) + token_bytes) * batch
        report.update(index_bytes=index_bytes, input_batch_bytes=input_batch_bytes)
        io += input_batch_bytes + index_bytes + (64 << 20)
    copies = max(params * 16, checkpoint * 3)
    asset_ram, asset_vram, asset_disk = _assets_budget(cfg)
    extra = 0 if generate else ((params * 4 if p["snapshot_step"] else 0) +
                                ceil(p["steps"]/p["preview_every"]) * (1 << 20) +
                                asset_disk * (1+bool(p["snapshot_step"])))
    return dict(**report, parameters=params, trainable=trainable, checkpoint_bytes=checkpoint,
                ram_bytes=(384 << 20) + io + (working if cpu else 0) + copies + asset_ram,
                vram_bytes=0 if cpu else (512 << 20) + working + asset_vram,
                disk_bytes=(110 << 20) if generate else checkpoint * 3 + params * 4 + extra + (64 << 20))
