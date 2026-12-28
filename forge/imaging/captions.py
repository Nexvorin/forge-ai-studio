"""Offline BLIP captioning. Local files supply numbers and vocabulary, never import paths."""
import json
import math
import os
import stat

from forge.data.common import checkpoint
from forge.paths import identifier, local_path, managed
from .settings import DATA, MAX_RECORDS, accepted, bounded, require, text

MIB = 1 << 20
MAX_WEIGHTS = 1280 * MIB
MAX_PARAMETERS = 310_000_000
BAD_CONFIG = "Нужна локальная модель BLIP для подписей с архитектурой BlipForConditionalGeneration."
BAD_FILES = "Проверьте папку BLIP. Нужны config.json, model.safetensors и словарь WordPiece."
BAD_VOCAB = "Словарь не подходит к BLIP. Проверьте vocab.txt или tokenizer.json формата WordPiece."
BAD_WEIGHTS = "Веса BLIP повреждены или несовместимы. Нужен один файл model.safetensors без квантования."
BAD_OUTPUT = "BLIP не вернула корректную подпись. Проверьте веса и словарь, затем повторите запуск."
BAD_RAM = "Недостаточно оперативной памяти для BLIP. Освободите память или выберите меньшую модель."
MEAN = (0.48145466, 0.4578275, 0.40821073)
STD = (0.26862954, 0.26130258, 0.27577711)
FIELDS = ("source", "dataset", "path", "only_empty", "max_tokens", "threads")


def _read(path, cap):
    require(path.is_file(), BAD_FILES)
    with path.open("rb") as stream:
        info = os.fstat(stream.fileno())
        require(stat.S_ISREG(info.st_mode) and 0 < info.st_size <= cap, BAD_FILES)
        raw = stream.read(cap + 1)
    require(len(raw) == info.st_size, BAD_FILES)
    return raw


def _object(raw, error):
    def unique(items):
        data = dict(items)
        require(len(data) == len(items), error)
        return data

    def finite(value):
        result = float(value)
        require(math.isfinite(result), error)
        return result

    try:
        data = json.loads(raw.decode("utf-8-sig"), object_pairs_hook=unique, parse_constant=finite, parse_float=finite)
    except (ValueError, RecursionError, OverflowError):
        raise ValueError(error) from None
    require(isinstance(data, dict), error)
    return data


def _block(data, name):
    require(isinstance(data, dict) and data.get("model_type", name) == name and
            data.get("hidden_act", "gelu") == "gelu" and not data.get("auto_map"), BAD_CONFIG)
    cfg = {key: bounded(data.get(key), low, high) for key, low, high in [
        ("hidden_size", 8, 1024), ("num_attention_heads", 1, 16),
        ("num_hidden_layers", 1, 16), ("intermediate_size", 8, 4096)]}
    require(cfg["hidden_size"] % cfg["num_attention_heads"] == 0, BAD_CONFIG)
    default = 1e-12 if name == "blip_text_model" else 1e-5
    cfg["layer_norm_eps"] = bounded(data.get("layer_norm_eps", default), 1e-14, .01, real=True)
    return cfg


def _configuration(folder):
    raw = _object(_read(managed(folder, "config.json"), 256 << 10), BAD_CONFIG)
    require(raw.get("model_type") == "blip" and raw.get("architectures") == ["BlipForConditionalGeneration"]
            and not any(raw.get(k) for k in ("auto_map", "trust_remote_code", "quantization_config")), BAD_CONFIG)
    text_cfg, image_cfg = raw.get("text_config"), raw.get("vision_config")
    language = _block(text_cfg, "blip_text_model")
    vision = _block(image_cfg, "blip_vision_model")
    require(image_cfg.get("num_channels", 3) == 3 and text_cfg.get("is_decoder", True) is True and
            text_cfg.get("tie_word_embeddings", True) is True, BAD_CONFIG)
    side = vision["image_size"] = bounded(image_cfg.get("image_size"), 16, 512)
    patch = vision["patch_size"] = bounded(image_cfg.get("patch_size"), 4, 64)
    require(side % patch == 0 and side // patch <= 32, BAD_CONFIG)
    count = language["vocab_size"] = bounded(text_cfg.get("vocab_size"), 8, 65_536)
    language["max_position_embeddings"] = bounded(text_cfg.get("max_position_embeddings", 512), 8, 1024)
    for name in ("bos_token_id", "sep_token_id", "pad_token_id"):
        language[name] = bounded(text_cfg.get(name), 0, count - 1)
    language["eos_token_id"] = language["sep_token_id"]
    # No external processor, generation or tokenizer configuration is executed.
    pre = managed(folder, "preprocessor_config.json")
    if pre.exists():
        spec = _object(_read(pre, 64 << 10), BAD_CONFIG)
        size = spec.get("size", side)
        require(size == side or size == {"height": side, "width": side}, BAD_CONFIG)
        for key in ("do_resize", "do_normalize", "do_rescale"):
            require(spec.get(key, True) is True, BAD_CONFIG)
        require(spec.get("resample", 3) == 3 and spec.get("rescale_factor", 1/255) == 1/255, BAD_CONFIG)
        for key, expected in (("image_mean", MEAN), ("image_std", STD)):
            values = spec.get(key, list(expected))
            require(isinstance(values, list) and len(values) == 3 and
                    all(type(x) in (float, int) and abs(x-y) < 1e-6 for x, y in zip(values, expected)), BAD_CONFIG)
    return language, vision


def _vocabulary(folder, config):
    path = managed(folder, "vocab.txt")
    count = config["vocab_size"]
    if path.exists():
        try:
            tokens = _read(path, 4*MIB).decode("utf-8-sig").splitlines()
        except UnicodeError:
            raise ValueError(BAD_VOCAB) from None
        # The standard BERT list omits the two BLIP control symbols.
        if len(tokens) == count-2 and config["bos_token_id"] == count-2:
            tokens.extend(("[DEC]", "[ENC]"))
    else:
        raw = _object(_read(managed(folder, "tokenizer.json"), 6*MIB), BAD_VOCAB)
        model = raw.get("model")
        require(isinstance(model, dict) and model.get("type") == "WordPiece" and
                model.get("continuing_subword_prefix", "##") == "##", BAD_VOCAB)
        vocab = model.get("vocab")
        require(isinstance(vocab, dict) and 0 < len(vocab) <= count, BAD_VOCAB)
        added = raw.get("added_tokens", [])
        require(isinstance(added, list) and len(added) <= 256, BAD_VOCAB)
        for item in added:
            require(isinstance(item, dict) and isinstance(item.get("content"), str), BAD_VOCAB)
            key, value = item["content"], item.get("id")
            require(vocab.setdefault(key, value) == value, BAD_VOCAB)
        require(len(vocab) == count and all(type(i) is int for i in vocab.values()) and
                set(vocab.values()) == set(range(count)), BAD_VOCAB)
        tokens = sorted(vocab, key=vocab.get)
    require(len(tokens) == count and len(set(tokens)) == count and
            all(0 < len(t) <= 128 and t.isprintable() for t in tokens), BAD_VOCAB)
    require(tokens[config["bos_token_id"]] == "[DEC]" and tokens[config["sep_token_id"]] == "[SEP]"
            and tokens[config["pad_token_id"]] == "[PAD]", BAD_VOCAB)
    return tokens


def _weights(folder):
    path = managed(folder, "model.safetensors")
    require(path.is_file(), BAD_FILES)
    with path.open("rb") as stream:
        info = os.fstat(stream.fileno())
        require(stat.S_ISREG(info.st_mode) and 8 < info.st_size <= MAX_WEIGHTS, BAD_WEIGHTS)
        length = int.from_bytes(stream.read(8), "little")
        require(2 <= length <= min(info.st_size-8, MIB), BAD_WEIGHTS)
        header = _object(stream.read(length), BAD_WEIGHTS)
    header.pop("__metadata__", None)
    require(0 < len(header) <= 1024, BAD_WEIGHTS)
    total = 0
    for name, row in header.items():
        require(len(name) <= 240 and isinstance(row, dict) and row.get("dtype") in ("F16", "BF16", "F32"), BAD_WEIGHTS)
        dims = row.get("shape")
        require(isinstance(dims, list) and 1 <= len(dims) <= 4 and
                all(type(d) is int and 0 < d <= 65536 for d in dims), BAD_WEIGHTS)
        total += math.prod(dims)
    require(total <= MAX_PARAMETERS and 2*total <= info.st_size-8-length <= 4*total, BAD_WEIGHTS)
    return path, total, info.st_size


def validate_caption(store, raw):
    accepted(raw, FIELDS)
    require(raw.get("source") == "caption")
    dataset = identifier(raw.get("dataset"))
    bounded(store.item(dataset, DATA)["meta"]["count"], 1, MAX_RECORDS)
    folder = local_path(raw.get("path"))
    require(folder.is_dir(), BAD_FILES)
    skip = raw.get("only_empty", True)
    require(type(skip) is bool)
    language, _ = _configuration(folder)
    _vocabulary(folder, language)
    _weights(folder)
    return dict(source="caption", dataset=dataset, path=str(folder), only_empty=skip,
                max_tokens=bounded(raw.get("max_tokens", 32), 1, min(64, language["max_position_embeddings"]-1)),
                threads=bounded(raw.get("threads", 2), 1, 8))


def _model(ctx, p):
    import psutil

    folder = local_path(p["path"])
    language, vision = _configuration(folder)
    tokens = _vocabulary(folder, language)
    path, count, size = _weights(folder)
    budget = (ctx.limits.get("ram_gb") or math.inf) * (1 << 30)
    need = count*4 + size + 960*MIB
    require(need <= min(budget, .9*psutil.virtual_memory().available), BAD_RAM)
    checkpoint(ctx.control)
    import torch
    from safetensors import SafetensorError, safe_open
    from transformers.models.blip.configuration_blip import BlipConfig, BlipTextConfig, BlipVisionConfig
    from transformers.models.blip.modeling_blip import BlipForConditionalGeneration

    torch.set_num_threads(bounded(p["threads"], 1, 8))
    config = BlipConfig(text_config=BlipTextConfig(**language), vision_config=BlipVisionConfig(**vision))
    # Instantiate the trusted architecture without allocating model weights.
    with torch.device("meta"):
        skeleton = BlipForConditionalGeneration(config)
    expected = skeleton.state_dict()
    links = skeleton.all_tied_weights_keys
    require(sum(v.numel() for v in skeleton.parameters()) <= MAX_PARAMETERS, BAD_WEIGHTS)
    try:
        with safe_open(str(path), framework="pt", device="cpu") as src:
            keys = set(src.keys())
            require(keys <= set(expected), BAD_WEIGHTS)
            sources = {key: key for key in keys}
            for dst, origin in links.items():
                if dst in keys:
                    sources.setdefault(origin, dst)
                elif origin in keys:
                    sources[dst] = origin
            require(set(sources) == set(expected), BAD_WEIGHTS)
            for key, name in sources.items():
                view = src.get_slice(name)
                require(view.get_dtype() in ("F32", "F16", "BF16") and
                        tuple(view.get_shape()) == tuple(expected[key].shape), BAD_WEIGHTS)
            checkpoint(ctx.control)
            model = BlipForConditionalGeneration(config).eval()
            with torch.no_grad():
                for index, (key, tensor) in enumerate(model.state_dict().items()):
                    if index % 20 == 0:
                        checkpoint(ctx.control)
                    value = src.get_tensor(sources[key])
                    require(torch.isfinite(value).all().item(), BAD_WEIGHTS)
                    if key in links and links[key] in keys and key in keys:
                        require(torch.equal(value, src.get_tensor(links[key])), BAD_WEIGHTS)
                    tensor.copy_(value)
    except SafetensorError:
        raise ValueError(BAD_WEIGHTS) from None
    return model, tokens, vision["image_size"]


def _decode(ids, vocab):
    words = []
    for index in ids:
        token = vocab[index]
        if token.startswith("[") and token.endswith("]"):
            continue
        if token.startswith("##") and words:
            words[-1] += token[2:]
        elif token in ".,!?:;%" and words:
            words[-1] += token
        else:
            words.append(token)
    caption = " ".join(words).strip()
    require(bool(caption) and len(caption) <= 512 and caption.isprintable(), BAD_OUTPUT)
    return caption


def _caption(image, model, vocab, side, limit, control):
    import numpy as np
    import torch
    from PIL import Image
    from transformers.generation.stopping_criteria import StoppingCriteria, StoppingCriteriaList

    class Cancel(StoppingCriteria):
        def __call__(self, input_ids, scores, **kwargs):
            if input_ids.shape[1] % 4 == 0:
                checkpoint(control)
            return False

    thumb = image.resize((side, side), Image.Resampling.BICUBIC)
    pixels = torch.from_numpy(np.array(thumb, dtype=np.float32)).permute(2, 0, 1)
    pixels = (pixels / 255 - torch.tensor(MEAN)[:, None, None]) / torch.tensor(STD)[:, None, None]
    with torch.inference_mode():
        output = model.generate(pixel_values=pixels[None], max_new_tokens=limit, do_sample=False, num_beams=1,
                                stopping_criteria=StoppingCriteriaList([Cancel()]))
    return _decode(output[0].tolist(), vocab)


def iter_captions(ctx, p, pairs):
    """Stream images into the existing transactional dataset publisher, preserving tags."""
    p = validate_caption(ctx.store, {key: p[key] for key in FIELDS})
    model = None
    for row, image in pairs:
        checkpoint(ctx.control)
        old = text(row["caption"])
        if old and p["only_empty"]:
            yield row, image, old
            continue
        if model is None:
            ctx.stage("Загрузка локальной модели BLIP")
            model, tokens, side = _model(ctx, p)
        caption = _caption(image, model, tokens, side, p["max_tokens"], ctx.control)
        yield row, image, caption
    require(model is not None, "В наборе нет изображений без подписей. Выберите замену в новой версии.")
