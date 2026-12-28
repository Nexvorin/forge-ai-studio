"""Explicit, offline model interchange. Never run a repository's code or chat template."""
import hashlib
import re
import shutil

import torch
from safetensors import SafetensorError, safe_open
from safetensors.torch import load_file, save_file

from forge.data import import_tokenizer, load_tokenizer
from forge.data.common import checkpoint as check_control, local, save_json, sha256

from .checkpoints import inspect_tensor_header, read_json
from .config import architecture, estimate, head_size
from .legacy_state import read_legacy
from .model import Decoder
from .runtime import DTYPES, require_ram
from .storage import _require_finite, load_bundle, staged, verify_roundtrip, write_bundle
from .trainer_state import TensorSpec


CLASSES = {
    "llama": "LlamaForCausalLM", "mistral": "MistralForCausalLM", "gemma": "GemmaForCausalLM",
    "qwen2": "Qwen2ForCausalLM", "qwen3": "Qwen3ForCausalLM",
}
MODULES = {
    "norm1": "input_layernorm", "norm2": "post_attention_layernorm",
    "q": "self_attn.q_proj", "k": "self_attn.k_proj", "v": "self_attn.v_proj",
    "out": "self_attn.o_proj", "up": "mlp.up_proj", "gate": "mlp.gate_proj",
    "down": "mlp.down_proj", "q_norm": "self_attn.q_norm", "k_norm": "self_attn.k_norm",
}


def _hf_key(name):
    if not name.startswith("layers."):
        return {"embed.weight": "model.embed_tokens.weight", "norm.weight": "model.norm.weight",
                "head.weight": "lm_head.weight"}[name]
    _, index, part, key = name.split(".")
    return f"model.layers.{index}.{MODULES[part]}.{key}"


def _forge_config(raw, codec):
    family = raw.get("model_type")
    if not isinstance(family, str) or family not in CLASSES:
        raise ValueError("Поддерживаются обычные Llama, Qwen2, Qwen3, Mistral и Gemma первого поколения.")
    if raw.get("auto_map") or raw.get("trust_remote_code"):
        raise ValueError("Модель запрашивает trust_remote_code. Пользовательский код не исполняется.")
    if raw.get("quantization_config") or raw.get("architectures", [CLASSES[family]]) != [CLASSES[family]]:
        raise ValueError("Нужны неквантованные веса поддерживаемой архитектуры CausalLM.")
    rope = raw.get("rope_parameters") or raw.get("rope_scaling") or {}
    if (not isinstance(rope, dict) or rope.get("rope_type", rope.get("type", "default")) != "default"
            or set(rope) - {"rope_theta", "type", "rope_type"}):
        raise ValueError("Поддерживается только стандартный RoPE без масштабирования.")
    act = raw.get("hidden_activation") or raw.get("hidden_act", "silu")
    if (family == "gemma" and act != "gelu_pytorch_tanh") or (family != "gemma" and act != "silu"):
        raise ValueError("Активация FFN этой модели не поддерживается.")
    layer_types = raw.get("layer_types")
    if (raw.get("attention_bias") or raw.get("mlp_bias") or raw.get("use_sliding_window")
            or layer_types is not None and (not isinstance(layer_types, list)
                                            or len(layer_types) != raw.get("num_hidden_layers")
                                            or any(t != "full_attention" for t in layer_types))):
        raise ValueError("Формат смещений или чередование типов внимания не поддерживаются.")
    vocab = raw.get("vocab_size")
    if type(vocab) is not int or not 0 <= vocab - codec.vocab_size <= 65536:
        raise ValueError("Размер словаря весов не согласуется с токенизатором.")
    eos = raw.get("eos_token_id")
    eos_values = eos if isinstance(eos, list) else [eos]
    if eos is not None and (any(type(v) is not int or not 0 <= v < vocab for v in eos_values)
                            or not any(v in eos_values for v in (codec.eos_id, codec.text_eos_id))):
        raise ValueError("Идентификатор EOS в config.json не совпадает со словарём.")
    return architecture({
        "family": family, "vocab_size": codec.vocab_size, "vocab_padding": vocab - codec.vocab_size,
        "width": raw.get("hidden_size"), "ffn": raw.get("intermediate_size"),
        "layers": raw.get("num_hidden_layers"), "heads": raw.get("num_attention_heads"),
        "kv_heads": raw.get("num_key_value_heads", raw.get("num_attention_heads")),
        "head_dim": raw.get("head_dim") or 0, "norm_eps": raw.get("rms_norm_eps", 1e-6),
        "activation": "geglu" if family == "gemma" else "swiglu",
        "tie_weights": raw.get("tie_word_embeddings", family == "gemma"),
        "context": raw.get("max_position_embeddings"),
        "window": (raw.get("sliding_window", 4096) or 0) if family == "mistral" else 0,
        "rope_theta": rope.get("rope_theta", raw.get("rope_theta", 10000.0)),
        "init_std": raw.get("initializer_range", 0.02),
    })


def _shards(root):
    index = local(root / "model.safetensors.index.json")
    if not index.exists():
        return [local(root / "model.safetensors")], None
    mapping = read_json(index, 16 << 20).get("weight_map")
    if not isinstance(mapping, dict) or not 1 <= len(mapping) <= 8192 or any(
        not isinstance(f, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,150}\.safetensors", f)
        for f in mapping.values()
    ):
        raise ValueError("Небезопасное имя файла или неверный индекс частей Safetensors.")
    names = set(mapping.values())
    if len(names) > 512:
        raise ValueError("Слишком много частей весов.")
    return [local(root / f) for f in sorted(names)], mapping


def _gemma_norm(config, name):
    return config["family"] == "gemma" and "norm" in name


@torch.no_grad()
def _load_hf(source, config):
    shards, index = _shards(source)
    plan = estimate(config, {})
    if not all(p.is_file() for p in shards):
        raise ValueError("Нужен model.safetensors либо индекс и все перечисленные в нём части.")
    total = sum(p.stat().st_size for p in shards)
    size = plan["weights_bytes"]
    if not size // 2 <= total <= size + (16 << 20) + plan["breakdown"]["embedding"] * 4:
        raise ValueError("Размер весов не соответствует конфигурации.")
    for path in shards:
        inspect_tensor_header(path)
    require_ram(size + total + 12 * config["context"] * head_size(config))
    net = Decoder(config)
    target = net.state_dict()
    keys = {_hf_key(name): name for name in target}
    seen = set()
    tied_head = None
    try:
        for file in shards:
            with safe_open(file, framework="pt", device="cpu") as tensors:
                for hf_name in tensors.keys():
                    if hf_name in seen or (index is not None and index.get(hf_name) != file.name):
                        raise ValueError("Имена тензоров не совпадают с индексом частей Safetensors.")
                    seen.add(hf_name)
                    if hf_name == "lm_head.weight" and config["tie_weights"]:
                        tied_head = tensors.get_tensor(hf_name)
                        if tied_head.dtype not in DTYPES.values() or tied_head.shape != target["embed.weight"].shape:
                            raise ValueError("Тип или форма выходной матрицы не соответствует общим весам.")
                        continue
                    if hf_name not in keys:
                        raise ValueError("Лишние тензоры в репозитории. Архитектура не совпадает.")
                    name = keys[hf_name]
                    value = tensors.get_tensor(hf_name)
                    if value.dtype not in DTYPES.values() or value.shape != target[name].shape:
                        raise ValueError(f"Проверьте тип и форму тензора · {name}")
                    target[name].copy_(value)
                    if _gemma_norm(config, name):
                        target[name].add_(1.0)
    except SafetensorError as exc:
        raise ValueError("Повреждён заголовок или данные Safetensors.") from exc
    if set(keys) - seen or (index is not None and set(index) != seen):
        raise ValueError("Не хватает весов для всех слоёв модели.")
    if tied_head is not None and not torch.equal(tied_head, target["embed.weight"]):
        raise ValueError("Конфигурация требует общих весов, но входная и выходная матрицы разные.")
    _require_finite(target)
    return net


def import_transformers(source, dest):
    root = local(source)
    raw = read_json(root / "config.json")
    tok = load_tokenizer(root)
    config = _forge_config(raw, tok)
    net = _load_hf(root, config)
    return write_bundle(dest, net, root, {}, step=0, tokens=None, metrics={}, origin="transformers",
                        tokenizer_hash=tok.fingerprint)


def _hf_config(c, codec, precision):
    family = c["family"]
    if family == "forge":
        family = "mistral" if c["window"] else "llama"
    expected = "geglu" if family == "gemma" else "swiglu"
    if (family not in CLASSES or c["norm"] != "rmsnorm" or c["position"] != "rope"
            or c["activation"] != expected or c["bias"] or c["window"] and family != "mistral"):
        raise ValueError("Для экспорта нужны совместимые RoPE, RMSNorm и SwiGLU без смещений "
                         "или исходная конфигурация поддерживаемой модели Transformers.")
    config = {
        "model_type": family, "architectures": [CLASSES[family]], "hidden_size": c["width"],
        "num_attention_heads": c["heads"], "num_key_value_heads": c["kv_heads"],
        "num_hidden_layers": c["layers"], "head_dim": head_size(c), "intermediate_size": c["ffn"],
        "hidden_act": "gelu_pytorch_tanh" if family == "gemma" else "silu",
        "vocab_size": c["vocab_size"] + c["vocab_padding"], "tie_word_embeddings": c["tie_weights"],
        "max_position_embeddings": c["context"], "rope_theta": c["rope_theta"],
        "rms_norm_eps": c["norm_eps"], "initializer_range": c["init_std"],
        "eos_token_id": codec.eos_id, "bos_token_id": codec.bos_id,
        "dtype": str(DTYPES[precision]).split(".")[-1],
    }
    if family == "mistral":
        config["sliding_window"] = c["window"] or None
    return config


def _hf_weights(net, precision):
    return {_hf_key(k): (v - 1 if _gemma_norm(net.config, k) else v).to(DTYPES[precision])
            for k, v in net.state_dict().items() if not k.endswith((".lora_a", ".lora_b"))}


def _save_hf(stage, checkpoint, net, codec, precision):
    config = _hf_config(net.config, codec, precision)
    try:
        import transformers
        cls = getattr(transformers, CLASSES[config["model_type"]])
    except (ImportError, AttributeError, OSError) as exc:
        raise ValueError("Для проверки экспорта нужны совместимые Transformers. "
                         "Установите дополнительный комплект или выберите формат Forge.") from exc
    tok = local(checkpoint / "tokenizer" / "tokenizer.json")
    if not tok.is_file():
        raise ValueError("Для экспорта Transformers требуется tokenizer.json. Выберите формат Forge.")
    shutil.copyfile(tok, stage / "tokenizer.json")
    if load_tokenizer(stage).fingerprint != codec.fingerprint:
        raise ValueError("Не совпадают контрольные суммы токенизаторов.")
    tokenizer = dict(tokenizer_class="PreTrainedTokenizerFast", eos_token=codec.piece(codec.eos_id),
                     model_max_length=net.config["context"])
    if codec.bos_id is not None:
        tokenizer["bos_token"] = codec.piece(codec.bos_id)
    save_json(stage / "tokenizer_config.json", tokenizer)
    save_json(stage / "config.json", config)
    weights = _hf_weights(net, precision)
    _require_finite(weights)
    save_file(weights, stage / "model.safetensors", metadata={"format": "pt"})
    del weights
    # Only our freshly written allowlisted config and class are ever passed to Transformers.
    reference = cls.from_pretrained(stage, local_files_only=True, use_safetensors=True, dtype=torch.float32,
                                    attn_implementation="eager")
    return verify_roundtrip(net, reference, precision, transformers=True)


def _base_digest(net):
    digest = hashlib.sha256()
    for key, weight in sorted(net.state_dict().items()):
        if not key.endswith((".lora_a", ".lora_b")):
            digest.update(key.encode("ascii"))
            digest.update(weight.contiguous().view(torch.uint8).numpy())
    return digest.hexdigest()


def _attach(net, codec, folder):
    config = read_json(folder / "adapter.json")
    path = local(folder / "adapter.safetensors")
    if (config.get("format") != "forge-lora-v1" or config.get("config") != net.config
            or config.get("tokenizer_hash") != codec.fingerprint):
        raise ValueError("Этот адаптер обучен на других весах или с другим словарём.")
    plan = estimate(net.config, config.get("train"))
    if (not plan["train"]["mode"].startswith("lora") or path.stat().st_size > 4 * plan["trainable"] + (4 << 20)
            or sha256(path) != config.get("sha256")):
        raise ValueError("Контрольная сумма или размер адаптера отличаются от манифеста.")
    if _base_digest(net) != config.get("base_sha256"):
        if plan["train"]["qlora"]:
            # The original FP32 model and an exported NF4 checkpoint differ
            # by the initial rounding. Reproduce it in this private copy.
            from .nf4 import convert
            convert(net, packed=False)
        if not plan["train"]["qlora"] or _base_digest(net) != config.get("base_sha256"):
            raise ValueError("Этот адаптер обучен на других весах или с другим словарём.")
    inspect_tensor_header(path)
    net.add_adapter(plan["train"])
    state = net.state_dict()
    weights = load_file(path)
    if set(weights) != {k for k in state if k.endswith((".lora_a", ".lora_b"))}:
        raise ValueError("Неверные имена проекций адаптера.")
    _require_finite(weights)
    net.load_state_dict({**state, **weights}, strict=True)
    return plan["train"]


def attach_adapter(checkpoint, source, dest, *, merge=False):
    net, codec, m = load_bundle(checkpoint)
    if net.adapter:
        raise ValueError("Выберите исходную модель без подключённого адаптера.")
    train = _attach(net, codec, local(source))
    if merge:
        net.merge_adapter()
        train["qlora"] = False
        train["mode"] = "sft" if train["mode"] == "lora_sft" else "pretrain"
    return write_bundle(dest, net, local(checkpoint) / "tokenizer", train, step=m["step"], tokens=m["tokens"],
                        metrics={}, origin=m["origin"], tokenizer_hash=codec.fingerprint)


def _save_peft(stage, net, codec, precision, weights):
    """Also supply standard PEFT files when an equivalent Transformers base exists."""
    try:
        config = _hf_config(net.config, codec, "fp32")
    except ValueError as exc:
        return {"available": False, "reason": str(exc)}
    try:
        import peft
        import transformers
        cls = getattr(transformers, CLASSES[config["model_type"]])
    except (ImportError, AttributeError, OSError):
        return {"available": False, "reason": "Адаптер Forge сохранён. Для экспорта PEFT нужны "
                                               "совместимые дополнительные пакеты peft и transformers."}

    settings = net.adapter
    layers = [i - 1 for i in settings["train_layers"]]
    targets = [MODULES[name].split(".")[-1] for name in settings["targets"]]
    peft.LoraConfig(task_type="CAUSAL_LM", inference_mode=True, r=settings["rank"],
                    lora_alpha=settings["alpha"], lora_dropout=settings["lora_dropout"],
                    target_modules=targets, layers_to_transform=layers or None,
                    layers_pattern="layers" if layers else None).save_pretrained(stage)
    converted = {}
    for key, tensor in weights.items():
        path, kind = key.rsplit(".", 1)
        name = _hf_key(path + ".weight").removesuffix(".weight")
        converted[f"base_model.model.{name}.lora_{kind[-1].upper()}.weight"] = tensor
    save_file(converted, stage / "adapter_model.safetensors", metadata={"format": "pt"})

    # Only local, generated metadata enters PEFT. Rebuild the typed base on CPU.
    reference = cls(cls.config_class.from_dict(config))
    base = _hf_weights(net, "fp32")
    if net.config["tie_weights"]:
        base["lm_head.weight"] = base["model.embed_tokens.weight"]
    reference.load_state_dict(base, strict=True)
    reloaded = peft.PeftModel.from_pretrained(reference, stage, local_files_only=True, torch_device="cpu")
    actual = peft.get_peft_model_state_dict(reloaded, save_embedding_layers=False)
    if set(actual) != set(converted) or any(not torch.equal(actual[k], v) for k, v in converted.items()):
        raise ValueError("Повторная загрузка PEFT изменила состав или значения параметров LoRA.")
    validation = verify_roundtrip(net, reloaded, precision, transformers=True)
    return {"available": True, "verified": True, "family": config["model_type"], **validation}


def _save_adapter(stage, net, codec, precision, train):
    if not net.adapter:
        raise ValueError("Для отдельного экспорта выберите модель с LoRA и отключите объединение.")
    weights = {k: v.to(DTYPES[precision]) for k, v in net.state_dict().items() if k.endswith((".lora_a", ".lora_b"))}
    _require_finite(weights)
    path = stage / "adapter.safetensors"
    save_file(weights, path)
    save_json(stage / "adapter.json",
              dict(format="forge-lora-v1", config=net.config, tokenizer_hash=codec.fingerprint,
                   base_sha256=_base_digest(net), train={**train, "prompts": []}, sha256=sha256(path)))
    base = Decoder(net.config)
    base.load_state_dict({k: v for k, v in net.state_dict().items() if k not in weights}, strict=True)
    _attach(base, codec, stage)
    validation = verify_roundtrip(net, base, precision)
    del base
    return {**validation, "peft": _save_peft(stage, net, codec, precision, weights)}


def _save_pt(stage, checkpoint, net, codec, precision):
    info = import_tokenizer(checkpoint / "tokenizer", stage / "tokenizer")
    if info["fingerprint"] != codec.fingerprint:
        raise ValueError("Токенизатор изменился во время экспорта.")
    save_json(stage / "config.json", dict(format="forge-state-v1", config=net.config, adapter=net.adapter))
    weights = {k: v.to(DTYPES[precision]) for k, v in net.state_dict().items()}
    _require_finite(weights)
    # Explicit, user-requested PyTorch export. Read back only the fixed data layout.
    expected = {name: tuple(t.shape) for name, t in weights.items()}
    limit = sum(t.nbytes for t in weights.values()) + (16 << 20)
    dtype = {"fp32": "F32", "bf16": "BF16", "fp16": "F16"}[precision]
    torch.save(weights, stage / "model.pt", pickle_protocol=2)
    del weights

    def validate(layout):
        if (set(layout) != expected.keys()
                or any(not isinstance(t, TensorSpec) or t.dtype != dtype or t.shape != expected[k]
                       for k, t in layout.items())):
            raise ValueError("Веса не соответствуют архитектуре или повреждены.")

    restored = read_legacy(stage / "model.pt", limit, validate)
    _require_finite(restored)
    model = Decoder(net.config)
    if net.adapter:
        model.add_adapter(net.adapter)
    model.load_state_dict(restored, strict=True)
    return verify_roundtrip(net, model, precision)


def export_external(checkpoint, dest, format, precision, net, codec, manifest, *, control=None):
    require_ram(manifest["parameters"] * 8)
    size = manifest["trainable"] * 8 if format == "adapter" else manifest["parameters"] * 4
    with staged(dest, size + (2 << 20)) as stage:
        if format == "transformers":
            if net.adapter:
                raise ValueError("Для Transformers включите объединение адаптера в отдельной копии.")
            validation = _save_hf(stage, local(checkpoint), net, codec, precision)
        elif format == "adapter":
            validation = _save_adapter(stage, net, codec, precision, manifest["train"])
        else:
            validation = _save_pt(stage, local(checkpoint), net, codec, precision)
        files = {p.relative_to(stage).as_posix(): sha256(p) for p in stage.rglob("*") if p.is_file()}
        check_control(control)
    return dict(format=format, precision=precision, config=net.config, path=str(dest),
                parameters=sum(p.numel() for p in net.parameters()), files=files, verified=True, **validation)
