"""Pure CPU-side planning. Do not import torch in the controller."""
import math
import re


ARCH = {
    "vocab_size": 16384, "layers": 2, "width": 64, "heads": 4, "kv_heads": 4,
    "ffn": 176, "context": 128, "dropout": 0.0, "activation": "swiglu",
    "norm": "rmsnorm", "position": "rope", "rope_theta": 10000.0,
    "tie_weights": True, "bias": False, "init_std": 0.02,
    "family": "forge", "head_dim": 0, "norm_eps": 1e-5, "vocab_padding": 0, "window": 0,
}
TRAIN = {
    "device": "cpu", "precision": "fp32", "seed": 42, "steps": 100, "batch_size": 2,
    "accumulation": 1, "lr": 0.0006, "weight_decay": 0.1, "warmup_steps": 0,
    "schedule": "cosine", "clip": 1.0, "gradient_checkpointing": False,
    "eval_interval": 20, "eval_batches": 4, "save_interval": 50, "save_seconds": 300,
    "keep": 3, "log_interval": 1, "patience": 0, "target_loss": 0, "max_seconds": 0,
    "max_epochs": 0, "max_tokens": 0, "prompts": [], "sample_interval": 50,
    "sample_tokens": 24, "mode": "pretrain", "rank": 8, "alpha": 16.0,
    "lora_dropout": 0.0, "targets": ["q", "v"], "threads": 2, "qlora": False,
    "sequence_length": 0, "train_layers": [], "prefetch": False, "auto_batch": False,
    "optimizer": "adamw", "whole_examples": False,
    "objective": "standard", "ce_weight": 0.5, "dpo_beta": 0.1,
}
NF4_GROUP = 64
NF4_CHUNK = 16384
MYAI = {
    **ARCH, "layers": 12, "width": 640, "heads": 10, "kv_heads": 10, "ffn": 2560,
    "context": 512, "activation": "gelu", "norm": "layernorm", "position": "learned",
}


def _defaults(values, defaults):
    if not isinstance(values, dict):
        raise ValueError("Ожидался словарь настроек.")
    unknown = values.keys() - defaults.keys()
    if unknown:
        raise ValueError("Неизвестная настройка: " + str(next(iter(unknown))))
    return {**defaults, **values}


def _ranges(values, ranges, types=(int,)):
    for key, (low, high) in ranges.items():
        x = values[key]
        if type(x) not in types or not low <= x <= high:
            kind = "целое число" if types == (int,) else "число"
            raise ValueError(f"{key}: требуется {kind} от {low} до {high}.")


def _choices(values, choices):
    for key, allowed in choices.items():
        if values[key] not in allowed:
            raise ValueError(f"{key}: допустимые значения — {', '.join(allowed)}.")


def architecture(values):
    c = _defaults(values, ARCH)
    _choices(c, {"activation": ("swiglu", "gelu", "geglu"), "norm": ("rmsnorm", "layernorm"),
                 "position": ("rope", "learned"),
                 "family": ("forge", "llama", "qwen2", "qwen3", "mistral", "gemma")})
    _ranges(c, {"vocab_size": (2, 1_048_576), "layers": (1, 256), "width": (4, 32768),
                "heads": (1, 256), "context": (2, 131072), "head_dim": (0, 2048),
                "vocab_padding": (0, 65536), "window": (0, 131072)})
    if "kv_heads" not in values:
        c["kv_heads"] = c["heads"]
    if "ffn" not in values:
        factor = 4 if c["activation"] == "gelu" else 8 / 3
        c["ffn"] = 16 * math.ceil(c["width"] * factor / 16)
    _ranges(c, {"kv_heads": (1, c["heads"]), "ffn": (1, 131072)})
    _ranges(c, {"dropout": (0, 0.95), "rope_theta": (1, 1e10), "init_std": (1e-7, 1),
                "norm_eps": (1e-12, 1.0)}, (int, float))
    if (not c["head_dim"] and c["width"] % c["heads"]) or c["heads"] % c["kv_heads"]:
        raise ValueError("Ширина должна делиться на число голов, а число голов — на число KV-голов.")
    if c["position"] == "rope" and head_size(c) % 2:
        raise ValueError("Для RoPE размер одной головы должен быть чётным.")
    if c["window"] == 1:
        raise ValueError("Выберите окно внимания не менее двух токенов или отключите его.")
    if type(c["bias"]) is not bool or type(c["tie_weights"]) is not bool:
        raise ValueError("Параметры bias и tie_weights должны быть логическими.")
    return c


def validate_device(device):
    if not isinstance(device, str) or not re.fullmatch(r"cpu|cuda(?::[0-9]{1,3})?", device):
        raise ValueError("Выберите CPU, CUDA или CUDA с номером видеокарты.")


def training(values):
    t = _defaults(values, TRAIN)
    validate_device(t["device"])
    _choices(t, {"mode": ("pretrain", "sft", "lora", "lora_sft"),
                 "objective": ("standard", "logits", "topk", "dpo"),
                 "precision": ("fp32", "fp16", "bf16"),
                 "optimizer": ("adamw", "sgd"),
                 "schedule": ("cosine", "linear", "constant")})
    if t["device"] == "cpu" and t["precision"] != "fp32":
        raise ValueError("Для обучения на CPU выберите FP32.")
    _ranges(t, {
        "seed": (0, 2**53 - 1), "steps": (1, 10**9), "batch_size": (1, 65536),
        "accumulation": (1, 65536), "warmup_steps": (0, 10**9), "eval_interval": (0, 10**9),
        "save_interval": (0, 10**9), "log_interval": (1, 10**9), "eval_batches": (1, 4096),
        "keep": (1, 10000), "patience": (0, 10**9), "max_tokens": (0, 2**53 - 1),
        "sample_interval": (0, 10**9), "sample_tokens": (1, 512),
        "rank": (1, 1024), "threads": (1, 256), "sequence_length": (0, 131072),
    })
    _ranges(t, {"lr": (1e-12, 1), "weight_decay": (0, 1), "clip": (1e-9, 1e5),
                "max_seconds": (0, 315360000), "save_seconds": (0, 315360000),
                "max_epochs": (0, 1e9), "target_loss": (0, 1e6),
                "alpha": (1e-6, 65536), "lora_dropout": (0, 0.95),
                "ce_weight": (0, 1), "dpo_beta": (1e-6, 100)}, (int, float))
    if t["warmup_steps"] > t["steps"]:
        raise ValueError("Разогрев не может длиться дольше всего обучения.")
    if any(type(t[k]) is not bool for k in ("gradient_checkpointing", "prefetch", "auto_batch",
                                            "whole_examples", "qlora")):
        raise ValueError("Для переключателей обучения допустимы только логические значения.")
    if t["qlora"] and not t["mode"].startswith("lora"):
        raise ValueError("Для квантованной основы NF4 выберите LoRA или LoRA SFT.")
    if t["whole_examples"] and not t["mode"].endswith("sft"):
        raise ValueError("Обучение целыми ответами требует режима SFT или LoRA SFT.")
    if t["objective"] != "standard" and not t["whole_examples"]:
        raise ValueError("Для дистилляции и DPO включите SFT или LoRA SFT на целых диалогах.")
    layers = t["train_layers"]
    if (not isinstance(layers, list) or len(layers) > 256
            or any(type(i) is not int or not 1 <= i <= 256 for i in layers)
            or len(layers) != len(set(layers))):
        raise ValueError("Укажите неповторяющиеся номера обучаемых блоков, начиная с 1.")
    t["train_layers"] = sorted(layers)
    prompts = t["prompts"]
    if not isinstance(prompts, list) or len(prompts) > 16 or any(
        not isinstance(p, str) or not p.strip() or len(p) > 4096 for p in prompts
    ):
        raise ValueError("Укажите не более 16 непустых контрольных запросов по 4096 символов.")
    targets = t["targets"]
    if (not isinstance(targets, list) or not 1 <= len(targets) <= 7
            or any(k not in ("q", "k", "v", "out", "up", "gate", "down") for k in targets)
            or len(set(targets)) != len(targets)):
        raise ValueError("Выберите неповторяющиеся проекции LoRA: q, k, v, out, up, gate, down.")
    t["prompts"], t["targets"] = prompts.copy(), targets.copy()
    return t


def head_size(c):
    return c["head_dim"] or c["width"] // c["heads"]


def context_for(c, t):
    default = c["context"] if c["family"] == "forge" else min(c["context"], 512)
    return t["sequence_length"] or default


def projection_bias(c, key):
    return c["bias"] or (c["family"] == "qwen2" and key in ("q", "k", "v"))


def projections(c):
    w = c["width"]
    q, kv = head_size(c) * c["heads"], head_size(c) * c["kv_heads"]
    f = c["ffn"]
    dims = {"q": (w, q), "k": (w, kv), "v": (w, kv), "out": (q, w),
            "up": (w, f), "down": (f, w)}
    if c["activation"] != "gelu":
        dims["gate"] = (w, f)
    return dims


def _breakdown(c):
    w, n = c["width"], c["layers"]
    norm = w * (2 if c["norm"] == "layernorm" else 1)
    count = {k: (a + int(projection_bias(c, k))) * b * n for k, (a, b) in projections(c).items()}
    embedding = w * (c["vocab_size"] + c["vocab_padding"])
    return {
        "embedding": embedding,
        "position": w * c["context"] if c["position"] == "learned" else 0,
        "attention": sum(count[k] for k in ("q", "k", "v", "out")),
        "ffn": count["up"] + count["down"] + count.get("gate", 0),
        "norm": (2 * n + 1) * norm + (2 * n * head_size(c) if c["family"] == "qwen3" else 0),
        "output": 0 if c["tie_weights"] else embedding,
    }


def presets(vocab_size=16384):
    """Choose nearby multiples of a head size using the real vocabulary."""
    out = {"tiny": architecture({"vocab_size": vocab_size, "width": 32, "heads": 2,
                                  "layers": 2, "context": 64})}
    for size, depth in ((1, 3), (5, 5), (10, 6), (25, 8), (50, 10), (70, 12),
                        (100, 12), (150, 14), (250, 16), (350, 18), (500, 22), (1000, 24)):
        goal = size * 1_000_000
        choices = []
        for n in range(max(1, depth - 2), depth + 3):
            # Solve 12·n·w² + vocab·w ≈ target, then count the rounded projections.
            width = (math.sqrt(vocab_size**2 + 48 * n * goal) - vocab_size) / (24 * n)
            head_dim = 16 if width < 192 else 32 if width < 512 else 64
            for heads in {max(1, math.floor(width / head_dim)), math.ceil(width / head_dim)}:
                cfg = architecture({"vocab_size": vocab_size, "layers": n, "width": heads * head_dim,
                                    "heads": heads, "context": 128 if size <= 5 else 512})
                choices.append((abs(sum(_breakdown(cfg).values()) - goal), cfg))
        out["1B" if size == 1000 else f"{size}M"] = min(choices, key=lambda item: item[0])[1]
    return out


def nf4_layout(c):
    """Frozen attention and MLP matrices only, including any untargeted blocks."""
    matrices = [a * b for a, b in projections(c).values()]
    groups = [(n + NF4_GROUP - 1) // NF4_GROUP for n in matrices]
    layers = c["layers"]
    elements = sum(matrices) * layers
    coding = sum(groups) * layers * (NF4_GROUP // 2 + 4) + len(groups) * layers * 16 * 4
    # One FP32 matrix, block indices in int32 and a temporary two-value lookup table.
    temporary = NF4_GROUP * (4 * max(groups) + 2 * min(NF4_CHUNK, max(groups))) + 4096
    return dict(group_size=NF4_GROUP, matrices=len(groups) * layers, elements=elements,
                original_bytes=4 * elements, packed_bytes=coding, temporary_bytes=temporary)


def estimate(config, train):
    c = architecture(config)
    t = training(train)
    parts = _breakdown(c)
    base = sum(parts.values())
    selected = t["train_layers"]
    if selected and selected[-1] > c["layers"]:
        raise ValueError(f"В модели только {c['layers']} блоков. Измените номера обучаемых слоёв.")
    blocks = len(selected) or c["layers"]
    context = context_for(c, t)
    if not 2 <= context <= c["context"]:
        raise ValueError("Длина окна обучения должна быть от 2 до длины контекста модели.")
    adapters = 0
    if t["mode"].startswith("lora"):
        dims = projections(c)
        if any(k not in dims for k in t["targets"]):
            raise ValueError("Для GELU нельзя выбирать gate как цель LoRA.")
        if any(t["rank"] > min(dims[k]) for k in t["targets"]):
            raise ValueError("Ранг LoRA больше одной из размерностей выбранной проекции.")
        adapters = t["rank"] * blocks * sum(sum(dims[k]) for k in t["targets"])
        parts["adapter"] = adapters
    total = base + adapters
    trainable = adapters or total
    if selected and not adapters:
        final_norm = c["width"] * (2 if c["norm"] == "layernorm" else 1)
        trainable = (parts["attention"] + parts["ffn"] + parts["norm"] - final_norm) // c["layers"] * blocks
    tokens = t["batch_size"] * context * (2 if t["objective"] == "dpo" else 1)
    step = tokens * t["accumulation"]
    budget = min(t["steps"] * step, t["max_tokens"] or math.inf)
    if budget < step:
        raise ValueError(f"Лимит токенов меньше одного шага ({step}). Уменьшите батч или контекст.")
    weights, gradients = total * 4, trainable * 4
    optimizer = trainable * (8 if t["optimizer"] == "adamw" else 4)
    precision = 4 if t["precision"] == "fp32" else 2
    live_layers = 1 if t["gradient_checkpointing"] else c["layers"]
    # Approximate saved activations, temporary projections and logits, assuming SDPA.
    layer = (6 * c["width"] + 4 * head_size(c) * c["heads"] + 4 * c["ffn"]) * precision
    activations = tokens * (4 * c["width"] * c["layers"] + layer * live_layers)
    if t["device"] == "cpu" and (c["heads"] != c["kv_heads"] or c["dropout"]):
        # Conservative allowance for the dense attention math fallback during training.
        columns = min(context, c["window"] + 511) if c["window"] else context
        activations += tokens * columns * c["heads"] * 8 * live_layers
    buffers = tokens * (8 * (c["vocab_size"] + c["vocab_padding"]) + 32) + min(gradients, 256 << 20)
    if t["objective"] in ("logits", "topk"):
        # FP32 teacher targets, student log probabilities and KL intermediates.
        buffers += 24 * tokens * c["vocab_size"]
    if c["position"] == "rope":
        buffers += c["context"] * head_size(c) * 4
    if c["window"] and context > c["window"]:
        buffers += context * context * (live_layers + 4)
    if t["prefetch"]:
        buffers += tokens * 16
    nf4 = nf4_layout(c) if t["qlora"] else None
    if nf4:
        weights += nf4["packed_bytes"] - nf4["original_bytes"]
        buffers += nf4["temporary_bytes"]
    if precision == 2:
        buffers += (total - (nf4["elements"] if nf4 else 0)) * 2
        if nf4:
            buffers += max(a * b for a, b in projections(c).values()) * 2
    gpu = t["device"] != "cpu"
    reserve = (512 << 20) if gpu else 0
    peak = weights + gradients + optimizer + activations + buffers + reserve
    checkpoint = total * 4 + optimizer + (2 << 20)
    ram = checkpoint if gpu else peak + checkpoint
    warnings = []
    if nf4:
        # The source is loaded on CPU before packing. Portable checkpoints
        # contain the rounded FP32 matrices, not the runtime representation.
        ram = max(ram, total * 8 + nf4["temporary_bytes"] + min(16 << 20, nf4["original_bytes"] * 4))
        warnings.append("NF4 сжимает замороженные проекции при обучении. Для загрузки и сохранения нужна ОЗУ "
                        "под FP32. После округления ответы могут измениться.")
    if not t["save_interval"] and not t["save_seconds"]:
        warnings.append("Автосохранение по времени и шагам выключено.")
    if context < c["context"]:
        warnings.append(f"Обучение использует окна по {context} токенов из контекста {c['context']}.")
    if t["whole_examples"]:
        warnings.append("Число позиций — верхняя граница с дополнением. Ошибка учитывает только ответы и EOS.")
    if t["objective"] == "dpo":
        warnings.append("Один пример DPO содержит две последовательности. В эпохе учитываются пары.")
    if context >= 4096:
        warnings.append("На длинном контексте расход памяти зависит от выбранного ядра SDPA.")
    if gpu and head_size(c) % 8:
        warnings.append("Размер головы не кратен 8. Некоторые быстрые ядра могут быть недоступны.")
    return {
        "config": c, "train": t, "parameters": total, "trainable": trainable,
        "tokens_per_step": step, "total_tokens": budget // step * step, "sequence_length": context,
        "weights_bytes": weights, "gradients_bytes": gradients, "optimizer_bytes": optimizer,
        "activations_bytes": activations, "buffers_bytes": buffers, "reserve_bytes": reserve,
        "vram_bytes": peak if gpu else 0, "ram_bytes": ram, "nf4": nf4,
        "checkpoint_bytes": checkpoint, "disk_bytes": (max(2, t["keep"]) + 2) * checkpoint,
        "breakdown": parts, "warnings": warnings,
    }
