"""Resource-aware starting points for native decoder training. No tensor imports."""
from dataclasses import dataclass
from shutil import disk_usage

import psutil

from . import ml
from .planning import card_for, check_resources, device_guard, limits_for, number


@dataclass(frozen=True)
class Profile:
    sizes: tuple[str, ...]
    vocab: int
    batch: int
    steps: int
    seconds: int
    rate: float
    keep: int


# These are opt-in targets. Custom model settings have independent limits.
PROFILES = {
    "quick": Profile(("tiny",), 768, 4, 300, 60, .003, 2),
    "memory": Profile(("tiny",), 512, 4, 400, 180, .002, 2),
    "balanced": Profile(("1M", "tiny"), 4096, 8, 600, 900, .0008, 3),
    "quality": Profile(("10M", "5M", "1M", "tiny"), 8192, 16, 1600, 3600, .0004, 4),
}


def recommend(store, hardware, external, request):
    if not isinstance(request, dict) or request.keys() - {"profile", "device", "mode", "vocab_size", "limits"}:
        raise ValueError("Неизвестный параметр подбора языковой модели.")
    key = request.get("profile", "quick")
    mode = request.get("mode", "pretrain")
    if not isinstance(key, str) or key not in PROFILES or mode not in ("pretrain", "sft"):
        raise ValueError("Выберите профиль и задачу обучения языковой модели.")
    profile = PROFILES[key]
    size = number(request.get("vocab_size", profile.vocab), 262, 262144, "Словарь", integer=True)
    settings = store.settings()
    limits = limits_for(settings, request.get("limits", {}))
    device = request.get("device", settings.get("device", "cpu"))
    device_guard(device, hardware, external, settings, pytorch=True)
    gpu = card_for(device, hardware)
    cap = (gpu or {}).get("compute_capability") or ""
    major = cap.split(".")[0]
    precision = "bf16" if major.isdecimal() and int(major) >= 8 else "fp32"
    cores = hardware["cpu"].get("cores") or 2
    threads = min(settings.get("threads") or 2, max(1, cores // 2))
    if key in ("quick", "memory"):
        threads = min(threads, 2)
    # Use one snapshot for the search. Actual launches repeat the safety checks
    # with current resources and the vocabulary actually learned by the BPE job.
    ram = min(psutil.virtual_memory().available, hardware["ram"]["free"])
    disk = disk_usage(store.root).free
    if gpu:
        gpu = {**gpu, "free": int((gpu["free"] or 0) * .85)}
    variants = ml.presets(size)
    error = None
    target = profile.batch
    initial = 1 if key == "memory" else min(target, 4 if not gpu else 16)
    for name in profile.sizes:
        for checkpointing in ((True,) if key == "memory" else (False, True)):
            batch = initial
            while batch:
                options = dict(mode=mode, device=device, precision=precision, threads=threads,
                               batch_size=batch, accumulation=target // batch,
                               lr=profile.rate, gradient_checkpointing=checkpointing, keep=profile.keep,
                               steps=profile.steps, eval_interval=profile.steps // 10, eval_batches=4,
                               log_interval=5, save_interval=profile.steps // 4, max_seconds=profile.seconds,
                               warmup_steps=profile.steps // 20, seed=42)
                plan = ml.estimate(variants[name], options)
                try:
                    check_resources(store, plan, limits, gpu, available=int(ram * .85), disk_free=disk)
                except ValueError as exc:
                    error = exc
                else:
                    return dict(profile=key, preset=name, vocab_size=size, seconds=profile.seconds,
                                plan=plan, reduced=name != profile.sizes[0], effective_batch=target)
                batch //= 2
    raise error
