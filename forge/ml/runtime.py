"""Runtime checks for a single, controller-owned ML worker."""
import os

import psutil
import torch

from .config import validate_device


DTYPES = {"fp32": torch.float32, "bf16": torch.bfloat16, "fp16": torch.float16}


class CapacityError(ValueError):
    """A smaller batch may fit without changing the architecture."""


def require_ram(amount):
    free = psutil.virtual_memory().available
    if free < amount + (128 << 20):
        raise CapacityError(f"Недостаточно ОЗУ. По оценке нужно {amount / 2**30:.2f} ГиБ, "
                            f"доступно {free / 2**30:.2f} ГиБ.")


def device_for(settings):
    name = settings["device"]
    validate_device(name)
    cap = os.environ.get("OMP_NUM_THREADS", "")
    threads = min(settings["threads"], int(cap)) if cap.isdecimal() and int(cap) > 0 else settings["threads"]
    torch.set_num_threads(threads)
    if name == "cpu":
        return torch.device("cpu")
    if not torch.cuda.is_available():
        raise ValueError("CUDA недоступна в этом окружении. Проверьте драйвер или выберите CPU.")
    index = int(name.split(":")[1]) if ":" in name else 0
    if index >= torch.cuda.device_count():
        raise ValueError("Видеокарта с выбранным индексом недоступна.")
    torch.cuda.set_device(index)
    if settings.get("precision") == "bf16" and not torch.cuda.is_bf16_supported():
        raise ValueError("Выбранная видеокарта не поддерживает BF16.")
    torch.cuda.reset_peak_memory_stats(index)
    return torch.device("cuda", index)


def peak_vram(device):
    return torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None


def check_vram(device, amount):
    if device.type == "cuda":
        free, _ = torch.cuda.mem_get_info(device)
        if free < amount:
            raise CapacityError(f"Недостаточно видеопамяти. По оценке нужно {amount / 2**30:.2f} ГиБ, "
                                f"свободно {free / 2**30:.2f} ГиБ. Уменьшите батч или контекст.")


def memory_budget(device, limits):
    ram = psutil.virtual_memory().available - (128 << 20)
    vram = torch.cuda.mem_get_info(device)[0] if device.type == "cuda" else 0
    for key in ("ram_gb", "vram_gb"):
        value = limits.get(key)
        if value is not None and (type(value) not in (int, float) or not 0 <= value <= 1e6):
            raise ValueError("Ограничение памяти должно быть неотрицательным числом в ГиБ.")
    if limits.get("ram_gb"):
        ram = min(ram, limits["ram_gb"] * 2**30 - psutil.Process().memory_info().rss)
    if limits.get("vram_gb"):
        vram = min(vram, limits["vram_gb"] * 2**30)
    return max(0, int(ram * 0.85)), int(vram * 0.85)
