"""Resolve durable experiment inputs and reject unsafe launches before allocating tensors."""
import math
import shutil
from pathlib import Path

import psutil

from . import data, ml
from .ml.config import validate_device
from .monitor import gpu_block, temperature_limit
from .modules import BY_JOB, MODULE_JOBS
from .paths import MYAI, local_path, safe_child
from .store import DEFAULTS, identifier, new_id

TRAIN = {"train", "benchmark"}
INFERENCE = {"generate", "arena", "evaluate", "diagnose", "compare_logits"}
DATA = {"prepare", "revise", "train_tokenizer", "import_tokenizer", "export_tokenizer",
        "export_dataset", "build_index", "download", "synthesize"}
MODELS = {"import_myai", "import_model", "export_model", "import_adapter"}
DISTILL = {"distill_probe", "distill_plan", "distill_generate", "distill_judge", "distill_pack",
           "distill_eval", "distill_compare", "distill_code", "distill_cache"}
KINDS = TRAIN | INFERENCE | DATA | MODELS | DISTILL | MODULE_JOBS
LIMITS = {"gpu_temp": (30, 110), "hysteresis": (0, 30), "disk_gb": (0.1, 100_000),
          "ram_gb": (0.1, 100_000), "vram_gb": (0.1, 10_000), "energy_kwh": (0.000001, 100_000)}
GB = 1 << 30


def number(value, low, high, label, *, integer=False):
    if (type(value) not in ((int,) if integer else (int, float))
            or not low <= value <= high):
        raise ValueError(f"{label} должен быть в диапазоне от {low} до {high}.")
    return value


def limits_for(settings, override):
    if not isinstance(override, dict) or override.keys() - LIMITS.keys():
        raise ValueError("Неизвестное ограничение ресурсов.")
    result = {}
    for key, (low, high) in LIMITS.items():
        value = override.get(key, settings.get(key, DEFAULTS[key]))
        if value is None and key in ("disk_gb", "hysteresis"):
            value = DEFAULTS[key]
        result[key] = None if value is None else number(value, low, high, key)
    return result


def card_for(device, hardware):
    validate_device(device)
    if device == "cpu":
        return None
    index = int(device.partition(":")[2] or 0)
    return next((c for c in hardware["gpus"] if c["index"] == index), None)


def device_guard(device, hardware, external, settings, *, pytorch=False):
    if device == "cpu":
        return
    card = card_for(device, hardware)
    reason = gpu_block(card, external, settings)
    if not reason and pytorch:
        reason = card.get("training_blocked")
    if reason:
        raise ValueError(reason)


def check_resources(store, plan, limits, gpu=None, benchmark=False, available=None, disk_free=None):
    disk_free = shutil.disk_usage(store.root).free if disk_free is None else disk_free
    required = plan["checkpoint_bytes"] if benchmark else plan["disk_bytes"]
    if disk_free < required + limits["disk_gb"] * GB:
        raise ValueError(f"Не хватает места на диске. Для точек и резерва нужно "
                         f"{required / GB + limits['disk_gb']:.2f} ГиБ.")
    available = psutil.virtual_memory().available if available is None else available
    if plan["ram_bytes"] > min(available * 0.92, (limits["ram_gb"] or math.inf) * GB):
        raise ValueError("По оценке не хватает оперативной памяти. Уменьшите модель, батч или контекст.")
    if plan["vram_bytes"]:
        if not gpu or not gpu["free"]:
            raise ValueError("Неизвестен объём доступной видеопамяти.")
        if plan["vram_bytes"] > min(gpu["free"], (limits["vram_gb"] or math.inf) * GB):
            raise ValueError("По оценке не хватает видеопамяти. Уменьшите модель, батч или контекст.")
        threshold = temperature_limit(gpu, limits)
        if threshold and (gpu["temp"] is None or gpu["temp"] >= threshold):
            raise ValueError("Порог температуры уже достигнут или датчик недоступен.")
        if limits["energy_kwh"] and gpu["power"] is None:
            raise ValueError("Для ограничения энергии нужен доступ к датчику мощности GPU.")


def check_sources(store, sources, *, optional=False):
    if not isinstance(sources, list) or len(sources) > 100 or not (optional or sources):
        raise ValueError("Укажите от одного до ста источников обучения.")
    known = set()
    result = []
    for source in sources:
        key = identifier(source["id"])
        if key in known:
            raise ValueError("В составе обучения дважды указан один набор.")
        known.add(key)
        dataset = store.item(key, "dataset")
        if dataset["meta"].get("review_required"):
            raise ValueError("Сначала проверьте и одобрите синтетические примеры в редакторе.")
        if not dataset["meta"].get("train"):
            raise ValueError("В выбранном наборе нет обучающих документов.")
        weight = number(source.get("weight", 1), 0, 1e6, "Вес источника")
        if weight:
            result.append({"id": key, "weight": weight})
    if sources and not result:
        raise ValueError("Хотя бы один источник должен иметь положительный вес.")
    return result


def model_configuration(store, params):
    tokenizer = store.item(params["tokenizer"], "tokenizer")
    size = tokenizer["meta"]["vocab_size"]
    if params.get("config", {}).get("vocab_size", size) != size:
        raise ValueError("Размер словаря не соответствует выбранному токенизатору.")
    config = {**params.get("config", {}), "vocab_size": size}
    plan = ml.estimate(config, params.get("train", {}))
    return {"config": plan["config"], "train": plan["train"], "parameters": plan["parameters"],
            "tokenizer_id": tokenizer["id"], "sources": check_sources(store, params.get("sources", []), optional=True)}


def create_model(store, data):
    meta = model_configuration(store, data)
    key = new_id()
    path = store.directory("model", key)
    path.mkdir()
    store.register("model", data["name"], path, meta | {"draft": True}, key=key)
    return store.item(key)


def model_with_weights(store, key):
    item = store.item(key, "model")
    if item["meta"].get("draft"):
        raise ValueError("У этой конфигурации пока нет обученных весов.")
    return item


def checkpoint_for(store, model, version="last", *, verify=True):
    item = model_with_weights(store, model)
    if item["meta"].get("inference_only"):
        raise ValueError("Для этой операции нужны веса с доступом к слоям. GGUF доступен для генерации.")
    directory = Path(item["path"])
    if not item["meta"].get("job_id"):
        if version not in ("last", "best", None, ""):
            raise ValueError("У импортированной модели одна версия весов.")
        return directory
    if version in ("last", "best", None, ""):
        return ml.resolve_checkpoint(directory, version or "last", verify=verify)
    return safe_child(directory / "checkpoints", version)


def experiment_parameters(store, params, settings):
    p = dict(params)
    key = p.get("base") or p.get("model")
    if key:
        item = store.item(key, "model")
        meta = item["meta"]
        if meta.get("inference_only"):
            raise ValueError("Связанный GGUF доступен только для генерации.")
        if bool(p.get("base")) == bool(meta.get("draft")):
            raise ValueError("Для дообучения нужна модель с весами, для обучения с нуля — конфигурация.")
        if p.get("tokenizer") and p["tokenizer"] != meta["tokenizer_id"]:
            raise ValueError("Токенизатор должен совпадать с исходной моделью.")
        p["tokenizer"] = meta["tokenizer_id"]
        if p.get("base"):
            if p.get("config") and p["config"] != meta["config"]:
                raise ValueError("Нельзя менять архитектуру весов при дообучении.")
            p["config"] = meta["config"]
            checkpoint_for(store, key, p.get("checkpoint"), verify=False)
        else:
            p["train"] = {**meta.get("train", {}), **p.get("train", {})}
            p.setdefault("config", meta["config"])
        if not p.get("sources"):
            p["sources"] = meta.get("sources", [])
    normalized = model_configuration(store, p)
    if not normalized["sources"]:
        raise ValueError("Выберите обучающие данные.")
    if normalized["train"]["objective"] != "standard" and not (p.get("distill_id") and p.get("cache_job")):
        raise ValueError("Для этой функции потерь нужен кэш из раздела дистилляции.")
    if normalized["train"]["mode"].startswith("lora") and not p.get("base"):
        raise ValueError("Для LoRA выберите модель с весами.")
    for k in ("config", "train", "sources"):
        p[k] = normalized[k]
    p["limits"] = limits_for(settings, p.get("limits", {}))
    p["tariff"] = settings.get("tariff")
    return p


def check_prompt(text):
    if not isinstance(text, str) or not text.strip() or len(text) > 200_000:
        raise ValueError("Введите непустой запрос длиной до 200 000 символов.")
    return text


def prepare_job(store, kind, params):
    if kind not in KINDS or not isinstance(params, dict):
        raise ValueError("Неизвестное задание или неверные параметры.")
    p = dict(params)
    settings = store.settings()
    device = "cpu"
    if kind in MODULE_JOBS:
        p, device = BY_JOB[kind].backend.prepare(store, kind, p)
        p["limits"] = limits_for(settings, params.get("limits", {}))
        p["tariff"] = settings.get("tariff")
    elif kind in DISTILL:
        from .distill import settings as distill_settings
        p, device = distill_settings(store, kind, p)
    elif kind in TRAIN:
        if p.get("distill_id"):
            from .distill.transfer import training_params
            p = training_params(store, {**p, "study": p["distill_id"]})
        p = experiment_parameters(store, p, settings)
        device = p["train"]["device"]
    elif kind in INFERENCE:
        p["limits"] = limits_for(settings, {})
        p["tariff"] = settings.get("tariff")
        if p.get("chat"):
            from .store import get
            with store.connection() as db:
                chat = get(db, "chats", p["chat"])
            p.update(model=chat["model"], checkpoint=chat["checkpoint"], knowledge=chat["knowledge"],
                     options={**chat["options"], **p.get("options", {})})
        if kind == "compare_logits":
            for role in ("teacher", "student"):
                checkpoint_for(store, p[role], p.get(role + "_checkpoint"), verify=False)
        elif kind == "arena":
            if not isinstance(p["models"], list) or not 2 <= len(p["models"]) <= 8:
                raise ValueError("Выберите для арены от 2 до 8 моделей или версий.")
            for choice in p["models"]:
                model_with_weights(store, choice["model"])
        else:
            model_with_weights(store, p["model"])
        if kind == "diagnose":
            checkpoint_for(store, p["model"], p.get("checkpoint"), verify=False)
        if kind == "evaluate":
            store.item(p["suite"], "suite")
        elif p.get("action", "send") == "send":
            check_prompt(p.get("prompt"))
        elif not p.get("chat") or p["action"] not in ("continue", "regenerate"):
            raise ValueError("Неизвестное действие в чате.")
        device = p.get("options", {}).get("device", "cpu")
        if kind != "compare_logits" and device != "cpu":
            for choice in p["models"] if kind == "arena" else [p]:
                if store.item(choice["model"], "model")["meta"].get("inference_only"):
                    raise ValueError("Для генерации со связанным GGUF выберите CPU.")
    elif kind == "prepare":
        if not isinstance(p.get("paths"), list) or not 1 <= len(p["paths"]) <= 2048:
            raise ValueError("Выберите от 1 до 2048 файлов или папок.")
        p["paths"] = [str(local_path(path)) for path in p["paths"]]
    elif kind in ("revise", "train_tokenizer", "export_dataset", "build_index", "synthesize"):
        dataset = store.item(p["dataset"], "dataset")
        if kind == "synthesize":
            from .local import configured_endpoint
            client = configured_endpoint(store)
            p["options"] = {**p.get("options", {}), "model": client.model}
            if p["options"].get("license_confirmed") is not True:
                raise ValueError("Подтвердите разрешение на синтез данных.")
        if kind in ("train_tokenizer", "build_index", "synthesize") and dataset["meta"].get("review_required"):
            raise ValueError("Подтвердите проверенные примеры перед использованием набора.")
    elif kind == "export_tokenizer":
        store.item(p["tokenizer"], "tokenizer")
    elif kind.startswith("import_"):
        if kind == "import_adapter":
            checkpoint_for(store, p["model"], p.get("checkpoint"), verify=False)
            if type(p.get("merge", False)) is not bool:
                raise ValueError("Проверьте режим объединения с адаптером.")
        if kind == "import_myai":
            p["path"] = p.get("path") or str(MYAI)
        p["path"] = str(local_path(p["path"]))
    elif kind == "export_model":
        checkpoint_for(store, p["model"], p.get("checkpoint"), verify=False)
    elif kind == "download":
        if p.get("options", {}).get("license_confirmed") is not True:
            raise ValueError("Перед загрузкой подтвердите условия использования.")
        p["source"] = data.validate_download(p["source"], p["options"])
        p["options"] = {k: p["options"][k] for k in ("files", "license_confirmed", "max_bytes", "rate_kbps", "parallel")
                        if k in p["options"]}
        if p["options"]["max_bytes"] > shutil.disk_usage(store.root).free - settings["disk_gb"] * GB:
            raise ValueError("Лимит загрузки превышает свободное место с учётом резерва.")
    validate_device(device)
    return p, device
