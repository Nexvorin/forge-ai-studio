"""Validate and estimate each run before creating a worker, with no torch import."""
from pathlib import Path
import math
import os

from ..ml.config import validate_device
from ..paths import local_path
from ..planning import card_for
from .dataset import augment_params, read_index, summarize
from .schema import TASKS, check, choice, code, flag, integer, names, scalar

RESNET18_SHA256 = "80c49dee3da4822c009c5a7fe591e9223c5a2cfcf95a4067ca4dfb5a7b89c612"
RESNET18_ID = "timm/resnet18.a1_in1k"
RESNET18_URL = "https://huggingface.co/" + RESNET18_ID
RESNET18_REV = "491b427b45c94c7fb0e78b5474cc919aff584bbf"
RESNET18_BYTES = 46_807_446
ARCHITECTURES = ("small", "resnet18")
SIZES = (32, 64, 96, 128, 160, 192, 224, 256, 320, 384, 448, 512)
MIB = 1 << 20


def source_card(store):
    import shutil
    fname = "model.safetensors"
    file = dict(path=fname, url=f"{RESNET18_URL}/resolve/{RESNET18_REV}/{fname}",
                bytes=RESNET18_BYTES, sha256=RESNET18_SHA256)
    return dict(source=dict(provider="models", id=RESNET18_ID, name=RESNET18_ID, url=RESNET18_URL,
                            license="Apache-2.0", files=[file]),
                free=shutil.disk_usage(store.root).free, reserve=int(store.settings()["disk_gb"] * (1 << 30)))


def model_config(params):
    check(isinstance(params, dict))
    architecture = choice(params.get("architecture", "small"), ARCHITECTURES)
    task = choice(params.get("task"), TASKS)
    size = integer(params.get("size", 64))
    check(size in SIZES and (architecture != "resnet18" or size >= 64),
          "Выберите поддерживаемое разрешение. Для ResNet-18 нужно от 64 пикселей.")
    classes = names(params.get("classes"))
    check(task != "classification" or len(classes) >= 2,
          "Для классификации нужны хотя бы два класса. Добавьте папки или назначьте классы в редакторе.")
    return dict(architecture=architecture, size=size, task=task, classes=classes)


def training_params(store, params, *, estimate_only=False, pinned=False, resume=False):
    item = store.item(params["dataset"], "vision_dataset")
    meta = item["meta"]
    if pinned:
        # A queued or paused job uses the original revision, even if the
        # current dataset was edited while this job was waiting.
        revision = code(params["revision"])
        if revision != meta["revision"]:
            previous = read_index(Path(item["path"]), revision)
            meta = {**meta, **summarize(previous, revision)}
    else:
        check(params.get("revision", meta["revision"]) == meta["revision"],
              "Разметка уже изменилась в другом окне. Обновите набор.")
    values = params.get("train", params)
    check(isinstance(values, dict))
    cfg = model_config({**values, "classes": meta["classes"], "task": meta["task"]})
    device = values.get("device", "cpu")
    validate_device(device)
    if device == "cuda":
        device = "cuda:0"
    precision = choice(values.get("precision", "auto"), ("auto", "fp32", "bf16", "fp16"))
    check(device != "cpu" or precision in ("auto", "fp32"), "На CPU выберите FP32 или автоматическую точность.")
    train = dict(**cfg, device=device, precision=precision,
                 epochs=integer(values.get("epochs", 10), 1, 1000),
                 batch_size=integer(values.get("batch_size", 8), 1, 256),
                 accumulation=integer(values.get("accumulation", 1), 1, 64),
                 learning_rate=scalar(values.get("learning_rate", .002), .0000001, .2),
                 weight_decay=scalar(values.get("weight_decay", .0001), 0, 1),
                 seed=integer(values.get("seed", 42)),
                 optimizer=choice(values.get("optimizer", "adamw"), ("adamw", "sgd")),
                 scheduler=choice(values.get("scheduler", "cosine"), ("cosine", "constant")),
                 freeze=flag(values.get("freeze", False)), checkpointing=flag(values.get("checkpointing", False)),
                 threshold=scalar(values.get("threshold", .25), .01, 1),
                 save_every=integer(values.get("save_every", 100), 1, 10000),
                 threads=integer(values.get("threads", min(2, os.cpu_count() or 1)), 1, 64),
                 **augment_params(values))
    if not estimate_only:
        check(meta["ready"]["train"] and meta["ready"]["validation"],
              "Нужны проверенные кадры для обучения и валидации. Разметьте больше файлов или измените доли.")
        check(meta["task"] == "classification" or meta["annotated"],
              "Добавьте хотя бы один объект в тренировочную выборку.")
        if "represented" in meta:
            if cfg["task"] == "classification":
                check(meta["represented"]["train"] == len(cfg["classes"]),
                      "Каждому классу нужен хотя бы один обучающий кадр. Проверьте разметку и дубликаты.")
            else:
                check(meta["represented"]["train"], "Добавьте хотя бы один объект в тренировочную выборку.")
                check(meta["represented"]["validation"],
                      "Добавьте хотя бы один объект для валидации. Проверьте выборку в редакторе.")
    base, weights = params.get("base") or None, params.get("weights") or None
    download = params.get("download") or None
    check(sum(map(bool, (base, weights, download))) <= 1, "Выберите только один источник весов.")
    if base:
        source = store.item(base, "vision_model")
        check(source["meta"]["architecture"] == train["architecture"],
              "Для переноса выберите ту же архитектуру, что у исходной модели.")
    if download or weights:
        if download:
            source = store.item(download, "download")
            check(any(file.get("path") == "model.safetensors" and file.get("sha256") == RESNET18_SHA256
                      for file in source["meta"].get("files", [])), "Выберите проверенную загрузку ResNet-18.")
        elif not estimate_only and not resume:
            path = local_path(weights)
            check(path.is_file() and path.suffix.lower() == ".safetensors" and path.stat().st_size <= 48 * MIB,
                  "Укажите локальный файл весов ResNet-18 в формате Safetensors.")
            weights = str(path)
        check(train["architecture"] == "resnet18", "Для внешних весов выберите ResNet-18.")
    check(not train["freeze"] or bool(base or weights or download), "Для заморозки сначала выберите обученную модель.")
    return dict(dataset=item["id"], revision=code(meta["revision"]), task=cfg["task"], train=train,
                base=base, weights=weights, download=download, pets=bool(meta.get("pets")),
                train_count=meta["ready"]["train"], val_count=meta["ready"]["validation"])


def estimate(p, hardware=None):
    train = p["train"]
    large, gpu = train["architecture"] == "resnet18", train["device"] != "cpu"
    batch = min(p["train_count"] or 1, train["batch_size"])
    count = len(train["classes"])
    weights = (48 if large else 2) * MIB
    optimizer = weights * (2 if train["optimizer"] == "adamw" else 1)
    checkpoint_bytes = weights + optimizer + (1 << 20)
    # Includes gradient storage, convolution workspaces and the largest dense output map.
    per_pixel = (1800 if large else 860) + (count * 16 if train["task"] == "segmentation" else 0)
    if train["checkpointing"]:
        per_pixel *= .8
    if train["precision"] in ("bf16", "fp16"):
        per_pixel *= .75
    per_image = math.ceil(train["size"]**2 * per_pixel)
    static = 2 * weights + optimizer + (512 if gpu else 384) * MIB
    validation = p["val_count"] * 28000 if train["task"] == "detection" else 0
    ram = 3 * checkpoint_bytes + 320 * MIB + validation + (static + batch * per_image if not gpu else 0)
    vram = static + batch * per_image if gpu else 0
    steps = math.ceil(p["train_count"] / (train["batch_size"] * train["accumulation"])) * train["epochs"]
    result = dict(ram_bytes=ram, vram_bytes=vram, checkpoint_bytes=checkpoint_bytes,
                  disk_bytes=3 * checkpoint_bytes + 3 * weights + train["epochs"] * 250_000, steps=steps)
    if hardware is not None:
        card = card_for(train["device"], hardware)
        free = card.get("free") if card else hardware.get("ram", {}).get("free") if not gpu else None
        overhead = static if gpu else ram - batch * per_image
        if free is not None:
            capacity = max(0, int((.72 * free - overhead) // per_image))
            result["recommended_batch"] = min(32 if gpu else 8, p["train_count"], capacity)
    return result


def predict_params(store, params):
    model = store.item(params["model"], "vision_model")
    p = dict(model=model["id"], threshold=scalar(params.get("threshold", .25), .01, 1))
    device = params.get("device", "cpu")
    validate_device(device)
    if device == "cuda":
        device = "cuda:0"
    if params.get("split"):
        check(model["meta"].get("dataset"), "У импортированной модели нет связанного тестового набора.")
        p["split"] = choice(params["split"], ("test", "validation"))
    elif "index" in params:
        check(model["meta"].get("dataset"), "У импортированной модели нет связанного тестового набора.")
        p["index"] = integer(params["index"], 0, 49999)
    else:
        paths = params.get("paths")
        check(isinstance(paths, list) and 1 <= len(paths) <= 64,
              "Для проверки за один раз выберите от 1 до 64 изображений.")
        p["paths"] = [str(local_path(path)) for path in paths]
        check(all(Path(path).is_file() for path in p["paths"]), "Для проверки нужны файлы изображений.")
    return p, device
