"""Small metadata operations. No torch import in the controller process."""
import json
import math
import re
import stat
from pathlib import Path

from forge.data.common import local, save_json, sha256

from .config import estimate


FORMAT = "forge-v1"
PACKED = {
    f"int{bits}": {"scheme": "symmetric-absmax-v1", "bits": bits, "group_size": 32,
                   "scales": "fp32", "vectors": "fp32", "load_dtype": "fp32"}
    for bits in (4, 8)
}
VERSION = re.compile(r"step-[0-9]{10}-[0-9a-f]{8}")
TRAINER = "trainer.safetensors"
LEGACY_TRAINER = "trainer.pt"
TRAINERS = frozenset((TRAINER, LEGACY_TRAINER))
ALLOWED = {"model.safetensors", "adapter.safetensors", *TRAINERS,
           "tokenizer/tokenizer.model", "tokenizer/tokenizer.json", "tokenizer/meta.json"}


def _finite_number(text):
    value = float(text)
    if not math.isfinite(value):
        raise ValueError("Недопустимое число в JSON.")
    return value


def _unique_keys(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("Ключи в JSON должны быть уникальными.")
    return result


def read_json(path, limit=2 << 20):
    file = local(path)
    if not file.is_file() or not 0 < file.stat().st_size <= limit:
        raise ValueError(f"Файл отсутствует, пуст или превышает допустимый размер. · {file.name}")
    try:
        with file.open("rb") as stream:
            raw = stream.read(limit + 1)
        if len(raw) > limit:
            raise ValueError("Превышен допустимый размер.")
        data = json.loads(raw, parse_float=_finite_number, parse_constant=_finite_number,
                          object_pairs_hook=_unique_keys)
    except (ValueError, RecursionError) as exc:
        raise ValueError(f"Повреждён файл · {file.name}") from exc
    if not isinstance(data, dict):
        raise ValueError(f"Ожидался объект JSON · {file.name}")
    return data


def describe(checkpoint):
    root = local(checkpoint)
    manifest = read_json(root / "manifest.json")
    digest = read_json(root / "manifest.sha256", 256).get("sha256")
    if digest != sha256(root / "manifest.json"):
        raise ValueError("Контрольная сумма манифеста не совпадает.")
    if manifest.get("format") != FORMAT:
        raise ValueError("Формат модели не поддерживается. Выберите каталог экспорта Forge.")
    files = manifest.get("files")
    if (not isinstance(files, dict) or set(files) - ALLOWED
            or TRAINERS <= files.keys()
            or any(not isinstance(h, str) or not re.fullmatch("[a-f0-9]{64}", h) for h in files.values())
            or not {"model.safetensors", "tokenizer/meta.json"} <= files.keys()
            or len({"tokenizer/tokenizer.model", "tokenizer/tokenizer.json"} & files.keys()) != 1
            or ("adapter.safetensors" in files) != bool(manifest.get("adapter"))):
        raise ValueError("Состав файлов модели отличается от ожидаемого.")
    has_trainer = not TRAINERS.isdisjoint(files)
    unknown_tokens = manifest.get("origin") in ("myai", "transformers") and not has_trainer
    if not (type(manifest.get("step")) is int and manifest["step"] >= 0
            and ("tokens" in manifest and unknown_tokens and manifest["tokens"] is None
                 or type(manifest.get("tokens")) is int and manifest["tokens"] >= 0)):
        raise ValueError("Отсутствуют счётчики шага и токенов модели.")
    plan = estimate(manifest.get("config"), manifest.get("train"))
    manifest.update(config=plan["config"], train=plan["train"])
    if (not isinstance(manifest.get("metrics"), dict)
            or not isinstance(manifest.get("tokenizer_hash"), str)
            or not re.fullmatch("[a-f0-9]{64}", manifest["tokenizer_hash"])
            or manifest.get("precision") not in ("fp32", "fp16", "bf16", *PACKED)
            or not isinstance(manifest.get("origin"), str)
            or bool(manifest.get("adapter")) != plan["train"]["mode"].startswith("lora")):
        raise ValueError("В манифесте нет полных настроек модели.")
    packed = PACKED.get(manifest["precision"])
    if manifest.get("quantization") != packed or packed and (has_trainer or manifest.get("adapter")):
        raise ValueError("Конфигурация квантования не соответствует формату весов.")
    val = manifest["metrics"].get("val_loss")
    if val is not None and (type(val) not in (int, float) or val < 0):
        raise ValueError("Повреждена проверочная метрика.")
    if has_trainer and (not isinstance(manifest.get("sources"), list) or not manifest["sources"]):
        raise ValueError("В контрольной точке отсутствуют сведения об источниках.")
    if plan["parameters"] != manifest.get("parameters") or plan["trainable"] != manifest.get("trainable"):
        raise ValueError("Число параметров не совпадает с конфигурацией.")
    if manifest.get("adapter"):
        adapter = manifest["adapter"]
        if not isinstance(adapter, dict) or {"train_layers": [], **adapter} != {
            k: plan["train"][k] for k in ("rank", "alpha", "targets", "lora_dropout", "train_layers")
        }:
            raise ValueError("Настройки адаптера не совпадают с конфигурацией.")
        adapter.setdefault("train_layers", [])
    return manifest


def optimizer_file_limit(manifest):
    return manifest["trainable"] * (8 if manifest["train"]["optimizer"] == "adamw" else 4) + (32 << 20)


def inspect_tensor_header(path, *, precision=None):
    """Reject unreasonably large or ambiguous headers before invoking the native parser.

    This reader handles only vectors and matrices in the supported model families.
    Safetensors still validates the data offsets and the payload itself.
    """
    try:
        with path.open("rb") as stream:
            size = int.from_bytes(stream.read(8), "little")
            if not 2 <= size <= min(2 << 20, path.stat().st_size - 8):
                raise ValueError
            header = json.loads(stream.read(size), object_pairs_hook=_unique_keys)
        if not isinstance(header, dict):
            raise ValueError
        header.pop("__metadata__", None)
        if not 1 <= len(header) <= 8192:
            raise ValueError
        dtype = {"fp32": "F32", "fp16": "F16", "bf16": "BF16"}.get(precision)
        for name, tensor in header.items():
            shape = tensor["shape"]
            if (not 1 <= len(name) <= 256 or not isinstance(shape, list) or not 1 <= len(shape) <= 2
                    or any(type(d) is not int or not 1 <= d <= 2**42 for d in shape)
                    or dtype is not None and tensor["dtype"] != dtype):
                raise ValueError
    except (TypeError, KeyError, RecursionError, ValueError) as exc:
        raise ValueError(f"Повреждён или несовместим заголовок Safetensors · {path.name}") from exc


def verify_files(checkpoint, *, trainer=False):
    root = local(checkpoint)
    manifest = describe(root)
    files = manifest["files"]
    if trainer and TRAINERS.isdisjoint(files):
        raise ValueError("Для продолжения нужна полная контрольная точка с оптимизатором.")
    limits = {"model.safetensors": 4 * manifest["parameters"] + (16 << 20),
              "adapter.safetensors": 4 * manifest["trainable"] + (4 << 20),
              **dict.fromkeys(TRAINERS, optimizer_file_limit(manifest)), "tokenizer/meta.json": 2 << 20}
    for name, digest in files.items():
        if name in TRAINERS and not trainer:
            continue
        path = local(root / name)
        if (not path.is_file() or not 0 < path.stat().st_size <= limits.get(name, 64 << 20)
                or sha256(path) != digest):
            raise ValueError(f"Файл повреждён. Выберите более раннюю точку. · {name}")
        if name == TRAINER:
            from .trainer_state import inspect_trainer_header
            inspect_trainer_header(path, manifest)
        elif name == LEGACY_TRAINER:
            from .trainer_state import inspect_legacy_trainer
            inspect_legacy_trainer(path, manifest)
        elif name.endswith(".safetensors"):
            inspect_tensor_header(path, precision=manifest["precision"])
    for name in ("tokenizer/tokenizer.json", "tokenizer/tokenizer.model"):
        if name not in files and (root / name).exists():
            raise ValueError("В точке несколько токенизаторов. Загрузите оригинал без изменений.")
    return manifest


def _pointer(run, which):
    try:
        value = read_json(run / f"{which}.json", 512).get("name")
        if isinstance(value, str) and VERSION.fullmatch(value):
            return value
    except (ValueError, OSError):
        pass
    return None


def list_checkpoints(run_dir):
    run = local(run_dir)
    root = local(run / "checkpoints")
    if not root.is_dir():
        return []
    last, best = _pointer(run, "last"), _pointer(run, "best")
    versions = []
    for folder in root.iterdir():
        if not VERSION.fullmatch(folder.name):
            continue
        try:
            m = describe(folder)
            if TRAINERS.isdisjoint(m["files"]):
                continue
            versions.append(dict(name=folder.name, path=str(folder), step=m["step"], tokens=m["tokens"],
                                 metrics=m.get("metrics", {}), last=last == folder.name,
                                 best=best == folder.name, created=folder.stat().st_mtime,
                                 manual=bool(m.get("manual"))))
        except (OSError, ValueError):
            continue
    return sorted(versions, key=lambda row: (row["step"], row["created"]), reverse=True)


def resolve_checkpoint(run_dir, which="last", *, verify=True):
    run = local(run_dir)
    if not isinstance(which, str) or (which not in ("last", "best") and not VERSION.fullmatch(which)):
        raise ValueError("Некорректное имя контрольной точки.")
    if which not in ("last", "best"):
        folder = local(run / "checkpoints" / which)
        if verify:
            verify_files(folder, trainer=True)
        else:
            describe(folder)
        return folder

    def valid(folder):
        try:
            data = verify_files(folder, trainer=True) if verify else describe(folder)
            return (not TRAINERS.isdisjoint(data["files"])
                    and (which != "best" or data["metrics"].get("val_loss") is not None))
        except (OSError, ValueError):
            return False

    pointer = _pointer(run, which)
    if pointer:
        folder = run / "checkpoints" / pointer
        if valid(folder):
            return folder
    # Never silently rewrite the pointer during a read. The caller can report a fallback.
    candidates = list_checkpoints(run)
    if which == "best":
        candidates = [r for r in candidates if isinstance(r["metrics"].get("val_loss"), (float, int))]
        candidates.sort(key=lambda r: r["metrics"]["val_loss"])
    for row in candidates:
        folder = Path(row["path"])
        if row["name"] != pointer and valid(folder):
            return folder
    raise ValueError("Нет исправной полной контрольной точки для выбранной версии.")


def _rotation_state(folder, names):
    """Only unmodified, ordinary files in a complete version may be retired."""
    token_dir = local(folder / "tokenizer")
    if ({p.name for p in folder.iterdir()} != {name.split("/")[0] for name in names}
            or {"tokenizer/" + p.name for p in token_dir.iterdir()} != {
                name for name in names if name.startswith("tokenizer/")
            }):
        return None
    files = {}
    for name in sorted(names, key=lambda value: (value.startswith("manifest."), value)):
        path = local(folder / name)
        info = path.lstat()
        if (not stat.S_ISREG(info.st_mode) or info.st_nlink != 1
                or getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_READONLY):
            return None
        files[path] = (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns)
    return files


def publish(run_dir, checkpoint, best, keep):
    """Retire only prior auto-saves in this run. Keep manual, best, last and a fallback."""
    run = local(run_dir)
    ref = {"name": checkpoint.name}
    save_json(local(run / "last.json"), ref)
    if best:
        save_json(local(run / "best.json"), ref)
    versions = list_checkpoints(run)
    limit = max(keep, 2)
    if len(versions) <= limit:
        return []
    # A damaged file can still have an intact manifest. Before rotating versions,
    # find a *verified* earlier recovery point or leave the entire history alone.
    backup = None
    for row in versions:
        if not row["last"]:
            try:
                verify_files(row["path"], trainer=True)
                backup = row["name"]
                break
            except (ValueError, OSError):
                continue
    if backup is None:
        return []
    removed = []
    for row in versions[limit:]:
        if row["manual"] or row["last"] or row["best"] or row["name"] == backup:
            continue
        try:
            folder = local(run / "checkpoints" / row["name"])
            manifest = describe(folder)
            if manifest.get("manual") is not False or manifest["step"] != int(folder.name[5:15]):
                continue
            known = set(manifest["files"]) | {"manifest.json", "manifest.sha256"}
            files = _rotation_state(folder, known)
            if not files:
                continue
            # A user may have changed a known file without changing its name or size.
            if verify_files(folder, trainer=True) != manifest or _rotation_state(folder, known) != files:
                continue
            for path in files:
                path.unlink()
            local(folder / "tokenizer").rmdir()
            folder.rmdir()
            removed.append(folder.name)
        except (OSError, ValueError):
            continue
    return removed
