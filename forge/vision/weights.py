"""Locally generated Safetensors, restricted state keys and two rotating recovery slots."""
import hashlib

import torch
from safetensors.torch import load, save

from ..images import atomic_bytes, atomic_json
from ..paths import local_path, managed
from .config import MIB, RESNET18_ID, RESNET18_REV, RESNET18_SHA256, RESNET18_URL, model_config
from .net import VisionNet
from .schema import check, code, decode_json, encoded, integer, read_file, scalar

MODEL_FORMAT = "forge-vision-1"
FILES_LIMIT = 72 * MIB
CHECKPOINT_LIMIT = 225 * MIB
ORIGIN = {"id": RESNET18_ID, "url": RESNET18_URL, "revision": RESNET18_REV,
          "sha256": RESNET18_SHA256, "license": "Apache-2.0"}


def digest(data):
    return hashlib.sha256(data).hexdigest()


def read_tensors(path, sha, limit=FILES_LIMIT):
    raw = read_file(path, limit)
    check(digest(raw) == code(sha), "Не совпала контрольная сумма весов. Восстановите файл из доверенного источника.")
    check(8 <= len(raw) and 2 <= int.from_bytes(raw[:8], "little") <= 256 << 10,
          "Некорректный заголовок Safetensors.")
    try:
        tensors = load(raw)
    except Exception as exc:
        raise ValueError("Не удалось прочитать Safetensors. Проверьте целостность и версию файла.") from exc
    check(0 < len(tensors) <= 1024, "Неожиданное число тензоров весов.")
    for value in tensors.values():
        check(value.dtype in (torch.float32, torch.int64) and value.ndim <= 4 and
              value.numel() > 0 and bool(torch.isfinite(value).all()),
              "Веса содержат несовместимые типы или неконечные значения.")
    return tensors


def cpu_state(model):
    return {name: tensor.detach().cpu().contiguous() for name, tensor in model.state_dict().items()}


def load_state(model, states):
    expected = model.state_dict()
    check(expected.keys() == states.keys(), "Набор слоёв не соответствует архитектуре.")
    for name, tensor in states.items():
        check(tensor.dtype == expected[name].dtype and tensor.shape == expected[name].shape,
              "Тип или размер тензора не соответствует архитектуре.")
        if name.endswith("running_var"):
            check((tensor >= 0).all().item(), "Веса содержат отрицательную дисперсию.")
    model.load_state_dict(states, strict=True)


def read_model(root, stem="model"):
    config = decode_json(read_file(managed(root, stem + ".json"), 128 << 10))
    check(isinstance(config, dict) and config.get("format") == MODEL_FORMAT,
          "Нужны model.json и model.safetensors из экспорта Forge Vision.")
    cfg = model_config(config)
    if "backbone_origin" in config:
        check(cfg["architecture"] == "resnet18" and config["backbone_origin"] == ORIGIN)
        cfg["backbone_origin"] = ORIGIN
    model = VisionNet(cfg)
    weights = read_tensors(managed(root, stem + ".safetensors"), config["sha256"])
    load_state(model, weights)
    model.eval()
    return model, cfg


def write_model(root, model, cfg, stem="model"):
    raw = save(cpu_state(model))
    check(len(raw) <= FILES_LIMIT)
    config = dict(**model_config(cfg), format=MODEL_FORMAT, sha256=digest(raw))
    if cfg.get("backbone_origin") == ORIGIN:
        config["backbone_origin"] = ORIGIN
    atomic_bytes(managed(root, stem + ".safetensors"), raw)
    atomic_json(managed(root, stem + ".json"), config)
    return config


def initialize(store, model, params):
    if params.get("base"):
        source, cfg = read_model(store.path_for(params["base"], "vision_model"))
        if cfg["task"] == params["task"] and cfg["classes"] == params["train"]["classes"]:
            load_state(model, source.state_dict())
        else:
            load_state(model.encoder, source.encoder.state_dict())
    elif params.get("weights") or params.get("download"):
        path = (managed(store.path_for(params["download"], "download"), "model.safetensors")
                if params.get("download") else local_path(params["weights"]))
        states = read_tensors(path, RESNET18_SHA256, 48 * MIB)
        # Discard the original 1000-class ImageNet head. It is not part of the Forge model.
        for key in ("fc.weight", "fc.bias"):
            states.pop(key, None)
        for key, tensor in model.encoder.state_dict().items():
            if key.endswith("num_batches_tracked") and key not in states:
                states[key] = torch.zeros_like(tensor)
        load_state(model.encoder, states)


def import_model(ctx):
    p, job, store = ctx.job["params"], ctx.job, ctx.store
    ctx.stage("Проверка модели")
    model, cfg = read_model(local_path(p["model_path"]))
    path = store.directory("vision_model", p["output_id"])
    path.mkdir(exist_ok=True)
    metadata = write_model(path, model, cfg)
    metadata.update(imported=True, parameters=sum(t.numel() for t in model.parameters()))
    key = store.register("vision_model", job["name"], path, metadata, key=p["output_id"], replace=True)
    return dict(item_id=key, task=cfg["task"])


def signature(params):
    return encoded({key: params.get(key) for key in
                    ("dataset", "revision", "train", "base", "output_id", "weights", "download")})[0]


def save_checkpoint(ctx, model, optimizer, state):
    """Write all weights before publishing the slot. The previous generation stays readable."""
    slot = (state.get("slot", 1) + 1) % 2
    params, root = ctx.job["params"], ctx.run_dir
    stem = f"recovery-{slot}"
    tensors = {"m." + key: value for key, value in cpu_state(model).items()}
    for index, param in enumerate(optimizer.param_groups[0]["params"]):
        for key, value in optimizer.state.get(param, {}).items():
            check(torch.is_tensor(value), "Неизвестный тип состояния оптимизатора.")
            tensors[f"o.{index}.{key}"] = value.detach().cpu().contiguous()
    raw = save(tensors)
    check(len(raw) <= CHECKPOINT_LIMIT, "Файл восстановления превышает допустимый размер.")
    data = dict(state, slot=slot, signature=signature(params), sha256=digest(raw))
    path = managed(root, stem + ".safetensors")
    atomic_bytes(path, raw)
    atomic_json(managed(root, stem + ".json"), data)
    state["slot"] = slot
    ctx.emit(dict(type="checkpoint", step=state["step"], name=stem, path=str(path), epoch=state["epoch"],
                  metrics=state.get("last", {}), last=True, best=False))


def restore_optimizer(optimizer, saved, step):
    fields = ("step", "exp_avg", "exp_avg_sq") if isinstance(optimizer, torch.optim.AdamW) else ("momentum_buffer",)
    params = optimizer.param_groups[0]["params"]
    result = {}
    if step:
        for i, param in enumerate(params):
            state = {}
            for field in fields:
                tensor = saved.pop(f"o.{i}.{field}", None)
                check(tensor is not None and tensor.dtype == torch.float32 and
                      tensor.shape == (() if field == "step" else param.shape), "Некорректная точка оптимизатора.")
                if field == "step":
                    check(tensor.item() == step, "Не совпадает шаг оптимизатора.")
                if field == "exp_avg_sq":
                    check(bool((tensor >= 0).all()), "Некорректная точка оптимизатора.")
                state[field] = tensor if field == "step" else tensor.to(param.device)
            result[param] = state
    check(not saved, "В точке восстановления есть неизвестные тензоры.")
    optimizer.state.update(result)


def restore(ctx, model, optimizer, steps):
    params, root = ctx.job["params"], ctx.run_dir
    candidates = []
    broken = False
    for slot in (0, 1):
        stem = f"recovery-{slot}"
        metadata = managed(root, stem + ".json")
        if not metadata.is_file():
            continue
        try:
            state = decode_json(read_file(metadata, 256 << 10))
            check(isinstance(state, dict) and state["slot"] == slot and state["signature"] == signature(params))
            integer(state["step"], 0, steps)
            integer(state["epoch"], 0, params["train"]["epochs"])
            integer(state["seen"], 0, params["train_count"])
            scalar(state["elapsed"], 0, 1e10)
            scalar(state["loss_sum"], 0, 1e20)
            scalar(state["best_loss"], 0, 1e20)
            scalar(state["best_score"], -1, 1)
            integer(state["best_slot"], 0, 1)
            integer(state["best_step"], 0, state["step"])
            check(isinstance(state.get("last", {}), dict))
            candidates.append(state)
        except (ValueError, KeyError, TypeError, OSError):
            broken = True
    for state in sorted(candidates, key=lambda x: (x["step"], x["epoch"]), reverse=True):
        try:
            tensors = read_tensors(managed(root, f"recovery-{state['slot']}.safetensors"), state["sha256"],
                                   CHECKPOINT_LIMIT)
            weights = {k[2:]: tensors.pop(k) for k in tuple(tensors) if k.startswith("m.")}
            load_state(model, weights)
            if state["best_step"]:
                # Check that the selected model still belongs to this slot.
                # If it was also the last step, the checkpoint can repair it.
                stem = f"best-{state['best_slot']}"
                checksum = code(state["best_sha256"])
                try:
                    info = decode_json(read_file(managed(root, stem + ".json"), 128 << 10))
                    check(info["sha256"] == checksum and model_config(info) == model_config(params["train"]))
                    check(digest(read_file(managed(root, stem + ".safetensors"), FILES_LIMIT)) == checksum)
                except (ValueError, KeyError, TypeError, OSError):
                    check(state["best_step"] == state["step"] and state["seen"] == 0)
                    fixed = write_model(root, model, params["train"], stem)
                    state["best_sha256"] = fixed["sha256"]
                    broken = True
            restore_optimizer(optimizer, tensors, state["step"])
        except (ValueError, KeyError, TypeError, OSError):
            broken = True
            continue
        if broken:
            ctx.warn("Одна точка повреждена. Использована последняя проверенная копия.")
        return state
    check(not broken, "Нет исправной точки восстановления. Создайте новый запуск.")
    return None
