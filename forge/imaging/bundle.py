"""Portable inference weights and a two-slot, tensor-only recovery journal."""
import hashlib
import json
import math
import os
import tempfile
from pathlib import Path

import torch
from safetensors import SafetensorError
from safetensors.torch import load, save_file

from forge.data.common import available, sha256
from forge.images import atomic_bytes, atomic_json
from forge.ml.checkpoints import read_json
from forge.paths import local_path, managed
from forge.planning import check_resources

from .dataset import output_directory, publish
from .designer import INT
from .network import is_adapter, network, set_strength, weights
from .settings import (BAD_BASE, BAD_MODEL, FORMAT, MAX_HEADER_BYTES, MODEL, bounded,
                       copy_plan, encoder_asset, manifest, require, validate_config)

BAD_STATE = "Нет исправной точки для продолжения. Проверьте версии модели и набора."


def _header(fields):
    result = dict(fields)
    require(len(result) == len(fields), BAD_MODEL)
    return result


def read_weights(file, expected, digest, *, external=False, training=False):
    """Bound and inspect the header before handing an immutable buffer to Safetensors."""
    header_limit = min(MAX_HEADER_BYTES, (64 << 10) + 512 * len(expected))
    limit = 8 + header_limit + 4 * sum(math.prod(shape) for shape in expected.values())
    file = local_path(file)
    size = file.stat().st_size
    require(file.is_file() and 8 < size <= limit, BAD_MODEL)
    with file.open("rb") as stream:
        raw = stream.read(size + 1)
    require(len(raw) == size and (external or hashlib.sha256(raw).hexdigest() == digest), BAD_MODEL)
    try:
        n = int.from_bytes(raw[:8], "little")
        require(2 <= n <= min(len(raw) - 8, header_limit), BAD_MODEL)
        header = json.loads(raw[8:8+n], object_pairs_hook=_header)
        require(isinstance(header, dict), BAD_MODEL)
        header.pop("__metadata__", None)
        aliases = {}
        for name, info in header.items():
            dest = name
            if external:
                from .unet_config import canonical_key
                dest = canonical_key(name)
            require(dest in expected and dest not in aliases and isinstance(info, dict), BAD_MODEL)
            require(info["dtype"] in (("F32", "F16", "BF16") if external else ("F32",)), BAD_MODEL)
            require(isinstance(info["shape"], list) and all(type(d) is int for d in info["shape"])
                    and tuple(info["shape"]) == tuple(expected[dest]), BAD_MODEL)
            aliases[dest] = name
        require(set(aliases) == set(expected), BAD_MODEL)
        decoded = load(raw)
        tensors = {key: decoded[name].float() for key, name in aliases.items()}
        require(all(finite(t) for t in tensors.values()), BAD_MODEL)
        return tensors
    except (ValueError, KeyError, TypeError, RecursionError, RuntimeError, SafetensorError) as exc:
        raise ValueError(BAD_MODEL) from exc


def finite(tensor):
    return all(torch.isfinite(chunk).all().item() for chunk in tensor.reshape(-1).split(1 << 20))


def _write(path, tensors):
    require(all(t.dtype == torch.float32 and finite(t) for t in tensors.values()),
            "Веса содержат нечисловые значения. Уменьшите скорость обучения.")
    available(path.parent, 4 * sum(t.numel() for t in tensors.values()) + 512 * len(tensors))
    path = local_path(path, exists=False)
    require(not path.exists() or path.is_file() and path.stat().st_nlink == 1, BAD_MODEL)
    with tempfile.TemporaryDirectory(dir=path.parent, prefix=".weights-") as private:
        temp = Path(private) / "weights.safetensors"
        save_file(tensors, str(temp))
        with temp.open("rb+") as f:
            os.fsync(f.fileno())
        digest = sha256(temp)
        os.replace(temp, path)
    return digest


def _load_into(model, folder, info):
    adapter = bool(info["rank"])
    shapes = {k: v.shape for k, v in model.state_dict().items() if is_adapter(k) == adapter}
    file = managed(folder, "adapter.safetensors" if adapter else "model.safetensors")
    values = read_weights(file, shapes, info["sha256"])
    model.load_state_dict(values, strict=False)


def _checked_model(store, key):
    item = store.item(key, MODEL)
    folder = Path(item["path"])
    m = manifest(folder)
    require(m["sha256"] == item["meta"]["sha256"] and m["config"] == item["meta"]["config"] and
            m["rank"] == item["meta"]["rank"] and m["base_hash"] == item["meta"]["base_hash"], BAD_MODEL)
    return folder, m


def from_library(store, key, *, adapter=None, rank=0, strength=1, expected_base=None):
    folder, m = _checked_model(store, key)
    require(not m["rank"], BAD_BASE)
    if expected_base is not None:
        # The memory plan for an imported adapter was derived from this manifest.
        # A foreign rank must never be applied to a different, larger network.
        require(expected_base["config"] == m["config"] and expected_base["base_hash"] == m["sha256"], BAD_BASE)
    if adapter:
        other_folder, delta = _checked_model(store, adapter)
        require(delta["rank"] and delta["base_hash"] == m["sha256"] and delta["config"] == m["config"], BAD_BASE)
        rank = delta["rank"]
    net = network(m["config"], rank, source=assets(folder, m["config"]))
    _load_into(net, folder, m)
    if adapter:
        _load_into(net, other_folder, delta)
        set_strength(net, strength)
    return net, m


def assets(folder, cfg):
    if cfg.get("text_encoder") != "external":
        return None
    return dict(folder=encoder_asset(folder, cfg).parent, pretrained=False)


def new_model(store, p, config):
    """Create a fresh model or add a new text route to a checked unconditional state."""
    source = None
    if config.get("text_encoder") == "external":
        source = dict(folder=Path(store.item(p["encoder_id"])["path"]), pretrained=True,
                      store=store, encoder_id=p["encoder_id"])
    net = network(config, source=source)
    if p["mode"] == "scratch":
        return net, None
    folder, m = _checked_model(store, p["base"])
    from .designer import TEXT_KEYS
    require(p["mode"] == "condition" and not m["rank"] and m["config"].get("text_encoder") == "none"
            and all(config[k] == v for k, v in m["config"].items() if k not in TEXT_KEYS), BAD_BASE)
    shapes = {k: v.shape for k, v in net.state_dict().items() if not k.startswith(("text.", "bridge."))}
    values = read_weights(managed(folder, "model.safetensors"), shapes, m["sha256"])
    missing, extra = net.load_state_dict(values, strict=False)
    require(not extra and all(k.startswith(("text.", "bridge.")) for k in missing), BAD_BASE)
    return net, m["sha256"]


def write_bundle(stage, net, config, steps, *, rank=0, base_hash=None, merge=False):
    tensors = dict(weights(net, adapter=bool(rank), merge=merge))
    filename = "adapter.safetensors" if rank else "model.safetensors"
    digest = _write(stage / filename, tensors)
    if not rank and config.get("text_encoder") == "external":
        folder = stage / "encoder"
        folder.mkdir()
        net.text.encoder.export_assets(folder)
        assets(stage, config)
    info = dict(format=FORMAT, config=config, rank=rank, base_hash=base_hash,
                sha256=digest, steps=steps)
    atomic_json(stage / "manifest.json", info)
    verified = manifest(stage)
    read_weights(stage / filename, {k: v.shape for k, v in tensors.items()}, digest)
    return verified


def register_model(ctx, net, cfg, steps, *, rank=0, base_hash=None, cover=None, imported=False, dataset=None,
                   snapshot=False, training=None):
    p = ctx.job["params"]
    key = p["output_id"]
    title = ctx.job["name"]
    if snapshot:
        key = hashlib.sha256(f"{ctx.key}:snapshot:{steps}".encode()).hexdigest()[:32]
        title = title[:140] + f" · {steps}"
        if ctx.job["attempt"] > 1:
            try:
                previous = ctx.store.item(key, MODEL)
            except ValueError:
                previous = None
            if previous:
                require(previous["meta"].get("job_id") == ctx.key and previous["meta"]["steps"] == steps, BAD_MODEL)
                return dict(item_id=key, **previous["meta"])
    out = output_directory(ctx, MODEL, key)
    with publish(out) as stage:
        info = write_bundle(stage, net, cfg, steps, rank=rank, base_hash=base_hash)
        if cover is not None:
            atomic_bytes(stage / "cover.png", cover)
    meta = dict(**info, architecture=cfg["architecture"], adapter=bool(rank), base=p.get("base"),
                job_id=ctx.key, dataset=dataset, imported=imported, cover=cover is not None,
                parameters=sum(t.numel() for name, t in net.named_parameters() if is_adapter(name) == bool(rank)),
                snapshot=snapshot, training=training or {})
    ctx.store.register(MODEL, title, out, meta, key=key)
    return dict(item_id=key, **meta)


def check_copy(ctx, cfg, rank):
    check_resources(ctx.store, copy_plan(cfg, rank), ctx.limits)


def import_model(ctx, p):
    root = local_path(p["path"])
    ctx.stage("Проверка модели")
    if not managed(root, "manifest.json").exists():
        from .unet_config import from_diffusers
        cfg = from_diffusers(root)
        check_copy(ctx, cfg, 0)
        net = network(cfg)
        tensors = read_weights(managed(root, "diffusion_pytorch_model.safetensors"),
                               {k: v.shape for k, v in net.state_dict().items()}, None, external=True)
        net.load_state_dict(tensors, strict=True)
        return register_model(ctx, net, cfg, 0, imported=True)
    m = manifest(root)
    check_copy(ctx, m["config"], m["rank"])
    if m["rank"]:
        require(p["base"], "Для импорта LoRA укажите исходную модель.")
        net, _ = from_library(ctx.store, p["base"], rank=m["rank"], expected_base=m)
    else:
        net = network(m["config"], source=assets(root, m["config"]))
    _load_into(net, root, m)
    return register_model(ctx, net, m["config"], m["steps"], rank=m["rank"],
                          base_hash=m["base_hash"], imported=True)


def export_model(ctx, p, item, stage):
    meta = item["meta"]
    check_copy(ctx, validate_config(meta["config"]), bounded(meta["rank"], 0, INT))
    if meta["adapter"]:
        net, _ = from_library(ctx.store, meta["base"], adapter=item["id"], strength=p["adapter_scale"])
    else:
        net, _ = from_library(ctx.store, item["id"])
    info = write_bundle(stage, net, meta["config"], meta["steps"],
                        rank=0 if p["merge"] else meta["rank"],
                        base_hash=None if p["merge"] else meta["base_hash"], merge=p["merge"])
    if not p["merge"]:
        require(info["sha256"] == meta["sha256"], BAD_MODEL)


def fingerprint(p, data_hash, base_hash):
    raw = json.dumps([p, data_hash, base_hash], ensure_ascii=False, sort_keys=True, allow_nan=False)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _training_params(net):
    return {k: v for k, v in net.named_parameters() if v.requires_grad}


def _keys(optimizer):
    return ("step", "exp_avg", "exp_avg_sq") if isinstance(optimizer, torch.optim.AdamW) else ("momentum_buffer",)


def _updates(ctx, name, step):
    warmup = ctx.job["params"].get("vae_steps", 0)
    if not warmup:
        return step
    return min(warmup, step) if name.startswith("vae.") else max(step-warmup, 0)


def save_state(ctx, slot, net, opt, scaler, step, elapsed, identity):
    model_state = _training_params(net)
    tensors = {k: t.detach().cpu().contiguous() for k, t in model_state.items()}
    for name, param in model_state.items():
        if not _updates(ctx, name, step):
            continue
        for key in _keys(opt):
            tensors[f"optimizer.{name}.{key}"] = opt.state[param][key].detach().cpu().contiguous()
    path = managed(ctx.run_dir, f"state-{slot}.safetensors")
    digest = _write(path, tensors)
    atomic_json(managed(ctx.run_dir, f"state-{slot}.json"),
                dict(fingerprint=identity, step=step, elapsed=elapsed,
                     sha256=digest, scaler=scaler.state_dict()))
    with ctx.store.connection(write=True) as db:
        db.execute("""UPDATE events SET kind='checkpoint_rolled'
                      WHERE job=? AND kind='checkpoint' AND json_extract(payload,'$.name')=?""",
                   (ctx.key, path.name))
    ctx.emit(dict(type="checkpoint", step=step, path=str(path), name=path.name))
    return 1 - slot


def restore(ctx, net, opt, scaler, identity):
    candidates = []
    present = False
    for slot in (0, 1):
        try:
            path = managed(ctx.run_dir, f"state-{slot}.json")
            if not path.exists():
                continue
            present = True
            desc = read_json(path, 8192)
            require(desc["fingerprint"] == identity, BAD_STATE)
            step = bounded(desc["step"], 1, ctx.job["params"]["steps"])
            elapsed = bounded(desc["elapsed"], 0, 315360000, real=True)
            candidates.append((step, slot, elapsed, desc))
        except (ValueError, KeyError, TypeError, OSError):
            continue
    for step, slot, elapsed, desc in sorted(candidates, reverse=True):
        try:
            params = _training_params(net)
            expected = {k: t.shape for k, t in params.items()}
            for name, param in params.items():
                if not _updates(ctx, name, step):
                    continue
                for key in _keys(opt):
                    expected[f"optimizer.{name}.{key}"] = () if key == "step" else tuple(param.shape)
            path = managed(ctx.run_dir, f"state-{slot}.safetensors")
            tensors = read_weights(path, expected, desc["sha256"], training=True)
            state = desc["scaler"]
            defaults = scaler.state_dict()
            require(isinstance(state, dict) and state.keys() == defaults.keys(), BAD_STATE)
            for k, v in state.items():
                if k in ("scale", "_growth_tracker"):
                    bounded(v, 0 if k == "_growth_tracker" else 1e-20, 1e30, real=k == "scale")
                else:
                    require(v == defaults[k], BAD_STATE)
            for name in params:
                updates = _updates(ctx, name, step)
                if isinstance(opt, torch.optim.AdamW) and updates:
                    require(tensors[f"optimizer.{name}.step"].item() == min(updates, 2**24), BAD_STATE)
            net.load_state_dict({k: tensors[k] for k in params}, strict=False)
            for name, param in params.items():
                if not _updates(ctx, name, step):
                    continue
                for key in _keys(opt):
                    tensor = tensors[f"optimizer.{name}.{key}"]
                    opt.state[param][key] = tensor if key == "step" else tensor.to(param.device)
            scaler.load_state_dict(state)
            from forge.worker import trim_uncommitted
            trim_uncommitted(ctx, step)
            ctx.warn("Продолжаем с проверенной контрольной точки.")
            return step, elapsed, 1 - slot
        except (ValueError, KeyError, TypeError, OSError):
            continue
    require(not present, BAD_STATE)
    if ctx.job["attempt"] > 1:
        from forge.worker import trim_uncommitted
        trim_uncommitted(ctx, 0)
    return 0, 0.0, 0
