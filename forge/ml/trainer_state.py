"""Versioned, non-executable training state inside one Safetensors file.

Header checks also run in the controller. Keep torch and model imports local.
"""
import json
import math
from dataclasses import dataclass

from .checkpoints import _finite_number, _unique_keys, optimizer_file_limit


_FORMAT = "forge-trainer-v1"
_HEADER_LIMIT = 8 << 20
_MAX_TENSORS = 32_768
_ERROR = "Не найдено состояние оптимизатора Forge."


@dataclass(frozen=True)
class TensorSpec:
    key: str
    dtype: str
    shape: tuple


def _check(condition):
    if not condition:
        raise ValueError(_ERROR)


def _json(raw):
    return json.loads(raw, object_pairs_hook=_unique_keys, parse_float=_finite_number,
                      parse_constant=_finite_number)


def _scalar(value):
    _check(value is None or type(value) is bool
           or type(value) is str and len(value) <= 1024
           or type(value) is int and -(2**127) <= value < 2**128
           or type(value) is float and math.isfinite(value))
    return value


def _key(k):
    _check(type(k) is str and len(k) <= 256 or type(k) is int and 0 <= k < _MAX_TENSORS)
    return k


def _encode(state, tensor):
    """JSON keys cannot preserve integer parameter IDs. Use ordered pairs."""
    budget = 200_000

    def visit(value, depth=0, best=False):
        nonlocal budget
        budget -= 1
        _check(depth <= 16 and budget >= 0)
        if type(value) is dict:
            return ["dict", [[_key(k), visit(v, depth + 1, depth == 0 and k == "best_loss")]
                             for k, v in value.items()]]
        if type(value) in (tuple, list):
            return ["tuple" if type(value) is tuple else "list", [visit(v, depth + 1) for v in value]]
        if best and type(value) is float and value == math.inf:
            # There is no validation loss at step zero. Never put Infinity in JSON.
            return ["unevaluated"]
        if value is None or type(value) in (str, bool, int, float):
            return _scalar(value)
        return ["tensor", tensor(value)]

    encoded = json.dumps(visit(state), ensure_ascii=True, separators=(",", ":"), allow_nan=False)
    _check(len(encoded) <= _HEADER_LIMIT)
    return encoded


def _decode(raw, specs):
    used = set()
    budget = 200_000

    def visit(value, depth=0, best=False):
        nonlocal budget
        budget -= 1
        _check(depth <= 16 and budget >= 0)
        if type(value) is not list:
            return _scalar(value)
        if best and value == ["unevaluated"]:
            return math.inf
        _check(len(value) == 2)
        tag, body = value
        if tag == "tensor":
            _check(type(body) is str and body in specs and body not in used)
            used.add(body)
            return specs[body]
        _check(type(body) is list and len(body) <= _MAX_TENSORS)
        if tag == "dict":
            result = {}
            for pair in body:
                _check(type(pair) is list and len(pair) == 2)
                k, v = pair
                _check(_key(k) not in result)
                result[k] = visit(v, depth + 1, depth == 0 and k == "best_loss")
            return result
        _check(tag in ("tuple", "list"))
        values = [visit(v, depth + 1) for v in body]
        return tuple(values) if tag == "tuple" else values

    result = visit(_json(raw))
    _check(used == specs.keys())
    return result


def _uint(n, maximum=2**63 - 1):
    return type(n) is int and 0 <= n <= maximum


def _number(n):
    return type(n) in (int, float) and math.isfinite(n) and n >= 0


def _groups(groups, adam):
    _check(type(groups) is list and len(groups) == 2)
    first = 0
    flags = {"maximize", "foreach", "differentiable", "fused"}
    flags.update({"capturable", "amsgrad", "decoupled_weight_decay"} if adam else {"nesterov"})
    numbers = {"lr", "weight_decay", "eps"} if adam else {"lr", "weight_decay", "momentum", "dampening"}
    for group in groups:
        _check(type(group) is dict and group.keys() <= flags | numbers | {"params", "betas"}
               and all(group[k] is None or type(group[k]) is bool for k in flags & group.keys())
               and all(_number(group[k]) for k in numbers))
        if adam:
            beta = group["betas"]
            _check(type(beta) is tuple and len(beta) == 2 and all(_number(x) and x < 1 for x in beta))
        else:
            _check("betas" not in group)
        params = group["params"]
        _check(type(params) is list and all(type(n) is int and n == first + i for i, n in enumerate(params)))
        first += len(params)
    _check(1 <= first <= _MAX_TENSORS)
    return first


def _validate_layout(state, manifest):
    required = {"optimizer", "scaler", "scheduler", "sampler", "positions", "cpu_rng",
                "cuda_rng", "elapsed", "best_loss", "supervised", "bad"}
    _check(type(state) is dict and required <= state.keys() <= required | {"draws"})
    step, train = manifest["step"], manifest["train"]
    schedule = state["scheduler"]
    _check(type(schedule) is dict and set(schedule) == {"step", "steps"}
           and _uint(schedule["step"]) and schedule["step"] == step
           and _uint(schedule["steps"], train["steps"]) and step <= schedule["steps"])
    _check(_uint(state["bad"], step) and _uint(state["supervised"], manifest["tokens"])
           and _number(state["elapsed"]) and (_number(state["best_loss"]) or state["best_loss"] == math.inf))
    for k in ("positions", "draws"):
        if k in state:
            values = state[k]
            _check(type(values) is list and len(values) == len(manifest["sources"])
                   and all(_uint(n, manifest["tokens"]) for n in values))
    _check(sum(state["positions"]) == manifest["tokens"])
    rng = state["sampler"]
    _check(type(rng) is dict and set(rng) == {"bit_generator", "state", "has_uint32", "uinteger"}
           and rng["bit_generator"] == "PCG64" and _uint(rng["has_uint32"], 1)
           and _uint(rng["uinteger"], 2**32 - 1) and type(rng["state"]) is dict
           and set(rng["state"]) == {"state", "inc"}
           and all(_uint(n, 2**128 - 1) for n in rng["state"].values())
           and rng["state"]["inc"] % 2 == 1)
    for k in ("cpu_rng", "cuda_rng"):
        value = state[k]
        if k == "cuda_rng" and train["device"] == "cpu":
            _check(value is None)
        else:
            _check(isinstance(value, TensorSpec) and value.dtype == "U8" and len(value.shape) == 1
                   and 1 <= value.shape[0] <= 65_536)
    scaler = state["scaler"]
    _check(type(scaler) is dict)
    if scaler:
        _check(set(scaler) == {"scale", "growth_factor", "backoff_factor", "growth_interval", "_growth_tracker"}
               and all(_number(scaler[k]) and 0 < scaler[k] <= 3.402823466e38
                       for k in ("scale", "growth_factor", "backoff_factor"))
               and scaler["growth_factor"] > 1 and scaler["backoff_factor"] < 1
               and _uint(scaler["growth_interval"], 2**31 - 1)
               and _uint(scaler["_growth_tracker"], scaler["growth_interval"] - 1))
    optimizer = state["optimizer"]
    _check(type(optimizer) is dict and set(optimizer) == {"state", "param_groups"})
    adam = train["optimizer"] == "adamw"
    count = _groups(optimizer["param_groups"], adam)
    moments = optimizer["state"]
    _check(type(moments) is dict and set(moments) == set(range(count if step else 0)))
    total = 0
    for value in moments.values():
        names = {"step", "exp_avg", "exp_avg_sq"} if adam else {"momentum_buffer"}
        _check(type(value) is dict and set(value) == names)
        for k, spec in value.items():
            _check(isinstance(spec, TensorSpec) and spec.dtype == "F32")
            if k == "step":
                _check(spec.shape == ())
            else:
                _check(len(spec.shape) in (1, 2))
                total += math.prod(spec.shape)
    _check(total == (manifest["trainable"] * (2 if adam else 1) if step else 0))


def inspect_trainer_header(path, manifest):
    """Check sizes, typed references, offsets and expected optimizer budget."""
    try:
        size = path.stat().st_size
        with path.open("rb") as stream:
            length = int.from_bytes(stream.read(8), "little")
            _check(2 <= length <= _HEADER_LIMIT and length % 8 == 0
                   and length + 8 < size <= optimizer_file_limit(manifest))
            header = _json(stream.read(length).decode("utf-8"))
        _check(type(header) is dict)
        meta = header.pop("__metadata__")
        _check(type(meta) is dict and set(meta) == {"format", "tree"} and meta["format"] == _FORMAT
               and type(meta["tree"]) is str and 1 <= len(header) <= _MAX_TENSORS
               and set(header) == {f"t{i}" for i in range(len(header))})
        spans, specs = [], {}
        for key, entry in header.items():
            _check(type(entry) is dict and set(entry) == {"dtype", "shape", "data_offsets"})
            shape, dtype, offsets = entry["shape"], entry["dtype"], entry["data_offsets"]
            _check(dtype in ("F32", "U8") and type(shape) is list and len(shape) <= 2
                   and all(type(n) is int and 1 <= n <= 2**42 for n in shape)
                   and type(offsets) is list and len(offsets) == 2 and all(_uint(n, size) for n in offsets)
                   and offsets[1] - offsets[0] == math.prod(shape) * (4 if dtype == "F32" else 1))
            specs[key] = TensorSpec(key, dtype, tuple(shape))
            spans.append(offsets)
        cursor = 0
        for start, end in sorted(spans):
            _check(start == cursor)
            cursor = end
        _check(cursor == size - length - 8)
        state = _decode(meta["tree"], specs)
        _validate_layout(state, manifest)
        return state, specs, meta
    except (ValueError, KeyError, TypeError, RecursionError, OverflowError) as exc:
        raise ValueError(_ERROR) from exc


def inspect_legacy_trainer(path, manifest):
    """Keep automatic fallback and retention independent of the torch runtime."""
    from .legacy_state import read_legacy

    try:
        read_legacy(path, optimizer_file_limit(manifest), lambda layout: _validate_layout(layout, manifest),
                    inspect_only=True)
    except (ValueError, KeyError, TypeError, RecursionError, OverflowError) as exc:
        raise ValueError(_ERROR) from exc


def _validate_model(state, manifest):
    """Compare every slot with the exact training order before reading payloads."""
    import torch

    from .model import Decoder

    _check(state["cpu_rng"].shape == tuple(torch.get_rng_state().shape))
    train = manifest["train"]
    with torch.device("meta"):
        model = Decoder(manifest["config"])
        if manifest.get("adapter"):
            model.add_adapter(manifest["adapter"])
        elif train["train_layers"]:
            model.requires_grad_(False)
            for index in train["train_layers"]:
                model.layers[index - 1].requires_grad_(True)
    groups = state["optimizer"]["param_groups"]
    moments = state["optimizer"]["state"]
    for decay, group in zip((True, False), groups):
        shapes = [tuple(p.shape) for p in model.parameters() if p.requires_grad and (p.ndim >= 2) == decay]
        _check(len(shapes) == len(group["params"]))
        if moments:
            for index, shape in zip(group["params"], shapes):
                _check(all(k == "step" or spec.shape == shape for k, spec in moments[index].items()))


def _finite(tensor):
    if tensor.is_floating_point():
        _check(all(part.isfinite().all().item() for part in tensor.flatten().split(4_000_000)))
    return tensor


def save_trainer(path, state):
    import torch
    from safetensors.torch import save_file

    tensors = {}

    def add(tensor):
        _check(type(tensor) is torch.Tensor and tensor.layout == torch.strided and tensor.ndim <= 2
               and tensor.dtype in (torch.float32, torch.uint8) and len(tensors) < _MAX_TENSORS)
        key = f"t{len(tensors)}"
        tensors[key] = _finite(tensor.detach().cpu().contiguous())
        return key

    tree = _encode(state, add)
    save_file(tensors, path, metadata={"format": _FORMAT, "tree": tree})


def load_trainer(path, manifest, *, legacy):
    if legacy:
        from .legacy_state import read_legacy

        def validate(layout):
            _validate_layout(layout, manifest)
            _validate_model(layout, manifest)

        return read_legacy(path, optimizer_file_limit(manifest), validate)

    from safetensors import SafetensorError, safe_open

    from .runtime import require_ram

    state, specs, meta = inspect_trainer_header(path, manifest)
    _validate_model(state, manifest)
    require_ram(path.stat().st_size + (16 << 20))
    try:
        with safe_open(path, framework="pt", device="cpu") as source:
            _check(source.metadata() == meta and set(source.keys()) == specs.keys())
            for key, spec in specs.items():
                section = source.get_slice(key)
                _check(section.get_dtype() == spec.dtype and tuple(section.get_shape()) == spec.shape)
            # Optimizers mutate these tensors. Detach from the file mapping so
            # checkpoint rotation remains possible on Windows, even during SGD.
            return _decode(meta["tree"], {k: _finite(source.get_tensor(k).clone()) for k in specs})
    except (SafetensorError, RuntimeError) as exc:
        raise ValueError(_ERROR) from exc
