"""Forge disk encoding. All computation after loading remains in floating point."""
import torch

from forge.data.common import checkpoint

from .checkpoints import PACKED


CHUNK_GROUPS = 32768


def _layout(tensor, precision):
    info = PACKED[precision]
    size, bits = info["group_size"], info["bits"]
    groups = (tensor.numel() + size - 1) // size
    return groups, size, size * bits // 8


def storage_bytes(state, precision):
    count = 0
    for tensor in state.values():
        if tensor.ndim == 2:
            groups, _, width = _layout(tensor, precision)
            count += groups * (width + 4)
        else:
            count += tensor.numel() * 4
    return count


@torch.no_grad()
def pack(state, precision, *, control=None):
    """Quantize matrices in bounded chunks. A zero group uses scale 1 and code zero."""
    result = {}
    narrow = precision == "int4"
    limit = 7 if narrow else 127
    for name, tensor in state.items():
        if tensor.ndim != 2:
            result[name] = tensor
            continue
        groups, size, width = _layout(tensor, precision)
        codes = torch.empty((groups, width), dtype=torch.uint8 if narrow else torch.int8)
        scales = torch.empty(groups, dtype=torch.float32)
        flat = tensor.flatten()
        for first in range(0, groups, CHUNK_GROUPS):
            checkpoint(control)
            end = min(first + CHUNK_GROUPS, groups)
            chunk = flat[first * size:end * size]
            if chunk.numel() % size:
                padded = chunk.new_zeros((end - first) * size)
                padded[:chunk.numel()] = chunk
                chunk = padded
            block = chunk.view(-1, size)
            scale = block.abs().amax(dim=1) / limit
            scale[scale == 0] = 1.0
            scales[first:end] = scale
            signed = (block / scale[:, None]).round_().clamp_(-limit, limit).to(torch.int8)
            if narrow:
                unsigned = (signed + 7).to(torch.uint8)
                codes[first:end] = unsigned[:, 0::2] | (unsigned[:, 1::2] << 4)
            else:
                codes[first:end] = signed
        result[name] = codes
        result[name + ".scale"] = scales
    return result


@torch.no_grad()
def unpack_into(state, packed, precision):
    """Decode into the FP32 model, rejecting unused keys, invalid values and dimensions."""
    narrow = precision == "int4"
    expected = set(state) | {k + ".scale" for k, v in state.items() if v.ndim == 2}
    if set(packed) != expected:
        raise ValueError("Не совпадают имена квантованных весов и масштабов.")
    for name, tensor in state.items():
        codes = packed[name]
        if tensor.ndim != 2:
            if codes.shape != tensor.shape or codes.dtype != torch.float32:
                raise ValueError("Векторы смещений и нормализации должны сохраняться в FP32.")
            tensor.copy_(codes)
            continue
        groups, size, width = _layout(tensor, precision)
        scales = packed[name + ".scale"]
        if (codes.shape != (groups, width) or codes.dtype != (torch.uint8 if narrow else torch.int8)
                or scales.shape != (groups,) or scales.dtype != torch.float32):
            raise ValueError("Неверная форма или тип упакованной матрицы.")
        flat = tensor.flatten()
        for first in range(0, groups, CHUNK_GROUPS):
            end = min(first + CHUNK_GROUPS, groups)
            scale = scales[first:end]
            if not (torch.isfinite(scale) & (scale > 0)).all():
                raise ValueError("Масштаб квантования должен быть конечным и положительным.")
            values = codes[first:end]
            if narrow:
                parts = torch.stack((values & 15, values >> 4), dim=-1)
                signed = parts.view(-1, size).to(torch.int8) - 7
                if (signed > 7).any():
                    raise ValueError("Неизвестный код INT4.")
            else:
                signed = values
                if (signed == -128).any():
                    raise ValueError("Неизвестный код INT8.")
            dest = flat[first * size:end * size]
            restored = (signed * scale[:, None]).flatten()
            if restored[dest.numel():].count_nonzero():
                raise ValueError("Обнаружены ненулевые значения в дополнении весов.")
            dest.copy_(restored[:dest.numel()])
