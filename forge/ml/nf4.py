"""Training-time NormalFloat4 projection storage for a frozen LoRA base.

Blocks consist of 64 contiguous matrix elements. A byte contains the earlier
element in its high nibble. Checkpoints store expanded values so that inference,
adapter export and weight merging keep the ordinary Forge model format.
"""
import torch
from torch.nn import functional as F

from .config import NF4_CHUNK, NF4_GROUP, projections


# Standard 16 normalized normal quantiles used in QLoRA, rounded to FP32.
LEVELS = (-1.0, -0.696192801, -0.525073051, -0.394917488, -0.284441382, -0.184773430,
          -0.0910500363, 0.0, 0.0795802996, 0.160930201, 0.246112302, 0.337915242,
          0.440709829, 0.562617004, 0.722956836, 1.0)


@torch.no_grad()
def encode(weight):
    """Normalize by absmax and round to the nearest NF4 value. Never modify the input."""
    if weight.device.type != "cpu" or weight.dtype != torch.float32 or weight.ndim != 2:
        raise ValueError("Для упаковки NF4 нужна исходная матрица FP32 на CPU.")
    book = torch.tensor(LEVELS, dtype=torch.float32)
    boundaries = (book[1:] + book[:-1]) * 0.5
    flat = weight.flatten()
    groups = (flat.numel() + NF4_GROUP - 1) // NF4_GROUP
    codes = torch.empty((groups, NF4_GROUP // 2), dtype=torch.uint8)
    scales = torch.empty(groups, dtype=torch.float32)
    for first in range(0, groups, NF4_CHUNK):
        end = min(first + NF4_CHUNK, groups)
        values = flat[first * NF4_GROUP:end * NF4_GROUP]
        if values.numel() % NF4_GROUP:
            values = F.pad(values, (0, NF4_GROUP - values.numel() % NF4_GROUP))
        rows = values.view(-1, NF4_GROUP)
        peak = rows.abs().amax(dim=1)
        if not torch.isfinite(peak).all():
            raise ValueError("Исходная модель содержит нечисловые веса. Квантование NF4 отменено.")
        scales[first:end] = peak
        normalized = rows / peak.masked_fill(peak == 0, 1.0)[:, None]
        idx = torch.bucketize(normalized, boundaries, out_int32=True).to(torch.uint8)
        codes[first:end] = (idx[:, ::2] << 4) | idx[:, 1::2]
    return codes, scales, book


def decode(codes, scales, book, shape):
    """Materialize just this projection, limiting temporary indices to one chunk."""
    table = torch.stack((book.repeat_interleave(16), book.repeat(16)), dim=1)
    matrix = scales.new_empty(len(scales), NF4_GROUP)
    for first in range(0, len(scales), NF4_CHUNK):
        chunk = matrix[first:first + NF4_CHUNK]
        indices = codes[first:first + NF4_CHUNK].flatten().int()
        torch.index_select(table, 0, indices, out=chunk.view(-1, 2))
        chunk.mul_(scales[first:first + NF4_CHUNK, None])
    return matrix.flatten()[:shape[0] * shape[1]].view(shape)


class _FrozenProjection(torch.autograd.Function):
    """Save only packed tensors. Recreate W for the input gradient dY @ W."""
    @staticmethod
    def forward(ctx, x, codes, scales, book, shape, bias):
        ctx.save_for_backward(codes, scales, book)
        ctx.shape = shape
        ctx.input_dtype = x.dtype
        return F.linear(x, decode(codes, scales, book, shape), bias)

    @staticmethod
    def backward(ctx, grad):
        weight = decode(*ctx.saved_tensors, ctx.shape)
        dx = grad.matmul(weight.to(grad.dtype)).to(ctx.input_dtype)
        return dx, None, None, None, None, None


def linear(layer, x):
    shape = (layer.out_features, layer.in_features)
    return _FrozenProjection.apply(x, layer.codes, layer.scales, layer.book, shape, layer.bias)


def _checkpoint(layer, state, prefix, _metadata):
    # No full-size matrix is copied back onto a GPU during saving.
    shape = (layer.out_features, layer.in_features)
    state[prefix + "weight"] = decode(layer.codes.cpu(), layer.scales.cpu(), layer.book.cpu(), shape)


@torch.no_grad()
def convert(net, *, packed, progress=None):
    """Pack frozen projections for training, or reproduce rounded weights in a copy."""
    for number, block in enumerate(net.layers, 1):
        for name in projections(net.config):
            layer = getattr(block, name)
            if packed and (layer.weight.requires_grad or layer.bias is not None and layer.bias.requires_grad):
                raise ValueError("Квантовать для LoRA можно только замороженные слои.")
            codes, scales, book = encode(layer.weight)
            if packed:
                layer.register_parameter("weight", None)
                layer.register_buffer("codes", codes, persistent=False)
                layer.register_buffer("scales", scales, persistent=False)
                layer.register_buffer("book", book, persistent=False)
                layer.register_state_dict_post_hook(_checkpoint)
            else:
                layer.weight.copy_(decode(codes, scales, book, layer.weight.shape))
        if progress:
            progress(dict(type="progress", stage="Квантование основы NF4", done=number, total=len(net.layers)))
