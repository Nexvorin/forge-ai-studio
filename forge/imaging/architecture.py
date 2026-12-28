"""Configurable conditional and unconditional generators. Worker imports only."""
import math
import unicodedata

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from .designer import DIT, TOKEN_BRIDGE, grid
from .network import Projection, features


def fourier(coordinates, width):
    fraction = torch.arange(width//2, device=coordinates.device) / max(1, width//2 - 1)
    angle = coordinates.float()[..., None] * torch.exp(-math.log(10000.) * fraction)
    return torch.cat((angle.cos(), angle.sin()), -1)


def apply_block(active, layer, *args):
    if active and torch.is_grad_enabled():
        return checkpoint(layer, *args, use_reentrant=False, preserve_rng_state=False)
    return layer(*args)


def groups(channels):
    return math.gcd(channels, min(32, max(1, channels//2)))


def normalized(channels):
    return nn.GroupNorm(groups(channels), channels, eps=1e-5)


def convolution(start, end, stride=1):
    return nn.Conv2d(start, end, 3, padding=1, stride=stride)


def feedforward(width, ratio):
    return nn.Sequential(Projection(width, width*ratio), nn.GELU(), Projection(width*ratio, width))


class Attention(nn.Module):
    def __init__(self, width, heads):
        super().__init__()
        self.heads = heads
        self.qkv = Projection(width, 3*width)
        self.out = Projection(width, width)

    def forward(self, x, mask=None):
        batch, length, channels = x.shape
        qkv = self.qkv(x).view(batch, length, 3, self.heads, channels//self.heads)
        q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(0)
        allowed = mask[:, None, None, :] if mask is not None else None
        values = F.scaled_dot_product_attention(q, k, v, attn_mask=allowed)
        return self.out(values.transpose(1, 2).reshape(batch, length, channels))


class TextBlock(nn.Module):
    def __init__(self, width, heads):
        super().__init__()
        self.pre = nn.LayerNorm(width)
        self.attention = Attention(width, heads)
        self.post = nn.LayerNorm(width)
        self.mlp = feedforward(width, 4)

    def forward(self, x, mask):
        x = x + self.attention(self.pre(x), mask)
        return x + self.mlp(self.post(x))


class ByteTransformer(nn.Module):
    """Trainable UTF-8 Transformer. BOS stays valid for classifier-free empty captions."""
    def __init__(self, cfg):
        super().__init__()
        width = cfg["text_width"]
        self.context = cfg["context"]
        self.tokens = nn.Embedding(258, width, padding_idx=0)
        self.layers = nn.ModuleList(TextBlock(width, cfg["text_heads"]) for _ in range(cfg["text_depth"]))
        self.norm = nn.LayerNorm(width)
        self.recompute = False

    def tokenize(self, captions):
        ids = [[1, *(b+2 for b in unicodedata.normalize("NFKC", text).casefold().encode("utf-8")[:self.context-1])]
               for text in captions]
        length = max(map(len, ids))
        tokens = torch.tensor([row + [0]*(length-len(row)) for row in ids], dtype=torch.long)
        return tokens, tokens.ne(0)

    def forward(self, ids, mask):
        x = self.tokens(ids)
        index = torch.arange(x.shape[1], device=x.device)
        x = x + fourier(index, x.shape[-1]).to(x.dtype)
        for block in self.layers:
            x = apply_block(self.recompute, block, x, mask)
        return self.norm(x)


class Text(nn.Module):
    def __init__(self, cfg, source):
        super().__init__()
        if cfg["text_encoder"] == "external":
            from .encoders import build_encoder
            self.encoder = build_encoder(cfg["encoder"], **source)
            self.width = cfg["encoder"]["width"]
        elif cfg["text_encoder"] == "transformer":
            self.encoder = ByteTransformer(cfg)
            self.width = cfg["text_width"]
        else:
            self.encoder = None
            self.width = 1024

    def forward(self, captions, device):
        if self.encoder is None:
            vectors = torch.stack([features(text) for text in captions]).to(device)
            return vectors[:, None], torch.ones((len(captions), 1), device=device, dtype=torch.bool)
        ids, mask = self.encoder.tokenize(captions)
        mask = mask.to(device=device, dtype=torch.bool)
        vectors = self.encoder(ids.to(device), mask)
        if vectors.shape != (*mask.shape, self.width) or mask.ndim != 2 or not mask.any(1).all().item():
            raise ValueError("Текстовый энкодер вернул несовместимые признаки или пустую маску.")
        return vectors, mask


class Bridge(nn.Module):
    """A zero-output residual API keeps the unconditional prior exactly intact at attachment."""
    def __init__(self, cfg, text_width):
        super().__init__()
        width, d = cfg["bridge_width"], cfg["hidden"]
        self.value = Projection(text_width, width)
        self.out = Projection(width, d)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)
        if cfg["bridge"] == "attention":
            self.query = Projection(d, width)
            self.key = Projection(text_width, width)
            self.grid = cfg["bridge_grid"]
            factors = min(width, max(4, d//4))
            self.features = Projection(width, factors * self.grid**2)
            self.spatial = Projection(factors, d)
            nn.init.zeros_(self.spatial.weight)
            nn.init.zeros_(self.spatial.bias)

    def forward(self, time, values, mask):
        if hasattr(self, "query"):
            # A timestep-conditioned query attends over valid source tokens.
            query = self.query(time)[:, None, None]
            key, value = self.key(values)[:, None], self.value(values)[:, None]
            hidden = F.scaled_dot_product_attention(query, key, value, attn_mask=mask[:, None, None, :])[:, 0, 0]
        else:
            mean = (values * mask[..., None]).sum(dim=1) / mask.sum(1, keepdim=True)
            hidden = self.value(mean)
        hidden = F.silu(hidden)
        grid = None
        if hasattr(self, "spatial"):
            # Low-rank spatial modulation of the existing visual features. This branch
            # has no RGB head and cannot bypass the trained generator's decoder.
            factors = self.features(hidden).view(hidden.shape[0], self.grid, self.grid, -1)
            grid = self.spatial(factors).permute(0, 3, 1, 2)
        return self.out(hidden), grid


class TokenAttention(nn.Module):
    """Every spatial position reads the masked text sequence with independent heads."""
    def __init__(self, visual, text, width, heads):
        super().__init__()
        self.visual_norm = nn.LayerNorm(visual)
        self.text_norm = nn.LayerNorm(text)
        self.query = Projection(visual, width)
        self.key_value = Projection(text, 2 * width)
        self.out = Projection(width, visual)
        self.heads, self.head_width = heads, width // heads
        # A newly attached residual must initially leave the visual model unchanged.
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, image, text, mask):
        visual = image.flatten(2).transpose(1, 2) if image.ndim == 4 else image
        batch, positions, _ = visual.shape
        query = self.query(self.visual_norm(visual))
        query = query.view(batch, positions, self.heads, self.head_width).transpose(1, 2)
        key_value = self.key_value(self.text_norm(text))
        key, value = key_value.view(batch, text.shape[1], 2, self.heads, self.head_width).permute(2, 0, 3, 1, 4)
        features = F.scaled_dot_product_attention(query, key, value, attn_mask=mask[:, None, None, :])
        delta = self.out(features.transpose(1, 2).reshape(batch, positions, -1))
        if image.ndim == 4:
            delta = delta.transpose(1, 2).reshape_as(image)
        return image + delta


class TokenBridge(nn.ModuleDict):
    """Own all new parameters outside the immutable visual backbone and its optimizer group."""
    def __init__(self, cfg, text_width):
        super().__init__()
        args = text_width, cfg["bridge_width"], cfg["cross_heads"]
        width = cfg["hidden"]
        if cfg["architecture"] == DIT:
            for block in range(cfg["depth"]):
                self[f"block{block}"] = TokenAttention(width, *args)
        else:
            for level in range(cfg["levels"]):
                if level or cfg["cross_full"]:
                    self[f"down{level}"] = TokenAttention(width << level, *args)
                    self[f"up{level}"] = TokenAttention(width << level, *args)
            self["middle"] = TokenAttention(width << (cfg["levels"] - 1), *args)


class Residual(nn.Module):
    def __init__(self, start, end, condition=0):
        super().__init__()
        self.first = nn.Sequential(normalized(start), nn.SiLU(), convolution(start, end))
        self.norm = normalized(end)
        self.second = convolution(end, end)
        self.skip = nn.Conv2d(start, end, 1) if start != end else nn.Identity()
        if condition:
            self.modulation = Projection(condition, 2*end)

    def forward(self, x, context=None):
        z = self.norm(self.first(x))
        if context is not None:
            gain, shift = self.modulation(context)[:, :, None, None].chunk(2, dim=1)
            z = z * (1 + gain) + shift
        return self.skip(x) + self.second(F.silu(z))


class SpatialAttention(nn.Module):
    def __init__(self, width, heads):
        super().__init__()
        self.norm = nn.LayerNorm(width)
        self.attention = Attention(width, heads)

    def forward(self, image):
        flat = image.flatten(2).transpose(1, 2)
        return image + self.attention(self.norm(flat)).transpose(1, 2).reshape_as(image)


class UNet(nn.Module):
    """Conditioned multiresolution residual U-Net with a self-attention bottleneck."""
    def __init__(self, cfg):
        super().__init__()
        channels = grid(cfg)[2]
        d, levels, depth = cfg["hidden"], cfg["levels"], cfg["depth"]
        self.start = convolution(channels, d)
        self.encode, self.decode = nn.ModuleList(), nn.ModuleList()
        self.down, self.up = nn.ModuleList(), nn.ModuleList()
        for level in range(levels):
            w = d << level
            self.encode.append(nn.ModuleList(Residual(w, w, d) for _ in range(depth)))
            self.decode.append(nn.ModuleList(Residual(w * (2 if i==0 else 1), w, d) for i in range(depth)))
            if level+1 < levels:
                self.down.append(convolution(w, 2*w, stride=2))
                self.up.append(convolution(2*w, w))
        middle = d << (levels-1)
        self.before = Residual(middle, middle, d)
        self.attn = SpatialAttention(middle, cfg["heads"]) if cfg["heads"] else nn.Identity()
        self.after = Residual(middle, middle, d)
        self.head = nn.Sequential(normalized(d), nn.SiLU(), convolution(d, channels))
        self.recompute = False

    def forward(self, image, condition, spatial=None, cross=None):
        def attend(name, hidden):
            if cross is None or name not in cross[0]:
                return hidden
            return apply_block(self.recompute, cross[0][name], hidden, *cross[1:])

        skips = []
        z = self.start(image)
        for level, stage in enumerate(self.encode):
            for block in stage:
                z = apply_block(self.recompute, block, z, condition)
            z = attend(f"down{level}", z)
            skips.append(z)
            if level < len(self.down):
                z = self.down[level](z)
        z = apply_block(self.recompute, self.before, z, condition)
        z = apply_block(self.recompute, self.attn, z)
        z = attend("middle", z)
        z = apply_block(self.recompute, self.after, z, condition)
        for level in reversed(range(len(self.decode))):
            if level < len(self.up):
                z = self.up[level](F.interpolate(z, scale_factor=2, mode="nearest"))
            z = torch.cat((z, skips.pop()), dim=1)
            for block in self.decode[level]:
                z = apply_block(self.recompute, block, z, condition)
            z = attend(f"up{level}", z)
        if spatial is not None:
            z = z + F.interpolate(spatial, z.shape[-2:], mode="bilinear", align_corners=False)
        return self.head(z)


def adaptive(layer, x, shift, scale):
    return layer(x) * (1 + scale) + shift


class DiTBlock(nn.Module):
    def __init__(self, width, heads, ratio):
        super().__init__()
        self.norm1 = nn.LayerNorm(width, elementwise_affine=False, eps=1e-6)
        self.attn = Attention(width, heads)
        self.norm2 = nn.LayerNorm(width, elementwise_affine=False, eps=1e-6)
        self.mlp = feedforward(width, ratio)
        self.modulate = Projection(width, width*6)
        nn.init.zeros_(self.modulate.weight)
        nn.init.zeros_(self.modulate.bias)

    def forward(self, tokens, context, cross=None, text=None, mask=None):
        shift1, scale1, gate1, shift2, scale2, gate2 = self.modulate(F.silu(context))[:, None].chunk(6, dim=-1)
        tokens = tokens + gate1 * self.attn(adaptive(self.norm1, tokens, shift1, scale1))
        if cross is not None:
            tokens = cross(tokens, text, mask)
        return tokens + gate2 * self.mlp(adaptive(self.norm2, tokens, shift2, scale2))


class PatchHead(nn.Module):
    def __init__(self, width, elements):
        super().__init__()
        self.norm = nn.LayerNorm(width, elementwise_affine=False, eps=1e-6)
        self.modulate = Projection(width, width*2)
        self.out = Projection(width, elements)

    def forward(self, tokens, context):
        shift, scale = self.modulate(F.silu(context))[:, None].chunk(2, dim=-1)
        return self.out(adaptive(self.norm, tokens, shift, scale))


class DiT(nn.Module):
    """Patch Transformer with two-dimensional sinusoidal positions and adaptive normalization."""
    def __init__(self, cfg):
        super().__init__()
        channels = grid(cfg)[2]
        self.patch = size = cfg["patch"]
        d = cfg["hidden"]
        self.start = nn.Conv2d(channels, d, size, stride=size)
        self.blocks = nn.ModuleList(DiTBlock(d, cfg["heads"], cfg["mlp_ratio"]) for _ in range(cfg["depth"]))
        self.head = PatchHead(d, channels*size**2)
        self.recompute = False

    def forward(self, image, context, spatial=None, cross=None):
        z = self.start(image)
        batch, width, rows, cols = z.shape
        yy, xx = torch.meshgrid(torch.arange(rows, device=z.device), torch.arange(cols, device=z.device),
                                indexing="ij")
        position = torch.cat([fourier(xx, width//2), fourier(yy, width//2)], dim=-1)
        tokens = z.flatten(2).transpose(1, 2) + position.to(z.dtype).reshape(1, rows*cols, width)
        for i, block in enumerate(self.blocks):
            args = (cross[0][f"block{i}"], *cross[1:]) if cross is not None else ()
            tokens = apply_block(self.recompute, block, tokens, context, *args)
        if spatial is not None:
            location = F.interpolate(spatial, (rows, cols), mode="bilinear", align_corners=False)
            tokens = tokens + location.flatten(2).transpose(1, 2)
        out = self.head(tokens, context)
        out = out.reshape(batch, rows, cols, self.patch, self.patch, image.shape[1])
        return out.permute(0, 5, 1, 3, 2, 4).reshape_as(image)


class VAE(nn.Module):
    """Spatial Gaussian posterior, differentiable reparameterisation and learned RGB decoder."""
    def __init__(self, cfg):
        super().__init__()
        start, latent = cfg["vae_width"], cfg["latent_channels"]
        self.start = convolution(3, start)
        self.down, self.up = nn.ModuleList(), nn.ModuleList()
        for index in range(cfg["vae_levels"]):
            width = start << index
            self.down.append(nn.Sequential(
                *(Residual(width, width) for _ in range(cfg["vae_depth"])), convolution(width, width*2, 2)))
            self.up.append(nn.Sequential(
                nn.Upsample(scale_factor=2, mode="nearest"), convolution(width*2, width),
                *(Residual(width, width) for _ in range(cfg["vae_depth"]))))
        end = start << cfg["vae_levels"]
        self.moments = nn.Sequential(normalized(end), nn.SiLU(), convolution(end, 2*latent))
        self.inflate = convolution(latent, end)
        self.finish = nn.Sequential(normalized(start), nn.SiLU(), convolution(start, 3), nn.Tanh())
        self.recompute = False

    def encode(self, image):
        z = self.start(image)
        for stage in self.down:
            for block in stage:
                z = apply_block(self.recompute, block, z)
        mean, log_var = self.moments(z).float().chunk(2, dim=1)
        return mean, log_var.clamp(-16, 8)

    def decode(self, latent):
        z = self.inflate(latent)
        for stage in reversed(self.up):
            for block in stage:
                z = apply_block(self.recompute, block, z)
        return self.finish(z)


class Generator(nn.Module):
    def __init__(self, config, source=None):
        super().__init__()
        self.config = config
        self.body = DiT(config) if config["architecture"] == DIT else UNet(config)
        width = config["hidden"]
        self.time = nn.Sequential(Projection(width, width), nn.SiLU(), Projection(width, width))
        self.vae = VAE(config) if config["vae"] else None
        self.text = Text(config, source) if config["text_encoder"] != "none" else None
        bridge = TokenBridge if config["bridge"] == TOKEN_BRIDGE else Bridge
        self.bridge = bridge(config, self.text.width) if self.text is not None else None

    def set_checkpointing(self, enabled):
        self.body.recompute = enabled
        if self.vae:
            self.vae.recompute = enabled
        if self.text and isinstance(self.text.encoder, ByteTransformer):
            self.text.encoder.recompute = enabled

    def condition(self, captions, device):
        return self.text(captions, device) if self.text else None

    def forward(self, noisy, t, condition):
        context = self.time(fourier(t.float()*1000, self.config["hidden"]))
        spatial = None
        if self.bridge is not None and condition is not None:
            if isinstance(self.bridge, TokenBridge):
                return self.body(noisy, context, cross=(self.bridge, *condition))
            delta, spatial = self.bridge(context, *condition)
            context = context + delta
        return self.body(noisy, context, spatial)
