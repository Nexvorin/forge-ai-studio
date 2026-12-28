"""Small denoisers and explicit low-rank updates. Imported only in the worker."""
import hashlib
import math
import re
import unicodedata

import numpy as np
import torch
from PIL import Image, ImageOps
from torch import nn
from torch.nn import functional as F

from .settings import DDPM, FEATURES
from .designer import CUSTOM


def features(caption):
    """Fixed feature hashing also handles new words when fine-tuning a frozen base."""
    vector = torch.zeros(FEATURES)
    words = re.findall(r"\w+", unicodedata.normalize("NFKC", caption).casefold())[:128]
    for word in set(words):
        value = hashlib.blake2s(word.encode("utf-8"), digest_size=4).digest()
        vector[int.from_bytes(value, "little") % FEATURES] = 1
    return F.normalize(vector, dim=0)


class Projection(nn.Linear):
    """nn.Linear shape and keys are unchanged until an adapter is explicitly attached."""
    def adapt(self, rank):
        self.down = nn.Parameter(torch.empty(rank, self.in_features, device=self.weight.device))
        self.up = nn.Parameter(torch.zeros(self.out_features, rank, device=self.weight.device))
        nn.init.kaiming_uniform_(self.down, a=math.sqrt(5))
        self.strength = 1.0

    def forward(self, x):
        out = super().forward(x)
        if hasattr(self, "down") and self.strength:
            out = out + F.linear(F.linear(x, self.down), self.up) * self.strength
        return out


class PixelDiffusion(nn.Module):
    """Predict clean RGB samples from a noisy canvas, caption and continuous time."""
    def __init__(self, config):
        super().__init__()
        pixels = config["width"] * config["height"] * 3
        d = config["hidden"]
        self.image = Projection(pixels // 16, d)
        self.text = Projection(FEATURES, d)
        self.time = Projection(16, d)
        self.norm1, self.norm2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.hidden = Projection(d, d)
        self.out = Projection(d, pixels)
        nn.init.normal_(self.text.weight, std=0.16)
        nn.init.normal_(self.image.weight, std=0.12 / math.sqrt(pixels / 16))
        nn.init.normal_(self.time.weight, std=0.028)
        nn.init.normal_(self.out.weight, std=0.008)
        self.register_buffer("frequencies", torch.arange(1, 9) * math.pi, persistent=False)

    def forward(self, sample, step, conditioning):
        t = ((step.float() + 1) / 1000).reshape(-1, 1)
        angle = self.frequencies * t
        context = self.text(conditioning) * 2.5
        canvas = self.image(F.avg_pool2d(sample, 4).flatten(1))
        z = (1 - 0.6 * t) * canvas + context + self.time(torch.cat([angle.sin(), angle.cos()], dim=1))
        z = self.norm1(z)
        z = self.norm2(z + self.hidden(F.silu(z)) + context)
        clean = self.out(F.silu(z)).reshape_as(sample)
        # Near zero noise preserve detail instead of reconstructing it through the bottleneck.
        skip = (1 - t).pow(4).reshape(-1, 1, 1, 1) * 0.55
        return (1 - skip) * clean + skip * sample


def network(config, rank=0, *, source=None):
    if config["architecture"] in CUSTOM:
        from .architecture import Generator
        net = Generator(config, source)
    elif config["architecture"] == DDPM:
        from .unet import UNet
        net = UNet(config)
    else:
        net = PixelDiffusion(config)
    if rank:
        net.requires_grad_(False)
        for layer in net.modules():
            if isinstance(layer, Projection):
                layer.adapt(rank)
    return net


def set_strength(model, strength):
    for layer in model.modules():
        if isinstance(layer, Projection) and hasattr(layer, "down"):
            layer.strength = strength


def is_adapter(name):
    return name.endswith((".down", ".up"))


@torch.no_grad()
def weights(model, *, adapter=False, merge=False):
    state = model.state_dict()
    for name in sorted(state):
        if is_adapter(name) != adapter:
            continue
        value = state[name].detach().cpu().contiguous()
        if merge and name.endswith(".weight"):
            layer = model.get_submodule(name.removesuffix(".weight"))
            if isinstance(layer, Projection) and hasattr(layer, "down"):
                value = value + (layer.up.cpu() @ layer.down.cpu()) * layer.strength
        yield name, value.contiguous()


def schedule(config, device):
    if config["architecture"] == DDPM or config["architecture"] in CUSTOM:
        beta = torch.linspace(0.0001, 0.02, 1000, dtype=torch.float64)
        alpha = (1 - beta).cumprod(0)
    else:
        t = torch.arange(1, 1001, dtype=torch.float64) / 1000
        alpha = torch.cos(t * math.pi / 2).square().clamp_min(1e-5)
    return alpha.float().to(device)


def image_tensor(image, config):
    fit = ImageOps.fit(image, (config["width"], config["height"]), method=Image.Resampling.LANCZOS)
    return torch.from_numpy(np.array(fit, dtype=np.uint8)).permute(2, 0, 1).float().div_(127.5).sub_(1)


def tensor_image(latent, width, height):
    array = latent[0].detach().float().cpu().permute(1, 2, 0)
    if not torch.isfinite(array).all():
        raise ValueError("Получены нечисловые пиксели. Уменьшите силу подсказки или проверьте веса.")
    pixels = (array.clamp(-1, 1).add(1).mul(127.5)).round().byte().numpy()
    return Image.fromarray(pixels).resize((width, height), Image.Resampling.BICUBIC)


@torch.inference_mode()
def sample(model, config, options, *, source=None, mask=None, on_step=None):
    """DDIM with eta=0 or generalized ancestral sampling with eta=1."""
    if config["architecture"] in CUSTOM:
        from .dynamics import draw
        current = draw(model, config, options, source, mask, on_step)
        return compose(current, options, source, mask)
    device = next(model.parameters()).device
    rng = torch.Generator(device=device).manual_seed(options["seed"])
    shape = (1, 3, config["height"], config["width"])
    noise = torch.randn(shape, generator=rng, device=device)
    alpha = schedule(config, device)
    ddpm = config["architecture"] == DDPM
    conditions = torch.stack([features(options["negative"]), features(options["prompt"])]).to(device)
    width, height = options["width"], options["height"]
    start = max(0, round(1000 * options["strength"]) - 1) if source is not None else 999
    total = min(start + 1, options["steps"])
    times = torch.linspace(start, 0, total).round().long().tolist() + [-1]
    current = noise
    if source is not None:
        original = image_tensor(source, config).unsqueeze(0).to(device)
        current = alpha[start].sqrt() * original + (1 - alpha[start]).sqrt() * noise
    if mask is not None:
        low_mask = mask.resize((config["width"], config["height"]), Image.Resampling.BOX)
        region = torch.from_numpy(np.array(low_mask)).to(device).float().div(255).view(1, 1, *shape[2:])
    for counter, (index, previous) in enumerate(zip(times, times[1:]), 1):
        a = alpha[index]
        b = alpha[previous] if previous >= 0 else alpha.new_ones(())
        indices = torch.full((1 if ddpm else 2,), index, device=device, dtype=torch.long)
        if ddpm:
            eps = model(current, indices, None)
            clean = ((current - (1 - a).sqrt() * eps) / a.sqrt()).clamp(-1, 1)
        else:
            uncond, cond = model(current.expand(2, -1, -1, -1), indices, conditions).chunk(2)
            clean = (uncond + options["guidance"] * (cond - uncond)).clamp(-1, 1)
            eps = (current - a.sqrt() * clean) / (1 - a).sqrt()
        variance = (1 - b) / (1 - a) * (1 - a / b) if options["algorithm"] == "ancestral" else 0
        current = b.sqrt() * clean + (1 - b - variance).clamp_min(0).sqrt() * eps
        if previous >= 0 and options["algorithm"] == "ancestral":
            current = current + variance.clamp_min(0).sqrt() * torch.randn(shape, generator=rng, device=device)
        if mask is not None:
            untouched = b.sqrt() * original + (1 - b).sqrt() * noise
            current = region * current + (1 - region) * untouched
        if on_step:
            on_step(counter, total)
    return compose(current, options, source, mask)


def compose(current, options, source, mask):
    result = tensor_image(current, options["width"], options["height"])
    if source is not None and options["strength"] < 1:
        # Direct clean-image prediction works on a small grid. Preserve fine input
        # detail at low denoising strengths before the exact mask composite.
        result = Image.blend(source, result, 1 - (1 - options["strength"]) ** 2)
    return Image.composite(result, source, mask) if mask is not None else result
