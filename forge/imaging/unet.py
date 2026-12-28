"""Static PyTorch implementation of the CIFAR-style unconditional DDPM denoiser."""
import math

import torch
from torch import nn
from torch.nn import functional as F

from .network import Projection


class TimeEmbedding(nn.Module):
    def __init__(self, base):
        super().__init__()
        self.linear_1 = Projection(base, base * 4)
        self.linear_2 = Projection(base * 4, base * 4)
        frequencies = torch.exp(torch.arange(base // 2).float() * (-math.log(10000) / (base // 2 - 1)))
        self.register_buffer("frequencies", frequencies, persistent=False)

    def forward(self, step):
        angle = step[:, None].float() * self.frequencies
        hidden = self.linear_1(torch.cat([angle.sin(), angle.cos()], dim=-1))
        return self.linear_2(F.silu(hidden))


class Residual(nn.Module):
    def __init__(self, inputs, outputs, time, groups):
        super().__init__()
        self.norm1 = nn.GroupNorm(groups, inputs, eps=1e-6)
        self.norm2 = nn.GroupNorm(groups, outputs, eps=1e-6)
        self.conv1 = nn.Conv2d(inputs, outputs, 3, padding=1)
        self.conv2 = nn.Conv2d(outputs, outputs, 3, padding=1)
        self.time_emb_proj = Projection(time, outputs)
        self.conv_shortcut = nn.Conv2d(inputs, outputs, 1) if inputs != outputs else nn.Identity()

    def forward(self, x, time_features):
        hidden = self.conv1(F.silu(self.norm1(x)))
        hidden = hidden + self.time_emb_proj(F.silu(time_features))[:, :, None, None]
        return self.conv_shortcut(x) + self.conv2(F.silu(self.norm2(hidden)))


class Attention(nn.Module):
    def __init__(self, width, groups):
        super().__init__()
        self.group_norm = nn.GroupNorm(groups, width, eps=1e-6)
        self.query = Projection(width, width)
        self.key = Projection(width, width)
        self.value = Projection(width, width)
        self.proj_attn = Projection(width, width)

    def forward(self, x):
        tokens = self.group_norm(x).flatten(2).transpose(1, 2)
        q, k, v = (projection(tokens).unsqueeze(1) for projection in (self.query, self.key, self.value))
        hidden = F.scaled_dot_product_attention(q, k, v)
        return x + self.proj_attn(hidden[:, 0]).transpose(1, 2).reshape_as(x)


class Resize(nn.Module):
    def __init__(self, width, up):
        super().__init__()
        self.up = up
        self.conv = nn.Conv2d(width, width, 3, stride=1 if up else 2, padding=1 if up else 0)

    def forward(self, x):
        return self.conv(F.interpolate(x, scale_factor=2, mode="nearest") if self.up else
                         F.pad(x, (0, 1, 0, 1)))


class Scale(nn.Module):
    def __init__(self, levels, outputs, time, groups, attention, resize=None):
        super().__init__()
        self.resnets = nn.ModuleList(Residual(dim, outputs, time, groups) for dim in levels)
        self.attentions = nn.ModuleList(Attention(outputs, groups) for _ in range(attention))
        self.downsamplers = nn.ModuleList([Resize(outputs, False)] if resize == "down" else [])
        self.upsamplers = nn.ModuleList([Resize(outputs, True)] if resize == "up" else [])

    def forward(self, x, time, skips=None, going_up=False):
        for i, block in enumerate(self.resnets):
            if going_up:
                x = torch.cat((x, skips.pop()), dim=1)
            x = block(x, time)
            if i < len(self.attentions):
                x = self.attentions[i](x)
            if skips is not None and not going_up:
                skips.append(x)
        for down in self.downsamplers:
            x = down(x)
            skips.append(x)
        for up in self.upsamplers:
            x = up(x)
        return x


class UNet(nn.Module):
    def __init__(self, config):
        super().__init__()
        c, groups = config["channels"], config["groups"]
        time = 4 * c
        width = [c, 2 * c, 2 * c, 2 * c]
        self.time_embedding = TimeEmbedding(c)
        self.conv_in = nn.Conv2d(3, c, 3, padding=1)
        self.down_blocks = nn.ModuleList()
        self.up_blocks = nn.ModuleList()
        current, skips = c, [c]
        for level, output in enumerate(width):
            self.down_blocks.append(Scale([current, output], output, time, groups, 2 if level == 1 else 0,
                                          "down" if level < 3 else None))
            skips.extend([output] * (3 if level < 3 else 2))
            current = output
        self.mid_block = Scale([current] * 2, current, time, groups, 1)
        for level in reversed(range(4)):
            output = width[level]
            levels = [current + skips.pop(), output + skips.pop(), output + skips.pop()]
            self.up_blocks.append(Scale(levels, output, time, groups, 3 if level == 1 else 0,
                                        "up" if level else None))
            current = output
        self.conv_norm_out = nn.GroupNorm(groups, c, eps=1e-6)
        self.conv_out = nn.Conv2d(c, 3, 3, padding=1)

    def forward(self, sample, step, conditioning=None):
        time = self.time_embedding(step)
        x = self.conv_in(sample)
        skips = [x]
        for block in self.down_blocks:
            x = block(x, time, skips)
        x = self.mid_block(x, time)
        for block in self.up_blocks:
            x = block(x, time, skips, True)
        return self.conv_out(F.silu(self.conv_norm_out(x)))
