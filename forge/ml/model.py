"""Causal decoder with tied/untied logits, optional GQA, LoRA and a generation KV cache."""
import math

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from .config import head_size, projection_bias, projections
from .nf4 import linear as nf4_linear


CPU_SCORE_LIMIT = 8 << 20


class Linear(nn.Linear):
    """The frozen weight keeps its original key when an adapter is attached."""

    def add_adapter(self, settings):
        rank = settings["rank"]
        self.scale = settings["alpha"] / rank
        self.lora_dropout = settings["lora_dropout"]
        self.lora_a = nn.Parameter(self.weight.new_empty((rank, self.in_features)))
        self.lora_b = nn.Parameter(self.weight.new_zeros((self.out_features, rank)))
        nn.init.kaiming_uniform_(self.lora_a, a=math.sqrt(5))
        self.enabled = True

    def forward(self, x):
        y = nf4_linear(self, x) if self.weight is None else super().forward(x)
        if getattr(self, "enabled", False):
            u = F.dropout(x, self.lora_dropout, self.training)
            y = y + F.linear(F.linear(u, self.lora_a), self.lora_b) * self.scale
        return y

    @torch.no_grad()
    def merge(self):
        if self.weight is None:
            raise ValueError("Для объединения NF4 загрузите сохранённую копию контрольной точки.")
        if hasattr(self, "lora_a"):
            self.weight.addmm_(self.lora_b, self.lora_a, alpha=self.scale)
            del self.lora_a, self.lora_b
            self.enabled = False


def _norm(c):
    cls = nn.RMSNorm if c["norm"] == "rmsnorm" else nn.LayerNorm
    return cls(c["width"], eps=c["norm_eps"])


def _rotate(x, cos, sin):
    a, b = x.chunk(2, dim=-1)
    return torch.cat((a * cos - b * sin, a * sin + b * cos), dim=-1)


class Block(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.norm1 = _norm(c)
        self.norm2 = _norm(c)
        self.dim = head_size(c)
        self.window = c["window"]
        self.activation = c["activation"]
        if c["family"] == "qwen3":
            self.q_norm = nn.RMSNorm(self.dim, eps=c["norm_eps"])
            self.k_norm = nn.RMSNorm(self.dim, eps=c["norm_eps"])
        self.dropout = c["dropout"]
        for key, (source, target) in projections(c).items():
            setattr(self, key, Linear(source, target, bias=projection_bias(c, key)))

    def _causal_mask(self, first, end, left, device):
        query = torch.arange(first, end, device=device)[:, None]
        key = torch.arange(left, end, device=device)
        mask = key <= query
        if self.window:
            mask &= key > query - self.window
        return mask

    def _attention(self, q, k, v):
        drop = self.dropout if self.training else 0.0
        gqa = q.size(1) != k.size(1)
        if q.size(2) == 1:
            # The cached one-token query attends the whole prefix, not just key 0.
            return F.scaled_dot_product_attention(q, k[:, :, -self.window:], v[:, :, -self.window:],
                                                  enable_gqa=gqa, dropout_p=drop)
        # The SDPA math fallback may allocate a dense B x H x S x S score tensor.
        # During inference limit the query rows live at once, retaining the full
        # causal prefix for each query. Autograd saves all rows during training.
        chunk = q.size(2)
        if not torch.is_grad_enabled():
            row_size = q.size(0) * q.size(1) * k.size(2)
            chunk = min(chunk, max(1, CPU_SCORE_LIMIT // row_size))
        sliding = self.window and self.window < q.size(2)
        if not sliding and chunk == q.size(2):
            return F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=gqa, dropout_p=drop)
        chunk = min(chunk, 512)
        chunks = []
        for i, part in enumerate(q.split(chunk, dim=2)):
            first, end = i * chunk, i * chunk + part.size(2)
            left = max(0, first - self.window + 1) if sliding else 0
            mask = self._causal_mask(first, end, left, q.device)
            chunks.append(F.scaled_dot_product_attention(part, k[:, :, left:end], v[:, :, left:end],
                                                        attn_mask=mask, enable_gqa=gqa, dropout_p=drop))
        return torch.cat(chunks, dim=2)

    def forward(self, x, rope=None, *, cache=None, trace=None):
        batch, size, _ = x.shape
        u = self.norm1(x)
        q, k, v = (layer(u).view(batch, size, -1, self.dim).transpose(1, 2)
                   for layer in (self.q, self.k, self.v))
        if hasattr(self, "q_norm"):
            q, k = self.q_norm(q), self.k_norm(k)
        if rope is not None:
            cos, sin = (part.to(q.dtype) for part in rope)
            q, k = _rotate(q, cos, sin), _rotate(k, cos, sin)
        if cache is not None:
            if cache:
                k, v = torch.cat((cache[0], k), 2), torch.cat((cache[1], v), 2)
            cache[:] = [k, v]
        if trace is not None:
            # Visualize a bounded window while retaining the true input distribution.
            scores = q[0, 0, -64:].float() @ k[0, 0].float().T / math.sqrt(self.dim)
            end = k.size(2)
            mask = self._causal_mask(end - scores.size(0), end, 0, q.device)
            attention = scores.masked_fill_(~mask, -math.inf).softmax(dim=-1)
            trace["attention"] = attention[:, -64:].tolist()
            trace["prefix_mass"] = attention[:, :-64].sum(dim=-1).tolist()
            del scores, mask, attention

        attn = self._attention(q, k, v)
        y = self.out(attn.transpose(1, 2).reshape(batch, size, -1))
        x = x + F.dropout(y, self.dropout, self.training)
        v = self.norm2(x)
        hidden = self.up(v)
        if hasattr(self, "gate"):
            gate = self.gate(v)
            hidden = hidden * (F.silu(gate) if self.activation == "swiglu" else F.gelu(gate, approximate="tanh"))
        else:
            hidden = F.gelu(hidden, approximate="tanh")
        return x + F.dropout(self.down(hidden), self.dropout, self.training)


class Decoder(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = c = config
        vocabulary = c["vocab_size"] + c["vocab_padding"]
        self.embed = nn.Embedding(vocabulary, c["width"])
        if c["position"] == "learned":
            self.position = nn.Parameter(torch.empty(c["context"], c["width"]))
        else:
            dim = head_size(c)
            freq = c["rope_theta"] ** (-torch.arange(0, dim, 2).float() / dim)
            phase = torch.outer(torch.arange(c["context"]), freq)
            self.register_buffer("cos", phase.cos(), persistent=False)
            self.register_buffer("sin", phase.sin(), persistent=False)
        self.layers = nn.ModuleList(Block(c) for _ in range(c["layers"]))
        self.norm = _norm(c)
        if not c["tie_weights"]:
            self.head = nn.Linear(c["width"], vocabulary, bias=False)
        self.gradient_checkpointing = False
        self.adapter = None
        for name, p in self.named_parameters():
            if p.ndim == 2:
                scale = math.sqrt(2 * c["layers"]) if name.endswith(("out.weight", "down.weight")) else 1
                nn.init.normal_(p, std=c["init_std"] / scale)
            elif name.endswith(".bias"):
                nn.init.zeros_(p)

    def add_adapter(self, settings):
        if self.adapter:
            raise ValueError("Перед обучением нового адаптера объедините предыдущий с копией модели.")
        self.requires_grad_(False)
        self.adapter = {k: settings[k] for k in ("rank", "alpha", "lora_dropout", "targets", "train_layers")}
        for i, block in enumerate(self.layers, start=1):
            if settings["train_layers"] and i not in settings["train_layers"]:
                continue
            for key in settings["targets"]:
                getattr(block, key).add_adapter(settings)

    def merge_adapter(self):
        for layer in self.modules():
            if isinstance(layer, Linear):
                layer.merge()
        self.adapter = None
        self.requires_grad_(True)

    def features(self, ids, *, last=False, cache=None, traces=None):
        size = ids.size(1)
        start = cache[0][0].size(2) if cache else 0
        if not size or start + size > self.config["context"]:
            raise ValueError("Последовательность пуста или превышает размер контекста.")
        if start and size != 1:
            raise ValueError("После заполнения кеша можно добавлять по одному токену.")
        x = self.embed(ids)
        if self.config["family"] == "gemma":
            x = x * math.sqrt(self.config["width"])
        rope = None
        if hasattr(self, "position"):
            x = x + self.position[start:start + size]
        else:
            rope = self.cos[start:start + size], self.sin[start:start + size]
        for index, layer in enumerate(self.layers):
            if self.gradient_checkpointing and self.training:
                x = checkpoint(layer, x, rope, use_reentrant=False)
                continue
            if cache is not None and len(cache) <= index:
                cache.append([])
            trace = {} if traces is not None else None
            x = layer(x, rope, cache=cache[index] if cache is not None else None, trace=trace)
            if traces is not None:
                trace.update(layer=index + 1, head=0, mean=x.float().mean().item(),
                             rms=x.float().square().mean().sqrt().item(),
                             activation=x[0, -1, :64].float().tolist())
                traces.append(trace)
        return self.norm(x[:, -1] if last else x)

    def project(self, features):
        return F.linear(features, self.embed.weight if self.config["tie_weights"] else self.head.weight)

    def forward(self, ids, targets=None, *, last=False, cache=None, traces=None):
        logits = self.project(self.features(ids, last=last, cache=cache, traces=traces))
        if targets is None:
            return logits
        return F.cross_entropy(logits.flatten(0, 1), targets.flatten())


def load_myai_state(net, weights):
    """Map packed QKV and the sequential FFN without executing any MyAI code."""
    state = {"embed.weight": weights["embed.weight"], "position": weights["position"]}
    for i in range(12):
        prefix = f"layers.{i}."
        q, k, v = weights[prefix + "qkv.weight"].chunk(3)
        for key, value in zip(("q", "k", "v"), (q, k, v)):
            state[prefix + key + ".weight"] = value
        for old, new in (("norm", "norm1"), ("ff.0", "norm2")):
            for suffix in (".weight", ".bias"):
                state[prefix + new + suffix] = weights[prefix + old + suffix]
        for old, new in (("out", "out"), ("ff.1", "up"), ("ff.3", "down")):
            state[prefix + new + ".weight"] = weights[prefix + old + ".weight"]
    for suffix in (".weight", ".bias"):
        state["norm" + suffix] = weights["layers.12" + suffix]
    if len(weights) != len(state) - 24:
        raise ValueError("Состав весов MyAI отличается от поддерживаемой архитектуры.")
    net.load_state_dict(state, strict=True)
