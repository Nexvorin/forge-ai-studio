"""Local autoregressive sampling, with reproducible prompts and optional layer diagnostics."""
import time
from contextlib import contextmanager

import torch

from .checkpoints import describe
from .config import _defaults, _ranges, head_size, validate_device
from .model import CPU_SCORE_LIMIT, Linear
from .runtime import check_vram, device_for, peak_vram, require_ram
from .storage import load_bundle


OPTIONS = {
    "device": "cpu", "temperature": 0.7, "top_p": 0.95, "top_k": 40, "min_p": 0.0,
    "repetition_penalty": 1.1, "max_tokens": 64, "seed": 42, "chat": True, "stop": [],
    "adapter": True, "threads": 2, "system": "", "context": 0, "prefix_ids": [],
}


def _options(values):
    o = _defaults(values, OPTIONS)
    validate_device(o["device"])
    _ranges(o, {"top_k": (0, 1_048_576), "max_tokens": (1, 32768), "seed": (0, 2**53 - 1),
                "threads": (1, 256), "context": (0, 131072)})
    _ranges(o, {"temperature": (0, 10), "top_p": (1e-6, 1), "min_p": (0, 1),
                "repetition_penalty": (0.1, 10)}, (int, float))
    if type(o["chat"]) is not bool or type(o["adapter"]) is not bool:
        raise ValueError("Параметры режима диалога и адаптера должны быть логическими.")
    if not isinstance(o["system"], str) or len(o["system"]) > 65536:
        raise ValueError("Системный запрос должен быть текстом до 65 536 символов.")
    prefix = o["prefix_ids"]
    if (not isinstance(prefix, list) or len(prefix) > 32768
            or any(type(i) is not int or i < 0 for i in prefix)):
        raise ValueError("Для продолжения укажите список до 32 768 целых идентификаторов токенов.")
    stop = o["stop"]
    if (not isinstance(stop, list) or len(stop) > 32
            or any(not isinstance(s, str) or not 1 <= len(s) <= 512 for s in stop)):
        raise ValueError("Укажите до 32 непустых стоп-строк по 512 символов.")
    return o


def prompt_ids(codec, prompt, options, context):
    messages = [{"role": "user", "content": prompt}] if isinstance(prompt, str) else prompt
    if not isinstance(messages, list) or not 1 <= len(messages) <= 4096:
        raise ValueError("Введите запрос или список сообщений.")
    if options["system"] and (not isinstance(messages[0], dict) or messages[0].get("role") != "system"):
        messages = [{"role": "system", "content": options["system"]}, *messages]
    ids, chars = [], 0
    for message in messages:
        if not isinstance(message, dict) or message.get("role") not in ("system", "user", "assistant"):
            raise ValueError("У сообщения отсутствует корректная роль.")
        text = message.get("content")
        if not isinstance(text, str) or not text.strip():
            raise ValueError("Пустое сообщение. Укажите текст для генерации.")
        chars += len(text)
        if chars > 1_000_000:
            raise ValueError("Длинная история. Создайте новую ветку или сократите вложенные материалы.")
    if options["chat"]:
        final_role = messages[-1]["role"]
        ids, _ = codec.encode_chat(messages, add_generation_prompt=final_role == "user")
        if final_role == "assistant" and ids and ids[-1] == codec.eos_id:
            ids.pop()  # Continue the assistant's unfinished response.
    else:
        for idx, message in enumerate(messages):
            if idx:
                ids.append(codec.text_eos_id)
            ids.extend(codec.encode(message["content"]))
    if not ids:
        raise ValueError("Не удалось выделить токены запроса.")
    limit = max(context // 2, context - options["max_tokens"])
    if len(ids) >= context:
        return ids[-limit:], len(ids) - limit
    return ids, 0


def distribution(logits, generated, options):
    """Return conditional probabilities in vocabulary order after decoding constraints."""
    scores = logits.float().clone()
    if generated and options["repetition_penalty"] != 1:
        ids = list(set(generated[-64:]))
        selected = scores[ids]
        penalty = options["repetition_penalty"]
        scores[ids] = torch.where(selected < 0, selected * penalty, selected / penalty)
    if not torch.isfinite(scores).all():
        raise ValueError("Модель вернула NaN или Inf в логитах.")
    if options["temperature"] == 0:
        return torch.zeros_like(scores).scatter_(0, scores.argmax().view(1), 1.0)
    k = min(options["top_k"] or scores.numel(), scores.numel())
    values, indices = scores.topk(k)
    probs = ((values - values[0]) / options["temperature"]).softmax(dim=-1)
    excluded = (probs.cumsum(dim=-1) - probs >= options["top_p"]) | (probs < probs[0] * options["min_p"])
    probs.masked_fill_(excluded, 0)
    return torch.zeros_like(scores).scatter_(0, indices, probs / probs.sum())


def _top(logits, probs, codec):
    raw = logits.float().softmax(dim=-1)
    count = min(10, logits.numel())
    # A repetition penalty can promote a token outside the original top ten.
    # Fill any remaining places with the highest-scoring excluded tokens.
    values, ranked = probs.topk(count)
    excluded = logits.masked_fill(probs > 0, -torch.inf).topk(count).indices
    order = torch.cat((ranked[values > 0], excluded))[:count]
    return [dict(id=i, piece=codec.display_piece(i), probability=p, raw_probability=r)
            for i, p, r in zip(order.tolist(), probs[order].tolist(), raw[order].tolist())]


def check_decode_memory(net, inputs, new_tokens=0, *, traces=False):
    """Estimate temporary allocations after the model weights are already resident."""
    c, device = net.config, net.embed.weight.device
    head = head_size(c)
    activations = 4 * inputs * (8 * c["width"] + 4 * c["ffn"] + 4 * c["heads"] * head)
    cache = 8 * (inputs + new_tokens) * c["kv_heads"] * head * (c["layers"] + 1) if new_tokens else 0
    scores = max(inputs * c["heads"], min(CPU_SCORE_LIMIT, inputs * inputs * c["heads"])) * 8
    diagnostics = 12 * min(64, inputs) * inputs if traces else 0
    amount = activations + cache + scores + diagnostics + 32 * (c["vocab_size"] + c["vocab_padding"])
    if device.type == "cpu":
        require_ram(amount)
    else:
        check_vram(device, amount)
    return amount


@contextmanager
def _memory_errors():
    try:
        yield
    except torch.cuda.OutOfMemoryError as exc:
        raise ValueError("Недостаточно видеопамяти для генерации. Уменьшите контекст или выберите CPU.") from exc
    except MemoryError as exc:
        raise ValueError("Недостаточно оперативной памяти для генерации.") from exc


@_memory_errors()
@torch.inference_mode()
def sample(net, codec, prompt, options, emit=None, control=None, *, diagnose=False):
    started = time.perf_counter()
    o = _options(options)
    context = net.config["context"]
    if o["context"]:
        if not 2 <= o["context"] <= context:
            raise ValueError(f"Доступный размер контекста — от 2 до {context} токенов.")
        context = o["context"]
    ids, truncated = prompt_ids(codec, prompt, o, context)
    device = net.embed.weight.device
    generator = torch.Generator(device=device)
    generated, cache, top = o["prefix_ids"].copy(), [], []
    stop_ids = {codec.eos_id, codec.text_eos_id, codec.im_start_id, codec.user_id, codec.bot_id}
    if any(i >= codec.vocab_size or i in stop_ids for i in generated):
        raise ValueError("В продолжении есть неизвестный токен или маркер конца ответа.")
    previous = len(generated)
    ids.extend(generated)
    if len(ids) > context or not diagnose and len(ids) == context:
        raise ValueError("Запрос с продолжением исчерпал контекст. Сократите запрос или начните новый ответ.")
    text = codec.decode(generated) if previous else ""
    finish, ttft = "length", None
    traces = [] if diagnose else None
    x = torch.tensor([ids], dtype=torch.long, device=device)
    limit = 1 if diagnose else min(o["max_tokens"], context - len(ids), 32768 - previous)
    check_decode_memory(net, len(ids), 0 if diagnose else limit, traces=diagnose)
    for index in range(limit):
        if control and control() in ("pause", "stop"):
            finish = "stopped"
            break
        logits = net(x, last=True, cache=None if diagnose else cache, traces=traces)[0, :codec.vocab_size]
        probs = distribution(logits, generated, o)
        if index == 0:
            top = _top(logits, probs, codec)
        if diagnose:
            return {
                "probabilities": top, "layers": traces, "input_tokens": len(ids),
                "ids": ids[-64:], "pieces": [codec.display_piece(i) for i in ids[-64:]], "context": context,
                "hidden_tokens": max(0, len(ids) - 64),
                "truncated": truncated, "device": str(device),
            }
        # A per-position generator lets the laboratory continue from exact byte IDs
        # without replaying every earlier sampling operation or storing mutable RNG state.
        generator.manual_seed(o["seed"] + len(generated))
        x = torch.multinomial(probs, 1, generator=generator).view(1, 1)
        token = x.item()
        if ttft is None:
            ttft = 1000 * (time.perf_counter() - started)
        if token in stop_ids:
            finish = "eos"
            break
        generated.append(token)
        text = codec.decode(generated)
        stops = [text.find(s) for s in o["stop"] if s in text]
        if stops:
            text = text[:min(stops)]
            finish = "stop"
        if emit:
            emit(dict(type="token", text=text, token_id=token, output_tokens=len(generated) - previous))
        if stops:
            break
    elapsed = time.perf_counter() - started
    count = len(generated) - previous
    return dict(text=text, input_tokens=len(ids), output_tokens=count, context=context,
                prefix_tokens=previous, output_ids=generated, tps=count / elapsed if count and elapsed > 0 else None,
                ttft_ms=ttft, elapsed=elapsed, peak_vram_bytes=peak_vram(device),
                device=str(device), finish_reason=finish, probabilities=top, truncated=truncated)


class Session:
    """One immutable model in memory. KV cache lives only for the current request."""
    @_memory_errors()
    def __init__(self, checkpoint, options=None):
        start = time.perf_counter()
        self.options = _options(options or {})
        device = device_for(self.options)
        if device.type == "cuda":
            info = describe(checkpoint)
            c = info["config"]
            rotary = c["context"] * head_size(c) * 4 if c["position"] == "rope" else 0
            check_vram(device, 4 * info["parameters"] + rotary + (128 << 20))
        self.net, self.codec, self.manifest = load_bundle(checkpoint)
        if device.type == "cuda":
            buffers = sum(t.nbytes for t in self.net.buffers())
            check_vram(device, 4 * self.manifest["parameters"] + buffers + (128 << 20))
        if not self.options["adapter"] and self.net.adapter:
            for layer in self.net.modules():
                if isinstance(layer, Linear):
                    layer.enabled = False
        self.net.eval().to(device)
        self.load_seconds = time.perf_counter() - start

    def _settings(self, options):
        merged = {**self.options, **(options or {})}
        if any(merged[k] != self.options[k] for k in ("device", "threads", "adapter")):
            raise ValueError("Для смены устройства, потоков или адаптера откройте новый сеанс модели.")
        return merged

    def generate(self, prompt, options=None, emit=None, control=None):
        return sample(self.net, self.codec, prompt, self._settings(options), emit, control)

    def diagnose(self, prompt, options=None):
        return sample(self.net, self.codec, prompt, self._settings(options), diagnose=True)


def generate(checkpoint, prompt, options, emit=None, control=None):
    session = Session(checkpoint, options)
    return {**session.generate(prompt, emit=emit, control=control), "load_seconds": session.load_seconds}


def diagnose(checkpoint, prompt, options=None):
    session = Session(checkpoint, options)
    return session.diagnose(prompt)
