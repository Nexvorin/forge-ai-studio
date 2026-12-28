"""Explicit pairwise preferences. The frozen reference is evaluated before student training."""
import hashlib
import math
import struct
import time

import numpy as np

from forge.data.common import checkpoint, progress

from .config import context_for
from .corpus import WholeSplit
from .distillation import (PROJECTION_LIMIT, budget, digest, frozen_model, inspect, model_id,
                           options, publish_cache, writer)


def _encoded_pairs(pairs, codec, length):
    if not isinstance(pairs, list) or not pairs:
        raise ValueError("Для DPO выберите подтверждённые пары ответов из обучающей части.")
    seen_ids, seen_pairs = set(), set()
    for item in pairs:
        if (not isinstance(item, dict) or item.get("approved") is not True
                or item.get("split", "train") != "train"):
            raise ValueError("Для DPO допустимы только явно подтверждённые пары из train.")
        key = item.get("id")
        if type(key) not in (int, str) or not str(key).strip() or len(str(key)) > 256 or str(key) in seen_ids:
            raise ValueError("У каждой подтверждённой пары должен быть уникальный идентификатор.")
        seen_ids.add(str(key))
        messages = item.get("messages")
        if not isinstance(messages, list) or not 1 <= len(messages) <= 4095:
            raise ValueError("Нужен общий диалог перед двумя ответами.")
        expected = "user"
        for index, turn in enumerate(messages):
            if (not isinstance(turn, dict) or not isinstance(turn.get("content"), str)
                    or not turn["content"].strip() or len(turn["content"]) > 1_000_000):
                raise ValueError("В диалоге DPO отсутствует текст сообщения.")
            if index == 0 and turn.get("role") == "system":
                continue
            if turn.get("role") != expected:
                raise ValueError("В диалоге DPO должны чередоваться пользователь и ассистент.")
            expected = "assistant" if expected == "user" else "user"
        if messages[-1]["role"] != "user":
            raise ValueError("Последнее общее сообщение должно принадлежать пользователю.")
        prefix, _ = codec.encode_chat(messages, add_generation_prompt=True)
        variants = []
        for name in ("chosen", "rejected"):
            text = item.get(name)
            if not isinstance(text, str) or not text.strip() or len(text) > 1_000_000:
                raise ValueError("Для DPO нужны непустые выбранный и отклонённый ответы.")
            ids, _ = codec.encode_chat([*messages, {"role": "assistant", "content": text}])
            if ids[:len(prefix)] != prefix or len(ids) <= len(prefix) + 1 or ids[-1] != codec.eos_id:
                raise ValueError("Не удалось выровнять общий префикс ответов DPO.")
            variants.append(ids)
        chosen, rejected = variants
        if chosen == rejected or item["chosen"].strip() == item["rejected"].strip():
            raise ValueError("После токенизации выбранный и отклонённый ответы совпадают.")
        pair = tuple(sorted((digest(chosen), digest(rejected))))
        if pair in seen_pairs:
            raise ValueError("Найдена повторная или противоречивая пара предпочтений.")
        seen_pairs.add(pair)
        if max(len(chosen), len(rejected)) <= length:
            yield key, len(prefix), chosen, rejected


def _plan(student, pairs, settings):
    manifest, codec = inspect(student)
    config = manifest["config"]
    length = context_for(config, settings)
    if not 2 <= length <= config["context"]:
        raise ValueError("Выберите длину последовательности в пределах контекста ученика.")
    count = tokens = supervised = 0
    identity = hashlib.sha256()
    for key, prefix, chosen, rejected in _encoded_pairs(pairs, codec, length):
        count += 1
        tokens += len(chosen) + len(rejected)
        supervised += len(chosen) + len(rejected) - 2 * prefix
        identity.update(digest((key, prefix, chosen, rejected)).encode("ascii"))
    plan = dict(method="dpo", teacher_hash=model_id(manifest), student_hash=model_id(manifest),
                tokenizer_hash=codec.fingerprint, vocab_size=codec.vocab_size, sequence_length=length,
                k=None, temperature=None, pairs_hash=identity.hexdigest(), documents=count,
                excluded=len(pairs) - count, supervised_tokens=supervised, tokens=tokens)
    plan = budget(plan, settings, manifest)
    if not count:
        plan.update(compatible=False, reason="Ни одна из подтверждённых пар не помещается в выбранное окно.")
    return plan, codec


def estimate_dpo(student, pairs, settings=None):
    return _plan(student, pairs, options(settings, pairs=True))[0]


def _reference(net, ids, prefix, vocab, control):
    import torch

    device = net.embed.weight.device
    values = torch.tensor(ids, device=device)
    features = net.features(values[:-1].unsqueeze(0))[0, prefix - 1:]
    targets = values[prefix:]
    total, start = 0.0, 0
    for part in features.split(max(1, PROJECTION_LIMIT // vocab)):
        checkpoint(control)
        logits = net.project(part)[:, :vocab].float()
        scores = logits.log_softmax(-1).gather(1, targets[start:start + len(part), None])
        total += scores.double().sum().item()
        start += len(part)
    if not math.isfinite(total):
        raise ValueError("Исходная модель вернула некорректную вероятность ответа DPO.")
    return total


def _write_reference(folder, plan, net, codec, pairs, emit, control):
    import torch

    from .inference import check_decode_memory

    length = plan["sequence_length"]
    check_decode_memory(net, length)
    cursor = 0
    identity = hashlib.sha256()
    with (torch.inference_mode(), (folder / "pairs.bin").open("xb") as table,
          (folder / "tokens.bin").open("xb") as tokens, (folder / "reference.bin").open("xb") as refs):
        for done, (key, prefix, chosen, rejected) in enumerate(_encoded_pairs(pairs, codec, length), 1):
            checkpoint(control)
            identity.update(digest((key, prefix, chosen, rejected)).encode("ascii"))
            scores = [_reference(net, ids, prefix, codec.vocab_size, control) for ids in (chosen, rejected)]
            refs.write(struct.pack("<dd", *scores))
            middle = cursor + len(chosen)
            end = middle + len(rejected)
            table.write(struct.pack("<QQQQ", cursor, middle, end, prefix))
            tokens.write(np.asarray(chosen + rejected, dtype="<u4").tobytes())
            cursor = end
            progress(emit, "Оценка подтверждённых пар исходной моделью", done, plan["documents"])
    if identity.hexdigest() != plan["pairs_hash"]:
        raise ValueError("Список пар изменился во время подготовки DPO.")


def prepare_dpo(cache_dir, student, pairs, settings=None, emit=None, control=None):
    started = time.perf_counter()
    settings = options(settings, pairs=True)
    checkpoint(control)
    plan, codec = _plan(student, pairs, settings)
    with writer(cache_dir, plan, settings, emit, control) as folder:
        net = frozen_model(student, plan, settings)
        _write_reference(folder, plan, net, codec, pairs, emit, control)
        del net
        result = publish_cache(folder, plan, control)
    return dict(**result, path=str(cache_dir), verified=True, elapsed=time.perf_counter() - started)


def _prompt_key(tokens):
    return hashlib.sha256(tokens.tobytes()).digest()


def _check_splits(source, codec, prompts, lengths, control):
    """Use only training prompts. Reject even one overlapping held-out prefix."""
    pending = prompts.copy()
    max_length = max(lengths)
    for _, training in source.splits["train"]:
        for name in ("train", "val", "test"):
            if not training.meta.get(name + "_answers"):
                continue
            split = training if name == "train" else WholeSplit(
                training.folder, name, training.meta, source.context, codec, 0)
            first = 0
            for n, limit in enumerate(split.ends):
                if n % 512 == 0:
                    checkpoint(control)
                end = int(limit)
                mask = split.mask[first:min(end, first + max_length + 1)]
                starts = np.flatnonzero((mask[:-1] == 0) & (mask[1:] == 1)) + 1
                for cut in starts:
                    if cut not in lengths:
                        continue
                    key = _prompt_key(split.tokens[first:first + cut])
                    if name == "train":
                        pending.discard(key)
                    elif key in prompts:
                        raise ValueError("Запрос пары DPO встречается в проверочной или тестовой части.")
                first = end
    if pending:
        raise ValueError("В train не найден исходный запрос одной из подтверждённых пар DPO.")


class PairSampler:
    def __init__(self, folder, meta, source, codec, control):
        self.validation = source
        self.context = source.context
        self.documents = n = meta["documents"]
        self.tokens = meta["tokens"]
        self.eos = codec.eos_id
        self.table = np.memmap(folder / "pairs.bin", mode="r", dtype="<u8", shape=(n, 4))
        self.ids = np.memmap(folder / "tokens.bin", mode="r", dtype="<u4", shape=(self.tokens,))
        prompts, lengths = set(), set()
        last, supervised = 0, 0
        for index, row in enumerate(self.table):
            if index % 512 == 0:
                checkpoint(control)
            a, b, c, prefix = map(int, row)
            if (a != last or not 0 < prefix < min(b - a, c - b) - 1 or c > self.tokens
                    or max(b - a, c - b) > self.context or self.ids[a:c].max() >= codec.vocab_size
                    or self.ids[b - 1] != self.eos or self.ids[c - 1] != self.eos
                    or not np.array_equal(self.ids[a:a + prefix], self.ids[b:b + prefix])
                    or np.array_equal(self.ids[a:b], self.ids[b:c])):
                raise ValueError("Нарушены границы или общая часть ответов DPO.")
            prompts.add(_prompt_key(self.ids[a:a + prefix]))
            lengths.add(prefix)
            supervised += c - a - 2 * prefix
            last = c
        if last != self.tokens or supervised != meta["supervised_tokens"]:
            raise ValueError("Размер коллекции DPO не совпадает с индексом.")
        _check_splits(source, codec, prompts, lengths, control)
        self.whole = True
        self.splits = {"val": source.splits["val"]}
        self.excluded = {"train": meta["excluded"], "val": source.excluded["val"]}
        self.sources = [dict(id="dpo", weight=1, dataset_hash=meta["pairs_hash"], train=self.tokens,
                             train_answers=supervised, sha256=meta["files"], validation_sources=source.sources)]
        self.positions, self.draws = [0], [0]
        self.selection = None
        self.rng = source.rng
        self.shift = int(self.rng.integers(n))
        stride = int(self.rng.integers(n)) or 1
        self.stride = stride if math.gcd(stride, n) == 1 else 1

    def batch(self, size, device, val_rng=None):
        import torch

        if val_rng is not None:
            return self.validation.batch(size, device, val_rng)
        x = np.full((2 * size, self.context), self.eos, dtype=np.int64)
        y = np.full_like(x, -100)
        slots = (np.arange(size) + self.draws[0] % self.documents) % self.documents
        self.selection = (slots * self.stride + self.shift) % self.documents
        for i, row in enumerate(self.table[self.selection]):
            start, middle, end, prefix = map(int, row)
            for j, tokens in enumerate((self.ids[start:middle], self.ids[middle:end])):
                width = len(tokens) - 1
                x[2 * i + j, :width] = tokens[:-1]
                y[2 * i + j, prefix - 1:width] = tokens[prefix:]
                self.positions[0] += width
        self.draws[0] += size
        return torch.from_numpy(x).to(device), torch.from_numpy(y).to(device), int(np.count_nonzero(y != -100))


def dpo_loss(policy, reference, beta):
    from torch.nn import functional as F

    rewards = beta * (policy - reference.detach())
    margin = rewards[:, 0] - rewards[:, 1]
    loss = -F.logsigmoid(margin.float()).mean()
    return loss, dict(preference_accuracy=(margin > 0).float().mean(), reward_margin=margin.detach().mean(),
                      chosen_logp=policy[:, 0].detach().mean(), rejected_logp=policy[:, 1].detach().mean())


class Preferences:
    def __init__(self, folder, meta, data, codec, control):
        self.meta = meta
        self.data = PairSampler(folder, meta, data, codec, control)
        self.reference = np.memmap(folder / "reference.bin", mode="r", dtype="<f8",
                                   shape=(self.data.documents, 2))
        if not np.isfinite(self.reference).all() or np.any(self.reference > 0):
            raise ValueError("Кэш DPO содержит недопустимые логарифмы вероятностей.")

    def loss(self, net, x, y, settings):
        import torch

        active = y != -100
        hidden = net.features(x)[active]
        logits = net.project(hidden)[:, :self.meta["vocab_size"]].float()
        selected = logits.log_softmax(dim=-1).gather(1, y[active][:, None]).flatten()
        scores = torch.zeros_like(y, dtype=torch.float32).masked_scatter(active, selected)
        policy = scores.sum(dim=1, dtype=torch.float64).reshape(-1, 2)
        reference = torch.from_numpy(self.reference[self.data.selection]).to(x.device)
        return dpo_loss(policy, reference, settings["dpo_beta"])
