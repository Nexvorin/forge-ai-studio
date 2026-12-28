"""Weighted, reproducible sampling from immutable memory-mapped token packs."""
import math

import numpy as np

from forge.data.common import local, sha256

from .checkpoints import read_json
from .config import context_for


BLOCK = 65536


class Split:
    def __init__(self, folder, name, meta, sft):
        self.folder, self.meta = folder, meta
        self.size = size = meta[name]
        self.vocab = meta["vocab_size"]
        for suffix, width in (("bin", 4), ("mask", 1)):
            key = f"{name}.{suffix}"
            path = local(folder / key)
            if not path.is_file() or path.stat().st_size != width * size:
                raise ValueError(f"Повреждён {key}. Повторите подготовку данных.")
            if sha256(path) != meta["sha256"].get(key):
                raise ValueError(f"Изменился {key}. Повторите подготовку данных.")
        self.tokens = np.memmap(folder / f"{name}.bin", mode="r", dtype="<u4")
        self.mask = None
        if sft:
            self.mask = np.memmap(folder / f"{name}.mask", mode="r", dtype=np.uint8)
            # Prefix sums over 64K blocks avoid an in-memory index of every answer token.
            counts = np.add.reduceat(self.mask, np.arange(0, size, BLOCK), dtype=np.int64)
            self.answers = counts.cumsum()
            if self.mask[0] != 0 or self.answers[-1] != meta[f"{name}_answers"] or self.mask.max() > 1:
                raise ValueError("Неверная маска токенов ответа.")

    def starts(self, rng, batch, context):
        # If there are fewer than context+1 tokens we repeat the training stream.
        if self.mask is None:
            return rng.integers(0, max(1, self.size - context), size=batch)
        targets = rng.integers(0, self.answers[-1], size=batch)
        blocks = np.searchsorted(self.answers, targets, side="right")
        starts = np.empty(batch, dtype=np.int64)
        for block in np.unique(blocks):
            first = block * BLOCK
            offsets = np.flatnonzero(self.mask[first:first + BLOCK])
            index = blocks == block
            targets_in_block = targets[index] - (self.answers[block - 1] if block else 0)
            anchor = first + offsets[targets_in_block]
            starts[index] = anchor - rng.integers(1, context + 1, size=anchor.size)
        return np.clip(starts, 0, max(0, self.size - context - 1))

    def gather(self, rng, batch, context, validation):
        offsets = self.starts(rng, batch, context)[:, None] + np.arange(context + 1)
        short = self.size <= context
        if short:
            offsets %= self.size
        tokens = self.tokens[offsets].astype(np.int64)
        if tokens.max() >= self.vocab:
            raise ValueError("В данных встречается токен за пределами словаря.")
        x, y = tokens[:, :-1], tokens[:, 1:].copy()
        if self.mask is not None:
            y[self.mask[offsets[:, 1:]] == 0] = -100
        if short and validation:
            y[:, self.size - 1:] = -100
        return x, y, batch * context


class WholeSplit(Split):
    """One complete, right-padded conversation per row, with no cross-document targets."""
    def __init__(self, folder, name, meta, context, codec, seed):
        super().__init__(folder, name, meta, True)
        path = local(folder / f"{name}.idx")
        docs = meta.get(name + "_documents")
        if (type(docs) is not int or docs < 1 or not path.is_file() or path.stat().st_size != docs * 8
                or sha256(path) != meta["sha256"].get(path.name)):
            raise ValueError("Нет исправного индекса границ диалогов. Повторите токенизацию набора.")
        self.ends = np.memmap(path, mode="r", dtype="<u8")
        self.eos = codec.eos_id
        self.context = context
        if self.ends[-1] != self.size:
            raise ValueError("Размер набора отличается от границы последнего диалога.")
        counts = [len(self._eligible(i)) for i in range(0, docs, BLOCK)]
        self.counts = np.cumsum(counts)
        self.eligible = int(self.counts[-1])
        self.excluded = docs - self.eligible
        # An affine permutation visits every eligible conversation once per source pass.
        self.stride = seed % max(1, self.eligible) or 1
        if math.gcd(self.stride, self.eligible) != 1:
            self.stride = 1
        self.shift = seed

    def _eligible(self, first):
        end = self.ends[first:first + BLOCK].astype(np.int64)
        start = np.r_[int(self.ends[first - 1]) if first else 0, end[:-1]]
        if (end <= start).any() or end[-1] > self.size:
            raise ValueError("Границы документов повреждены или расположены в неверном порядке.")
        length = end - start
        complete = (self.mask[end - 1] == 1) & (self.tokens[end - 1] == self.eos) & (self.mask[start] == 0)
        return np.flatnonzero(complete & (length >= 2) & (length <= self.context)) + first

    def whole(self, rng, batch, cursor, validation):
        if validation:
            targets = rng.integers(0, self.eligible, size=batch)
        else:
            targets = np.array([((cursor + i) * self.stride + self.shift) % self.eligible for i in range(batch)])
        blocks = np.searchsorted(self.counts, targets, side="right")
        rows = np.empty(batch, dtype=np.int64)
        for block in np.unique(blocks):
            slots = blocks == block
            offset = self.counts[block - 1] if block else 0
            rows[slots] = self._eligible(block * BLOCK)[targets[slots] - offset]
        x = np.full((batch, self.context), self.eos, dtype=np.int64)
        y = np.full_like(x, -100)
        count = 0
        for i, row in enumerate(rows):
            start = int(self.ends[row - 1]) if row else 0
            end = int(self.ends[row])
            width = end - start - 1
            ids = self.tokens[start:end].astype(np.int64)
            if ids.max() >= self.vocab:
                raise ValueError("В диалоге обнаружен токен за границами словаря.")
            x[i, :width] = ids[:-1]
            y[i, :width] = np.where(self.mask[start + 1:end], ids[1:], -100)
            count += width
        return x, y, count, rows


class Corpus:
    def __init__(self, sources, codec, config, settings):
        if not isinstance(sources, list) or not 1 <= len(sources) <= 256:
            raise ValueError("Выберите от 1 до 256 токенизированных наборов.")
        self.rng = np.random.default_rng(settings["seed"])
        self.context = context_for(config, settings)
        self.tokens = 0
        self.sources = []
        self.positions = [0] * len(sources)
        self.draws = [0] * len(sources)
        self.whole = settings["whole_examples"]
        self.documents = 0
        self.selection = None
        self.row_offsets = []
        self.total_rows = 0
        self.excluded = {"train": 0, "val": 0}
        self.splits = {"train": [], "val": []}
        self.weights = {}
        sft = settings["mode"].endswith("sft")
        if codec.vocab_size != config["vocab_size"]:
            raise ValueError("Размер словаря в архитектуре и в токенизаторе отличается.")
        for idx, source in enumerate(sources):
            self.row_offsets.append(self.total_rows)
            if not isinstance(source, dict) or not source.get("path"):
                raise ValueError("Укажите каталог токенизированного набора.")
            weight = source.get("weight", 1)
            if type(weight) not in (int, float) or not 0 < weight <= 1e12:
                raise ValueError("Доля каждого источника должна быть положительным числом.")
            folder = local(source["path"])
            meta = read_json(folder / "meta.json")
            if (meta.get("tokenizer_hash") != codec.fingerprint or meta.get("vocab_size") != codec.vocab_size
                    or meta.get("dtype") != "uint32"):
                raise ValueError("Нужна повторная токенизация исходных документов выбранным словарём.")
            if not isinstance(meta.get("sha256"), dict) or not isinstance(meta.get("dataset_hash"), str):
                raise ValueError("У набора нет сведений о версии или контрольных суммах.")
            for name, splits in self.splits.items():
                size, answers = meta.get(name), meta.get(f"{name}_answers")
                if type(size) is not int or type(answers) is not int or not 0 <= answers <= size:
                    raise ValueError("Повреждены счётчики токенизированного набора.")
                if size < 2 or sft and not answers:
                    if name == "train":
                        if sft:
                            raise ValueError("Для SFT нужны диалоги с ответами ассистента в каждом источнике.")
                        raise ValueError("В тренировочной части недостаточно токенов.")
                    continue
                if self.whole:
                    split = WholeSplit(folder, name, meta, self.context, codec, settings["seed"] + idx)
                    self.excluded[name] += split.excluded
                    if name == "train":
                        if not split.eligible:
                            raise ValueError("Нет целых ответов, помещающихся в контекст. Подготовьте более короткие диалоги.")
                        self.documents += split.eligible
                        self.total_rows += len(split.ends)
                    elif not split.eligible:
                        continue
                else:
                    split = Split(folder, name, meta, sft)
                splits.append((idx, split))
            self.tokens += meta["train"]
            self.sources.append({
                "id": str(source.get("id", meta["dataset_hash"])), "weight": weight,
                "dataset_hash": meta["dataset_hash"], "sha256": meta["sha256"],
                "train": meta["train"], "val": meta["val"], "train_answers": meta["train_answers"],
            })
        for name, splits in self.splits.items():
            if splits:
                w = np.asarray([self.sources[idx]["weight"] for idx, _ in splits], dtype=np.float64)
                self.weights[name] = w / math.fsum(w)

    def batch(self, size, device, val_rng=None):
        import torch

        validation = val_rng is not None
        name = "val" if validation else "train"
        pool = self.splits[name]
        rng = val_rng if validation else self.rng
        x = np.empty((size, self.context), dtype=np.int64)
        y = np.empty_like(x)
        selected = rng.choice(len(pool), size=size, p=self.weights[name])
        if self.whole and not validation:
            self.selection = np.empty(size, dtype=np.int64)
        for i in np.unique(selected):
            index, split = pool[i]
            slots = selected == i
            count = int(slots.sum())
            if self.whole:
                x[slots], y[slots], positions, rows = split.whole(rng, count, self.draws[index], validation)
                if not validation:
                    self.selection[slots] = rows + self.row_offsets[index]
            else:
                x[slots], y[slots], positions = split.gather(rng, count, self.context, validation)
            if not validation:
                self.positions[index] += positions
                self.draws[index] += count
        valid = int(np.count_nonzero(y != -100))
        if valid == 0:
            raise ValueError("В батче нет целевых токенов. Проверьте маски ответов.")
        return torch.from_numpy(x).to(device), torch.from_numpy(y).to(device), valid
