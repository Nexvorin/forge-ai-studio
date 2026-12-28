"""Differentiable objectives for the student. No teacher weights enter this module."""
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from .checkpoints import describe
from .distillation import cache_metadata, digest, model_id


def grouped_log_probs(logits, indices, temperature):
    """Preserve each retained ID and combine all others before normalizing.

    A masked logsumexp avoids subtracting the top-k probabilities from 1,
    which loses the tail when the retained mass rounds to 1 in FP32.
    """
    scaled = logits.float() / temperature
    retained = scaled.gather(-1, indices)
    other = scaled.scatter(-1, indices, -torch.inf).logsumexp(dim=-1, keepdim=True)
    return torch.cat((retained, other), dim=-1).log_softmax(dim=-1)


def kd_loss(logits, labels, teacher, temperature, ce_weight, indices=None):
    """Inputs have one row per supervised token. Teacher values never receive gradients."""
    scores = logits.float()
    ce = F.cross_entropy(scores, labels)
    if indices is None:
        log_p = (teacher.detach().float() / temperature).log_softmax(dim=-1)
        log_q = (scores / temperature).log_softmax(dim=-1)
    else:
        log_p = teacher.detach().float()
        log_q = grouped_log_probs(scores, indices, temperature)
    kl = F.kl_div(log_q, log_p, reduction="batchmean", log_target=True).clamp_min(0)
    soft = kl * (temperature ** 2)
    metrics = dict(ce_loss=ce.detach(), kl_loss=kl.detach(), soft_loss=soft.detach())
    if indices is not None:
        metrics["tail_mass"] = log_p[:, -1].exp().mean()
    return ce_weight * ce + (1 - ce_weight) * soft, metrics


def configure(settings, folder):
    if not isinstance(settings, dict):
        raise ValueError("Ожидался словарь настроек обучения.")
    objective = settings.get("objective", "standard")
    if folder is None:
        if objective != "standard":
            raise ValueError("Для выбранной функции потерь укажите каталог подготовленного кэша.")
        return settings
    meta = cache_metadata(folder)
    if objective not in ("standard", meta["method"]):
        raise ValueError("Выбранный метод не совпадает с подготовленным кэшем.")
    return {**settings, "objective": meta["method"],
            "sequence_length": settings.get("sequence_length") or meta["sequence_length"]}


def bind(folder, data, config, codec, base, control, objective):
    meta = cache_metadata(folder, verify=True, control=control)
    if meta["method"] != objective:
        raise ValueError("Метод дистилляции изменился после проверки параметров.")
    if (meta["sequence_length"] != data.context or meta["tokenizer_hash"] != codec.fingerprint
            or meta["vocab_size"] != config["vocab_size"]):
        raise ValueError("Кэш рассчитан для другой длины последовательности или словаря ученика.")
    if base and model_id(describe(base)) != meta["student_hash"]:
        raise ValueError("Кэш рассчитан для другой версии ученика. Подготовьте его заново.")
    if meta["method"] == "dpo":
        from .preferences import Preferences
        result = Preferences(Path(folder), meta, data, codec, control)
    else:
        result = CachedTargets(Path(folder), meta, data)
    spec = {k: meta[k] for k in ("method", "temperature", "k", "cache_hash", "teacher_hash", "student_hash")}
    for source in result.data.sources:
        source["targets"] = spec
    return result


class CachedTargets:
    def __init__(self, folder, meta, data):
        if digest(data.sources) != meta["sources_hash"] or data.documents != meta["documents"]:
            raise ValueError("Данные или порядок источников изменились после подготовки целей учителя.")
        self.meta, self.data = meta, data
        count, vocab, k = meta["supervised_tokens"], meta["vocab_size"], meta["k"]
        self.rows = np.memmap(folder / "rows.bin", mode="r", dtype="<u8", shape=(data.documents, 3))
        if (self.rows[0, 1] != 0 or self.rows[-1, 2] != count or self.rows[-1, 0] >= data.total_rows
                or np.any(self.rows[:-1, 2] != self.rows[1:, 1]) or np.any(self.rows[:, 2] <= self.rows[:, 1])
                or np.any(self.rows[:-1, 0] >= self.rows[1:, 0])):
            raise ValueError("Повреждён индекс позиций кэша.")
        name = "log_probs.bin" if k else "logits.bin"
        self.scores = np.memmap(folder / name, mode="r", dtype="<f4", shape=(count, k + 1 if k else vocab))
        self.ids = np.memmap(folder / "indices.bin", mode="r", dtype="<u4", shape=(count, k)) if k else None

    def loss(self, net, x, y, settings):
        active = y != -100
        ids = self.data.selection
        slots = np.searchsorted(self.rows[:, 0], ids)
        if np.any(slots >= len(self.rows)):
            raise ValueError("Для диалога отсутствует запись учителя.")
        rows = self.rows[slots]
        if (not np.array_equal(ids, rows[:, 0])
                or not np.array_equal(rows[:, 2] - rows[:, 1], active.sum(dim=1).cpu().numpy())):
            raise ValueError("Маска ответа не совпадает с позициями кэша учителя.")

        def gather(array):
            return np.concatenate([array[left:right] for _, left, right in rows])

        teacher = gather(self.scores)
        if not np.isfinite(teacher).all():
            raise ValueError("Кэш содержит нечисловые цели учителя.")
        indices = None
        if self.ids is not None:
            ids = gather(self.ids)
            if ids.max() >= self.meta["vocab_size"] or (np.diff(np.sort(ids, axis=1), axis=1) == 0).any():
                raise ValueError("Идентификаторы Top-K повторяются или выходят за пределы словаря.")
            if teacher.max() > 0 or not np.allclose(np.exp(teacher).sum(axis=1), 1.0, rtol=1e-5):
                raise ValueError("Нарушена нормировка вероятностей Top-K.")
            indices = torch.from_numpy(ids).to(device=x.device, dtype=torch.long)
        teacher = torch.from_numpy(teacher).to(x.device)
        student = net.project(net.features(x)[active])[:, :self.meta["vocab_size"]]
        return kd_loss(student, y[active], teacher, self.meta["temperature"], settings["ce_weight"], indices)
