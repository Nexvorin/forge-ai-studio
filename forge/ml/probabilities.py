"""Read-only, sequential comparison of two real next-token distributions."""
import torch

from forge.data.common import checkpoint

from .config import _defaults, _ranges
from .inference import Session, check_decode_memory, prompt_ids


@torch.inference_mode()
def _next(path, prompt, settings):
    session = Session(path, settings)
    model = session.net
    codec = session.codec
    ids, truncated = prompt_ids(codec, prompt, session.options, model.config["context"])
    if truncated:
        raise ValueError("Запрос не помещается в контекст одной из моделей. Сократите текст для точного сравнения.")
    check_decode_memory(model, len(ids))
    x = torch.tensor([ids], device=model.embed.weight.device)
    scores = model(x, last=True)[0].detach().to(device="cpu", dtype=torch.float64)
    if not scores.isfinite().all():
        raise ValueError("Модель вернула NaN или Inf вместо логитов.")
    alignment = (codec.fingerprint, codec.vocab_size, codec.eos_id, codec.text_eos_id, codec.im_start_id,
                 codec.bos_id, codec.user_id, codec.bot_id, codec.nl_id, scores.numel(), ids)
    logits = scores[:codec.vocab_size]
    log_p = (logits / settings["temperature"]).log_softmax(dim=0)
    p = log_p.exp()
    top = torch.argsort(logits, descending=True, stable=True)[:settings["top_k"]].tolist()
    rows = [dict(id=i, piece=codec.display_piece(i)[:256], rank=rank,
                 logit=logits[i].item(), probability=p[i].item()) for rank, i in enumerate(top, 1)]
    result = dict(rows=rows, entropy=-(p * log_p).sum().item(), vocab_size=codec.vocab_size,
                  input_ids=ids, tokenizer_hash=codec.fingerprint, logits=None)
    return alignment, logits, log_p, result


def compare_logits(teacher, student, prompt, options=None, control=None):
    settings = _defaults({} if options is None else options,
                         {"device":"cpu", "threads":1, "temperature":1.0, "top_k":10, "chat":False})
    _ranges(settings, {"temperature": (0.01, 10)}, (int, float))
    _ranges(settings, {"top_k": (1, 128)})
    checkpoint(control)
    a, raw_teacher, teacher_logp, first = _next(teacher, prompt, settings)
    checkpoint(control)
    b, raw_student, student_logp, second = _next(student, prompt, settings)
    result = dict(teacher=first, student=second, aligned=a == b, kl=None, differences=[],
                  temperature=settings["temperature"], warning=None)
    warnings = []
    # Only compare distributions over the same vocabulary after exactly the same token prefix.
    if a == b:
        kl = (teacher_logp.exp() * (teacher_logp - student_logp)).sum().item()
        result["kl"] = max(0.0, kl)
        pieces = {r["id"]: r["piece"] for r in first["rows"] + second["rows"]}
        for i, piece in pieces.items():
            p = teacher_logp[i].exp().item()
            q = student_logp[i].exp().item()
            result["differences"].append(dict(id=i, piece=piece, teacher=p, student=q, delta=p - q))
    else:
        warnings.append("Словари, служебные токены или ввод не совпадают. Распределения показаны отдельно. "
                        "Для обучения выбирайте дистилляцию по текстам ответов.")
    count = raw_teacher.numel() + raw_student.numel()
    if count <= 260000 and 26 * count + 9 * (len(first["input_ids"]) + len(second["input_ids"])) <= 7300000:
        first["logits"] = raw_teacher.tolist()
        second["logits"] = raw_student.tolist()
    else:
        warnings.append("Полные векторы слишком велики для панели. Метрики рассчитаны по всему словарю.")
    result["warning"] = " ".join(warnings) or None
    return result
