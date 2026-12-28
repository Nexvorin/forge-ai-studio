"""Сопоставление столбцов, нормализация и локальные эвристики качества."""
import json
import re
import unicodedata

from .common import bounded_int
from .extract import CODE, MAX_RECORD, strip_html, suffix

DEFAULTS = dict(encoding="auto", normalize="NFC", clean=True, html=True, dedup=True, near_dedup=True,
                remove_repeated_lines=False, min_chars=1, quality=False, language="all", privacy="flag",
                split="document", val_pct=5, test_pct=5, seed=42, mapping={}, sample=8)

ALIASES = {
    "text": ("text", "content", "body", "article", "document", "sentence", "текст"),
    "question": ("question", "instruction", "prompt", "input", "query", "user", "вопрос"),
    "answer": ("answer", "response", "completion", "output", "assistant", "ответ"),
    "messages": ("messages", "conversation", "conversations", "dialog", "dialogue"),
    "system": ("system", "system_prompt"), "chosen": ("chosen",), "rejected": ("rejected",),
    "role": ("role", "from", "speaker"), "content": ("content", "value", "text")
}
ROLES = {"human": "user", "gpt": "assistant", "bot": "assistant", "model": "assistant"}
LABELS = {"system": "Система", "user": "Пользователь", "assistant": "Ассистент"}
PRIVATE = {
    "email": re.compile(r"(?i)[\w.+-]{1,128}@[\w.-]{1,128}\.[a-zа-я]{2,24}\b"),
    "phone": re.compile(r"(?<!\d)(?:\+7|8)[\s(-]{0,3}\d{3}[\s)-]{0,3}\d{3}[\s-]?\d{2}[\s-]?\d{2}(?!\d)"),
    "secret": re.compile(r"(?i)(?:\b(?:sk-|ghp_|github_pat_|hf_|AKIA|xox[bp]-)[\w-]{14,}"
                         r"|\b(?:api[_ -]?key|token|secret|password|пароль)\s{0,8}[:=]\s{0,8}[^\s]{4,}"
                         r"|-----BEGIN (?:RSA |OPENSSH |EC )?PRIVATE KEY-----[\s\S]+?-----END (?:RSA |OPENSSH |EC )?PRIVATE KEY-----)")
}
TAG = re.compile(r"(?i)</?(?:html|body|script|style|p|div|br|ul|ol|li|strong|span|a|h[1-6])\b[^>]{0,512}>")


def settings(user):
    opts = {**DEFAULTS, **(user or {})}
    for name, choices in (("normalize", ("none", "NFC", "NFKC")), ("language", ("all", "ru", "en")),
                          ("privacy", ("flag", "mask", "drop", "off")),
                          ("split", ("document", "line", "paragraph"))):
        if opts[name] not in choices:
            raise ValueError("Проверьте выбранные параметры обработки")
    for k in ("clean", "html", "dedup", "near_dedup", "remove_repeated_lines", "quality"):
        if not isinstance(opts[k], bool):
            raise ValueError("Параметры фильтров должны быть логическими")
    for k in ("val_pct", "test_pct"):
        if type(opts[k]) not in (float, int) or not 0 <= opts[k] < 100:
            raise ValueError("Укажите доли выборок в процентах от 0 до 100")
    if opts["val_pct"] + opts["test_pct"] >= 100:
        raise ValueError("Оставьте данные для обучения. Сумма долей проверки должна быть ниже 100 %")
    bounded_int(opts["min_chars"], 0, MAX_RECORD, "Минимальная длина")
    bounded_int(opts["seed"], 0, 2**63 - 1, "Seed")
    bounded_int(opts["sample"], 1, 100, "Объём предпросмотра")
    if not isinstance(opts["mapping"], dict) or any(
            key not in ALIASES or not isinstance(value, str) or len(value) > 256
            for key, value in opts["mapping"].items()):
        raise ValueError("Неверное сопоставление столбцов")
    return opts


def _get(row, field, mapping):
    custom = mapping.get(field)
    names = (custom,) if custom else ALIASES[field]
    for key in names:
        if key in row and row[key] not in (None, ""):
            return row[key]


def _string(value):
    if isinstance(value, (int, float)):
        return str(value)
    if not isinstance(value, str) or len(value) > MAX_RECORD:
        raise ValueError("Ожидается текстовое поле до 2 млн символов. Проверьте сопоставление столбцов")
    return value


def _conversation(messages, mapping):
    if isinstance(messages, str):
        messages = json.loads(messages)
    if not isinstance(messages, list) or len(messages) > 8_192:
        raise ValueError("Диалог должен содержать список сообщений")
    turns = []
    for m in messages:
        if not isinstance(m, dict):
            raise ValueError("Укажите роль и текст каждого сообщения")
        role = _get(m, "role", mapping)
        role = ROLES.get(role, role)
        if role not in LABELS:
            raise ValueError("Роль должна быть system, user или assistant")
        turns.append(dict(role=role, content=_string(_get(m, "content", mapping))))
    return turns


def _prompt(row, mapping):
    question = _get(row, "question", mapping)
    if question is None:
        return []
    if isinstance(question, list):
        return _conversation(question, mapping)
    prompt = []
    if system := _get(row, "system", mapping):
        prompt.append(dict(role="system", content=_string(system)))
    question = _string(question)
    if row.get("instruction") and row.get("input") and not mapping.get("question"):
        question += "\n" + _string(row["input"])
    prompt.append(dict(role="user", content=question))
    return prompt


def _preference(row, mapping, turns, chosen, rejected):
    """Preserve the shared prompt in both explicit and implicit preference formats."""
    def branch(value):
        if isinstance(value, dict):
            value = [value]
        if isinstance(value, list):
            chat = _conversation(value, mapping)
            if not chat or chat[-1]["role"] != "assistant":
                raise ValueError("Вариант ответа должен завершаться репликой ассистента")
            return chat[:-1], chat[-1]["content"]
        return [], _string(value)

    prompt = _conversation(turns, mapping) if turns is not None else _prompt(row, mapping)
    previous = None
    if prompt and prompt[-1]["role"] == "assistant":
        previous = prompt.pop()["content"]
    if chosen is None:
        answer = _get(row, "answer", mapping)
        chosen = previous if answer is None else answer
    preferred_prompt, good = branch(chosen)
    rejected_prompt, bad = branch(rejected)
    if previous is not None and previous != good:
        raise ValueError("Предпочтительный ответ не совпадает с последней репликой")
    prefix = prompt or preferred_prompt or rejected_prompt
    if not prefix or prefix[-1]["role"] != "user":
        raise ValueError("Для пары предпочтений нужен общий вопрос пользователя")
    if any(p and p != prefix for p in (preferred_prompt, rejected_prompt)):
        raise ValueError("У ответов разные вопросы или история диалога")
    return "", prefix + [dict(role="assistant", content=good)], bad


def _structure(value, mapping):
    if isinstance(value, str):
        return value, [], None
    if isinstance(value, list):
        return "", _conversation(value, mapping), None
    if not isinstance(value, dict):
        raise ValueError("Каждая запись должна быть текстом или объектом с полями")
    row = value
    if mapping.get("text"):
        return _string(_get(row, "text", mapping)), [], None
    turns = _get(row, "messages", mapping)
    rejected = _get(row, "rejected", mapping)
    chosen = _get(row, "chosen", mapping)
    if rejected is not None:
        return _preference(row, mapping, turns, chosen, rejected)
    if isinstance(chosen, list):
        return "", _conversation(chosen, mapping), None
    if turns is not None:
        return "", _conversation(turns, mapping), None
    answer = chosen if chosen is not None else _get(row, "answer", mapping)
    if answer is not None and (parts := _prompt(row, mapping)):
        return "", parts + [dict(role="assistant", content=_string(answer))], None
    text = _get(row, "text", mapping)
    if text is None and len(row) == 1 and not mapping:
        text = next(iter(row.values()))
    if text is None:
        raise ValueError("Не найден текст или диалог. Сопоставьте столбцы вручную")
    return _string(text), [], None


def _clean(text, opts, flags, code):
    # Preserve indentation and literal HTML in fenced examples, including chat answers.
    code = code or "```" in text or "~~~" in text
    if opts["normalize"] != "none":
        text = unicodedata.normalize(opts["normalize"], text)
    if opts["html"] and not code and TAG.search(text):
        text = strip_html(text)
    if opts["clean"]:
        text = re.sub(r"[\x00-\x08\x0b-\x0c\x0e-\x1f\x7f\u200b\ufeff]", "", text)
        text = text.replace("\r\n", "\n").replace("\r", "\n")
        if not code:
            text = re.sub(r"[ \t]+", " ", text)
            text = re.sub(r"\n{3,}", "\n\n", text).strip()
    if opts["remove_repeated_lines"]:
        seen, kept = set(), []
        for line in text.splitlines():
            key = line.strip().casefold()
            if not key or key not in seen:
                kept.append(line)
                seen.add(key)
        text = "\n".join(kept)
    if opts["privacy"] != "off":
        for name, pattern in PRIVATE.items():
            if pattern.search(text):
                flags.add(name)
                if opts["privacy"] == "mask":
                    text = pattern.sub(f"[{name.upper()}]", text)
    return text


def _lang(text):
    sample = text[:5000]
    ru = len(re.findall(r"[а-яА-ЯёЁ]", sample))
    en = len(re.findall("[a-zA-Z]", sample))
    if not (ru or en):
        return "other"
    return "ru" if ru > en else "en"


def render(messages):
    return "\n".join(f"{LABELS[m['role']]}: {m['content']}" for m in messages)


def transform(record, opts, preview=False):
    raw, messages, rejected = _structure(record.value, opts["mapping"])
    source = record.source.rsplit(".", 1)[0] if suffix(record.source) in {"gz", "bz2"} else record.source
    code = suffix(source) in CODE
    original = render(messages) if messages else raw
    if len(original) > MAX_RECORD or len(rejected or "") > MAX_RECORD:
        raise ValueError("Разделите документ на части до 2 млн символов")
    flags = set()
    for m in messages:
        m["content"] = _clean(m["content"], opts, flags, code)
    if rejected:
        rejected = _clean(rejected, opts, flags, code)
    if flags and opts["privacy"] == "drop":
        return None
    text = render(messages) if messages else _clean(raw, opts, flags, code)
    if not text.strip() or any(not m["content"].strip() for m in messages):
        return None
    if (flags and opts["privacy"] == "drop") or len(text) < opts["min_chars"]:
        return None
    language = _lang(" ".join(m["content"] for m in messages) if messages else text)
    if opts["language"] not in ("all", language):
        return None
    if "\ufffd" in text:
        flags.add("damaged")
    if opts["quality"] and ("damaged" in flags or sum(c.isalnum() for c in text) < len(text) * 0.25):
        return None
    result = dict(text=text, kind=("preference" if rejected else "chat") if messages else "text",
                  messages=messages, rejected=rejected, source=record.source, position=record.position,
                  language=language, chars=len(text), words=len(text.split()), flags=sorted(flags))
    if preview:
        result["original"] = text if flags and opts["privacy"] == "mask" else original
    return result
