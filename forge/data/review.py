"""Проверка ответов учителя. Содержимое ответов никогда не исполняется."""
import ast
import json
import operator
import re
import unicodedata
from collections import Counter, defaultdict, deque
from difflib import SequenceMatcher
from fractions import Fraction

from .clean import PRIVATE
from .codec import load_tokenizer
from .common import strict_loads
from .packing import _encoded


def strict_json(text):
    if not isinstance(text, str) or not 0 < len(text) <= 262_144:
        raise ValueError("Пустой или слишком длинный JSON")
    fenced = re.fullmatch(r"\s*```(?:json)?\s*(.*?)\s*```\s*", text, re.S | re.I)
    try:
        return strict_loads(fenced[1] if fenced else text)
    except (ValueError, RecursionError):
        raise ValueError("Учитель не вернул корректный JSON без повторов полей") from None


def _field(text, label):
    if not isinstance(text, str) or not text.strip() or len(text) > 131_072:
        raise ValueError(f"{label} отсутствует, не является текстом или превышает предел длины")
    # Preserve the exact bytes used by SFT. Normalize only derived comparison keys.
    if re.search(r"[\x00-\x08\x0b\x0c\x0e-\x1f\ud800-\udfff\ufffd]", text):
        raise ValueError("Повреждённая кодировка или управляющие символы в тексте")
    return text


def parse_candidate(raw, question=None):
    """Parse a Q/A object, strict multi-turn chat or one answer to a known question."""
    if isinstance(raw, str):
        if question is None:
            raw = strict_json(raw)
        elif raw.lstrip().lower().startswith(("{", "```json")):
            decoded = strict_json(raw)
            if isinstance(decoded, dict) and any(k in decoded for k in (
                    "messages", "question", "prompt", "choices", "answer", "completion")):
                raw = decoded
            else:
                raw = {"question": question, "answer": raw}
        else:
            raw = {"question": question, "answer": raw}
    if isinstance(raw, list):
        raw = {"messages": raw}
    if not isinstance(raw, dict):
        raise ValueError("Нужны вопрос и ответ или список реплик")
    if "choices" in raw:
        choices = raw["choices"]
        if not isinstance(choices, list) or len(choices) != 1 or not isinstance(choices[0], dict):
            raise ValueError("Ожидается один вариант ответа")
        item = parse_candidate(choices[0].get("message"), question)
        if choices[0].get("finish_reason") is not None:
            item["finish_reason"] = choices[0]["finish_reason"]
        return item
    if raw.get("role") == "assistant" and "content" in raw:
        item = parse_candidate(raw["content"], question)
        if raw.get("finish_reason") is not None:
            item["finish_reason"] = raw["finish_reason"]
        return item
    if "messages" in raw:
        turns = raw["messages"]
        if not isinstance(turns, list) or not 2 <= len(turns) <= 257:
            raise ValueError("В диалоге должно быть от 2 до 257 реплик")
        messages, expected, total = [], "user", 0
        for i, turn in enumerate(turns):
            if not isinstance(turn, dict):
                raise ValueError("Не найдена роль реплики")
            role = turn.get("role")
            if role != expected and not (i == 0 and role == "system"):
                raise ValueError("Нарушено чередование ролей system, user, assistant")
            content = _field(turn.get("content"), "Текст реплики")
            total += len(content)
            if total > 262_144:
                raise ValueError("Диалог превышает предел длины")
            messages.append(dict(role=role, content=content))
            expected = "assistant" if role == "user" else "user"
        if messages[-1]["role"] != "assistant":
            raise ValueError("Диалог не завершён ответом ассистента")
        q, a = messages[-2]["content"], messages[-1]["content"]
        if "question" in raw and _field(raw["question"], "Вопрос") != q:
            raise ValueError("Вопрос не совпадает с последней репликой пользователя")
        if "answer" in raw and _field(raw["answer"], "Ответ") != a:
            raise ValueError("Ответ не совпадает с последней репликой ассистента")
    else:
        q = _field(raw.get("question", raw.get("prompt", question)), "Вопрос")
        a = _field(raw.get("answer", raw.get("completion")), "Ответ")
        messages = [dict(role="user", content=q), dict(role="assistant", content=a)]
    if question is not None and q != _field(question, "Вопрос"):
        raise ValueError("Учитель заменил исходный вопрос")
    result = dict(question=q, answer=a, messages=messages)
    if raw.get("finish_reason") is not None:
        result["finish_reason"] = raw["finish_reason"]
    return result



_MATH = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
         ast.Div: operator.truediv, ast.Pow: operator.pow}
_CALC_PREFIX = re.compile(
    r"^(?:(?:сколько(?: будет)?|вычисли(?:те)?|посчитай(?:те)?|реши(?:те)?|чему равно|найди(?:те)?(?: значение)?"
    r"|calculate|what is|evaluate)\s*[:=]?\s*)?", re.I)
_NUMBER = re.compile(r"([+-]?(?:\d{1,30}(?:[.,]\d{1,24})?|\d{1,30}/\d{1,30}))(?:\s*([а-яa-z°²³%/·]{1,18}))?", re.I)
_SYMBOLS = str.maketrans({"−": "-", "×": "*", "÷": "/", ",": "."})


def arithmetic(expression):
    """A bounded arithmetic grammar with exact rationals. No evaluation of Python source."""
    if not isinstance(expression, str) or not 1 <= len(expression) <= 160:
        raise ValueError("Слишком длинное или пустое выражение")
    expr = expression.strip().translate(_SYMBOLS).replace("^", "**")
    if not re.fullmatch(r"[\d .+*/()-]+", expr, re.ASCII) or re.search(r"\d{25}", expr):
        raise ValueError("Ожидаются числа, скобки и арифметические операции")
    try:
        tree = ast.parse(expr, mode="eval")
    except (SyntaxError, RecursionError):
        raise ValueError("Некорректная арифметическая запись") from None
    if sum(1 for _ in ast.walk(tree)) > 64:
        raise ValueError("Слишком сложное выражение")

    def calculate(node):
        if isinstance(node, ast.Constant) and type(node.value) in (int, float):
            return Fraction(ast.get_source_segment(expr, node))
        if isinstance(node, ast.UnaryOp) and type(node.op) in (ast.UAdd, ast.USub):
            x = calculate(node.operand)
            return -x if isinstance(node.op, ast.USub) else x
        if not isinstance(node, ast.BinOp) or type(node.op) not in _MATH:
            raise ValueError("Операция не поддерживается")
        left, right = calculate(node.left), calculate(node.right)
        if isinstance(node.op, ast.Pow) and (right.denominator != 1 or abs(right) > 8 or left == right == 0):
            raise ValueError("Допустим целый показатель степени от −8 до 8, кроме 0 в степени 0")
        value = _MATH[type(node.op)](left, right)
        if max(value.numerator.bit_length(), value.denominator.bit_length()) > 256:
            raise ValueError("Результат выходит за пределы проверки")
        return value

    try:
        return calculate(tree.body)
    except ZeroDivisionError:
        raise ValueError("Деление на ноль") from None


def _expression(question):
    if not isinstance(question, str) or re.fullmatch(r"\s*\d{4}-\d{2}-\d{2}\s*", question):
        return None
    value = _CALC_PREFIX.sub("", question.strip(), count=1).rstrip(" ?=.！!").translate(_SYMBOLS)
    if (re.fullmatch(r"[\d .+*/()^\-]{1,160}", value) and re.search(r"\d.+\d", value)
            and any(c in value for c in "+-*/^")):
        return value


def _answer_value(text):
    if not text.strip():
        return None, ""
    last = text.strip().splitlines()[-1].strip().rstrip(".!")
    last = re.split(r"(?:ответ|итого|answer)\s*:\s*", last, flags=re.I)[-1]
    if "=" in last:
        last = last.rsplit("=", 1)[1].strip()
    match = _NUMBER.fullmatch(last)
    if match:
        try:
            return Fraction(match[1].replace(",", ".")), match[2] or ""
        except ZeroDivisionError:
            pass
    return None, ""


def _canonical(text):
    return " ".join(unicodedata.normalize("NFKC", str(text)).casefold().replace("ё", "е").split()).strip(" .!")


def _expected(answer, expected, value, unit):
    ref = str(expected)
    number, units = _answer_value(ref)
    if number is not None and _NUMBER.fullmatch(ref.strip().rstrip(".!")):
        return number == value and (not units or _canonical(unit) == _canonical(units))
    return _canonical(answer) == _canonical(ref)


def _format_checks(answer, rules, checks, flags):
    word_count = len(re.findall(r"\b\w+(?:[-’']\w+)*\b", answer))
    for field, size in (("words", word_count), ("chars", len(answer)), ("lines", len(answer.splitlines()))):
        for prefix, comparator in (("min", operator.ge), ("max", operator.le), ("exact", operator.eq)):
            name = f"{prefix}_{field}"
            if name in rules:
                number = rules[name]
                checks[name] = type(number) is int and number >= 0 and comparator(size, number)
    for field in ("contains", "must_include", "must_not_include", "forbidden"):
        if field in rules:
            needles = rules[field] if isinstance(rules[field], list) else [rules[field]]
            want = field in ("contains", "must_include")
            lower = answer.casefold()
            checks[field] = bool(needles) and all(isinstance(v, str) and v.strip()
                and (v.casefold() in lower) == want for v in needles)
    for field, fn in (("starts_with", answer.startswith), ("ends_with", answer.endswith)):
        if field in rules:
            checks[field] = isinstance(rules[field], str) and fn(rules[field])
    fmt = rules.get("format")
    if fmt == "json" or "json_keys" in rules:
        try:
            obj = strict_json(answer)
            keys = rules.get("json_keys")
            checks["json"] = keys is None or (isinstance(obj, dict) and isinstance(keys, list)
                                               and all(isinstance(k, str) and k in obj for k in keys))
        except ValueError:
            checks["json"] = False
    elif fmt == "number":
        n, unit = _answer_value(answer)
        checks["number"] = n is not None and not unit and bool(_NUMBER.fullmatch(answer.strip()))
    elif fmt and fmt not in ("python", "text", "code"):
        flags.append("Указанный формат ответа требует ручной проверки")
    if fmt in ("python", "code") or "```" in answer:
        flags.append("Код не выполнялся. Нужны изолированные тесты")
        snippets = re.findall(r"```(?:python|py)\s*\n(.*?)```", answer, re.I | re.S)
        if fmt == "python" and not snippets:
            snippets = [answer]
        for snippet in snippets:
            try:
                if not snippet.strip() or len(snippet) > 16_384:
                    raise ValueError
                ast.parse(snippet)
                checks["python_syntax"] = True
            except (SyntaxError, ValueError, RecursionError):
                checks["python_syntax"] = False
                break
    unknown = rules.keys() - checks.keys() - {"unit", "expression", "format", "json_keys", "min_tokens",
                                             "max_tokens", "must_cite", "language"}
    if unknown:
        flags.append("Часть формальных ограничений требует ручной проверки")


def assess_answer(candidate):
    """Объективные проверки. correct=None означает отсутствие объективного критерия."""
    checks, flags, reasons = {}, [], []
    answer = candidate.get("answer")
    question = candidate.get("question") or candidate.get("prompt") or ""
    rules = candidate.get("constraints") or {}
    if not isinstance(answer, str) or not answer.strip() or not isinstance(rules, dict):
        return dict(verified=False, correct=False, checks={"structure": False},
                    reasons=["Нет ответа или повреждены условия задания"], flags=[])
    expected = candidate.get("expected")
    quantity, unit = _answer_value(answer)
    if expected not in (None, ""):
        alternatives = expected if isinstance(expected, list) else [expected]
        checks["reference"] = any(_expected(answer, ref, quantity, unit) for ref in alternatives)
        if not checks["reference"]:
            reasons.append("Ответ не совпадает с эталоном")
    expr = rules.get("expression", candidate.get("expression", _expression(question)))
    if expr is not None:
        try:
            correct = arithmetic(expr)
            checks["arithmetic"] = correct == quantity
            if not checks["arithmetic"]:
                reasons.append("Число в ответе не подтверждено вычислением")
            if "=" in answer:
                for line in answer.splitlines():
                    chain = line.strip().rstrip(".!").translate(_SYMBOLS).split("=")
                    if len(chain) > 1 and all(re.fullmatch(r"[\d .+*/()^\-]{1,160}", side) for side in chain):
                        checks["calculation"] = len({arithmetic(side) for side in chain}) == 1
                        if not checks["calculation"]:
                            reasons.append("Неверное промежуточное равенство в ответе")
                            break
        except ValueError:
            checks["arithmetic"] = False
            reasons.append("Нельзя безопасно проверить выражение")
    wanted = rules.get("unit", candidate.get("unit"))
    if wanted is not None:
        checks["unit"] = bool(unit) and unicodedata.normalize("NFKC", unit) == unicodedata.normalize("NFKC", str(wanted))
        if not checks["unit"]:
            reasons.append("Не совпадает единица измерения")
    _format_checks(answer, rules, checks, flags)
    if any(not ok for k, ok in checks.items() if k not in ("unit", "reference", "arithmetic", "calculation")):
        reasons.append("Не выполнены формальные ограничения задания")
    verified = not reasons and ("reference" in checks or "arithmetic" in checks)
    return dict(verified=verified, correct=all(checks.values()) if checks else None,
                checks=checks, reasons=reasons, flags=flags)



_TECH = re.compile(r"(?i)<(?:\|[^>\n]{1,80}\||/?(?:think|analysis|reasoning|assistant|user|bot|system|eos|bos|unk|pad|s))>"
                   r"|\[/?INST\]|(?:^|\n)\s*(?:assistant|system|user)\s*:", re.MULTILINE)
_FILLER = set("пожалуйста скажи скажите расскажи расскажите объясни объясните опиши опишите пожалуйста "
              "кратко простыми словами вот мне вы что такое это the a please explain tell me about is what".split())


def _key(text):
    expr = _expression(text)
    if expr:
        return " ".join(re.findall(r"\d+(?:\.\d+)?|[+*/()^-]", expr))
    terms = re.findall(r"\w+|[+*/^=-]", _canonical(text).translate(_SYMBOLS))
    core = [term for term in terms if term not in _FILLER]
    return " ".join(core or terms)


def _literal_tokens(text):
    return re.findall(r"\d+\.\d+|\w+|[+*/()^=-]", _canonical(text).translate(_SYMBOLS))


class _Phrases:
    """Aho–Corasick over complete tokens. Common prefixes never limit recall."""
    def __init__(self, patterns):
        self.edges = [{}]
        self.final = set()
        for pattern in patterns:
            state = 0
            for word in pattern.split():
                if word not in self.edges[state]:
                    self.edges[state][word] = len(self.edges)
                    self.edges.append({})
                state = self.edges[state][word]
            self.final.add(state)
        self.fail = [0] * len(self.edges)
        queue = deque(self.edges[0].values())
        while queue:
            state = queue.popleft()
            for word, target in self.edges[state].items():
                queue.append(target)
                fallback = self._next(self.fail[state], word)
                self.fail[target] = fallback
                if fallback in self.final:
                    self.final.add(target)

    def _next(self, state, word):
        while state and word not in self.edges[state]:
            state = self.fail[state]
        return self.edges[state].get(word, 0)

    def contains(self, tokens):
        state = 0
        for word in tokens:
            state = self._next(state, word)
            if state in self.final:
                return True
        return False


class _Index:
    """Inverted index limits fuzzy matching to texts with shared informative terms."""
    def __init__(self, *, guard=False):
        self.values = []
        self.rows = defaultdict(list)
        self.exact = set()
        self.guard = guard
        self.literals = set()
        self.phrases = None
        self.longest = self.widest = 0

    def add(self, text):
        key = _key(text)
        if self.guard and (len(key) < 8 or re.search(r"[()×÷−]|\d[.,]\d", text)):
            literal = " ".join(_literal_tokens(text))
            if len(literal) >= 8:
                self.literals.add(literal)
                self.phrases = None
        if key and key not in self.exact:
            self.exact.add(key)
            self.phrases = None
            words = frozenset(key.split())
            self.longest = max(self.longest, len(key))
            self.widest = max(self.widest, len(words))
            for term in words:
                self.rows[term].append(len(self.values))
            self.values.append((key, words, re.findall(r"\d+", key)))

    def match(self, text, *, embedded=False):
        if not self.exact and not self.literals:
            return None
        key = _key(text)
        if not key:
            return None
        if key in self.exact:
            return "exact"
        terms = key.split()
        if embedded:
            if self.phrases is None:
                patterns = {v for v in self.exact if len(v) >= 8 or re.fullmatch(r"\d+ [+/^*\-] \d+", v)}
                self.phrases = _Phrases(patterns | self.literals)
            if self.phrases.contains(terms) or self.literals and self.phrases.contains(_literal_tokens(text)):
                return "embedded"
        words = set(terms)
        if len(words) * 0.84 > self.widest and len(key) * 0.86 > self.longest:
            return None
        numbers = re.findall(r"\d+", key)
        common = sorted((t for t in words if t in self.rows), key=lambda t: (len(self.rows[t]), t))
        candidates = set()
        for term in common[:5]:
            candidates.update(self.rows[term][:80])
        for i in sorted(candidates):
            known, tokens, operands = self.values[i]
            # Two numerical questions with different operands need not be duplicates.
            if operands != numbers:
                continue
            shared = len(words & tokens)
            overlap = shared / max(1, len(words) + len(tokens) - shared)
            if len(words) >= 6 and overlap >= 0.84:
                return "near"
            if (min(len(key), len(known)) >= 15 and min(len(key), len(known)) >= 0.86 * max(len(key), len(known))
                    and overlap >= 0.45 and SequenceMatcher(None, known[:1024], key[:1024]).ratio() >= 0.91):
                return "near"
        return None


def _prompt(row):
    if isinstance(row, str):
        return row
    if row.get("messages"):
        return " ".join(x["content"] for x in row["messages"] if x["role"] == "user")
    return row.get("question") or row.get("prompt") or ""


def _repeats(text):
    words = re.findall(r"\w+", text.casefold())
    if re.search(r"(\S{1,12})\1{6,}", text):
        return True
    if len(words) >= 4 and max(Counter(words).values()) >= max(4, len(words) * 0.7):
        return True
    if len(words) >= 9:
        trigrams = Counter(zip(words, words[1:], words[2:]))
        if max(trigrams.values()) >= 3 and len(trigrams) / (len(words) - 2) < 0.55:
            return True
    return False


def _source(candidate, rules, checks, reasons, flags):
    passage = candidate.get("source_text")
    quote = candidate.get("quote")
    answer = candidate["answer"]
    fragment = candidate.get("fragment_id", candidate.get("source_id"))
    citations = candidate.get("citations") or []
    if isinstance(citations, list):
        citations = citations + re.findall(r"\[(?:[Ии]сточник\s+|#)?([\w.-]{1,64})\]", answer)
    if not passage and not rules.get("must_cite") and not quote:
        return {}
    if not isinstance(passage, str) or not passage.strip():
        checks["source"] = False
        reasons.append("Нет исходного фрагмента для проверки")
        return {}
    result = {"fragment_id": fragment}
    if quote:
        checks["quote"] = isinstance(quote, str) and _canonical(quote) in _canonical(passage)
        if not checks["quote"]:
            reasons.append("Цитата не найдена в исходном фрагменте")
    if rules.get("must_cite") or (fragment is not None and citations):
        checks["citation"] = (isinstance(citations, list) and bool(citations) and fragment is not None
                              and all(str(c) == str(fragment) for c in citations))
        if not checks["citation"]:
            reasons.append("Нет корректной ссылки на выбранный фрагмент")
    terms = {word for word in _key(answer).split() if len(word) >= 4}
    text = _canonical(passage)
    result["term_coverage"] = sum(word in text for word in terms) / len(terms) if terms else None
    checks["source"] = True
    if len(terms) >= 3 and result["term_coverage"] < 0.2:
        flags.append("Очень мало общих слов с источником")
    flags.append("Проверьте фактическую опору ответа на источник")
    return result


class Reviewer:
    """Проверка не меняет индекс. Добавляйте выбранный вариант через add после отбора."""
    def __init__(self, tokenizer, context, heldout=(), *, min_tokens=1, max_tokens=None, language=None,
                 embedding_model=None):
        if type(context) is not int or context <= 0:
            raise ValueError("Нужна длина контекста ученика")
        self.codec = tokenizer if hasattr(tokenizer, "eos_id") else load_tokenizer(tokenizer)
        self.context = context
        self.min_tokens = min_tokens
        self.max_tokens = max_tokens if max_tokens is not None else context
        self.language = language
        self.existing = _Index()
        self.heldout = _Index(guard=True)
        self.protected = _Index(guard=True)
        self.embed = None
        self.vectors = []
        self.size = 0
        if embedding_model:
            from .knowledge import _bert
            self.embed = _bert(embedding_model)[0]
        for item in heldout:
            self.heldout.add(_prompt(item))
            if isinstance(item, dict):
                ref = item.get("expected") or item.get("answer")
                for answer in ref if isinstance(ref, list) else [ref]:
                    if isinstance(answer, str) and len(_key(answer)) >= 16:
                        self.protected.add(answer)

    def add(self, candidate):
        question = _prompt(candidate)
        self.existing.add(question)
        if self.embed:
            import numpy as np
            vector = self.embed([question])[0]
            if self.size % 256 == 0:
                self.vectors.append(np.empty((256, len(vector)), dtype=np.float32))
            self.vectors[-1][self.size % 256] = vector
            self.size += 1

    def is_protected(self, text: str) -> bool:
        """Check a prompt or source before sending it to a teacher."""
        return bool(self.heldout.match(text, embedded=True) or self.protected.match(text, embedded=True))

    def check(self, candidate, existing=(), *, alternative=False):
        result = dict(eligible=False, review_required=False, status="rejected", reasons=[], flags=[],
                      checks={}, student_tokens=0, answer_tokens=0, prompt_tokens=0, duplicate=False,
                      leakage=False, verified=False, correct=None)
        checks, flags, reasons = result["checks"], result["flags"], result["reasons"]
        try:
            parsed = parse_candidate(candidate)
        except (ValueError, TypeError, RecursionError) as exc:
            checks["structure"] = False
            reasons.append(str(exc) if isinstance(exc, ValueError) else "Неверная структура примера")
            return result
        checks["structure"] = True
        row = {**candidate, **parsed} if isinstance(candidate, dict) else parsed
        rules = row.get("constraints") or {}
        if not isinstance(rules, dict):
            checks["constraints"] = False
            reasons.append("Ограничения задания должны быть объектом")
            return result
        messages = parsed["messages"]
        question = _prompt(row)
        responses = [m["content"] for m in messages if m["role"] == "assistant"]
        answers = "\n".join(responses)
        entire = "\n".join(m["content"] for m in messages)
        checks["finish"] = (row.get("finish_reason") in (None, "stop", "eos", "end_turn", "eos_token", "completed",
                                                        "stop_sequence", "complete")
                            and not row.get("truncated") and not any(s.count("```") % 2 for s in responses))
        if not checks["finish"]:
            reasons.append("Ответ обрезан или не завершён штатно")
        checks["technical_tokens"] = not bool(_TECH.search(entire))
        if not checks["technical_tokens"]:
            reasons.append("В тексте есть служебные токены или скрытые рассуждения учителя")
        checks["encoding"] = not bool(re.search(r"(?:[ÐÑ][\u0080-\u00bf]){3,}|(?:[РС][\u0400-\u045f]){5,}", entire))
        if not checks["encoding"]:
            reasons.append("Похоже на ошибку декодирования текста")
        checks["nonempty"] = any(c.isalnum() for c in answers)
        if not checks["nonempty"]:
            reasons.append("В ответе нет букв или цифр")
        ids, mask = _encoded(self.codec, {"messages": json.dumps(messages, ensure_ascii=False)})
        targets = sum(mask)
        result.update(student_tokens=len(ids), answer_tokens=targets, prompt_tokens=len(ids)-targets,
                      response_tokens=targets-len(responses), context=self.context)
        checks["context"] = len(ids) <= self.context
        if not checks["context"]:
            reasons.append("Диалог с маркерами ролей и EOS не помещается в контекст ученика")
        lo = rules.get("min_tokens", self.min_tokens)
        hi = rules.get("max_tokens", self.max_tokens)
        checks["length"] = (type(lo) is int and type(hi) is int and lo >= 0
                            and lo <= result["response_tokens"] <= hi)
        if not checks["length"]:
            reasons.append("Неподходящая длина ответа в токенах ученика")
        checks["repetition"] = not any(_repeats(s) for s in responses)
        if not checks["repetition"]:
            reasons.append("В ответе обнаружены циклические повторы")
        if _canonical(row["question"]) == _canonical(row["answer"]):
            flags.append("Ответ повторяет вопрос")
        if any(pattern.search(entire) for pattern in PRIVATE.values()):
            flags.append("Возможно, в тексте есть персональные данные или секреты")
        visible = re.sub(r"```.*?```", "", answers, flags=re.S)
        language = rules.get("language") or row.get("language") or self.language
        ru, en = len(re.findall(r"[А-Яа-яЁё]", visible)), len(re.findall(r"[A-Za-z]", visible))
        if language in ("ru", "en") and ru+en >= 8:
            checks["language"] = (ru if language == "ru" else en) >= (ru+en) * 0.25
            if not checks["language"]:
                flags.append("Язык ответа требует проверки")
        if len(visible) >= 40 and sum(c.isalnum() for c in visible) < len(visible) * 0.25:
            flags.append("Высокая доля технических символов")
        if visible.rstrip().endswith((",", ":", ";", "…", "...", "—")):
            flags.append("Проверьте окончание ответа")
        overlap_q = set(_key(question).split())
        overlap_a = set(_key(answers).split())
        if len(overlap_q) >= 6 and len(overlap_a) >= 8 and not overlap_q.intersection(overlap_a):
            flags.append("У вопроса и ответа нет общих значимых слов")
        # Only the coordinator knows whether a previous variant for this exact slot passed.
        duplicate = None if alternative is True else self.existing.match(question)
        if alternative is not True and existing and not duplicate:
            index = _Index()
            for prior in existing:
                index.add(_prompt(prior))
            duplicate = index.match(question)
        result.update(duplicate=bool(duplicate), duplicate_kind=duplicate)
        if alternative is not True:
            checks["unique"] = not duplicate
        if duplicate:
            reasons.append("Вопрос совпадает с уже отобранным или очень похож на него")
        if alternative is not True and self.embed and self.size and not duplicate:
            vector = self.embed([question])[0]
            score = max(float((block[:min(256, self.size - i*256)] @ vector).max())
                        for i, block in enumerate(self.vectors))
            result["semantic_similarity"] = score
            if score >= 0.96:
                flags.append("Вопрос семантически близок к отобранному. Проверьте дубликат")
        leak = any(self.is_protected(m["content"]) for m in messages)
        if not leak and isinstance(row.get("source_text"), str):
            leak = self.is_protected(row["source_text"])
        checks["heldout"] = not leak
        result["leakage"] = leak
        if leak:
            reasons.append("Обнаружено пересечение с контрольным набором")
        formal = assess_answer(row)
        for key, values in (("flags", flags), ("reasons", reasons)):
            values.extend(formal[key])
        checks.update(formal["checks"])
        result["correct"] = formal["correct"]
        if source := _source(row, rules, checks, reasons, flags):
            result["source"] = source
        if not formal["verified"] and not reasons:
            flags.append("Правильность открытого ответа требует ручной проверки")
        result["eligible"] = not reasons
        result["review_required"] = bool(flags) and not reasons
        result["verified"] = formal["verified"] and not flags and not reasons
        result["status"] = "rejected" if reasons else "review" if flags else "passed"
        return result
