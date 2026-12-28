"""Источники для уроков и независимые закрытые вопросы. Два потока не смешиваются."""
import heapq
import random
import re
from contextlib import closing
from itertools import batched
from pathlib import Path

from .common import bounded_int, readonly, reviewed
from .knowledge import _terms


CATEGORIES = (
    "Грамматика", "Общение", "Следование инструкциям", "Простая математика",
    "Физика", "Пересказ", "Программирование", "Понимание вопросов",
    "Использование контекста", "Склонность к повторениям", "Фактические ошибки",
)
_HEADING = re.compile(r"^(?:#{1,6}\s+|§\s*\d|(?:глава|раздел|параграф|тема)\s+[\dIVX]+|"
                      r"(?:\d+\.){1,3}\d+\s+[А-ЯA-ZЁ])", re.I)
_DEFINE = re.compile(r"\b(?:называют|называется|называются|определяется как|означает|понимают)\b"
                     r"|\s[—–-]\s+(?:это\s+)?\w+|\bis defined as\b", re.I)
_FACT = re.compile(r"\d|\b(?:был[аои]?|составляет|находится|происходит|состоит|имеет|образуется|является|is|are)\b", re.I)
_FORMULA = re.compile(r"[\w)\]}]\s*(?:=|≈|≤|≥|≠|∝|→)\s*[\w({\[\-+\\]|\$[^$]+\$|\\(?:frac|sqrt|sum)\b")


def _lines(text):
    """Offsets are positions in the original cleaned document, not a normalized copy."""
    for line in re.finditer(r"[^\r\n]+", text):
        raw = line.group()
        body = raw.strip()
        if not body:
            continue
        at = line.start() + len(raw) - len(raw.lstrip())
        if len(body) <= 180 and _HEADING.search(body):
            yield at, at + len(body), True
            continue
        start = 0
        for gap in re.finditer(r'(?<=[.!?…])\s+(?=[А-ЯЁA-Z«“"])', body):
            if re.search(r"\b(?:[А-ЯЁA-Z]|им|г|ст|см|стр|рис|др)\.$", body[max(0, gap.start()-8):gap.start()]):
                continue
            yield at+start, at+gap.start(), False
            start = gap.end()
        yield at+start, at+len(body), False


def _sections(text, maximum, chapter):
    begin = last = None
    for lo, hi, heading in _lines(text):
        if begin is not None and (heading or hi - begin > maximum or "\n\n" in text[last:lo]):
            yield begin, last, chapter
            begin = None
        if heading:
            chapter = text[lo:hi].lstrip("# ").strip()
        elif hi - lo <= maximum:
            if begin is None:
                begin = lo
            last = hi
    if begin is not None:
        yield begin, last, chapter
    yield None, None, chapter


def _annotate(text):
    labels = dict(definitions=[], facts=[], formulas=[])
    for lo, hi, heading in _lines(text):
        sentence = text[lo:hi]
        if heading or sentence.endswith("?"):
            continue
        if _FORMULA.search(sentence):
            labels["formulas"].append(sentence)
        elif _DEFINE.search(sentence):
            labels["definitions"].append(sentence)
        elif len(sentence) >= 12 and _FACT.search(sentence):
            labels["facts"].append(sentence)
    return {k: v[:6] for k, v in labels.items()}


def _rows(db, meta, terms, limit, rng):
    query = "SELECT id,source,position,text,family FROM docs WHERE split='train'"
    n = meta["count"]
    if terms or n <= max(2000, limit * 8) or meta["train"] < n // 4:
        yield from db.execute(query + " ORDER BY id")
    else:
        # Для небольшой выборки из миллионов документов не считываем весь корпус.
        indices = sorted(rng.sample(range(1, n + 1), min(n, max(256, limit * 8))))
        for group in batched(indices, 500):
            placeholders = ",".join("?" for _ in group)
            yield from db.execute(query + f" AND id IN ({placeholders}) ORDER BY id", group)


def _keep(heap, item, limit):
    if len(heap) < limit:
        heapq.heappush(heap, item)
    elif item > heap[0]:
        heapq.heapreplace(heap, item)


def passages(dataset: Path, limit: int, max_chars: int, seed: int, query: str = ""):
    bounded_int(limit, 1, 5000, "Число фрагментов")
    bounded_int(max_chars, 32, 32_768, "Длина фрагмента")
    if not isinstance(query, str) or len(query) > 1000:
        raise ValueError("Запрос фрагментов должен содержать до 1000 символов")
    rng = random.Random(bounded_int(seed, 0, 2**63 - 1, "Seed"))
    meta = reviewed(dataset)
    terms = {s[:6] for s in _terms(query)[:32]}
    candidates, more = [], []
    previous, chapter = None, None
    with closing(readonly(dataset / "documents.sqlite3")) as db:
        for row in _rows(db, meta, terms, limit, rng):
            group = (row["source"], row["family"])
            if group != previous:
                chapter = None
            previous = group
            best = None
            for lo, hi, chapter in _sections(row["text"], max_chars, chapter):
                if lo is None:
                    break
                text = row["text"][lo:hi]
                if len(text) < 4:
                    continue
                lower = ((chapter or "") + " " + text).casefold().replace("ё", "е")
                matches = sum(t in lower for t in terms)
                if terms and not matches:
                    continue
                entry = (matches, rng.random(), row["id"], lo, hi, chapter)
                if best is None or entry > best:
                    if best is not None:
                        _keep(more, best, limit)
                    best = entry
                else:
                    _keep(more, entry, limit)
            if best is not None:
                _keep(candidates, best, limit)
        chosen, seen = [], set()
        for _, _, doc_id, start, end, chapter in sorted(candidates, reverse=True) + sorted(more, reverse=True):
            src = db.execute("SELECT source,position,substr(text,?,?) AS text FROM docs WHERE id=?",
                             (start+1, end-start, doc_id)).fetchone()
            text = src["text"]
            canonical = " ".join(text.casefold().split())
            if canonical in seen:
                continue
            seen.add(canonical)
            chosen.append(dict(text=text, doc_id=doc_id, source=src["source"], position=src["position"],
                               start=start, end=end, chapter=chapter, **_annotate(text)))
            if len(chosen) == limit:
                break
    return chosen



_PLURALS = [
    ("город", "города"), ("окно", "окна"), ("книга", "книги"), ("площадь", "площади"),
    ("музей", "музеи"), ("письмо", "письма"), ("море", "моря"), ("стол", "столы"),
    ("слово", "слова"), ("дерево", "деревья"), ("стул", "стулья"), ("цветок", "цветы"),
]
_REPLIES = [
    ("Спасибо за помощь!", "Рад был помочь!", "Хватит отвлекать."),
    ("Извини, что опоздал.", "Спасибо, что предупредил.", "Надоел уже."),
    ("Можно спросить?", "Конечно, слушаю.", "Отстань."),
    ("Я волнуюсь перед выступлением.", "Давай порепетируем вместе.", "Какая глупость!"),
    ("Мы выиграли конкурс!", "Поздравляю, вы молодцы!", "Мне это неинтересно."),
    ("Поможешь найти ошибку?", "Давай посмотрим вместе.", "Разбирайся сам."),
    ("Хорошего дня!", "Спасибо, и тебе!", "Не мешай."),
    ("Мне трудно понять правило.", "Попробую объяснить иначе.", "Как можно не понимать?"),
    ("Я случайно удалил пример.", "Давай попробуем его восстановить.", "Ты вечно всё портишь."),
    ("Покажешь дорогу к музею?", "Да, пройдём вместе до угла.", "Мне-то что?"),
    ("Меня зовут Аня.", "Приятно познакомиться!", "Не спрашивал."),
    ("Мы закончили раньше срока.", "Спасибо за слаженную работу!", "Давно пора."),
]
_FACTS = [
    ("Сколько сторон у треугольника?", "3"), ("Сколько углов у квадрата?", "4"),
    ("Сколько минут в одном часе?", "60"), ("Сколько часов в сутках?", "24"),
    ("Сколько сантиметров в метре?", "100"), ("Сколько метров в километре?", "1000"),
    ("Сколько секунд в двух минутах?", "120"), ("Сколько букв в русском алфавите с буквой ё?", "33"),
    ("Сколько рёбер у куба?", "12"), ("Сколько граней у куба?", "6"),
    ("Сколько вершин у куба?", "8"), ("Сколько месяцев в году?", "12"),
    ("Сколько дней в обычной неделе?", "7"), ("Сколько граммов в килограмме?", "1000"),
    ("Сколько миллиметров в сантиметре?", "10"), ("Сколько сторон у пятиугольника?", "5"),
    ("Сколько сантиметров в дециметре?", "10"), ("Сколько минут в трёх часах?", "180"),
    ("Сколько часов в двух сутках?", "48"), ("Сколько дней в невисокосном году?", "365"),
    ("Сколько градусов в прямом угле?", "90"), ("Сколько дней в феврале високосного года?", "29"),
    ("Сколько секунд в одном часе?", "3600"), ("Сколько сторон у шестиугольника?", "6"),
]
_NAMES = ["Маша", "Ира", "Кира", "Вера", "Настя", "Юля", "Аня", "Лена", "Лиза", "Саша", "Катя", "Зоя"]
_OBJECTS = ["лист", "лампа", "мост", "река", "карта", "берег", "парус", "чай", "лес", "мяч", "книга", "окно"]


def _case(k, i, rng):
    a, b = rng.sample(range(2, 19), 2)
    name, other = rng.sample(_NAMES, 2)
    words = rng.sample(_OBJECTS, 3)
    rules = {}
    if k == 0:
        first, second = _PLURALS[i % len(_PLURALS)]
        if i < len(_PLURALS):
            prompt, expected = f"Поставь «{first}» во множественное число, именительный падеж.", second
        else:
            prompt, expected = f"Поставь «{second}» в единственное число, именительный падеж.", first
        prompt += " Только слово."
        rules = {"exact_words": 1}
    elif k == 1:
        line, polite, rude = _REPLIES[i % len(_REPLIES)]
        expected = str(rng.choice((1, 2)))
        choices = (polite, rude) if expected == "1" else (rude, polite)
        task = "Выбери вежливый ответ." if i < len(_REPLIES) else "Как ответить доброжелательно?"
        prompt = f"Реплика «{line}» {task} 1) {choices[0]} 2) {choices[1]} Напиши только номер."
        rules = {"format": "number"}
    elif k == 2:
        prompt = f"Даны слова «{', '.join(words)}». Напиши последнее и первое через пробел. Без кавычек и точки."
        expected = words[2] + " " + words[0]
        rules = {"exact_words": 2, "starts_with": words[2], "ends_with": words[0]}
    elif k == 3:
        expression, expected = ((f"{a} + {b}", a+b), (f"{a*b} / {a}", b),
                                (f"{a} × {b}", a*b), (f"{a+b} − {b}", a))[i % 4]
        prompt = f"Вычисли {expression}. Напиши только число."
        rules = {"format": "number", "expression": expression}
    elif k == 4:
        task, value, unit, expression = (
            (f"Тело проходит равномерно {a*b} м за {b} с. Найди скорость.", a, "м/с", f"{a*b}/{b}"),
            (f"Тело массой {a} кг получает ускорение {b} м/с². Найди модуль равнодействующей.", a*b, "Н", f"{a}*{b}"),
            (f"На резисторе {a} Ом сила тока {b} А. Чему равно напряжение?", a*b, "В", f"{a}*{b}"),
            (f"Постоянная сила {a} Н направлена вдоль перемещения {b} м. Найди работу.", a*b, "Дж", f"{a}*{b}"),
        )[i % 4]
        prompt = f"{task} Ответь числом и единицей {unit}."
        expected, rules = f"{value} {unit}", {"unit": unit, "expression": expression}
    elif k == 5:
        title, opposite, passage = rng.choice([
            ("Книги снова доступны", "Библиотеку закрыли навсегда",
             f"В посёлке завершили ремонт библиотеки. Вчера {name} первой взяла там книгу."),
            ("Поход перенесли", "Группа ушла в поход",
             f"{name} собрала рюкзак. Ночью начался ливень. Группа решила пойти в горы на следующей неделе."),
            ("Потерянный ключ нашёлся", "Пришлось менять замок",
             f"{name} долго искала ключ. Перед звонком мастеру {other} обнаружила его в кармане куртки."),
            ("Сад спасли от засухи", "Растения погибли",
             f"За всё лето не было дождя. {name} и {other} наладили полив. К осени сад дал урожай."),
        ])
        expected = str(rng.choice((1, 2)))
        choices = (title, opposite) if expected == "1" else (opposite, title)
        prompt = f"{passage} Какой заголовок передаёт итог? 1) {choices[0]}. 2) {choices[1]}. Напиши номер."
        rules = {"format": "number"}
    elif k == 6:
        code, expected = ((f"len('{words[0]}')", len(words[0])), (f"[{a}, {b}][1]", b),
                          (f"sum(range({a}))", a*(a-1)//2), (f"{a} % {b}", a % b))[i % 4]
        prompt = f"Что выведет Python 3 при вызове print({code})? Ответь только числом."
        rules = {"format": "number"}
    elif k == 7:
        prompt = (f"{name} пришла к вокзалу раньше, чем {other}. {other} взяла билеты. "
                  "Кто пришёл первой? Укажи только имя." if i % 2 else
                  f"{name} прочитала книгу, а {other} посмотрела фильм. Кто читал? Только имя.")
        expected, rules = name, {"exact_words": 1}
    elif k == 8:
        key = str(rng.randint(100, 999))
        prompt = (f"Для {name} указан номер {a}, для {other} — {key}. Исправление: у {name} теперь номер {b}. "
                  f"Какой номер у {other}? Только число.")
        expected, rules = key, {"format": "number"}
    elif k == 9:
        expected = words[0]
        prompt = f"В записи «{', '.join(words + [words[0]]*3)}» одно слово повторяется. Напиши его ровно один раз."
        rules = {"exact_words": 1, "contains": expected}
    else:
        question, expected = _FACTS[i]
        prompt = question + " Напиши только число."
        rules = {"format": "number"}
    return dict(prompt=prompt, expected=str(expected), constraints=rules, category=CATEGORIES[k], language="ru")


def _english_case(k, i, rng):
    from ..locale import english
    a, b = rng.randint(2, 40), i + 2
    name = rng.choice(("Ari", "Mae", "Niko", "Lee"))
    color = rng.choice(("brown", "orange", "teal", "grey"))
    word = rng.choice(("box", "pen", "lamp", "kite"))
    question, answer = (
        (f"Choose was or were. The {b} lamps ___ bright. One word.", "were"),
        (f"A visitor asks about room {b}. Which is polite? A Go away. B Please follow me. One letter.", "B"),
        (f"Reverse these two words, with one space and no punctuation: {color} room{b}", f"room{b} {color}"),
        (f"What is {a} plus {b}? Number only.", str(a+b)),
        (f"A cart moves {a*b} meters in {b} seconds. Average speed in m/s? Number only.", str(a)),
        (f"{name} left {b} books at home and ran to work. Give only the number of books left.", str(b)),
        (f"What does Python print for print({b} % 2)? Just the number.", str(b % 2)),
        (f"Who carried the {b} parcels? {name} did. Reply with the name alone.", name),
        (f"Code {b} means {color}. Code {b+1} means gold. Give only the color of code {b}.", color),
        (f"Write the word {word} once even though I repeat it {b} times. Nothing else.", word),
        (f"Does a square have {b+4} sides? Answer yes or no.", "no"),
    )[k]
    return dict(prompt=question, expected=answer, constraints={}, category=english(CATEGORIES[k]), language="en")


def heldout_cases(seed: int, count: int = 24, language="ru"):
    """Closed classroom exercises. These measure a narrow rule, not model intelligence."""
    rng = random.Random(bounded_int(seed, 0, 2**63 - 1, "Seed"))
    bounded_int(count, 1, len(CATEGORIES) * len(_FACTS), "Число контрольных вопросов")
    pools = [rng.sample(range(len(_FACTS)), len(_FACTS)) for _ in CATEGORIES]
    answers, prompts = [], set()
    for i in range(len(_FACTS)):
        for k in rng.sample(range(len(CATEGORIES)), len(CATEGORIES)):
            for _ in range(128):
                case = (_english_case if language == "en" else _case)(k, pools[k][i], rng)
                if case["prompt"] not in prompts:
                    break
            else:
                raise ValueError("Не удалось подобрать уникальное задание. Измените seed")
            prompts.add(case["prompt"])
            answers.append(case)
            if len(answers) == count:
                return answers
