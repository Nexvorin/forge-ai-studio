"""Immutable study plans and private held-out sets. The teacher only receives task material."""
import json
import time

from .. import data
from ..paths import identifier
from ..planning import check_prompt, model_with_weights, number
from ..store import dump, log, new_id, title
from .teachers import pin, teacher, text

TASKS = ("Вопрос и ответ", "Инструкция", "Многоходовой диалог", "Краткое объяснение", "Подробное объяснение",
         "Пересказ", "Исправление ошибок", "Заполнение пропусков", "Классификация", "Перевод",
         "Продолжение текста", "Задача по математике", "Объяснение формулы", "Программирование",
         "Поиск ошибок в коде", "Вопросы по документу", "Ответ по источнику", "Сравнение понятий", "Логика",
         "Выбор верного ответа", "Признание нехватки данных", "Перефразирование", "Несколько условий")
DEFAULT_BUDGET = {"seconds": 10800, "tokens": 100000, "disk_gb": 8, "energy_kwh": None,
                  "cycles": 1, "min_gain": 0.01, "failures": 3}
LIMITS = {"seconds": (1, 31_536_000), "tokens": (1, 10**10), "disk_gb": (.001, 100_000),
          "energy_kwh": (.000001, 100000), "cycles": (1, 100), "min_gain": (0, 1), "failures": (1, 50)}


def limit_settings(values):
    limits = {}
    for key, (lo, hi) in LIMITS.items():
        value = values.get(key, DEFAULT_BUDGET[key])
        limits[key] = None if key == "energy_kwh" and value is None else number(
            value, lo, hi, key, integer=key in ("cycles", "tokens", "failures"))
    return limits


def plan_rows(raw, count, goal):
    raw = raw or [dict(topic=goal[:180], count=count)]
    if not isinstance(raw, list) or not 1 <= len(raw) <= 50:
        raise ValueError("Укажите от 1 до 50 этапов учебной программы.")
    result = []
    for i, row in enumerate(raw):
        if not isinstance(row, dict):
            raise ValueError("Проверьте этапы программы.")
        result.append(dict(
            topic=title(row["topic"]), skill=text(row.get("skill", ""), 1024), subtopic=text(row.get("subtopic", ""), 512),
            count=number(row["count"], 1, 100_000, "Размер этапа", integer=True),
            task=title(row.get("task") or TASKS[0]), level=number(row.get("level", min(i+1, 5)), 1, 5, "Уровень", integer=True),
            criterion=text(row.get("criterion", ""), 1024), length=text(row.get("length", ""), 128),
            weight=number(row.get("weight", 1), .00001, 100_000, "Вес"),
            lr=number(row.get("lr", .0001), 1e-8, .1, "Скорость обучения"),
            steps=number(row.get("steps", 20), 1, 10_000_000, "Шаги", integer=True),
            repeats=number(row.get("repeats", 1), 1, 1000, "Повторы", integer=True)))
    if sum(r["count"] for r in result) != count:
        raise ValueError("Сумма примеров на этапах должна совпадать с общим количеством.")
    return result


def fixed_tasks(raw, count):
    if isinstance(raw, str):
        rows = []
        for line in raw.splitlines():
            if line.strip():
                question, sep, expected = line.partition("\t" if "\t" in line else " ||| ")
                if sep and not expected.strip():
                    raise ValueError("После разделителя укажите эталонный ответ.")
                rows.append({"question": question.strip(), "expected": expected.strip()})
        raw = rows
    if not isinstance(raw, list) or len(raw) > count:
        raise ValueError("Число своих заданий не может превышать размер программы.")
    result = []
    for v in raw:
        if isinstance(v, str):
            v = {"question": v}
        if not isinstance(v, dict):
            raise ValueError("В каждой строке нужен вопрос.")
        q = check_prompt(v["question"])
        expected = text(v.get("expected", ""), 4096)
        constraints = v.get("constraints", {})
        if not isinstance(constraints, dict) or len(dump(constraints)) > 4096 or len(q) > 16384:
            raise ValueError("Сократите вопрос или его ограничения.")
        result.append(dict(question=q, expected=expected, constraints=constraints))
    return result


def get_study(store, key, *, private=False):
    with store.connection() as db:
        r = db.execute("SELECT * FROM studies WHERE id=?", (identifier(key),)).fetchone()
        if not r:
            raise ValueError("Эксперимент дистилляции не найден.")
        result = dict(r)
    for name in ("params", "tests", "final"):
        result[name] = json.loads(result[name])
    if not private:
        result["tests"] = len(result["tests"])
        result["final"] = len(result["final"])
    return result


def create(store, p):
    name = title(p["name"])
    student = model_with_weights(store, p["student"])
    meta = student["meta"]
    if meta.get("inference_only"):
        raise ValueError("Для ученика нужны обучаемые веса и токенизатор.")
    version, weights = pin(store, student["id"], p.get("checkpoint"))
    choices = p["teachers"]
    if not isinstance(choices, list) or not 1 <= len(choices) <= 8 or len(set(choices)) != len(choices):
        raise ValueError("Выберите от 1 до 8 разных профилей учителя.")
    teachers = [teacher(store, key) for key in choices]
    judge = teacher(store, p["judge"]) if p.get("judge") else None
    if p.get("license_confirmed") is not True:
        raise ValueError("Проверьте лицензии моделей и источников и подтвердите возможность обучения.")
    sources = p.get("sources", [])
    if not isinstance(sources, list) or len(sources) > 20 or len(set(sources)) != len(sources):
        raise ValueError("Выберите до 20 разных наборов.")
    for source in sources:
        entry = store.item(source, "dataset")["meta"]
        if entry.get("review_required") or not entry.get("train"):
            raise ValueError("В качестве источников нужны проверенные обучающие данные.")
    goal = text(check_prompt(p.get("goal")), 4000)
    count = number(p.get("count", 50), 1, 100_000, "Число примеров", integer=True)
    rows = plan_rows(p.get("plan"), count, goal)
    seed = number(p.get("seed", 42), 0, 2**31-1, "Seed", integer=True)
    variants = number(p.get("variants", 1), 1, 8, "Число вариантов", integer=True)
    method = p.get("method", "sequence")
    if method not in ("sequence", "multi"):
        raise ValueError("Неизвестный метод дистилляции.")
    if method == "multi" and variants < 2:
        raise ValueError("Для выбора лучшего ответа нужны хотя бы два варианта.")
    language = p.get("language", "ru")
    if language not in ("ru", "en", "any"):
        raise ValueError("Выберите язык примеров.")
    context = number(p.get("context") or min(meta["config"]["context"], 512), 2, meta["config"]["context"],
                     "Контекст ученика", integer=True)
    min_tokens = number(p.get("min_tokens", 1), 1, context, "Минимум токенов", integer=True)
    maximum = number(p.get("max_tokens") or context - 1, min_tokens, context, "Максимум токенов", integer=True)
    params = dict(student=student["id"], student_name=student["name"], checkpoint=version, weights=weights,
                  tokenizer=meta["tokenizer_id"], tokenizer_hash=meta["tokenizer_hash"], context=context,
                  teachers=teachers, judge=judge, goal=goal, sources=sources, method=method, plan=rows,
                  seed=seed, count=count, language=language, license_confirmed=True, template_version=1,
                  min_tokens=min_tokens, max_tokens=maximum, variants=variants,
                  template=text(p.get("template", ""), 8192), style=text(p.get("style", ""), 1024),
                  fixed=fixed_tasks(p.get("fixed", []), count), budget=limit_settings(p.get("budget", {})),
                  short_pct=number(p.get("short_pct", 70), 0, 100, "Доля коротких ответов"),
                  diversity=number(p.get("diversity", 1), 0, 2, "Разнообразие"),
                  source_chars=number(p.get("source_chars", 1500), 64, 20000, "Размер фрагмента", integer=True),
                  category=text(p.get("category", ""), 180), profile=text(p.get("profile", ""), 180),
                  embedding_model=text(p.get("embedding_model", ""), 2048),
                  tariff=store.settings().get("tariff"))
    if len(dump(params)) > 4_000_000:
        raise ValueError("Для такого количества исходных заданий подключите набор данных.")
    parent = get_study(store, p["parent"], private=True) if p.get("parent") else None
    if parent:
        tests, final = parent["tests"], parent["final"]
    else:
        n = number(p.get("test_count", 22), 1, 110, "Число заданий для диагностики", integer=True)
        nf = number(p.get("final_count", 22), 1, 110, "Число заданий для финала", integer=True)
        cases = data.heldout_cases(seed ^ 0x61D451, n + nf, language)
        tests, final = cases[:n], cases[n:]
        if p.get("suite"):
            suite = store.item(p["suite"], "suite")
            tests = suite["meta"]["cases"]
            if {q["prompt"].casefold().strip() for q in tests} & {q["prompt"].casefold().strip() for q in final}:
                raise ValueError("Вопросы собственной проверки пересекаются с финальной серией.")
    key = new_id()
    with store.connection(write=True) as db:
        db.execute("""INSERT INTO studies(id,name,version,parent,created,params,tests,final)
                      VALUES(?,?,?,?,?,?,?,?)""", (key, name, parent["version"]+1 if parent else 1,
                      parent["id"] if parent else None, time.time(), dump(params), dump(tests), dump(final)))
        log(db, "Создан эксперимент дистилляции · " + name)
    return get_study(store, key)


def list_studies(store):
    with store.connection() as db:
        rows = db.execute("""SELECT id,name,created,version,parent,phase,snapshot,
            json_extract(params,'$.student') AS student, json_extract(params,'$.count') AS count,
            json_extract(params,'$.profile') AS profile FROM studies ORDER BY created DESC""")
        return dict(studies=[dict(r) for r in rows], tasks=TASKS, categories=data.CATEGORIES, defaults=DEFAULT_BUDGET)


def stage_of(params, index):
    for stage, row in enumerate(params["plan"]):
        if index < row["count"]:
            return stage, row
        index -= row["count"]
    raise ValueError("Пример находится за границами учебной программы.")
