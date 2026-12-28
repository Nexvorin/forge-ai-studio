"""Reproducible, offline routing exercise through Forge Studio's real CPU queue.

Run tests/experiments/skill.py in the Studio Python environment. Each invocation
owns a fresh trial under build/reforge/experiments/skill. No previous runs,
weights, student history or chat data participate.
"""
from collections import Counter
from importlib import metadata
import hashlib
import json
import os
from pathlib import Path
import random
import sys
import time


ROOT = Path(__file__).resolve().parents[2] / "build/reforge/experiments/skill"
SEED = 20261224
CONFIG = dict(layers=2, width=80, heads=4, kv_heads=2, ffn=224, context=96, dropout=0.08)
TRAIN = dict(device="cpu", precision="fp32", threads=1, mode="sft", whole_examples=True,
             seed=SEED, batch_size=8, accumulation=1, steps=1200, lr=0.002, weight_decay=0.03,
             clip=1.0, warmup_steps=60, schedule="cosine", eval_interval=80, eval_batches=16,
             save_interval=240, save_seconds=0, keep=32, log_interval=10, prefetch=False,
             prompts=["Не приходит код на телефон.", "Прошу заменить рюкзак по размеру."],
             sample_interval=240, sample_tokens=20)
DECODE = dict(device="cpu", threads=1, seed=SEED, chat=True, temperature=0, max_tokens=20,
              top_k=0, top_p=1.0, repetition_penalty=1.0)
TOKENIZER = dict(algorithm="byte_bpe", vocab_size=768)

# A fixed, reviewed set of label-preserving sentence frames. Validation is held
# out by frame, while the independently written evaluation prompts below never
# enter the dataset at all.
FRAMES = [
    "Здравствуйте, {}.", "Помогите, пожалуйста, {}.", "У меня проблема: {}.",
    "Что делать, если {}?", "Подскажите, почему {}?", "Вопрос по заказу: {}.",
    "Пишу вам, потому что {}.", "Недавно заметил, что {}.", "Скажите, как быть, если {}?",
    "Прошу разобраться — {}.",
]
VALIDATION = ["Пожалуйста, проверьте: {}.", "Куда обратиться, когда {}?"]
TOPICS = {
    "касса": [
        "деньги списали дважды", "оплата картой не проходит", "мне не пришёл чек",
        "в счёте указана неверная сумма", "с карты сняли лишние деньги",
        "не вижу платёж в истории", "платёж отклонён банком", "цена в чеке выше ожидаемой",
        "часть суммы списали второй раз", "нужен счёт для бухгалтерии",
        "картой не удаётся оплатить покупку", "в чеке ошибка", "банк отклонил оплату",
        "после покупки нет электронного чека", "не могу оплатить заказ", "платёж завис",
    ],
    "доставка": [
        "курьер опаздывает", "посылку не привезли", "указан неверный адрес",
        "нужно изменить адрес получения", "курьер не позвонил", "посылка задерживается",
        "не меняется статус отправления", "трек не отслеживается", "курьер приехал слишком рано",
        "заказ в пути уже неделю", "нужно перенести время приезда курьера",
        "посылка ушла в другой город", "пункт выдачи закрыт", "срок прибытия прошёл",
        "в адресе ошибка", "номер отправления не найден",
    ],
    "доступ": [
        "забыт пароль", "не приходит код подтверждения", "мой профиль заблокирован",
        "не могу войти в аккаунт", "нужно сменить пароль", "не открывается личный кабинет",
        "ссылка для входа устарела", "не удаётся войти по номеру телефона",
        "логин не распознаётся", "код из смс неверный", "аккаунт заблокировали",
        "сброс пароля не работает", "вход недоступен", "нужно восстановить профиль",
        "не помню логин", "пароль больше не подходит",
    ],
    "обмен": [
        "хочу вернуть куртку", "не подошёл размер", "товар оказался с браком",
        "нужно заменить товар", "получен другой цвет", "нужен возврат обуви",
        "хочу поменять рубашку", "у покупки дефект", "размер оказался слишком большим",
        "товар сломан", "хочу вернуть покупку", "прислали бракованную вещь",
        "хочу заменить на другой цвет", "нужно оформить возврат товара",
        "товар не подходит по размеру", "изделие с дефектом",
    ],
}

# Eight novel situations with recognizable vocabulary and four less direct
# paraphrases per class. All 48 are frozen together before training starts.
HELD_OUT = {
    "касса": (
        [
            "Похоже, с моей карты дважды сняли за один заказ.",
            "Оплатить удалось сразу, а чек где искать?",
            "Платёж был утром, почему его до сих пор нет в истории?",
            "Вместо трёхсот рублей списали пятьсот!",
            "Как запросить повторный электронный чек?",
            "Сегодня у вас снова не проходит оплата?",
            "В полученном счёте забыли учесть скидку.",
            "Третий раз подряд банк отклоняет мою карту.",
        ],
        [
            "Баланс уменьшился на двойную стоимость одного рюкзака.",
            "Выпишите для фирмы документ с итоговой стоимостью.",
            "Транзакция зависла на последнем экране.",
            "Дважды вижу расход за единственную покупку.",
        ],
    ),
    "доставка": (
        [
            "Можно попросить курьера приехать вечером?",
            "Адрес на посылке старый, я уже переехал.",
            "Трек показывает, что коробка осталась на складе.",
            "Мой заказ в пути с понедельника, когда его привезут?",
            "Посылку обещали вчера, но я всё ещё жду.",
            "Откройте другой пункт выдачи для моего заказа.",
            "Все ещё нет звонка от курьера.",
            "Кто может уточнить статус отправления?",
        ],
        [
            "Ваш водитель никак не найдёт мой дом.",
            "Буду дома только после девяти, передайте это водителю.",
            "Заказали неделю назад, до нас ничего не доехало.",
            "Перенаправьте коробку в соседний район.",
        ],
    ),
    "доступ": (
        [
            "С утра никак не войти на сайт.",
            "При смене пароля не пришло смс.",
            "Разблокируйте мой аккаунт, я могу подтвердить личность.",
            "Отправьте ещё один код подтверждения.",
            "Где можно посмотреть свой логин?",
            "Личный кабинет открывается только на старом телефоне.",
            "Какой пароль теперь указывать при входе?",
            "Забыл, как восстановить профиль после блокировки.",
        ],
        [
            "Сайт перестал меня узнавать после смены телефона.",
            "Очередная попытка авторизации закончилась ошибкой.",
            "Для подтверждения личности жду шесть цифр уже полчаса.",
            "Мои учётные данные больше не действуют.",
        ],
    ),
    "обмен": (
        [
            "Купленные вчера ботинки не подошли по размеру.",
            "Могу ли я вернуть нераспакованный чайник?",
            "Вместо синего прислали красный, хочу заменить.",
            "На сумке заметил дефект, нужна новая.",
            "Куда отправить товар с браком?",
            "Поменяйте, пожалуйста, маленькую куртку на большую.",
            "Нужен бланк для возврата платья.",
            "Присланный прибор сломан, заберите его обратно.",
        ],
        [
            "Швы на новой рубашке уже разошлись.",
            "Вместо этой пары хотелось бы такую же на номер меньше.",
            "Заберите неподходящее кресло обратно в магазин.",
            "Дайте исправную лампу взамен разбитой.",
        ],
    ),
}


def dumps(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":"), sort_keys=True)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2), "utf8", newline="\n")


def response(label):
    return dumps({"отдел": label})


def samples():
    rows, cases = [], []
    for label, topics in TOPICS.items():
        for split, frames in (("train", FRAMES), ("val", VALIDATION)):
            for frame in frames:
                for topic in topics:
                    rows.append(dict(messages=[dict(role="user", content=frame.format(topic)),
                                               dict(role="assistant", content=response(label))],
                                     split=split, synthetic=True,
                                     origin=dict(generator="skill.py", template=frame, topic=topic, seed=SEED)))
        for category, prompts in zip(("Знакомая лексика", "Перефразировки"), HELD_OUT[label], strict=True):
            for prompt in prompts:
                cases.append(dict(prompt=prompt, expected=response(label), category=category))
    prompts = ([r["messages"][0]["content"] for r in rows] + [r["prompt"] for r in cases] + TRAIN["prompts"])
    if len({" ".join(s.casefold().split()) for s in prompts}) != len(prompts):
        raise ValueError("Обнаружен повтор запроса.")
    random.Random(SEED).shuffle(rows)
    return rows, cases


def isolate():
    if not ROOT.is_absolute() or not ROOT.anchor or not Path(ROOT.anchor).is_dir():
        raise RuntimeError("Для отдельной библиотеки эксперимента нужен локальный диск.")
    if ROOT.resolve() != ROOT:
        raise RuntimeError("Каталог эксперимента перенаправлен.")
    ROOT.mkdir(parents=True, exist_ok=True)
    for i in range(1, 10000):
        run = ROOT / f"trial-{i:03d}"
        try:
            run.mkdir()
            break
        except FileExistsError:
            continue
    else:
        raise FileExistsError(ROOT)
    temp = run / "cache" / "Temp"
    temp.mkdir(parents=True)
    os.environ.update(FORGE_HOME=str(run / "library"), FORGE_CACHE=str(run / "cache"),
                      FORGE_AI_ROOT=str(run / "ai"), TEMP=str(temp), TMP=str(temp),
                      CUDA_VISIBLE_DEVICES="-1", HF_HUB_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1",
                      HF_HOME=str(run / "cache" / "hf"), TOKENIZERS_PARALLELISM="false",
                      PYTHONDONTWRITEBYTECODE="1", PYTHONUTF8="1", PYTHONHASHSEED="0",
                      OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", RAYON_NUM_THREADS="1",
                      OPENBLAS_NUM_THREADS="1", NUMEXPR_NUM_THREADS="1")
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    return run


class Run:
    def __init__(self, root):
        from forge.service import Studio
        from forge.store import Store

        self.studio = Studio(Store(root / "library"))
        self.call = self.studio.call
        self.call("settings", dict(device="cpu", threads=1))
        self.root = root
        self.jobs = []

    def submit(self, kind, name, **params):
        import psutil

        then = time.monotonic()
        job = self.call("submit", dict(kind=kind, name=name, params=params))
        if job["device"] != "cpu":
            raise RuntimeError("Непредвиденный выбор устройства.")
        key = job["id"]
        print(name, key, flush=True)
        rss, next_update, worker = 0, then + 15, None
        while job["status"] in ("queued", "running"):
            self.studio.tick()
            job = self.call("job", {"id": key})
            worker = self.studio.dispatcher.children.get(key)
            # On Windows the virtual environment launcher can be a different
            # process from the worker. Measure the PID registered by that worker.
            if job.get("pid") and job.get("birth"):
                try:
                    proc = psutil.Process(job["pid"])
                    if abs(proc.create_time() - job["birth"]) < 0.01:
                        rss = max(rss, proc.memory_info().rss)
                except (psutil.NoSuchProcess, psutil.AccessDenied):
                    pass
            if time.monotonic() > next_update:
                print(job["stage"], "RSS", round(rss / 2**20, 1), "MiB", flush=True)
                next_update += 15
            if time.monotonic() - then > 1800 and job["status"] in ("queued", "running"):
                self.call("control", {"id": key, "action": "stop"})
                raise TimeoutError(name)
            time.sleep(0.1)
        if worker:
            worker.wait(30)
        self.jobs.append(dict(id=key, kind=kind, name=name, elapsed=time.monotonic() - then,
                              sampled_peak_rss=rss or None, status=job["status"]))
        write(self.root / "jobs.json", self.jobs)
        if job["status"] != "completed":
            raise RuntimeError((name, job["status"], job["error"], job["stage"]))
        return job["result"]

    def dataset(self, raw, fixtures):
        opts = dict(near_dedup=False, dedup=True, val_pct=0, test_pct=0, remove_repeated_lines=False)
        original = self.submit("prepare", "Синтетические обращения", paths=[str(raw)], options=opts)
        if not original.get("review_required") or original["count"] != len(fixtures):
            raise RuntimeError("Потеряны документы или происхождение синтетики.")
        # Approve only our exact, local, fixed test fixtures, including label,
        # split and origin. No generated model responses are accepted here.
        selected = []
        for offset in range(0, len(fixtures), 200):
            page = self.call("documents", dict(dataset=original["item_id"], offset=offset, limit=200))
            for row in page["items"]:
                expected = fixtures[row["id"] - 1]
                if any(row.get(key) != value for key, value in expected.items()):
                    raise RuntimeError(f"Документ {row['id']} не совпал с контрольным образцом.")
                selected.append(row["id"])
        if sorted(selected) != list(range(1, len(fixtures) + 1)):
            raise RuntimeError("В наборе обнаружены посторонние записи или пропуски.")
        revised = self.submit("revise", "Проверенные обращения",
                              dataset=original["item_id"], options={"approve": selected})
        if revised.get("approved_from") != original["dataset_hash"] or revised["review_required"]:
            raise RuntimeError("Нарушена связь с проверенным набором.")
        if [revised[k] for k in ("train", "val", "test")] != [640, 128, 0]:
            raise RuntimeError("Изменилось разделение примеров.")
        return revised


def score(cases):
    """Strict schema, class and exact-string metrics with malformed replies counted as errors."""
    labels = list(TOPICS)
    confusion = {k: dict.fromkeys([*labels, "ошибка формата"], 0) for k in labels}
    exact, schema, correct = 0, 0, 0
    by_group = {}
    for case in cases:
        gold = json.loads(case["expected"])["отдел"]
        text = case["text"]
        # json.loads alone would silently accept duplicate keys.
        try:
            pairs = json.loads(text, object_pairs_hook=tuple)
        except (ValueError, RecursionError):
            pairs = None
        label = next((l for l in labels if pairs == (("отдел", l),)), None)
        confusion[gold][label or "ошибка формата"] += 1
        schema += label is not None
        correct += label == gold
        exact += text == case["expected"]
        group = by_group.setdefault(case["category"], dict(total=0, correct=0))
        group["total"] += 1
        group["correct"] += label == gold
    f1 = {}
    for label in labels:
        predicted = sum(row[label] for row in confusion.values())
        actual = sum(confusion[label].values())
        f1[label] = 2 * confusion[label][label] / (actual + predicted)
    return dict(total=len(cases), exact=exact, schema=schema, correct=correct,
                f1=f1, macro_f1=sum(f1.values()) / len(f1), groups=by_group, confusion=confusion)


def main():
    started = time.monotonic()
    root = isolate()
    print("Experiment", root.name, "library", flush=True)
    from forge import data, ml

    run = Run(root)
    fixtures, cases = samples()
    raw, sealed = root / "fixtures.jsonl", root / "holdout.json"
    raw.write_text("".join(dumps(row) + "\n" for row in fixtures), "utf8", newline="\n")
    write(sealed, cases)
    plan = dict(seed=SEED, config=CONFIG, train=TRAIN, tokenizer=TOKENIZER, generation=DECODE,
                selection="Minimum repeated-sample validation CE before opening holdout",
                fixture_sha256=sha(raw), holdout_sha256=sha(sealed), script_sha256=sha(Path(__file__)),
                python=sys.version, packages={k: metadata.version(k) for k in
                                              ("torch", "numpy", "safetensors", "tokenizers", "psutil")})
    write(root / "plan.json", plan)
    dataset = run.dataset(raw, fixtures)
    tok = run.submit("train_tokenizer", "Словарь обращений", dataset=dataset["item_id"], options=TOKENIZER)
    codec = data.load_tokenizer(Path(tok["path"]))
    lengths = [len(codec.encode_chat(row["messages"])[0]) for row in fixtures]
    if max(lengths) > CONFIG["context"]:
        raise RuntimeError("Учебный диалог длиннее контекста.")
    config = dict(CONFIG, vocab_size=tok["vocab_size"])
    estimate = ml.estimate(config, TRAIN)
    draft = run.call("create_model", dict(name="Маршрутизатор обращений", tokenizer=tok["item_id"],
                                          config=config, train=TRAIN, sources=[{"id": dataset["item_id"]}]))
    bench = run.submit("benchmark", "Проверка скорости на CPU", model=draft["id"])
    trained = run.submit("train", "Обращения в четыре отдела", model=draft["id"])
    if trained["step"] != TRAIN["steps"] or any(trained["excluded"].values()):
        raise RuntimeError("Не все документы или шаги участвовали в обучении.")
    train_id = run.jobs[-1]["id"]
    history = run.call("history", dict(id=train_id, limit=10000))
    directory = Path(run.studio.store.item(trained["item_id"])["path"])
    zero = next(v["name"] for v in ml.list_checkpoints(directory) if v["step"] == 0)
    chosen = {k: ml.resolve_checkpoint(directory, name) for k, name in
              [("initial", zero), ("best", "best"), ("final", "last")]}
    validated = [row for row in history["metrics"] if row.get("val_loss") is not None]
    if ml.describe(chosen["best"])["metrics"]["val_loss"] != min(row["val_loss"] for row in validated):
        raise RuntimeError("Указатель лучшей версии расходится с журналом.")
    if sha(sealed) != plan["holdout_sha256"] or sha(raw) != plan["fixture_sha256"]:
        raise RuntimeError("Изменён состав эксперимента.")
    cases = json.loads(sealed.read_text("utf8"))
    for case in cases:
        prefix, _ = codec.encode_chat([dict(role="user", content=case["prompt"])], add_generation_prompt=True)
        if len(prefix) + DECODE["max_tokens"] > CONFIG["context"]:
            raise RuntimeError("Отложенный запрос не помещается в контекст.")
    suite = run.call("suite", dict(name="Отдельная проверка маршрутизации", cases=cases))
    results = {}
    descriptions = {"initial": "До обучения", "best": "По минимуму ошибки проверки", "final": "Итоговая"}
    for name, checkpoint in chosen.items():
        manifest = ml.describe(checkpoint)
        step = manifest["step"]
        reply = run.submit("evaluate", f"{descriptions[name]}, шаг {step}", model=trained["item_id"],
                           checkpoint=checkpoint.name, options=DECODE, suite=suite["id"])
        if [dict(prompt=r["prompt"], expected=r["expected"], category=r["category"])
                for r in reply["cases"]] != cases:
            raise RuntimeError("Набор проверочных заданий изменился.")
        metrics = score(reply["cases"])
        write(root / (name + ".json"), reply)
        results[name] = dict(step=step, checkpoint=checkpoint.name, val_loss=manifest["metrics"].get("val_loss"),
                             weights_sha256=manifest["files"]["model.safetensors"],
                             finish_reasons=Counter(x["finish_reason"] for x in reply["cases"]), **metrics)
        print(name, dumps(metrics), flush=True)
    reports = {fmt: run.call("report", {"id": train_id, "format": fmt})["path"]
               for fmt in ("csv", "html", "json")}
    write(root / "summary.json", dict(plan=plan, dataset=dataset, tokenizer=tok, max_sequence=max(lengths),
                                      estimate=estimate, benchmark=bench, training=trained,
                                      validation=validated, samples=history["samples"], scores=results,
                                      jobs=run.jobs, reports=reports, elapsed=time.monotonic() - started))
    print(root.name + "/summary.json", flush=True)


if __name__ == "__main__":
    main()
