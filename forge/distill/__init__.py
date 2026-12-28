"""Desktop actions and worker dispatch for offline distillation."""
import time

from ..paths import identifier
from ..planning import check_prompt, limits_for, number
from ..store import dump
from .budget import BudgetReached, Meter, totals
from .review import accept_verified, decide, review_page, stats
from .studies import create, get_study, list_studies
from .teachers import pin, probe, teacher, teacher_action, text


def study_status(store, key):
    study = get_study(store, key)
    with store.connection() as db:
        entries = [dict(r) for r in db.execute("""SELECT id,kind,status,created FROM jobs WHERE
                     json_extract(params,'$.study')=? OR json_extract(params,'$.distill_id')=?
                     ORDER BY created DESC""", (key, key))]
    return dict(study=study, stats=stats(store, key), usage=totals(store, key), jobs=entries)


def action(studio, name, p):
    store = studio.store
    if name.startswith("teacher_"):
        return teacher_action(store, name, p)
    if name == "distill_list":
        return list_studies(store)
    if name == "distill_create":
        return create(store, p)
    if name == "distill_status":
        return study_status(store, p["study"])
    if name == "distill_rows":
        return review_page(store, p)
    if name == "distill_decide":
        return decide(store, p)
    if name in ("distill_preference", "distill_preferences"):
        from .targets import preference, preferences
        return preference(store, p) if name == "distill_preference" else preferences(store, p)
    if name == "distill_verified":
        return accept_verified(store, identifier(p["study"]))
    if name == "distill_sandbox":
        from ..data.sandbox import availability
        return availability()
    if name == "distill_estimate":
        from .estimate import estimate
        return estimate(store, p)
    if name in ("distill_train", "distill_benchmark"):
        from ..queue import submit
        params = {**p, "distill_id": p["study"]}
        kind = "train" if name == "distill_train" else "benchmark"
        study = get_study(store, p["study"])
        label = " · ученик" if kind == "train" else " · замер"
        label += " · " + {"standard":"SFT", "topk":"Top-K", "logits":"KL", "dpo":"DPO"}.get(
            params.get("train", {}).get("objective", "standard"), "SFT")
        return submit(store, dict(kind=kind, name=study["name"][:155] + label, params=params),
                      studio.monitor.current, studio.external)
    raise ValueError("Неизвестная операция дистилляции.")


def settings(store, kind, raw):
    teachers = []
    params = {}
    device = "cpu"
    if kind == "distill_probe":
        t = teacher(store, raw["teacher"])
        teachers = [t]
        params.update(teacher=t["id"], updated=t["updated"])
    else:
        study = get_study(store, raw["study"])
        cfg = study["params"]
        params["study"] = study["id"]
        if kind == "distill_cache":
            from .targets import request
            params, device = request(store, study, raw)
        if kind == "distill_plan":
            teachers = cfg["teachers"][:1]
        if kind == "distill_generate":
            teachers = cfg["teachers"]
            limit = number(raw.get("limit", cfg["count"]), 1, cfg["count"], "Примеры", integer=True)
            params.update(limit=limit, revision=0)
            if raw.get("slot") is not None:
                slot = number(raw["slot"], 0, cfg["count"]-1, "Номер задания", integer=True)
                with store.connection() as db:
                    prior = db.execute("SELECT max(revision) FROM candidates WHERE study=? AND slot=?",
                                       (study["id"], slot)).fetchone()[0]
                    if prior is None:
                        raise ValueError("Задание ещё не генерировалось.")
                    if db.execute("SELECT 1 FROM candidates WHERE study=? AND slot=? AND status='accepted'",
                                  (study["id"], slot)).fetchone():
                        raise ValueError("Уже есть выбранный ответ. Сначала отмените его выбор.")
                params.update(slot=slot, revision=prior+1, limit=1)
        if kind == "distill_code":
            if len(dump(raw).encode()) > 256 << 10:
                raise ValueError("Уменьшите объем тестового задания до 256 КиБ.")
            if raw.get("confirmed") is not True:
                raise ValueError("Подтвердите однократную изолированную проверку функции.")
            if not isinstance(raw.get("tests"), list) or not 1 <= len(raw["tests"]) <= 8:
                raise ValueError("Добавьте от 1 до 8 тестов.")
            params.update(candidate=identifier(raw["candidate"]), function=text(raw["function"], 64),
                          tests=raw["tests"], updated=raw["updated"], confirmed=True)
        if kind == "distill_judge":
            if not cfg["judge"]:
                raise ValueError("В программе не выбран судья.")
            teachers = [cfg["judge"]]
            params["limit"] = number(raw.get("limit", 50), 1, 10000, "Лимит оценок", integer=True)
        if kind in ("distill_eval", "distill_compare"):
            if kind == "distill_compare":
                teachers = cfg["teachers"][:1]
                params.update(prompt=check_prompt(raw["prompt"]), expected=text(raw.get("expected", ""), 4096),
                              blind=raw.get("blind") is True)
                if not raw.get("model"):
                    raise ValueError("Выберите обученную версию для сравнения.")
            else:
                params["final"] = raw.get("final") is True
                if raw.get("categories"):
                    if not isinstance(raw["categories"], list) or len(raw["categories"]) > 100:
                        raise ValueError("Выберите категории проверки.")
                    params["categories"] = [text(v, 180) for v in raw["categories"]]
                if raw.get("limit") and not params["final"]:
                    params["limit"] = number(raw["limit"], 1, 500, "Лимит проверки", integer=True)
            key = raw.get("model") or study["snapshot"] or cfg["student"]
            if key not in (cfg["student"], study["snapshot"]) and (
                    store.item(key, "model")["meta"].get("distill_id") != study["id"]):
                raise ValueError("Модель не относится к этому эксперименту.")
            version = cfg["checkpoint"] if key == cfg["student"] else raw.get("checkpoint")
            params["model"], params["checkpoint"] = key, pin(store, key, version)[0]
            opts = raw.get("options", {})
            device = opts.get("device", "cpu")
            params["options"] = dict(temperature=number(opts.get("temperature", 0), 0, 2, "Температура"),
                 seed=cfg["seed"], max_tokens=number(opts.get("max_tokens", 64), 1, 8192, "Длина", integer=True),
                 device=device, threads=number(opts.get("threads", 1), 1, 128, "Потоки", integer=True))
    if any(t["device"] != "cpu" for t in teachers):
        device = "cuda:0"
    if any(t["backend"] == "api" for t in teachers):
        from ..local import external_guard
        external_guard(store)
    if any(t["backend"] == "strata" for t in teachers) and raw.get("allow_strata") is not True:
        raise ValueError("Подтвердите запуск локальной Qwen 35B через Strata.")
    params["allow_strata"] = raw.get("allow_strata") is True
    prefs = store.settings()
    limits = limits_for(prefs, {})
    for key in ("ram_gb", "vram_gb"):
        values = [v for v in [limits[key], *(t.get(key) for t in teachers)] if v is not None]
        limits[key] = min(values) if values else None
    if params.get("study") and cfg["budget"]["energy_kwh"] and teachers and device == "cpu":
        raise ValueError("На CPU или внешнем сервере нельзя измерить лимит энергии GPU учителя.")
    params.update(limits=limits, tariff=prefs.get("tariff"))
    return params, device


def run(ctx):
    from .evaluation import compare, evaluation
    from .generation import design_plan, generate, judge
    from .transfer import pack
    from .review import code_test
    from .targets import prepare

    kind = ctx.job["kind"]
    if kind == "distill_probe":
        return probe(ctx)
    study = get_study(ctx.store, ctx.job["params"]["study"], private=True)
    meter = Meter(ctx, study)
    funcs = {"distill_plan": design_plan, "distill_generate": generate, "distill_pack": pack, "distill_cache": prepare,
             "distill_judge": judge, "distill_eval": evaluation, "distill_compare": compare, "distill_code": code_test}
    try:
        meter.check()
        result = funcs[kind](ctx, study, meter)
    except BudgetReached as exc:
        ctx.warn(str(exc))
        result = dict(status="stopped", reason=str(exc), stats=stats(ctx.store, study["id"]))
    finally:
        ctx.safety(time.monotonic(), final=True)
        meter.save()
    if kind == "distill_cache" and "temperature" in result:
        result["distill_temperature"] = result.pop("temperature")
    return {"elapsed": meter.elapsed(), **result, "usage": totals(ctx.store, study["id"]), **ctx.sensors}
