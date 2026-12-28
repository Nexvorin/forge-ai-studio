"""Explicit choices and versioned, size-checked targets. Text transfer needs no logits."""
import hashlib
import json
import time

from .. import ml
from ..data.common import checkpoint
from ..ml.distillation import cache_metadata
from ..paths import identifier, managed
from ..planning import GB, card_for, check_resources, check_sources, checkpoint_for, number
from ..store import dump, log, new_id
from .review import confirm_free, decode, make_reviewer
from .studies import get_study
from .teachers import pin


def preferences(store, p):
    key = identifier(p["study"])
    slot = number(p["slot"], 0, 99999, "Номер задания", integer=True) if p.get("slot") is not None else None
    with store.connection() as db:
        n = db.execute("SELECT count(*) FROM preferences WHERE study=? AND revoked IS NULL", (key,)).fetchone()[0]
        rows = db.execute("""SELECT p.id,p.created,p.chosen,p.rejected,c.slot,c.stage
                             FROM preferences p JOIN candidates c ON p.chosen=c.id
                             WHERE p.study=? AND p.revoked IS NULL AND (? IS NULL OR c.slot=?)
                             ORDER BY p.created DESC LIMIT 100""",(key, slot, slot))
        return dict(total=n, items=[dict(r) for r in rows])


def preference(store, p):
    key = identifier(p["study"])
    reviewer = make_reviewer(store, get_study(store, key, private=True))
    now = time.time()
    with store.connection(write=True) as db:
        confirm_free(db, key)
        if p.get("revoke"):
            if not db.execute("UPDATE preferences SET revoked=? WHERE study=? AND id=? AND revoked IS NULL",
                              (now, key, identifier(p["revoke"]))).rowcount:
                raise ValueError("Подтверждение пары не найдено.")
            log(db, "Отозвано предпочтение в дистилляции")
            return {"revoked": True}
        if p.get("confirmed") is not True:
            raise ValueError("Подтвердите выбор двух ответов для DPO.")
        chosen, rejected = [decode(db.execute("SELECT * FROM candidates WHERE study=? AND id=?",
                                 (key, identifier(p[role]))).fetchone()) for role in ("chosen","rejected")]
        if p.get("updated") != [chosen["updated"], rejected["updated"]]:
            raise ValueError("Ответы изменились. Сравните их снова.")
        if chosen["status"] != "accepted" or rejected["status"] != "rejected":
            raise ValueError("Выберите один принятый и один вручную отклонённый ответ.")
        a, b = chosen["candidate"], rejected["candidate"]
        if (chosen["slot"] != rejected["slot"] or not a.get("messages") or not b.get("messages")
                or a["messages"][:-1] != b["messages"][:-1] or a["answer"].strip() == b["answer"].strip()):
            raise ValueError("Нужны разные ответы на один и тот же диалог.")
        for candidate in (a,b):
            check = reviewer.check(candidate)
            if not check["eligible"]:
                raise ValueError("В пару нельзя включить повреждённый ответ. " + " ".join(check["reasons"]))
        pair = new_id()
        if not db.execute("INSERT OR IGNORE INTO preferences VALUES(?,?,?,?,?,NULL)",
                          (pair, key, chosen["id"], rejected["id"], now)).rowcount:
            raise ValueError("Пара уже подтверждена.")
        log(db, "Подтверждена пара предпочтений · задание " + str(chosen["slot"] + 1))
        return {"id": pair}


def pairs_for(store, key, sources):
    stages = {store.item(s["id"], "dataset")["meta"]["stage"] for s in sources}
    pairs = []
    size = 0
    with store.connection() as db:
        for r in db.execute("""SELECT p.id,c.stage,c.candidate good,b.candidate bad FROM preferences p
                 JOIN candidates c ON c.id=p.chosen JOIN candidates b ON b.id=p.rejected
                 WHERE p.study=? AND p.revoked IS NULL AND c.status='accepted' AND b.status='rejected'
                 ORDER BY p.id""", (key,)):
            if r["stage"] not in stages:
                continue
            size += len(r["good"]) + len(r["bad"])
            if size > 16 << 20:
                raise ValueError("Разделите большой набор предпочтений на несколько этапов.")
            a,b = json.loads(r["good"]),json.loads(r["bad"])
            pairs.append(dict(id=r["id"], messages=a["messages"][:-1], chosen=a["answer"],
                              rejected=b["answer"], approved=True))
    if not pairs:
        raise ValueError("На выбранных этапах нет подтверждённых пар предпочтений.")
    return pairs


def pair_hash(pairs):
    return hashlib.sha256(dump(pairs).encode()).hexdigest()


def request(store, study, raw):
    cfg, key = study["params"], study["id"]
    if not study["snapshot"]:
        raise ValueError("Создайте сборку одобренных примеров.")
    if raw.get("plan_id"):
        plan = store.job(raw["plan_id"])
        if (plan["kind"] != "distill_cache" or plan["status"] != "completed"
                or plan["params"]["study"] != key or not plan["result"].get("compatible")
                or not plan["params"].get("plan_only") or raw.get("confirmed") is not True):
            raise ValueError("Ознакомьтесь с размером кэша и подтвердите его создание.")
        params = {**plan["params"], "plan_id": plan["id"], "plan_only": False}
        params.pop("output_id", None)
        return params, params["options"]["device"]
    method = raw.get("method")
    if method not in ("topk", "logits", "dpo"):
        raise ValueError("Выберите метод расчёта целей.")
    sources = check_sources(store, raw["sources"])
    for source in sources:
        if store.item(source["id"], "dataset")["meta"].get("distill_id") != key:
            raise ValueError("Для кэша выберите этапы этого эксперимента.")
    base = raw.get("base") or study["snapshot"]
    if store.item(base, "model")["meta"].get("distill_id") != key:
        raise ValueError("Версия ученика из другого эксперимента.")
    version, weights = pin(store, base, "last")
    device = raw.get("device", "cpu")
    from ..ml.config import validate_device
    validate_device(device)
    options = dict(device=device, sequence_length=cfg["context"],
                   threads=number(raw.get("threads",1),1,128,"Число потоков",integer=True))
    params = dict(study=key, method=method, base=base, checkpoint=version, weights=weights,
                  sources=sources, tokenizer=cfg["tokenizer"], plan_only=True, options=options)
    if method == "dpo":
        params["pairs"] = pair_hash(pairs_for(store, key, sources))
    else:
        teacher = next((t for t in cfg["teachers"] if t["id"] == raw.get("teacher")), None)
        if not teacher or teacher["backend"] != "forge" or not teacher["weights"]:
            raise ValueError("Без доступа к полным весам учителя используйте обучение по тексту.")
        params["teacher"] = teacher["id"]
        options.update(method=method, temperature=number(raw.get("temperature",2), .01,100,"Температура"),
                       k=number(raw.get("k",32),1,1048576,"Top-K",integer=True))
    # Inspection reads manifests and tokenized sources only. The generation job owns the device.
    return params, "cpu"


def target_dir(store, key, job):
    return managed(store.directory("distill", key), identifier(job) + "/targets")


def require_cache(store, key, cache_job, method, base, sources):
    if not cache_job:
        raise ValueError("Сначала подготовьте кэш для выбранного метода.")
    job = store.job(cache_job)
    p = job["params"]
    if (job["kind"] != "distill_cache" or job["status"] != "completed" or not job["result"].get("verified")
            or p["method"] != method or p["study"] != key or p["base"] != base or p["sources"] != sources):
        raise ValueError("Кэш не соответствует методу, версии ученика или смеси данных.")
    if method == "dpo" and p["pairs"] != pair_hash(pairs_for(store, key, sources)):
        raise ValueError("Состав подтверждённых пар изменился. Пересчитайте кэш.")
    folder = target_dir(store, key, cache_job)
    if cache_metadata(folder)["cache_hash"] != job["result"]["cache_hash"]:
        raise ValueError("Описание кэша изменилось. Снова выполните расчёт.")
    return job


def training_cache(store, p):
    job = require_cache(store, p["distill_id"], p["cache_job"], p["train"]["objective"], p["base"], p["sources"])
    return target_dir(store, p["distill_id"], job["id"])


def prepare(ctx, study, meter):
    from ..worker import packs

    p, store = ctx.job["params"], ctx.store
    cfg = study["params"]
    checkpoint(meter.control)
    if pin(store, p["base"], p["checkpoint"])[1] != p["weights"]:
        raise ValueError("Исходная точка ученика изменилась.")
    base = checkpoint_for(store, p["base"], p["checkpoint"], verify=False)
    ctx.stage("Сверка токенизаторов и масок ответов")
    _, sources, _ = packs(ctx)
    if p["method"] == "dpo":
        pairs = pairs_for(store, study["id"], p["sources"])
        if pair_hash(pairs) != p["pairs"]:
            raise ValueError("Предпочтения изменились. Повторите расчёт.")
        estimate, write, args = ml.estimate_dpo, ml.prepare_dpo, (base, pairs)
    else:
        teacher = next(t for t in cfg["teachers"] if t["id"] == p["teacher"])
        if pin(store, teacher["model"], teacher["checkpoint"])[1] != teacher["weights"]:
            raise ValueError("Точка учителя изменилась. Создайте новую версию программы.")
        path = checkpoint_for(store, teacher["model"], teacher["checkpoint"], verify=False)
        estimate, write, args = ml.estimate_distillation, ml.prepare_distillation, (path, base, sources)
    options = p["options"]
    plan = estimate(*args, options)
    if p["plan_only"]:
        if plan["cache_bytes"] > meter.remaining("disk_gb"):
            plan.update(compatible=False, reason="Кэш превышает доступный бюджет диска.")
        return plan
    expected = store.job(p["plan_id"])["result"]
    expected["temperature"] = expected.get("distill_temperature")
    if not plan["compatible"] or any(expected.get(k) != v for k,v in plan.items()):
        raise ValueError("Расчёт изменился. Ещё раз проверьте параметры и размер кэша.")
    out = target_dir(store, study["id"], ctx.key)
    if out.exists():
        saved = cache_metadata(out, verify=True, control=meter.control)
        if any(saved.get(k) != v for k,v in plan.items()):
            raise ValueError("Оставшийся после прерывания кэш не соответствует настройкам.")
        result = {**saved, "verified": True, "path": str(out)}
    else:
        meter.check(plan["cache_bytes"])
        sizes = dict(disk_bytes=plan["cache_bytes"], ram_bytes=plan["peak_ram_bytes"],
                     vram_bytes=plan["peak_vram_bytes"], checkpoint_bytes=plan["cache_bytes"])
        check_resources(store, sizes, p["limits"], card_for(ctx.job["device"], ctx.monitor.sample()))
        out.parent.mkdir(parents=True, exist_ok=True)
        result = write(out, *args, {**options, "max_cache_bytes": plan["cache_bytes"]}, ctx.emit, meter.control)
    meter.bytes = sum(f.stat().st_size for f in out.iterdir() if f.is_file())
    meter.save()
    return result
