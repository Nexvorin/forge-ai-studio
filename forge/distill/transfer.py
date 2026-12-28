"""Convert only explicitly selected examples into immutable, reusable datasets."""
import hashlib
import math
import time

from .. import data, ml
from ..data.common import checkpoint, metadata, save_json, sha256
from ..ml.checkpoints import verify_files
from ..planning import GB, check_sources, checkpoint_for, number
from ..store import dump
from .budget import totals
from .review import decode, make_reviewer, with_material
from .studies import get_study
from .teachers import pin


def derived_id(key, suffix):
    return hashlib.sha256((key + ":" + suffix).encode()).hexdigest()[:32]


def snapshot(ctx, study, meter):
    p = study["params"]
    if study["snapshot"]:
        return ctx.store.item(study["snapshot"], "model")["id"]
    key = derived_id(study["id"], "student")
    dest = ctx.store.directory("model", key)
    if pin(ctx.store, p["student"], p["checkpoint"])[1] != p["weights"]:
        raise ValueError("Исходная версия изменилась. Нужна исходная контрольная точка.")
    cp = checkpoint_for(ctx.store, p["student"], p["checkpoint"])
    required = ml.describe(cp)["parameters"] * 4 + (8 << 20)
    meter.check(required)
    ctx.stage("Копирование исходного ученика")
    if not dest.exists():
        ml.export_model(cp, dest)
    m = verify_files(dest)
    if m["tokenizer_hash"] != p["tokenizer_hash"]:
        raise ValueError("Токенизатор копии отличается от исходного.")
    size = sum((dest / f).stat().st_size for f in m["files"])
    info = {**m, "tokenizer_id": p["tokenizer"], "draft": False, "sources": [],
            "base": p["student"], "distill_id": study["id"], "snapshot": True,
            "source_checkpoint": p["checkpoint"], "source_sha256": p["weights"]}
    ctx.store.register("model", study["name"][:140] + " · до обучения", dest, info, key=key, replace=True)
    with ctx.store.connection() as db:
        db.execute("UPDATE studies SET snapshot=? WHERE id=?", (key, study["id"]))
    meter.bytes += size
    meter.save()
    return key


def pack(ctx, study, meter):
    p, job = study["params"], ctx.job["params"]
    with ctx.store.connection() as db:
        stages = [r[0] for r in db.execute("""SELECT DISTINCT stage FROM candidates
                     WHERE study=? AND status='accepted' ORDER BY stage""", (study["id"],))]
    if not stages:
        raise ValueError("Сначала примите хотя бы один проверенный пример.")
    base = snapshot(ctx, study, meter)
    folder = ctx.store.directory("distill", study["id"]) / job["output_id"]
    folder.mkdir(parents=True, exist_ok=True)
    reviewer = make_reviewer(ctx.store, study)
    variants = []
    total_examples = 0
    for stage in stages:
        ctx.stage("Повторная проверка · этап " + str(stage + 1))
        row = p["plan"][stage]
        key = derived_id(job["output_id"], str(stage))
        dest = ctx.store.directory("dataset", key)
        source = folder / f"stage-{stage+1}.jsonl"
        origins = folder / f"stage-{stage+1}.provenance.jsonl"
        started = time.monotonic()
        digest = hashlib.sha256()
        n = 0
        with ctx.store.connection() as db, source.with_suffix(".tmp").open("wb") as lines, origins.with_suffix(".tmp").open("wb") as refs:
            for raw in db.execute("""SELECT * FROM candidates WHERE study=? AND status='accepted'
                       AND stage=? ORDER BY slot""", (study["id"], stage)):
                checkpoint(meter.control)
                item = decode(raw)
                c = item["candidate"]
                check = reviewer.check(with_material(c, item["origin"]))
                if not check["eligible"]:
                    reasons = " · ".join(check["reasons"])
                    raise ValueError(f"Задание {item['slot']+1} больше не проходит проверку. " + reasons)
                reviewer.add(c)
                origin = dict(model=item["teacher"], source_id=item["slot"], candidate_id=item["id"],
                              study=study["id"], variant=item["variant"], revision=item["revision"])
                line = (dump(dict(messages=c["messages"], synthetic=True, origin=origin)) + "\n").encode()
                ref = (dump(dict(id=item["id"], slot=item["slot"], variant=item["variant"], origin=item["origin"],
                                 validation=check, judge=item["judge"], manual_score=item["score"])) + "\n").encode()
                digest.update(line)
                if n % 100 == 0:
                    meter.check(lines.tell() + refs.tell() + 4 * (len(line) + len(ref)))
                lines.write(line)
                refs.write(ref)
                n += 1
        for file in (source, origins):
            tmp = file.with_suffix(".tmp")
            if file.exists():
                if sha256(file) != sha256(tmp):
                    raise ValueError("Отбор изменился после паузы. Создайте следующую версию набора.")
                tmp.unlink()
            else:
                tmp.replace(file)
        size = source.stat().st_size + origins.stat().st_size
        meter.check(size * 4 + (1 << 20))
        opts = dict(near_dedup=False, html=False, clean=False, normalize="none", val_pct=0, test_pct=0,
                    seed=p["seed"], privacy="flag")
        if not (dest / "meta.json").is_file():
            data.prepare([source], dest, opts, ctx.emit, meter.control)
        meta = metadata(dest)
        if meta["count"] != n or meta["chats"] != n or meta["train"] != n or sha256(source) != digest.hexdigest():
            raise ValueError("Число или состав подготовленных диалогов не совпадает с проверенным набором.")
        meta.update(distill_id=study["id"], stage=stage, origin_sha256=sha256(origins),
                    source_sha256=digest.hexdigest(), provenance=str(origins), inputs=[str(source)],
                    method=p["method"], license_confirmed=True, verified_at=time.time(),
                    synthetic=True, review_required=False)
        save_json(dest / "meta.json", meta)
        ctx.store.register("dataset", study["name"][:90] + " · " + row["topic"][:70], dest, meta, key=key, replace=True)
        meter.bytes += size + sum(q.stat().st_size for q in dest.iterdir() if q.is_file())
        meter.save()
        variants.append(dict(id=key, count=n, stage=stage, hash=meta["dataset_hash"], weight=row["weight"],
                             seconds=time.monotonic()-started, bytes=size, path=str(dest)))
        total_examples += n
    manifest = dict(study=study["id"], base=base, datasets=variants, count=total_examples,
                    version=study["version"], created=time.time())
    save_json(folder / "manifest.json", manifest)
    with ctx.store.connection() as db:
        db.execute("UPDATE studies SET phase='packed' WHERE id=?", (study["id"],))
    return manifest


def training_params(store, p):
    study = get_study(store, p["study"])
    cfg = study["params"]
    if not study["snapshot"]:
        raise ValueError("Сначала соберите одобренные данные и копию ученика.")
    sources = check_sources(store, p["sources"])
    count = 0
    for s in sources:
        meta = store.item(s["id"], "dataset")["meta"]
        if meta.get("distill_id") != study["id"]:
            raise ValueError("Выбирайте проверенные этапы этой программы. Другие данные доступны в дообучении.")
        count += meta["train"]
    base = p.get("base") or study["snapshot"]
    if base != study["snapshot"]:
        m = store.item(base, "model")["meta"]
        if m.get("distill_id") != study["id"]:
            raise ValueError("Этот ученик не относится к выбранному эксперименту.")
    user = p.get("train", {})
    if user.get("mode", "sft") not in ("sft", "lora_sft"):
        raise ValueError("Для дистилляции по ответам нужен SFT или LoRA SFT.")
    train = dict(threads=1, batch_size=1, accumulation=1, lr=.0001, mode="sft")
    train.update(user, whole_examples=True, sequence_length=cfg["context"])
    method = train.get("objective", "standard")
    cache_job = None
    version = p.get("checkpoint") or "last"
    if method != "standard":
        from .targets import require_cache
        cached = require_cache(store, study["id"], p.get("cache_job"), method, base, sources)
        cache_job = cached["id"]
        version = cached["params"]["checkpoint"]
        count = cached["result"]["documents"]
    if "steps" not in user:
        batch = number(train["batch_size"], 1, 1_000_000, "Батч", integer=True)
        accum = number(train["accumulation"], 1, 1_000_000, "Накопление", integer=True)
        epochs = number(user.get("max_epochs") or 1, .01, 10000, "Эпохи")
        train["steps"] = max(1, math.floor(count * epochs / (batch * accum)))
    used = totals(store, study["id"])
    budget = cfg["budget"]
    remaining = math.floor(budget["seconds"] - used["seconds"])
    if remaining <= 0:
        raise ValueError("Время эксперимента исчерпано.")
    train["max_seconds"] = min(remaining, train.get("max_seconds") or remaining)
    limits = dict(p.get("limits", {}))
    if budget.get("energy_kwh"):
        if train.get("device", "cpu") == "cpu":
            raise ValueError("Лимит энергии GPU нельзя проверить при обучении на CPU.")
        allowed = budget["energy_kwh"] - (used["energy_kwh"] or 0)
        if allowed <= 0:
            raise ValueError("Лимит энергии GPU исчерпан.")
        limits["energy_kwh"] = min(limits.get("energy_kwh") or allowed, allowed)
    plan = ml.estimate(store.item(base, "model")["meta"]["config"], train)
    if plan["disk_bytes"] + used["bytes"] > budget["disk_gb"] * GB:
        raise ValueError("Бюджет диска меньше оценки для точек обучения и уже созданных файлов.")
    return dict(base=base, sources=sources, train=train, limits=limits, distill_id=study["id"],
                cache_job=cache_job, checkpoint=version)


def training_with_budget(ctx, run):
    from .budget import BudgetReached, Meter
    key = ctx.job["params"]["distill_id"]
    study = get_study(ctx.store, key)
    meter = Meter(ctx, study)
    # A training worker must get a cooperative signal so it can commit its last valid step.
    original = ctx.control

    def guarded():
        command = original()
        try:
            meter.check()
        except BudgetReached as exc:
            if not ctx.pause_reason:
                ctx.pause_reason = str(exc)
                ctx.warn(ctx.pause_reason)
            return "stop"
        return command

    ctx.control = guarded
    try:
        meter.check()
        result = run(ctx)
        if ctx.job["kind"] == "train" and result.get("checkpoint"):
            with ctx.store.connection() as db:
                db.execute("UPDATE studies SET phase='trained' WHERE id=?", (key,))
        return result
    finally:
        if ctx.run_dir.is_dir():
            size = sum(f.stat().st_size for f in ctx.run_dir.rglob("*") if f.is_file())
            with ctx.store.connection() as db:
                previous = db.execute("SELECT sum(bytes) FROM usage WHERE job=? AND attempt<?",
                                      (ctx.key, ctx.job["attempt"])).fetchone()[0] or 0
            meter.bytes = max(0, size-previous)
        meter.save()
