"""Show assumptions and measured rates separately. Missing observations stay null."""
import math
from statistics import mean

from .. import ml
from ..planning import GB, number
from ..store import row
from .budget import totals
from .review import stats
from .studies import get_study


def estimate(store, p):
    study = get_study(store, p["study"])
    cfg = study["params"]
    count = number(p.get("count", cfg["count"]), 1, 1_000_000, "Число примеров", integer=True)
    variants = number(p.get("variants", cfg["variants"]), 1, 8, "Варианты", integer=True)
    requested = count * variants
    seconds = number(p.get("seconds", cfg["budget"]["seconds"]), 1, 31_536_000, "Время")
    epochs = number(p.get("epochs", 1), .01, 1000, "Эпохи")
    teacher = cfg["teachers"][0]
    probe = teacher.get("probe") or {}
    measured = probe.get("request", {})
    summary = stats(store, study["id"])
    used = totals(store, study["id"])
    with store.connection() as db:
        samples = dict(db.execute("""SELECT count(*) AS n,
            avg(json_extract(origin,'$.elapsed')) AS elapsed, avg(json_extract(origin,'$.input_tokens')) AS inputs,
            avg(json_extract(origin,'$.output_tokens')) AS outputs,
            avg(json_extract(origin,'$.prefill_tps')) AS prefill, avg(json_extract(origin,'$.decode_tps')) AS decode,
            avg(json_extract(origin,'$.review_seconds')) AS review,
            avg(length(CAST(candidate AS blob))) AS bytes, avg(json_extract(origin,'$.ttft_ms')) ttft_ms
            FROM candidates WHERE study=?""", (study["id"],)).fetchone())
        jobs = [row(r) for r in db.execute("""SELECT * FROM jobs WHERE status='completed' AND
             (json_extract(params,'$.study')=? OR json_extract(params,'$.distill_id')=?) ORDER BY created DESC""",
             (study["id"], study["id"]))]
    generation = [j["result"] for j in jobs if j["kind"] == "distill_generate" and j["result"].get("generated")]
    student = store.item(cfg["student"], "model")["meta"]
    train_jobs = [j for j in jobs if j["kind"] in ("train", "benchmark")]
    training = train_jobs[0]["result"] if train_jobs else {}
    train = train_jobs[0]["params"]["train"] if train_jobs else dict(mode="sft", batch_size=1)
    size = ml.estimate(student["config"], {**train, "sequence_length": cfg["context"]})
    inputs = number(p.get("inputs", samples["inputs"] or measured.get("input_tokens") or 96), 1, 131072, "Длина вопроса")
    outputs = number(p.get("outputs", samples["outputs"] or measured.get("output_tokens") or 64), 1, 32768, "Длина ответа")
    prefill = samples["prefill"] or measured.get("prefill_tps")
    decode = samples["decode"] or measured.get("decode_tps")
    elapsed = samples["elapsed"] or measured.get("elapsed")
    observed_in = samples["inputs"] or measured.get("input_tokens")
    observed_out = samples["outputs"] or measured.get("output_tokens")
    # Only add unaccounted latency once. TTFT includes prefill.
    question_time = inputs / prefill if prefill else None
    decode_time = outputs / decode if decode else None
    if prefill and decode:
        overhead = max(0, (elapsed or 0) - (observed_in or 0)/prefill - (observed_out or 0)/decode)
        cost = overhead + question_time + decode_time
    elif elapsed and observed_out:
        cost = elapsed * outputs / observed_out
    else:
        cost = None
    load = mean(r["load_seconds"] for r in generation) if generation else probe.get("load_seconds")
    unload = mean(r["unload_seconds"] for r in generation) if generation else None
    measured_review = samples["review"]
    retries = max(0, samples["n"] - summary["tasks"] * cfg["variants"])
    retry_fraction = number(p.get("retry_fraction", retries/max(samples["n"], 1)), 0, 5, "Доля повторных запросов")
    judge = next((j["result"] for j in jobs if j["kind"] == "distill_judge" and j["result"].get("checked")), None)
    judge_seconds = judge.get("elapsed", 0)/judge["checked"] if judge and judge.get("elapsed") else None
    accepted = summary["accepted"] / summary["tasks"] if summary["tasks"] else None
    batch = (training.get("batch_size") or train["batch_size"]) * train.get("accumulation", 1)
    steps = math.ceil(count * epochs/batch)
    ms = training.get("step_ms") or training.get("metrics", {}).get("step_ms")
    eval_jobs = [j["result"] for j in jobs if j["kind"] == "distill_eval" and j["result"].get("total")]
    eval_rate = mean(r["elapsed"]/r["total"] for r in eval_jobs) if eval_jobs else None
    test_n = study["tests"] * 2 + study["final"]
    gen_unit = (cost + (measured_review or 0) + (judge_seconds or 0)) * variants * (1 + retry_fraction) if cost else None
    train_unit = ms/1000 * epochs / batch if ms else None
    per_unit = (gen_unit or 0) + (train_unit or 0)
    prep = training.get("preparation_seconds")
    save = training.get("save_seconds")
    fixed = (load or 0) + (unload or 0) + (prep or 0) + (save or 0) + (eval_rate or 0) * test_n
    partial = (not cost or not train_unit or measured_review is None or eval_rate is None or prep is None
               or bool(cfg.get("judge") and not judge_seconds))
    duration = fixed + count * per_unit if cost else None
    time_count = math.floor(max(0, seconds - fixed) / per_unit) if cost else None
    token_count = math.floor(cfg["budget"]["tokens"] / (outputs * (1 + retry_fraction) * variants))
    bytes_per_example = samples["bytes"]
    disk_count = math.floor(max(0, cfg["budget"]["disk_gb"]*GB-size["disk_bytes"]) /
                            max(1, bytes_per_example * variants)) if bytes_per_example else None
    feasible = min(v for v in (time_count, token_count, disk_count, 100000) if v is not None) if cost else None
    # CPU-only work has no process energy meter. Never price it using board power.
    kwh = None
    if duration and used["energy_kwh"] and used["seconds"] and all(j["device"] != "cpu" for j in jobs):
        kwh = used["energy_kwh"] / used["seconds"] * duration
    tariff = cfg.get("tariff")
    vocab = student["config"]["vocab_size"]
    k = number(p.get("top_k", min(32, vocab)), 1, vocab, "Top-K", integer=True)
    targets = summary["targets"]/summary["accepted"] if summary["accepted"] else outputs
    return dict(samples=samples, count=count, variants=variants, epochs=epochs, inputs=inputs, outputs=outputs,
                teacher=teacher["name"], requested=requested, seconds=seconds, estimated_tokens=math.ceil(
                    requested * outputs * (1 + retry_fraction)), retries=retries, acceptance=accepted,
                prefill_tps=prefill, decode_tps=decode, load=load, unload=unload,
                prefill=question_time*requested if question_time is not None else None,
                decode=decode_time*requested if decode_time is not None else None,
                generation=cost*requested*(1+retry_fraction) if cost else None,
                review=measured_review*requested if measured_review is not None else None,
                judge=judge_seconds*requested if judge_seconds else None, prepare=prep, save=save, train_steps=steps,
                training=steps*ms/1000 if ms else None, evaluation=eval_rate*test_n if eval_rate else None,
                student_disk=size["disk_bytes"], dataset_bytes=round(bytes_per_example*count) if bytes_per_example else None,
                cache_full=math.ceil(count*targets*vocab*4), cache_topk=math.ceil(count*targets*(8*k+4)),
                top_k=k, time_count=time_count, feasible=feasible, partial=partial, duration=duration,
                kwh=kwh, price=kwh*tariff if kwh is not None and tariff is not None else None,
                budget=cfg["budget"], usage=used, calibration=train_jobs[0]["id"] if train_jobs else None)
