"""Sequential evaluation with separate diagnostic and final partitions."""
import json
import math
import random
from collections import Counter, defaultdict

from ..conversation import repeated_trigrams
from ..data.common import checkpoint
from ..data.review import assess_answer
from ..local import open_model
from ..store import new_id
from .teachers import connect


def answer_summary(answer, case):
    text = answer["text"]
    formal = assess_answer({**case, "answer": text})
    fields = {k: answer.get(k) for k in ("text", "output_tokens", "input_tokens", "elapsed", "ttft_ms",
              "tps", "prefill_tps", "decode_tps", "finish_reason", "peak_vram_bytes", "device", "truncated")}
    checks = formal["checks"]
    valid = formal["correct"]
    if answer.get("finish_reason") == "length" or answer.get("truncated"):
        formal["flags"].append("Контекст или ответ обрезан")
        if valid is True:
            valid = None
    return {**fields, "correct": valid, "checks": checks, "reasons": formal["reasons"], "flags": formal["flags"],
            "rubric": sum(checks.values()) / len(checks) if checks else None, "repetition": repeated_trigrams(text)}


def categories(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[row["category"]].append(row)
    stats = []
    for label, cases in groups.items():
        verified = [r["correct"] for r in cases if r["correct"] is not None]
        rubrics = [r["rubric"] for r in cases if r["rubric"] is not None]
        failures = Counter(reason for r in cases for reason in r["reasons"] + r["flags"])
        n = len(verified)
        accuracy = sum(verified) / n if n else None
        interval = None
        if n:
            z = 1.96
            div = 1 + z*z/n
            center = (accuracy+z*z/(2*n))/div
            delta = z * math.sqrt(accuracy*(1-accuracy)/n + z*z/(4*n*n)) / div
            interval = [max(0, center - delta), min(1, center + delta)]
        stats.append(dict(category=label, count=len(cases), checked=n, correct=sum(verified), accuracy=accuracy,
                          rubric=sum(rubrics)/len(rubrics) if rubrics else None, interval=interval,
                          errors=dict(failures.most_common(5))))
    return sorted(stats, key=lambda r: r["accuracy"] if r["accuracy"] is not None else 2)


def evaluation(ctx, study, meter):
    p = ctx.job["params"]
    final = p.get("final", False)
    cases = study["final"] if final else study["tests"]
    if p.get("categories") and not final:
        cases = [r for r in cases if r["category"] in p["categories"]]
    if not cases:
        raise ValueError("Нет тестов в выбранных категориях.")
    cases = cases[:p.get("limit") or len(cases)]
    results = []
    with ctx.store.connection() as db:
        for row in db.execute("SELECT payload FROM events WHERE job=? AND kind='assessment' ORDER BY seq", (ctx.key,)):
            results.append(json.loads(row[0]))
    if len(results) < len(cases):
        ctx.stage("Загрузка ученика")
        with open_model(ctx.store, p["model"], p.get("checkpoint"), p["options"], meter.control) as session:
            for i in range(len(results), len(cases)):
                checkpoint(meter.control)
                case = cases[i]
                answer = meter.request(session, case["prompt"])
                summary = answer_summary(answer, case)
                entry = {**summary, "category": case["category"], "number": i+1}
                if not final:
                    entry.update(prompt=case["prompt"], expected=case.get("expected"))
                else:
                    entry.pop("text", None)
                ctx.store.event(ctx.key, "assessment", entry)
                results.append(entry)
                ctx.emit({"stage": "Итоговая проверка" if final else "Диагностика",
                          "done": len(results), "total": len(cases), "category": case["category"]})
    verified = [r["correct"] for r in results if r["correct"] is not None]
    return dict(categories=categories(results), cases=results, checked=len(verified),
                total=len(cases), accuracy=sum(verified)/len(verified) if verified else None,
                model=p["model"], final=final, elapsed=meter.elapsed())


def compare(ctx, study, meter):
    p, cfg = ctx.job["params"], study["params"]
    before = study.get("snapshot") or cfg["student"]
    choices = [
        ("teacher", cfg["teachers"][0]["model"], None),
        ("before", before, "last" if study.get("snapshot") else cfg["checkpoint"]),
        ("after", p["model"], p.get("checkpoint")),
    ]
    results = []
    with ctx.store.connection() as db:
        for row in db.execute("SELECT payload FROM events WHERE job=? AND kind='answer' ORDER BY seq", (ctx.key,)):
            results.append(json.loads(row[0]))
    for i, (role, model, version) in enumerate(choices):
        if i < len(results):
            continue
        checkpoint(meter.control)
        ctx.emit({"stage": "Последовательное сравнение", "done": i, "total": 3})
        adapter = (connect(ctx, cfg["teachers"][0]) if role == "teacher" else
                   open_model(ctx.store, model, version, p["options"], meter.control))
        with adapter as session:
            cap = min(p["options"]["max_tokens"], session.options.get("max_tokens", 256))
            raw = meter.request(session, p["prompt"], max_tokens=cap, seed=p["options"]["seed"],
                                temperature=p["options"]["temperature"])
            summary = answer_summary(raw, {"prompt": p["prompt"], "expected": p.get("expected")})
            entry = {**summary, "id": new_id(), "model": model, "role": role, "checkpoint": version,
                     "load_seconds": session.load_seconds}
            ctx.store.event(ctx.key, "answer", entry)
            results.append(entry)
    if p.get("blind"):
        random.SystemRandom().shuffle(results)
    return {"answers": results, "prompt": p["prompt"], "elapsed": meter.elapsed()}
