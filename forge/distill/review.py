"""Review decisions are auditable. Only one accepted reply may enter a training set per task."""
import json
import time

from ..data.review import Reviewer, parse_candidate
from ..paths import identifier
from ..planning import number
from ..store import dump, log
from .studies import get_study
from .teachers import text

STATUSES = ("pending", "accepted", "rejected", "deferred", "disputed", "invalid", "error")
CHANGES = {"accept": "accepted", "reject": "rejected", "defer": "deferred", "dispute": "disputed"}


def decode(row):
    if not row:
        raise ValueError("Пример не найден.")
    result = dict(row)
    for k in ("candidate", "validation", "origin", "judge"):
        if result.get(k):
            result[k] = json.loads(result[k])
    return result


def make_reviewer(store, study):
    p = study["params"]
    return Reviewer(store.path_for(p["tokenizer"], "tokenizer"), p["context"],
                    study["tests"] + study["final"], min_tokens=p["min_tokens"], max_tokens=p["max_tokens"],
                    language=p["language"], embedding_model=p.get("embedding_model") or None)


def with_material(candidate, origin):
    return {**candidate, "source_text": (origin.get("source") or {}).get("text"),
            "expected": origin.get("expected"), "constraints": origin.get("constraints", {})}


def score_of(validation, candidate):
    if not validation.get("eligible"):
        return 0
    # This score orders alternatives for review. It is not an estimate of accuracy.
    n = validation.get("response_tokens", 0)
    length = min(n / 10, 1) if not validation.get("verified") else 1
    overlap = (validation.get("source") or {}).get("overlap")
    source = min(overlap, 1) if type(overlap) in (int, float) else 0
    return round(max(.05, min(1, .45 + .28 * validation["verified"] + .12 * length
                             + .15 * source - .08 * len(validation["flags"]))), 3)


def review_page(store, p):
    study = identifier(p["study"])
    status = p.get("status", "pending")
    if status != "all" and status not in STATUSES:
        raise ValueError("Неизвестный фильтр очереди.")
    offset = number(p.get("offset", 0), 0, 10**8, "Смещение", integer=True)
    limit = number(p.get("limit", 20), 1, 100, "Размер страницы", integer=True)
    clauses, args = ["study=?"], [study]
    if status != "all":
        clauses.append("status=?")
        args.append(status)
    if p.get("slot") is not None:
        clauses.append("slot=?")
        args.append(number(p["slot"], 0, 99999, "Задание", integer=True))
    if p.get("query"):
        clauses.append("instr(fold(candidate),?)")
        args.append(text(p["query"], 240).casefold())
    where = " AND ".join(clauses)
    with store.connection() as db:
        db.create_function("fold", 1, str.casefold)
        total = db.execute("SELECT count(*) FROM candidates WHERE " + where, args).fetchone()[0]
        records = db.execute("SELECT * FROM candidates WHERE " + where +
             " ORDER BY slot,revision DESC,json_extract(validation,'$.rank') DESC,variant LIMIT ? OFFSET ?",
             [*args, limit, offset])
        return dict(total=total, offset=offset, items=[decode(r) for r in records])


def stats(store, key):
    with store.connection() as db:
        counts = {status: 0 for status in STATUSES}
        counts.update(dict(db.execute("SELECT status,count(*) FROM candidates WHERE study=? GROUP BY status", (key,))))
        values = db.execute("""SELECT count(*) total, count(DISTINCT slot) tasks,
            avg(json_extract(validation,'$.student_tokens')) avg_tokens,
            sum(json_extract(validation,'$.duplicate')) duplicates, sum(json_extract(validation,'$.leakage')) leakage,
            sum(json_extract(validation,'$.verified')) verified, avg(score) user_score,
            sum(CASE WHEN status='accepted' THEN json_extract(validation,'$.answer_tokens') ELSE 0 END) targets
            FROM candidates WHERE study=?""", (key,)).fetchone()
        reasons = dict(db.execute("""SELECT r.value,count(*) FROM candidates c, json_each(c.validation,'$.reasons') r
            WHERE study=? GROUP BY r.value ORDER BY count(*) DESC LIMIT 24""", (key,)))
        distribution = dict(db.execute("""SELECT COALESCE(json_extract(validation,'$.status'),'error'),count(*)
            FROM candidates WHERE study=? GROUP BY 1""", (key,)))
        stages = dict(db.execute("""SELECT stage,count(*) FROM candidates WHERE study=? AND status='accepted'
                                   GROUP BY stage""", (key,)))
    return {**dict(values), **counts, "reasons": reasons, "quality": distribution, "stages": stages}


def confirm_free(db, key):
    if db.execute("""SELECT 1 FROM jobs WHERE status IN ('running','queued')
                  AND kind IN ('distill_generate','distill_pack','distill_judge','distill_code','distill_cache')
                  AND json_extract(params,'$.study')=?""", (key,)).fetchone():
        raise ValueError("Сначала приостановите обработку этого эксперимента.")


def decide(store, p):
    key = identifier(p["study"])
    study = get_study(store, key, private=True)
    action = p["action"]
    if action not in (*CHANGES, "edit", "comment", "rate"):
        raise ValueError("Неизвестное решение по примеру.")
    reviewer = make_reviewer(store, study) if action in ("edit", "accept") else None
    with store.connection(write=True) as db:
        confirm_free(db, key)
        item = decode(db.execute("SELECT * FROM candidates WHERE id=? AND study=?",
                                 (identifier(p["id"]), key)).fetchone())
        if p.get("updated") != item["updated"]:
            raise ValueError("Пример уже изменён. Обновите страницу проверки.")
        previous = {k: item[k] for k in ("status", "candidate", "validation", "score", "comment", "judge")}
        status = CHANGES.get(action, item["status"])
        if action == "edit":
            item["candidate"] = parse_candidate(p["candidate"])
            item["judge"], item["score"] = None, None
            status = "pending"
        if reviewer:
            prior = (json.loads(row[0]) for row in db.execute(
                "SELECT candidate FROM candidates WHERE study=? AND status='accepted' AND slot<>?", (key, item["slot"])))
            validation = reviewer.check(with_material(item["candidate"], item["origin"]), existing=prior)
            validation["rank"] = score_of(validation, item["candidate"])
            if not validation["eligible"]:
                if action == "accept":
                    raise ValueError("Пример не прошёл проверку. " + " ".join(validation["reasons"]))
                status = "invalid"
            item["validation"] = validation
        if action == "accept":
            if db.execute("SELECT 1 FROM candidates WHERE study=? AND slot=? AND status='accepted' AND id<>?",
                          (key, item["slot"], item["id"])).fetchone():
                raise ValueError("Для этого вопроса уже выбран ответ. Сначала отмените его выбор.")
            if not item["candidate"].get("messages"):
                raise ValueError("Пустой пример нельзя принять.")
        if action == "rate":
            item["score"] = number(p["score"], 1, 5, "Оценка", integer=True)
        if "comment" in p:
            item["comment"] = text(p["comment"], 4096)
        now = time.time()
        if action == "edit" or status != previous["status"]:
            db.execute("UPDATE preferences SET revoked=? WHERE (chosen=? OR rejected=?) AND revoked IS NULL",
                       (now, item["id"], item["id"]))
        db.execute("INSERT INTO decisions(candidate,time,action,previous) VALUES(?,?,?,?)",
                   (item["id"], now, action, dump(previous)))
        db.execute("""UPDATE candidates SET candidate=?,validation=?,status=?,comment=?,updated=?,score=?,judge=?
                      WHERE id=?""", (dump(item["candidate"]), dump(item["validation"]), status,
                      item["comment"], now, item["score"], dump(item["judge"]) if item["judge"] else None, item["id"]))
        db.execute("UPDATE studies SET phase='review' WHERE id=?", (key,))
        return decode(db.execute("SELECT * FROM candidates WHERE id=?", (item["id"],)).fetchone())


def accept_verified(store, key, *, automated=False):
    study = get_study(store, key, private=True)
    reviewer = make_reviewer(store, study)
    choices = []
    with store.connection(write=True) as db:
        if not automated:
            confirm_free(db, key)
        seen = set()
        for row in db.execute("SELECT candidate,slot FROM candidates WHERE study=? AND status='accepted'", (key,)):
            reviewer.add(json.loads(row[0]))
            seen.add(row[1])
        for row in db.execute("""SELECT * FROM candidates WHERE study=? AND status='pending'
            AND json_extract(validation,'$.verified')=1 ORDER BY slot,json_extract(validation,'$.rank') DESC""", (key,)):
            item = decode(row)
            if item["slot"] in seen:
                continue
            check = reviewer.check(with_material(item["candidate"], item["origin"]))
            if not check["verified"] or check["flags"] or item["score"] and item["score"] < 4:
                continue
            reviewer.add(item["candidate"])
            seen.add(item["slot"])
            choices.append(item["id"])
        now = time.time()
        db.executemany("UPDATE candidates SET status='accepted',updated=? WHERE id=?", [(now, i) for i in choices])
        db.executemany("INSERT INTO decisions(candidate,time,action,previous) VALUES(?,?,?,?)",
                       [(i, now, "verified", dump({"status": "pending"})) for i in choices])
        log(db, f"Принято примеров по формальным проверкам · {len(choices)}")
    return {"accepted": len(choices)}


def code_test(ctx, study, meter):
    import re
    from ..data.sandbox import check_python
    p = ctx.job["params"]
    with ctx.store.connection() as db:
        item = decode(db.execute("SELECT * FROM candidates WHERE id=? AND study=?",
                                 (p["candidate"], study["id"])).fetchone())
    if p["updated"] != item["updated"]:
        raise ValueError("Пример изменён после подтверждения. Проверьте код ещё раз.")
    code = item["candidate"]["answer"].strip()
    blocks = re.findall(r"\x60{3}(?:py|python)?\s*\n(.*?)\x60{3}", code, re.S | re.I)
    if len(blocks) == 1:
        code = blocks[0]
    ctx.stage("Изолированная проверка Python")
    meter.check()
    if meter.remaining("seconds") < 30:
        raise ValueError("На изолированную проверку необходим запас 30 секунд.")
    result = check_python(code, p["function"], p["tests"], confirmed=p["confirmed"])
    item["validation"]["python_tests"] = {**result, "job": ctx.key}
    with ctx.store.connection() as db:
        if not db.execute("UPDATE candidates SET validation=?,updated=? WHERE id=? AND updated=?",
                          (dump(item["validation"]), time.time(), p["candidate"], p["updated"])).rowcount:
            raise ValueError("Пример изменился за время проверки.")
    return {"verification": result}
