"""Dialogs, grounding, sequential comparisons and evaluation. Never execute a model reply."""
import json
import random
import re
import time
from pathlib import Path

from . import data, ml
from .data.common import checkpoint
from .local import open_model
from .planning import check_prompt, checkpoint_for, model_with_weights, number
from .store import dump, get, identifier, log, new_id, row, title


def messages(db, key):
    return [row(r) for r in db.execute(
        """SELECT m.*,ratings.score FROM messages m LEFT JOIN ratings USING(id)
           WHERE chat=? ORDER BY m.created,m.rowid""", (key,))]


def record(db, chat, role, content, meta):
    key, now = new_id(), time.time()
    db.execute("INSERT INTO messages(id,chat,role,content,meta,created) VALUES(?,?,?,?,?,?)",
               (key, chat, role, content, dump(meta), now))
    db.execute("UPDATE chats SET updated=? WHERE id=?", (now, chat))
    return key


def chat_values(store, payload):
    model = model_with_weights(store, payload["model"])
    version = payload.get("checkpoint") or "last"
    if not model["meta"].get("inference_only"):
        checkpoint_for(store, model["id"], version, verify=False)
    knowledge = payload.get("knowledge") or None
    if knowledge:
        store.item(knowledge, "knowledge")
    options = payload.get("options", {})
    if not isinstance(options, dict):
        raise ValueError("Проверьте параметры диалога.")
    return (title(payload.get("name") or "Новый чат"), model["id"], version, knowledge, dump(options))


def chat_action(store, action, p):
    key = p.get("id")
    if action == "chat_search":
        value = str(p.get("query", "")).strip().casefold()
        with store.connection() as db:
            db.create_function("fold", 1, str.casefold)
            found = db.execute("""SELECT * FROM chats c WHERE instr(fold(c.name),?) OR EXISTS
                               (SELECT 1 FROM messages WHERE chat=c.id AND instr(fold(content),?))
                               ORDER BY c.updated DESC""", (value, value))
            return {"chats": [row(r) for r in found]}
    if action in ("chat_create", "chat_update"):
        now = time.time()
        with store.connection(write=True) as db:
            if action == "chat_create":
                key = new_id()
                db.execute("INSERT INTO chats VALUES(?,?,?,?,?,?,?,?)", (key, *chat_values(store, p), now, now))
                log(db, "Создан чат")
            else:
                current = get(db, "chats", key)
                db.execute("""UPDATE chats SET name=?,model=?,checkpoint=?,knowledge=?,options=?,updated=? WHERE id=?""",
                           (*chat_values(store, {**current, **p}), now, key))
            return get(db, "chats", key)
    with store.connection(write=action == "chat_branch") as db:
        chat = get(db, "chats", key)
        items = messages(db, key)
        if action == "chat":
            return {"chat": chat, "messages": items}
        if action == "chat_branch":
            new, now = new_id(), time.time()
            name = chat["name"][:160] + " · ветка"
            db.execute("INSERT INTO chats VALUES(?,?,?,?,?,?,?,?)",
                       (new, name, chat["model"], chat["checkpoint"], chat["knowledge"], dump(chat["options"]), now, now))
            for msg in items:
                is_last = msg["id"] == p["message"]
                edited = is_last and "content" in p and p["content"] != msg["content"]
                content = check_prompt(p["content"]) if edited else msg["content"]
                meta = {"edited": True} if edited else msg["meta"]
                record(db, new, msg["role"], content, {**meta, "parent": msg["id"]})
                if is_last:
                    break
            else:
                raise ValueError("Сообщение для ветки не найдено.")
            log(db, "Создана ветка диалога")
            return get(db, "chats", new)
    if action == "chat_export":
        folder = store.directory("export", new_id())
        folder.mkdir()
        fmt = p.get("format", "md")
        if fmt == "md":
            roles = {"user": "Вы", "assistant": "Модель", "system": "Инструкция"}
            body = "# " + chat["name"] + "\n\n" + "\n\n".join(
                f"## {roles[m['role']]}\n\n{m['content']}" for m in items)
        elif fmt == "json":
            body = json.dumps({"chat": chat, "messages": items}, indent=2, ensure_ascii=False)
        else:
            raise ValueError("Неизвестный формат экспорта чата.")
        path = folder / ("chat." + fmt)
        path.write_text(body, encoding="utf-8")
        store.register("export", chat["name"], folder, {"chat": key, "format": fmt})
        return {"path": str(path)}
    raise ValueError("Неизвестная операция с диалогом.")


def rate(store, p):
    key = identifier(p["id"])
    score = number(p["score"], 1, 5, "Балл", integer=True)
    with store.connection(write=True) as db:
        if not db.execute("""SELECT 1 FROM messages WHERE id=? UNION ALL SELECT 1 FROM events
                              WHERE kind IN ('sample','answer') AND json_extract(payload,'$.id')=? LIMIT 1""",
                          (key, key)).fetchone():
            raise ValueError("Ответ не найден.")
        if p.get("winner"):
            job = identifier(p["winner"])
            if not db.execute("""UPDATE jobs SET result=json_set(result,'$.winner',?)
                                 WHERE id=? AND status='completed' AND kind IN ('distill_compare','arena')
                                 AND EXISTS(SELECT 1 FROM json_each(result,'$.answers')
                                 WHERE json_extract(value,'$.id')=?)""", (key, job, key)).rowcount:
                raise ValueError("Ответ не принадлежит выбранному сравнению.")
        db.execute("INSERT OR REPLACE INTO ratings VALUES(?,?)", (key, score))
    return {"score": score}


def dialog_input(store, p):
    action = p.get("action", "send")
    with store.connection() as db:
        chat = get(db, "chats", p["chat"])
        history = messages(db, chat["id"])
    turns = []
    for m in history[-250:]:
        if m["meta"].get("superseded") or not m["content"].strip():
            continue
        turns.append({"role": m["role"], "content": m["content"]})
    if action == "send":
        turns.append({"role": "user", "content": check_prompt(p["prompt"])})
    elif action == "regenerate":
        if turns and turns[-1]["role"] == "assistant":
            turns.pop()
        if not turns or turns[-1]["role"] != "user":
            raise ValueError("В чате нет вопроса для повторной генерации.")
    elif not turns or turns[-1]["role"] != "assistant":
        raise ValueError("Для продолжения нужен предыдущий ответ модели.")
    return turns, history


def _prompt_size(session, messages, settings, context):
    """Include the actual system prompt, conversation markers and chat template."""
    if session.codec is None:
        # A local text endpoint does not expose a tokenizer. This is only an estimate.
        return (8 + len(settings.get("system", "").encode("utf-8"))
                + sum(8 + len(m["content"].encode("utf-8")) for m in messages))
    from .ml.inference import prompt_ids

    ids, omitted = prompt_ids(session.codec, messages, settings, context)
    return len(ids) + omitted + len(settings.get("prefix_ids", ()))


def _verified_fragment(store, dataset_id, match):
    start, end = match.get("start"), match.get("end")
    doc_id = match.get("doc_id")
    if (type(doc_id) is not int or not 1 <= doc_id < 2**63
            or type(start) is not int or type(end) is not int or start < 0 or end <= start
            or not isinstance(match.get("text"), str) or end - start != len(match["text"])):
        return False
    records = data.documents(store.path_for(dataset_id, "dataset"), filters={"id": doc_id})["items"]
    if not records:
        return False
    doc = records[0]
    return (doc["id"] == doc_id and doc["source"] == match["source"] and doc["position"] == match["position"]
            and doc["text"][start:end] == match["text"])


def _quote(text, question, fits):
    """Keep an exact contiguous excerpt around a matching word when space is tight."""
    if fits(text):
        return 0, text
    words = sorted(set(re.findall(r"\w{3,}", question[:8192])), key=lambda w: (-len(w), w))
    anchor = None
    for word in words[:32]:
        anchor = re.search(re.escape(word), text, re.IGNORECASE)
        if anchor:
            break
    min_chars = min(len(text), max(8, len(anchor[0]) if anchor else 0))
    lo, hi, best = min_chars, len(text) - 1, None
    while lo <= hi:
        length = (lo + hi) // 2
        start = 0 if not anchor else min(len(text) - length,
            max(0, anchor.start() - (length - len(anchor[0])) // 3))
        value = text[start:start + length]
        if fits(value):
            best = start, value
            lo = length + 1
        else:
            hi = length - 1
    return best if best and best[1].strip() else None


def ground(store, key, turns, options, session, *, details=None):
    kb = store.item(key, "knowledge")
    question = turns[-1]["content"]
    settings = {"chat": True, "system": "", "max_tokens": 64, **(getattr(session, "options", None) or {}), **options}
    context = settings.get("context") or session.manifest["config"]["context"]
    # Keep the entire current question. For one high-ranking source we may
    # reduce the reply reserve to one eighth of a local model's context.
    local = session.codec is not None
    requested = settings["max_tokens"]
    if local:
        requested = min(requested, 32768 - len(settings.get("prefix_ids", ())))
    normal = context - min(requested, max(1, context // 2))
    budget = context - min(requested, max(1, context // 8)) if local else normal

    def size(prompt):
        return _prompt_size(session, prompt, settings, context)

    if local and size(turns[-1:]) >= context:
        raise ValueError("Вопрос и системная инструкция не помещаются в контекст. Сократите их или увеличьте окно.")
    matches = data.retrieve(Path(kb["path"]), question[:8192], {"limit": 5})["items"]
    dataset_id = kb["meta"]["dataset_id"]
    sources = []
    prefix = ""
    clipped = invalid = 0

    def latest(body):
        return dict(turns[-1], content=body + "\n" + question) if body else turns[-1]

    for match in matches:
        if sources and size([latest(prefix)]) >= normal:
            break
        if not _verified_fragment(store, dataset_id, match):
            invalid += 1
            continue
        label = f"[{len(sources)+1}] "
        limit = normal if sources else budget
        quote = _quote(match["text"], question, lambda text: size([latest(prefix + label + text + "\n")]) <= limit)
        if not quote:
            continue
        offset, snippet = quote
        start = match["start"] + offset
        clipped += len(snippet) != len(match["text"])
        prefix += label + snippet + "\n"
        sources.append({**match, "text": snippet, "start": start, "end": start + len(snippet),
                        "dataset_id": dataset_id, "knowledge": key})

    # Add only whole previous exchanges. Token-level truncation could otherwise
    # remove evidence while leaving misleading citations in the transcript.
    prompt = [latest(prefix)]
    starts = [i for i, turn in enumerate(turns[:-1]) if turn["role"] == "user"]
    while starts:
        i = starts.pop()
        candidate = turns[i:-1] + prompt[-1:]
        if sum(len(m["content"]) for m in candidate) + len(settings["system"]) > 1_000_000:
            break
        if size(candidate) > normal:
            break
        prompt = candidate
    if details is not None:
        details.update(found=len(matches), included=len(sources), shortened=clipped, invalid=invalid,
                       dropped=len(turns) - len(prompt), estimated=not local,
                       reply_tokens=max(0, min(requested, context - size(prompt))))
    return prompt, sources


def measured_answer(ctx, session, prompt, *, stream=False):
    # Sample while the model and child process are still in memory.
    ctx.safety(time.monotonic(), final=True)
    previous = ctx.power.kwh or 0
    result = session.generate(prompt, emit=ctx.emit if stream else None, control=ctx.control)
    ctx.safety(time.monotonic(), final=True)
    result["process_ram"] = ctx.process_ram()
    if ctx.power.kwh is not None and not ctx.power.incomplete:
        result["energy_kwh"] = ctx.power.kwh - previous
    return result


def generate_chat(ctx, session, p):
    options = p.get("options", {})
    turns, history = dialog_input(ctx.store, p)
    prompt, sources = turns, []
    grounding = {}
    if p.get("knowledge") and p.get("action") != "continue":
        ctx.stage("Поиск фрагментов")
        prompt, sources = ground(ctx.store, p["knowledge"], turns, options, session, details=grounding)
    action = p.get("action", "send")
    answer = measured_answer(ctx, session, prompt, stream=True)
    if action == "continue":
        answer["text"] = turns[-1]["content"] + answer["text"]
        sources = history[-1]["meta"].get("sources", [])
        grounding = history[-1]["meta"].get("grounding", {})
    elif grounding and answer.get("truncated"):
        # A backend that discarded part of the prompt cannot substantiate
        # which excerpts it actually saw, so do not attach citations.
        sources = []
        grounding.update(included=0, shortened=0, omitted=True)
    if grounding:
        answer["grounding"] = grounding
    answer.update(sources=sources, model=p["model"], checkpoint=p["checkpoint"],
                  step=session.manifest.get("step"), load_seconds=session.load_seconds)
    with ctx.store.connection(write=True) as db:
        key = p["chat"]
        if action == "send":
            record(db, key, "user", p["prompt"], {})
            if not history and get(db, "chats", key)["name"] in ("Новый чат", "New chat"):
                db.execute("UPDATE chats SET name=? WHERE id=?", (p["prompt"].strip()[:60], key))
        elif history and history[-1]["role"] == "assistant":
            previous = history[-1]
            meta = {**previous["meta"], "superseded": True}
            db.execute("UPDATE messages SET meta=? WHERE id=?", (dump(meta), previous["id"]))
        content = answer.pop("text")
        msg_id = record(db, key, "assistant", content, {**answer, "options": options, "action": action})
    return {**answer, "id": msg_id, "text": content}


def repeated_trigrams(text):
    tokens = re.findall(r"\w+", text.casefold())
    if len(tokens) < 3:
        return None
    grams = list(zip(tokens, tokens[1:], tokens[2:]))
    return 1 - len(set(grams)) / len(grams)


def evaluate(ctx, session, p):
    cases = ctx.store.item(p["suite"], "suite")["meta"]["cases"]
    results = []
    for index, case in enumerate(cases):
        checkpoint(ctx.control)
        ctx.emit({"done": index, "total": len(cases), "stage": "Проверка ответов"})
        answer = session.generate(case["prompt"], control=ctx.control)
        if answer["finish_reason"] == "stopped":
            return {"status": "stopped", "cases": results}
        text = answer["text"]
        expected = case.get("expected")
        exact = text.strip().casefold() == expected.strip().casefold() if expected else None
        result = {k: answer[k] for k in ("text", "tps", "ttft_ms", "output_tokens", "finish_reason")}
        results.append({**case, **result, "exact": exact, "repetition": repeated_trigrams(text)})
    checked = [r["exact"] for r in results if r["exact"] is not None]
    return {"cases": results, "exact": sum(checked) / len(checked) if checked else None,
            "checked": len(checked), "total": len(cases)}


def inference_task(ctx):
    p, kind = ctx.job["params"], ctx.job["kind"]
    options = p.get("options", {})
    if kind == "compare_logits":
        ctx.stage("Сравнение распределений")
        teacher = checkpoint_for(ctx.store, p["teacher"], p.get("teacher_checkpoint"))
        student = checkpoint_for(ctx.store, p["student"], p.get("student_checkpoint"))
        return ml.compare_logits(teacher, student, p["prompt"], options, ctx.control)
    if kind == "arena":
        models = list(p["models"])
        if p.get("blind"):
            random.SystemRandom().shuffle(models)
        answers = []
        for i, choice in enumerate(models):
            checkpoint(ctx.control)
            ctx.emit({"stage": "Сравнение версий", "done": i, "total": len(models)})
            version = choice.get("checkpoint") or "last"
            with open_model(ctx.store, choice["model"], version, options, ctx.control) as session:
                result = measured_answer(ctx, session, p["prompt"])
                result["load_seconds"] = session.load_seconds
            if result["finish_reason"] == "stopped":
                return {"answers": answers, "status": "stopped"}
            answer = {**result, "model": choice["model"], "checkpoint": version, "id": new_id(), "score": None}
            answers.append(answer)
            ctx.store.event(ctx.key, "answer", answer)
        return {"answers": answers}
    ctx.stage("Загрузка модели")
    with open_model(ctx.store, p["model"], p.get("checkpoint"), options, ctx.control) as session:
        checkpoint(ctx.control)
        if kind == "diagnose":
            return session.diagnose(p["prompt"])
        if kind == "evaluate":
            return evaluate(ctx, session, p)
        if p.get("chat"):
            result = generate_chat(ctx, session, p)
        else:
            result = measured_answer(ctx, session, p["prompt"], stream=True)
            result["load_seconds"] = session.load_seconds
    if result.get("finish_reason") == "stopped":
        result["status"] = "stopped"
    return result
