"""Неизменяемые версии корпусов с промежуточным состоянием и разбиением по группам."""
import csv
import hashlib
import json
import os
import re
import sqlite3
import time
from contextlib import ExitStack, closing
from difflib import SequenceMatcher
from functools import partial
from itertools import islice
from pathlib import Path

from forge.paths import FOLDERS

from .clean import settings, transform
from .common import (Interrupted, available, bounded_int, check_file, checkpoint, local, metadata,
                     output, progress, read_object, readonly, reviewed, save_json, sha256, sqlite_control, sqlite_path)
from .extract import CODE, TEXT, Record, assigned_split, discover, extract, suffix

SCHEMA = """
CREATE TABLE IF NOT EXISTS docs (
 id INTEGER PRIMARY KEY, text TEXT NOT NULL, kind TEXT, messages TEXT, rejected TEXT,
 source TEXT, position INTEGER, language TEXT, chars INTEGER, words INTEGER, flags TEXT,
 split TEXT, checksum TEXT, family TEXT, signature TEXT, head TEXT, tail TEXT
);
CREATE INDEX IF NOT EXISTS exact_doc ON docs(checksum);
CREATE INDEX IF NOT EXISTS families ON docs(family);
CREATE INDEX IF NOT EXISTS norm_doc ON docs(signature);
CREATE INDEX IF NOT EXISTS doc_head ON docs(head, chars);
CREATE INDEX IF NOT EXISTS doc_tail ON docs(tail, chars);
CREATE TABLE IF NOT EXISTS state (id INTEGER PRIMARY KEY, value TEXT);
CREATE TABLE IF NOT EXISTS origins (doc_id INTEGER PRIMARY KEY, data TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS aliases (family TEXT PRIMARY KEY, target TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS assigned (family TEXT PRIMARY KEY, split TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS named_sources (source TEXT PRIMARY KEY);
"""
FIELDS = "id,text,kind,messages,rejected,source,position,language,chars,words,flags,split"


def _fields(meta):
    if meta.get("synthetic"):
        return FIELDS + ",(SELECT data FROM origins WHERE doc_id=docs.id) AS origin"
    return FIELDS


def _hash(value):
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _normal(text):
    return " ".join(re.findall(r"\w+|[+\-*/=<>%×÷^]", text.casefold())) or text.strip()


def _related(a, b):
    if a == b:
        return True
    if min(len(a), len(b)) < 60:
        return False
    if re.findall(r"\d+|[+\-*/=<>%×÷^]", a) != re.findall(r"\d+|[+\-*/=<>%×÷^]", b):
        return False
    if max(len(a), len(b)) < 900:
        return SequenceMatcher(None, a, b).ratio() >= 0.93
    # Триграммы слов сохраняют порядок, а сравнение не строит квадратичную матрицу.
    def shingles(text):
        words = text[:32_768].split()
        return set(zip(words, words[1:], words[2:]))
    x, y = shingles(a), shingles(b)
    return len(x | y) >= 5 and len(x & y) >= 0.84 * len(x | y)


def _pin(db, family, split):
    if not split:
        return
    row = db.execute("SELECT split FROM assigned WHERE family=?", (family,)).fetchone()
    if row and row[0] != split:
        raise ValueError("Один документ или вопрос отнесён к разным выборкам. Устраните пересечение")
    if not row:
        db.execute("INSERT INTO assigned VALUES(?,?)", (family, split))


def _insert(db, item, group, opts, stats, split=None):
    text = item["text"]
    checksum = _hash(json.dumps((text, item["messages"], item["rejected"]), ensure_ascii=False))
    normal = _normal(text + ("\n" + item["rejected"] if item["rejected"] else ""))
    signature = _hash(normal)
    head, tail = normal[:24], normal[-24:]
    question = next((m["content"] for m in item["messages"] if m["role"] == "user"), None)
    key = group if group is not None else (_normal(question) if question else normal)
    family = _hash(f"{opts['seed']}\0{key}")
    # A duplicate page can join two files halfway through either document.
    # All subsequent pages must follow the same canonical family.
    while alias := db.execute("SELECT target FROM aliases WHERE family=?", (family,)).fetchone():
        family = alias[0]
    exact = db.execute("SELECT family FROM docs WHERE checksum=? LIMIT 1", (checksum,)).fetchone()
    close = None
    if not exact:
        close = db.execute("SELECT family FROM docs WHERE signature=? LIMIT 1", (signature,)).fetchone()
        if not close and len(normal) >= 60 and not question and not item["rejected"]:
            candidates = db.execute("""SELECT family,text FROM docs WHERE (head=? OR tail=?)
                AND chars BETWEEN ? AND ? LIMIT 48""", (head, tail, len(text)*0.85, len(text)*1.18))
            close = next((row for row in candidates if _related(normal, _normal(row[1]))), None)
    if match := exact or close:
        if family != match[0]:
            fixed = db.execute("SELECT split FROM assigned WHERE family=?", (family,)).fetchone()
            if fixed:
                _pin(db, match[0], fixed[0])
                db.execute("DELETE FROM assigned WHERE family=?", (family,))
            db.execute("INSERT INTO aliases VALUES(?,?)", (family, match[0]))
            db.execute("UPDATE docs SET family=? WHERE family=?", (match[0], family))
            family = match[0]
        _pin(db, family, split)
        if (exact and opts["dedup"]) or (close and opts["near_dedup"]):
            stats["duplicates" if exact else "near_duplicates"] += 1
            return False
    else:
        _pin(db, family, split)
    db.execute("""INSERT INTO docs
        (text,kind,messages,rejected,source,position,language,chars,words,flags,checksum,family,signature,head,tail)
        VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
        (text, item["kind"], json.dumps(item["messages"], ensure_ascii=False) if item["messages"] else None,
         item["rejected"], item["source"], item["position"], item["language"], item["chars"], item["words"],
         json.dumps(item["flags"]), checksum, family, signature, head, tail))
    stats["accepted"] += 1
    stats["flagged"] += int(bool(item["flags"]))
    return True


def _split(db, opts):
    db.execute("UPDATE docs SET split=assigned.split FROM assigned WHERE docs.family=assigned.family")
    n = db.execute("SELECT COUNT(DISTINCT family) FROM docs WHERE split IS NULL").fetchone()[0]
    if not n:
        return
    val = round(n * opts["val_pct"] / 100)
    test = round(n * opts["test_pct"] / 100)
    if n >= 3:
        val = max(val, int(opts["val_pct"] > 0))
        test = max(test, int(opts["test_pct"] > 0))
    val = min(val, n - 1)
    test = min(test, n - 1 - val)
    for name, limit in (("val", val), ("test", test)):
        if limit:
            db.execute("""UPDATE docs SET split=? WHERE family IN
                       (SELECT DISTINCT family FROM docs WHERE split IS NULL ORDER BY family LIMIT ?)""",
                       (name, limit))
    db.execute("UPDATE docs SET split='train' WHERE split IS NULL")


def _stats():
    return dict(seen=0, accepted=0, duplicates=0, near_duplicates=0, filtered=0, flagged=0)


def _shorten(item, size=600):
    item["truncated"] = max(len(item["text"]), len(item.get("rejected") or "")) > size
    if item["truncated"]:
        item["messages"] = []
        if item["rejected"]:
            item["rejected"] = item["rejected"][:size]
    for k in ("text", "original"):
        if item.get(k):
            item[k] = item[k][:size]
    return item


def preview(paths, options=None):
    opts = settings(options)
    files = discover(paths)
    columns, items, warnings = {}, [], []
    stats = _stats()
    budget = 8_000_000
    with closing(sqlite3.connect(":memory:")) as db:
        db.executescript(SCHEMA)
        for path in files:
            for record in islice(extract(path, opts), opts["sample"] - stats["seen"]):
                stats["seen"] += 1
                if isinstance(record.value, dict):
                    columns.update(dict.fromkeys(str(k)[:256] for k in list(record.value)[:256]))
                try:
                    item = transform(record, opts, preview=True)
                except ValueError as exc:
                    if not columns:
                        raise
                    if str(exc) not in warnings:
                        warnings.append(str(exc))
                    item = None
                if item is None:
                    stats["filtered"] += 1
                else:
                    split = assigned_split(record)
                    budget -= len(item["text"]) + len(item["rejected"] or "")
                    if budget < 0:
                        stats["seen"] -= 1
                        warnings.append("Предпросмотр ограничен восемью миллионами символов")
                        break
                    if _insert(db, item, record.group, opts, stats, split):
                        items.append(_shorten(dict(item, id=len(items)+1, split=split), 2000))
            if budget < 0 or stats["seen"] >= opts["sample"]:
                break
    formats = sorted({suffix(path) for path in files})
    suggestions = []
    if set(formats) & CODE:
        suggestions.append("В исходном коде сохраняются отступы. Проверьте табуляцию и служебные символы.")
    if any(x["split"] for x in items):
        suggestions.append("Найдена разметка выборок. Указанные в источнике разделы сохранятся.")
    if not items and columns:
        suggestions.append("Укажите столбцы текста или пары вопроса и ответа, затем обновите просмотр.")
    elif len(files) == 1 and formats[0] in TEXT - CODE and opts["split"] == "document":
        suggestions.append("Один файл останется в общей группе. Для независимых записей выберите строки или абзацы.")
    if stats["flagged"] and opts["privacy"] == "flag":
        suggestions.append("Проверьте отмеченные записи. Для скрытия контактов выберите маскирование.")
    if "pdf" in formats and not items:
        suggestions.append("У сканированного PDF может отсутствовать текстовый слой. Проверьте распознавание.")
    return dict(files=len(files), bytes=sum(s[0] for s in files.values()), columns=list(columns),
                items=items, stats=stats, warnings=warnings, formats=formats, suggestions=suggestions)


def _finish(db, state, opts, file_count, source_bytes, emit, control):
    if not state["stats"]["accepted"]:
        raise ValueError("Нет подходящих документов. Проверьте формат, кодировку и фильтры")
    _split(db, opts)
    content = hashlib.sha256()
    names = {}
    for i, (digest, split, source) in enumerate(db.execute("SELECT checksum,split,source FROM docs ORDER BY id")):
        if i % 16_384 == 0:
            checkpoint(control)
            progress(emit, "Проверка выборок", i, state["stats"]["accepted"])
        content.update((digest + split).encode("ascii"))
        if len(names) < 301:
            names[source] = None
    db.executemany("INSERT OR IGNORE INTO named_sources VALUES(?)", ((name,) for name in names))
    count, chars, words, chats, prefs = db.execute("""SELECT COUNT(*), SUM(chars), SUM(words),
        SUM(kind!='text'), SUM(kind='preference') FROM docs""").fetchone()
    languages = dict(db.execute("SELECT language,COUNT(*) FROM docs GROUP BY language"))
    splits = dict(train=0, val=0, test=0)
    splits.update(db.execute("SELECT split,COUNT(*) FROM docs GROUP BY split"))
    db.execute("CREATE INDEX IF NOT EXISTS split_id ON docs(split,id)")
    return dict(count=count, chars=chars, words=words, chats=chats, preferences=prefs, languages=languages,
                **splits, files=file_count, bytes=source_bytes, dataset_hash=content.hexdigest(),
                stats=state["stats"], options=opts)


def _build(streams, out, opts, identity, file_count, size, emit, control, extra=None, *,
           portable=None, legacy_identity=None):
    out = output(out)
    work = out / "working.sqlite3"
    final = out / "documents.sqlite3"
    checkpoint(control)
    identities = {identity, legacy_identity} if legacy_identity else {identity}
    if final.exists():
        # Recovery if the worker exited after the database rename but before publishing metadata.
        with closing(readonly(final)) as db:
            saved = db.execute("SELECT value FROM state WHERE id=1").fetchone()
        state = json.loads(saved[0]) if saved else {}
        if state.get("identity") not in identities or "result" not in state:
            raise ValueError("В каталоге результата есть другая версия. Выберите новый каталог")
        return save_json(out / "meta.json", state["result"])
    with closing(sqlite3.connect(sqlite_path(work))) as db:
        db.execute("PRAGMA trusted_schema=OFF")
        db.executescript(SCHEMA)
        saved = db.execute("SELECT value FROM state WHERE id=1").fetchone()
        state = (json.loads(saved[0]) if saved else
                 dict(identity=identity, file=0, row=0, stats=_stats(), portable=bool(portable)))
        if state["identity"] not in identities:
            raise ValueError("Исходные данные или настройки изменились. Создайте новую версию")
        stats = state["stats"]

        def flush():
            db.execute("INSERT OR REPLACE INTO state VALUES(1,?)", (json.dumps(state),))
            db.commit()

        flush()
        last = time.monotonic()
        try:
            for i, stream in enumerate(streams):
                if i < state["file"]:
                    continue
                cursor = state.get("cursor", {}) if callable(stream) else {}
                records = stream(cursor) if callable(stream) else stream
                for index, record in enumerate(records, cursor.get("position", 0)):
                    if index % 64 == 0:
                        action = checkpoint(control)
                        if action == "save" or time.monotonic() - last >= 1.0:
                            flush()
                            available(out)
                            if index < state["row"]:
                                progress(emit, "Восстановление позиции", index, state["row"])
                            else:
                                progress(emit, "Подготовка данных", i, file_count, documents=stats["accepted"])
                            last = time.monotonic()
                    if index < state["row"]:
                        continue
                    item = transform(record, opts)
                    group = record.group
                    if group and portable and state.get("portable"):
                        before, after = portable[i]
                        group = after + group[len(before):] if group.startswith(before) else group
                    if item is None:
                        stats["filtered"] += 1
                    elif _insert(db, item, group, opts, stats, assigned_split(record)):
                        origin = record.origin
                        if origin is None and isinstance(record.value, dict) and record.value.get("synthetic") is True:
                            origin = record.value.get("origin") or {"source": record.source}
                            if isinstance(origin, str):
                                origin = json.loads(origin)
                            if not isinstance(origin, dict):
                                raise ValueError("Неверный формат сведений о синтетическом примере")
                        if origin is not None:
                            db.execute("INSERT INTO origins VALUES(?,?)",
                                       (stats["accepted"], json.dumps(origin, ensure_ascii=False)))
                    stats["seen"] += 1
                    state["row"] = index + 1
                    if record.cursor:
                        state["cursor"] = record.cursor
                state["file"], state["row"] = i + 1, 0
                state.pop("cursor", None)
                progress(emit, "Подготовка данных", i + 1, file_count, documents=stats["accepted"])
            checkpoint(control)
        except Interrupted:
            flush()
            raise
        if "result" not in state:
            # Commit imported rows first. SQLite may roll back a long UPDATE when interrupted.
            flush()
            progress(emit, "Разделение выборок", 0, 1)
            with sqlite_control(db, control):
                result = _finish(db, state, opts, file_count, size, emit, control)
            if db.execute("SELECT 1 FROM origins LIMIT 1").fetchone():
                result.update(synthetic=True, review_required=True)
            result.update(extra or {})
            state["result"] = result
            flush()
    work.replace(final)
    return save_json(out / "meta.json", state["result"])


def prepare(paths, out, options=None, emit=None, control=None):
    opts = settings(options)
    files = discover(paths)
    size = sum(pair[0] for pair in files.values())
    out = local(out)
    root = out.parent.parent
    managed = out.parent.name == FOLDERS["dataset"] and re.fullmatch(r"[0-9a-f]{32}", out.name)

    def stable_name(path):
        if managed and path.is_relative_to(root):
            relative = path.relative_to(root)
            parts = relative.parts
            if len(parts) >= 3 and parts[0] in FOLDERS.values() and re.fullmatch(r"[0-9a-f]{32}", parts[1]):
                return "@forge/" + relative.as_posix()
        return str(path)

    # Stable document families are required when a paused import continues on a different drive.
    names = [(str(path), stable_name(path)) for path in files]

    def fingerprint(index):
        return _hash(json.dumps([[(pair[index], stamp) for pair, stamp in zip(names, files.values())], opts],
                                sort_keys=True))

    identity = fingerprint(1)
    legacy = fingerprint(0) if any(a != b for a, b in names) else None

    def records(path, cursor):
        yield from extract(path, opts, cursor)
        stat = path.stat()
        if files[path] != (stat.st_size, stat.st_mtime_ns):
            raise ValueError("Файл изменился в процессе чтения. Создайте новую версию")

    return _build((partial(records, path) for path in files), out, opts, identity, len(files), size, emit, control,
                  portable=names if legacy else None, legacy_identity=legacy)


def _decode(row):
    item = dict(row)
    item["messages"] = json.loads(item["messages"]) if item["messages"] else []
    item["flags"] = json.loads(item["flags"])
    if item.get("origin"):
        item["origin"] = json.loads(item["origin"])
        item["synthetic"] = True
    return item


def documents(dataset: Path, query="", offset=0, limit=40, filters=None):
    bounded_int(offset, 0, 2**63 - 1, "Смещение")
    bounded_int(limit, 1, 250, "Количество строк")
    if not isinstance(query, str) or len(query) > 1000:
        raise ValueError("Строка поиска длиннее 1000 символов")
    filters = filters or {}
    full = filters.get("id") not in (None, "")
    if full:
        bounded_int(filters["id"], 1, 2**63 - 1, "Идентификатор документа")
    conditions, args = [], []
    for k in ("split", "source", "language", "kind", "id"):
        if filters.get(k) not in (None, ""):
            conditions.append(k + "=?")
            args.append(filters[k])
    if "flagged" in filters:
        conditions.append("flags!='[]'" if filters["flagged"] else "flags='[]'")
    if query:
        conditions.append("instr(fold(text), ?)>0")
        args.append(query.casefold())
    where = " WHERE " + " AND ".join(conditions) if conditions else ""
    fields = _fields(metadata(dataset))
    with closing(readonly(dataset / "documents.sqlite3")) as db:
        db.create_function("fold", 1, str.casefold, deterministic=True)
        total = db.execute("SELECT count(*) FROM docs" + where, args).fetchone()[0]
        rows = db.execute(f"SELECT {fields} FROM docs{where} ORDER BY id LIMIT ? OFFSET ?",
                          [*args, limit, offset])
        items = [_decode(r) if full else _shorten(_decode(r)) for r in rows]
        result = dict(total=total, offset=offset, items=items)
        if filters.get("list_sources") is True:
            indexed = db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='named_sources'").fetchone()
            table = "named_sources" if indexed else "docs"
            names = [row[0] for row in db.execute(f"SELECT DISTINCT source FROM {table} LIMIT 301")]
            result.update(sources=names[:300], sources_truncated=len(names) > 300)
        return result


def _ids(ids):
    if not isinstance(ids, list) or len(ids) > 20_000 or any(type(i) is not int or not 1 <= i < 2**63 for i in ids):
        raise ValueError("Выберите до 20 000 документов")
    return set(ids)


def preference_pairs(dataset: Path, approved_ids: list[int]) -> list[dict]:
    """Build DPO inputs only from the caller's explicitly confirmed, reviewed train examples."""
    from .review import parse_candidate

    reviewed(dataset)
    selected = _ids(approved_ids)
    if not selected or len(selected) != len(approved_ids):
        raise ValueError("Укажите подтверждённые пары без повторов")
    pairs = []
    budget = 16 << 20
    with closing(readonly(dataset / "documents.sqlite3")) as db:
        for key in approved_ids:
            row = db.execute("""SELECT messages,rejected FROM docs
                              WHERE id=? AND split='train' AND kind='preference'""", (key,)).fetchone()
            if row is None:
                raise ValueError(f"Документ {key} не является парой из обучающей выборки")
            budget -= len(row["messages"].encode("utf-8")) + len(row["rejected"].encode("utf-8"))
            if budget < 0:
                raise ValueError("Разделите пары предпочтений на части до 16 МиБ")
            chat = parse_candidate({"messages":json.loads(row["messages"])})["messages"]
            prefix = chat[:-1]
            chosen = chat[-1]["content"]
            alternative = prefix + [dict(role="assistant", content=row["rejected"])]
            rejected = parse_candidate({"messages":alternative})["answer"]
            if chosen.strip() == rejected.strip():
                raise ValueError(f"Ответы пары {key} совпадают")
            pairs.append(dict(id=str(key), messages=prefix, chosen=chosen, rejected=rejected, approved=True))
    return pairs


def revise(dataset, out, options, emit=None, control=None):
    meta = metadata(dataset)
    edits = {e["id"]: e for e in options.get("edits", [])}
    exclude = _ids(options.get("exclude", []))
    selected = _ids(options.get("ids", []))
    approve = _ids(options.get("approve", []))
    if "approve" in options and (not approve or not meta.get("review_required")):
        raise ValueError("Выберите проверенные синтетические примеры")
    find, replacement = options.get("find", ""), options.get("replace", "")
    if not isinstance(find, str) or not isinstance(replacement, str):
        raise ValueError("Образец и замена должны быть строками")
    if not (edits or exclude or find or approve):
        raise ValueError("Нет изменений для сохранения")
    if any(i > meta["count"] for i in exclude | selected | approve | _ids(list(edits))):
        raise ValueError("Выбранный документ не найден")

    def records(cursor):
        position = cursor.get("position", 0)
        with closing(readonly(dataset / "documents.sqlite3")) as db:
            for row in db.execute(f"SELECT {_fields(meta)},family FROM docs WHERE id>? ORDER BY id",
                                  (cursor.get("doc_id", 0),)):
                if row["id"] in exclude or (approve and row["id"] not in approve):
                    continue
                old = _decode(row)
                edit = edits.get(row["id"], {})
                value = {k: edit.get(k, old[k]) for k in ("text", "messages", "rejected")}
                if not value["messages"]:
                    value.pop("messages")
                elif "text" in edit and "messages" not in edit:
                    raise ValueError("Правьте реплики диалога отдельно")
                if find and (not selected or row["id"] in selected):
                    def replace(s):
                        if len(s) + s.count(find) * (len(replacement)-len(find)) > 2_000_000:
                            raise ValueError("После замены документ будет слишком большим")
                        return s.replace(find, replacement)
                    if not value.get("messages"):
                        value["text"] = replace(value["text"])
                    else:
                        value["messages"] = [dict(m, content=replace(m["content"])) for m in value["messages"]]
                    if value["rejected"]:
                        value["rejected"] = replace(value["rejected"])
                family = None if value.get("messages") else row["family"]
                position += 1
                yield Record(old["source"], old["position"], family, value, old.get("origin"), old["split"],
                             dict(position=position, doc_id=row["id"]))

    opts = settings({**meta["options"], "mapping": {}, "dedup": False, "near_dedup": False,
                     "html": False, "language": "all", "min_chars": 1, "quality": False})
    identity = _hash(meta["dataset_hash"] + json.dumps(options, sort_keys=True))
    extra = {k: meta[k] for k in ("synthetic", "review_required", "generator") if k in meta}
    if approve:
        extra.update(review_required=False, approved_from=meta["dataset_hash"])
    return _build([records], out, opts, identity, meta["files"], meta["bytes"], emit, control, extra)


def export_dataset(dataset, out, options=None, emit=None, control=None):
    options = options or {}
    fmt = options.get("format", "jsonl")
    if fmt not in ("jsonl", "txt", "csv", "parquet"):
        raise ValueError("Поддерживаются JSONL, TXT, CSV и Parquet")
    meta = metadata(dataset)
    if meta.get("synthetic") and fmt in {"txt", "csv"}:
        raise ValueError("Сохраняйте синтетические примеры вместе с происхождением в JSONL или Parquet")
    selected = _ids(options.get("ids", []))
    split = options.get("split")
    if split and split not in ("train", "val", "test"):
        raise ValueError("Неверная выборка")
    out = local(out)
    identity = _hash(json.dumps([meta["dataset_hash"], sorted(selected), split, fmt]))
    dest = local(out / f"dataset.{fmt}")
    tmp = local(out / "dataset.partial")
    marker = local(out / "exporting.json")
    if local(out / "meta.json").is_file():
        result = metadata(out)
        if result.get("selection") != identity or result.get("file") != dest.name:
            raise ValueError("В этом каталоге сохранена другая выборка")
        check_file(dest, result, control)
        return result
    output(out)
    saved = read_object(marker) if marker.is_file() else {"identity":identity}
    if saved.get("identity") != identity:
        raise ValueError("Выборка экспорта изменилась. Начните новую задачу")
    if result := saved.get("result"):
        if result.get("file") != dest.name:
            raise ValueError("Сведения об экспорте повреждены")
        check_file(dest if dest.exists() else tmp, result, control)
        if not dest.exists():
            tmp.replace(dest)
        return save_json(out / "meta.json", result)
    if dest.exists():
        raise ValueError("Файл назначения уже существует")
    count, last = saved.get("count", 0), saved.get("last", 0)
    stream = None
    with closing(readonly(dataset / "documents.sqlite3")) as db, ExitStack() as stack:
        if fmt == "parquet":
            import pyarrow as pa
            import pyarrow.parquet as pq

            string = pa.string()
            schema = pa.schema({"text": string, "messages": pa.list_(pa.struct({"role": string, "content": string})),
                                "rejected": string, "split": string, "source": string, "position": pa.int64(),
                                "synthetic": pa.bool_(), "origin": string})
            parquet = stack.enter_context(pq.ParquetWriter(tmp, schema))
            batch = []
            batch_chars = 0
        else:
            offset = saved.get("offset", 0)
            if offset and (not tmp.is_file() or tmp.stat().st_size < offset):
                raise ValueError("Не хватает данных экспорта после паузы")
            stream = stack.enter_context(tmp.open("r+" if offset else "w", encoding="utf8", newline=""))
            if offset:
                stream.seek(offset)
                stream.truncate()
            if fmt == "csv":
                writer = csv.writer(stream)
                if not offset:
                    writer.writerow(["text", "split", "source", "position"])

        def flush():
            if stream:
                stream.flush()
                os.fsync(stream.fileno())
                saved.update(last=last, count=count, offset=stream.tell())
            save_json(marker, saved)

        flush()
        previous = time.monotonic()
        n = meta["count"]
        try:
            for i, row in enumerate(db.execute(f"SELECT {_fields(meta)} FROM docs WHERE id>? ORDER BY id", (last,))):
                if i % 256 == 0:
                    action = checkpoint(control)
                    available(out)
                    progress(emit, "Экспорт", last, n)
                    if action == "save" or time.monotonic() - previous >= 1:
                        flush()
                        previous = time.monotonic()
                last = row["id"]
                if (split and row["split"] != split) or (selected and last not in selected):
                    continue
                text = row["text"]
                if fmt in ("jsonl", "parquet"):
                    data = _decode(row)
                    if not data["messages"]:
                        data.pop("messages")
                    if fmt == "jsonl":
                        stream.write(json.dumps(data, ensure_ascii=False) + "\n")
                    else:
                        if data.get("origin"):
                            data["origin"] = row["origin"]
                        batch.append(data)
                        batch_chars += len(text) + len(row["rejected"] or "")
                        if len(batch) >= 128 or batch_chars >= 4_000_000:
                            parquet.write_table(pa.Table.from_pylist(batch, schema=schema))
                            batch.clear()
                            batch_chars = 0
                elif fmt == "csv":
                    if text.lstrip().startswith(("=", "+", "-", "@")):
                        text = "'" + text
                    writer.writerow((text, row["split"], row["source"], row["position"]))
                else:
                    stream.write(text + "\n\n")
                count += 1
            if fmt == "parquet" and batch:
                parquet.write_table(pa.Table.from_pylist(batch, schema=schema))
        except Interrupted:
            flush()
            raise
        flush()
    if not count:
        raise ValueError("Нет документов для экспорта")
    result = dict(file=dest.name, count=count, bytes=tmp.stat().st_size,
                  sha256=sha256(tmp, control), selection=identity)
    save_json(marker, dict(identity=identity, result=result))
    tmp.replace(dest)
    save_json(out / "meta.json", result)
    marker.unlink(missing_ok=True)
    return result
