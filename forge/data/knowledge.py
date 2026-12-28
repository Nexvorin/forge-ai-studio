"""Локальный индекс SQLite FTS5, поиск по векторам и объединение рангов."""
import heapq
import json
import re
import sqlite3
import zlib
from contextlib import closing
from pathlib import Path

from .common import (Interrupted, available, bounded_int, checkpoint, local, metadata, output,
                     progress, readonly, reviewed, save_json, sha256, sqlite_control, sqlite_path)
from .datasets import _ids

MODES = {"hybrid", "text", "vector"}
STOP = set("это как что зачем почему который которая для или есть где кто когда какой чем про каким какая the what of and was who how".split())


def _terms(text):
    words = re.findall(r"[^\W_]+", text.casefold().replace("ё", "е"))
    return [w for w in words if w not in STOP and (len(w) > 1 or w.isdigit())] or words


def _features(texts):
    """Signed hashing of word prefixes and trigrams. This projection is lexical, not a neural embedding."""
    import numpy as np

    batch = np.zeros((len(texts), 512), dtype=np.float32)
    for row, text in zip(batch, texts):
        features = {}
        for word in _terms(text):
            for key in [word[:5], *(word[i:i+3] for i in range(len(word)-2))]:
                features[key] = features.get(key, 0) + 1
        for term, count in features.items():
            digest = zlib.crc32(term.encode("utf-8"))
            row[digest % len(row)] += (1 if digest & 512 else -1) * count ** 0.5
        row /= max(float(np.linalg.norm(row)), 1e-9)
    return batch


def _bert(path, expected=None):
    """Allowlisted BERT encoder from local weights only, without loading repository code."""
    from forge.ml.checkpoints import inspect_tensor_header, read_json

    path = local(path)
    files = {}
    for key, max_mb in (("config.json", 1), ("tokenizer.json", 64), ("model.safetensors", 1024)):
        source = local(path / key)
        if not source.is_file() or source.stat().st_size > (max_mb << 20):
            raise ValueError(f"Для BERT нужен локальный файл {key} до {max_mb} МиБ")
        files[key] = sha256(source)
    if expected is not None and expected != files:
        raise ValueError("Файлы BERT изменились. Пересоберите индекс")
    config = read_json(path / "config.json", 1 << 20)
    if config.get("model_type") != "bert":
        raise ValueError("Поддерживается только локальный энкодер BERT с усреднением токенов")
    bounds = dict(vocab_size=500_000, hidden_size=1536, max_position_embeddings=8192,
                  num_attention_heads=32, num_hidden_layers=32, intermediate_size=8192, type_vocab_size=16)
    sizes = {k: bounded_int(config.get(k, 2 if k == "type_vocab_size" else None), 1, hi, k)
             for k, hi in bounds.items()}
    dim = sizes["hidden_size"]
    ff, heads = sizes["intermediate_size"], sizes["num_attention_heads"]
    # BertModel without a pooler, including projection biases and LayerNorm.
    params = dim * (sizes["vocab_size"] + sizes["max_position_embeddings"] + sizes["type_vocab_size"] + 2)
    params += sizes["num_hidden_layers"] * (dim * (4 * dim + 2 * ff + 9) + ff)
    if params > 250_000_000 or dim % sizes["num_attention_heads"]:
        raise ValueError("Проверьте число голов BERT и лимит 250 млн параметров")
    if config.get("hidden_act", "gelu") != "gelu":
        raise ValueError("Энкодер BERT должен использовать GELU")
    weights = path / "model.safetensors"
    weight_bytes = weights.stat().st_size
    if weight_bytes < 2 * params:
        raise ValueError("Веса BERT несовместимы с конфигурацией энкодера")
    inspect_tensor_header(weights)

    from forge.ml.runtime import require_ram

    # FP32 model + source weights and tokenizer + up to eight documents per
    # inference batch. Include the CPU fallback with materialized attention.
    tokens = min(512, sizes["max_position_embeddings"])
    activations = 4 * 8 * tokens * (12 * dim + 2 * ff + 4 * heads * tokens)
    require_ram(4 * params + weight_bytes + 12 * (path / "tokenizer.json").stat().st_size + activations)

    import torch
    from safetensors.torch import load_file
    from tokenizers import Tokenizer
    from transformers import BertConfig, BertModel

    from forge.ml.storage import _require_finite

    tokenizer = Tokenizer.from_file(str(path / "tokenizer.json"))
    tokenizer.enable_truncation(max_length=tokens)
    pad_id = bounded_int(config.get("pad_token_id", 0), 0, sizes["vocab_size"] - 1, "ID заполнения")
    tokenizer.enable_padding(pad_id=pad_id)
    cfg = BertConfig(**sizes, pad_token_id=pad_id, layer_norm_eps=float(config.get("layer_norm_eps", 1e-12)))
    raw = load_file(weights, device="cpu")
    tensors = {k.removeprefix("bert."): v for k, v in raw.items()}
    if len(tensors) != len(raw):
        raise ValueError("Веса BERT несовместимы с конфигурацией энкодера")
    for k in ("pooler.dense.weight", "pooler.dense.bias", "embeddings.position_ids"):
        tensors.pop(k, None)
    _require_finite(tensors)
    with torch.device("cpu"):
        model = BertModel(cfg, add_pooling_layer=False).eval()
    try:
        model.load_state_dict(tensors, strict=True)
    except RuntimeError as exc:
        raise ValueError("Веса BERT несовместимы с конфигурацией энкодера") from exc

    @torch.inference_mode()
    def encode(texts):
        rows = tokenizer.encode_batch(texts)
        ids = torch.tensor([r.ids for r in rows], device="cpu")
        mask = torch.tensor([r.attention_mask for r in rows], device="cpu")
        hidden = model(input_ids=ids, attention_mask=mask).last_hidden_state
        pooled = (hidden * mask[..., None]).sum(1) / mask.sum(-1, keepdim=True).clamp_min(1)
        if not torch.isfinite(pooled).all():
            raise ValueError("Энкодер BERT вернул NaN или Inf")
        return torch.nn.functional.normalize(pooled).numpy()

    return encode, files


def _chunks(text, size, overlap, start=0):
    while start < len(text):
        end = min(len(text), start + size)
        if end < len(text):
            lo = start + max(overlap + 1, size * 2 // 3)
            gap = max(text.rfind(" ", lo, end), text.rfind("\n", lo, end))
            if gap >= lo:
                end = gap
        if text[start:end].strip():
            yield start, end, text[start:end]
        if end == len(text):
            return
        start = end - overlap


def build_index(dataset: Path, out: Path, options=None, emit=None, control=None):
    opts = options or {}
    mode = opts.get("mode", "hybrid")
    if not isinstance(mode, str) or mode not in MODES:
        raise ValueError("Выберите текстовый, векторный или гибридный поиск")
    size = bounded_int(opts.get("chunk_size", 800), 32, 8192, "Размер фрагмента")
    overlap = bounded_int(opts.get("overlap", size // 8), 0, size * 4 // 5, "Перекрытие")
    exclude = _ids(opts.get("exclude", []))
    meta = reviewed(dataset)
    out = output(out)
    checkpoint(control)
    model = opts.get("embedding_model")
    embed = None
    identity = dict(dataset_hash=meta["dataset_hash"], chunk_size=size, overlap=overlap,
                    mode=mode, embedding=None, exclude=sorted(exclude))
    if mode != "text":
        if model:
            embed, checksums = _bert(model)
            identity.update(embedding="BERT · CPU", embedding_model=str(local(model)), model_files=checksums)
        else:
            embed = _features
            identity["embedding"] = "Лексические триграммы · 512"
    name = out / "index.sqlite3"
    with closing(readonly(dataset / "documents.sqlite3")) as src, closing(sqlite3.connect(sqlite_path(name))) as db:
        db.execute("PRAGMA trusted_schema=OFF")
        db.executescript("""
        CREATE TABLE IF NOT EXISTS chunks(
            id INTEGER PRIMARY KEY, doc_id INTEGER, source TEXT, position INTEGER, start INTEGER, end INTEGER,
            text TEXT, vector BLOB);
        CREATE TABLE IF NOT EXISTS state(id INTEGER PRIMARY KEY, identity TEXT, doc_id INTEGER);
        """)
        saved = db.execute("SELECT identity,doc_id FROM state WHERE id=1").fetchone()
        stamp = json.dumps(identity, sort_keys=True)
        if saved and saved[0] != stamp:
            raise ValueError("Параметры индекса изменились после паузы. Создайте новый индекс")
        last = saved[1] if saved else 0
        db.execute("INSERT OR REPLACE INTO state VALUES(1,?,?)", (stamp, last))
        db.commit()
        batch = []
        previous = db.execute("SELECT doc_id,end FROM chunks ORDER BY id DESC LIMIT 1").fetchone()
        pending = 0

        def flush():
            if not batch:
                return
            vectors = (embed([r[-1] for r in batch]).astype("<f2") if embed else [None] * len(batch))
            db.executemany("""INSERT INTO chunks (doc_id,source,position,start,end,text,vector)
                              VALUES (?,?,?,?,?,?,?)""",
                           ((*row, vec.tobytes() if embed else None) for row, vec in zip(batch, vectors)))
            batch.clear()

        def commit():
            flush()
            db.execute("UPDATE state SET doc_id=? WHERE id=1", (last,))
            db.commit()

        try:
            for doc in src.execute("SELECT id,source,position,text FROM docs WHERE id>? ORDER BY id", (last,)):
                if doc["id"] not in exclude:
                    offset = 0
                    if previous and previous[0] == doc["id"]:
                        offset = previous[1] if previous[1] == len(doc["text"]) else previous[1] - overlap
                    for start, end, text in _chunks(doc["text"], size, overlap, offset):
                        batch.append((doc["id"], doc["source"], doc["position"], start, end, text))
                        pending += 1
                        if len(batch) >= 8:
                            action = checkpoint(control)
                            flush()
                            if action == "save" or pending >= 512:
                                available(out)
                                commit()
                                pending = 0
                last = doc["id"]
                if last % 64 == 0:
                    progress(emit, "Индексация", last, meta["count"])
                    available(out)
                    if checkpoint(control) == "save" or last % 512 == 0:
                        commit()
            checkpoint(control)
        except Interrupted:
            # The final chunk records an exact restart point inside the current document.
            commit()
            raise
        commit()
        n, docs = db.execute("SELECT count(*),count(DISTINCT doc_id) FROM chunks").fetchone()
        if not n:
            raise ValueError("Нет документов для индексации")
        progress(emit, "Полнотекстовый индекс", 0, 1)
        checkpoint(control)
        with sqlite_control(db, control):
            db.execute("CREATE INDEX IF NOT EXISTS sources ON chunks(source)")
            db.execute("""CREATE VIRTUAL TABLE IF NOT EXISTS search USING
                          fts5(text,content='chunks',content_rowid='id',tokenize='unicode61')""")
            db.execute("INSERT INTO search(search) VALUES('rebuild')")
        db.commit()
    return save_json(out / "meta.json", dict(identity, chunks=n, documents=docs))


def _nearest(db, vector, source, limit, neural):
    import numpy as np

    sql = "SELECT id,CASE WHEN typeof(vector)='blob' AND length(vector)=? THEN vector END AS vector FROM chunks"
    params = (2 * len(vector),)
    if source:
        sql += " WHERE source=?"
        params += (source,)
    cursor = db.execute(sql, params)
    best = []
    while rows := cursor.fetchmany(512):
        if any(r["vector"] is None for r in rows):
            raise ValueError("Размерность векторов изменилась. Пересоберите индекс")
        block = np.frombuffer(b"".join(r["vector"] for r in rows), dtype="<f2").reshape(len(rows), -1)
        if not np.isfinite(block).all():
            raise ValueError("Некорректные значения векторов. Пересоберите индекс")
        for row, score in zip(rows, block.astype(np.float32) @ vector):
            if score > (0.0 if neural else 0.1):
                if len(best) < limit:
                    heapq.heappush(best, (float(score), row["id"]))
                else:
                    heapq.heappushpop(best, (float(score), row["id"]))
    return [i for _, i in sorted(best, reverse=True)]


def retrieve(index: Path, query: str, options=None):
    if not isinstance(query, str) or not query.strip() or len(query) > 8192:
        raise ValueError("Введите вопрос до 8192 символов")
    opts = options or {}
    meta = metadata(index)
    mode = opts.get("mode", meta.get("mode"))
    if not isinstance(mode, str) or mode not in MODES or (mode != "text" and not meta.get("embedding")):
        raise ValueError("В этой базе нет векторов. Используйте текстовый поиск или пересоберите индекс")
    limit = bounded_int(opts.get("limit", 5), 1, 50, "Количество фрагментов")
    terms = list(dict.fromkeys(_terms(query)))[:24]
    if not terms:
        return dict(items=[], mode=mode)
    source = opts.get("source")
    if source is not None and (not isinstance(source, str) or len(source) > 65536):
        raise ValueError("Проверьте путь источника")
    ranks = {}
    k = max(limit * 4, 24)
    with closing(readonly(index / "index.sqlite3")) as db:
        stored = db.execute("SELECT identity FROM state WHERE id=1").fetchone()
        identity = {k: v for k, v in meta.items() if k not in {"documents", "chunks"}}
        if not stored or stored[0] != json.dumps(identity, sort_keys=True):
            raise ValueError("Описание и содержимое индекса различаются. Пересоберите индекс")
        if mode != "vector":
            match = " OR ".join('"' + t[:6] + '"*' for t in terms)
            condition = "AND chunks.source=?" if source else ""
            cursor = db.execute(f"""SELECT chunks.id FROM search JOIN chunks ON chunks.id=search.rowid
                         WHERE search MATCH ? {condition} ORDER BY rank, chunks.id LIMIT ?""",
                         (match, source, k) if source else (match, k))
            for rank, row in enumerate(cursor, 1):
                ranks[row["id"]] = dict(text_rank=rank)
        if mode != "text":
            model = meta.get("embedding_model")
            embed = _bert(model, meta["model_files"])[0] if model else _features
            ids = _nearest(db, embed([query])[0], source, k, bool(model))
            for rank, i in enumerate(ids, 1):
                ranks.setdefault(i, {})["vector_rank"] = rank
        items = []
        for key, positions in ranks.items():
            row = db.execute("""SELECT id,doc_id,source,position,start,end,text FROM chunks WHERE id=?
                                AND doc_id>0 AND start>=0 AND end>start AND end-start<=8192
                                AND length(text)<=8192 AND length(source)<=65536""", (key,)).fetchone()
            if (not row or not isinstance(row["text"], str) or not isinstance(row["source"], str)
                    or type(row["start"]) is not int or type(row["end"]) is not int
                    or row["end"] - row["start"] != len(row["text"])):
                raise ValueError("В индексе повреждён фрагмент. Пересоберите индекс")
            fragment = dict(row)
            score = sum(1 / (60 + rank) for rank in positions.values())
            if opts.get("rerank"):
                lower = fragment["text"].casefold().replace("ё", "е")
                score *= 1 + sum(t in lower for t in terms) / len(terms)
            items.append(dict(fragment, **positions, score=score))
    items.sort(key=lambda x: (-x["score"], x["id"]))
    return dict(items=items[:limit], mode=mode)
