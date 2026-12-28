"""Train only on training documents. Store packed tokens and answer masks as plain mmap files."""
import hashlib
import io
import json
import os
import unicodedata
from contextlib import ExitStack, closing
from pathlib import Path

from .codec import Codec, load_tokenizer, save_tokenizer
from .common import (Interrupted, available, bounded_int, checkpoint, output,
                     progress, read_object, readonly, reviewed, save_json)

SPECIAL = ["<unk>", "<bos>", "<eos>", "<user>", "<bot>", "<nl>"]
SPLITS = ("train", "val", "test")


def _samples(db, total, limit, normalize, emit, control):
    used = 0
    rows = db.execute("SELECT text,messages FROM docs WHERE split='train' ORDER BY id")
    for count, row in enumerate(rows):
        if count % 128 == 0:
            checkpoint(control)
            progress(emit, "Сбор словаря", count, total)
        parts = (m["content"] for m in json.loads(row["messages"])) if row["messages"] else (row["text"],)
        for text in parts:
            if normalize != "none":
                text = unicodedata.normalize(normalize, text)
            for start in range(0, len(text), 2048):
                piece = text[start:start + min(2048, limit - used)]
                if piece.strip():
                    yield piece
                    used += len(piece)
                if used >= limit:
                    return


def _train_hf(algorithm, vocab_size, special, frequency, normalize, samples):
    from tokenizers import Tokenizer, decoders, models, normalizers, pre_tokenizers, trainers

    args = dict(vocab_size=vocab_size, special_tokens=special, show_progress=False)
    if algorithm == "wordpiece":
        tokenizer = Tokenizer(models.WordPiece(unk_token="<unk>"))
        tokenizer.pre_tokenizer = pre_tokenizers.BertPreTokenizer()
        tokenizer.decoder = decoders.WordPiece()
        trainer = trainers.WordPieceTrainer(min_frequency=frequency, **args)
    else:
        if algorithm == "unigram":
            tokenizer = Tokenizer(models.Unigram())
            trainer = trainers.UnigramTrainer(unk_token="<unk>", **args)
        else:
            tokenizer = Tokenizer(models.BPE(unk_token="<unk>"))
            if algorithm == "byte_bpe":
                args["initial_alphabet"] = pre_tokenizers.ByteLevel.alphabet()
            trainer = trainers.BpeTrainer(min_frequency=frequency, **args)
        if algorithm == "byte_bpe":
            tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
            tokenizer.decoder = decoders.ByteLevel()
        else:
            tokenizer.pre_tokenizer = pre_tokenizers.Metaspace(prepend_scheme="never")
            tokenizer.decoder = decoders.Metaspace(prepend_scheme="never")
    if normalize != "none":
        tokenizer.normalizer = getattr(normalizers, normalize)()
    tokenizer.train_from_iterator(samples, trainer=trainer)
    return tokenizer.to_str().encode("utf-8")


def train_tokenizer(dataset: Path, out: Path, options=None, emit=None, control=None):
    options = options or {}
    algorithm = options.get("algorithm", "byte_bpe")
    if algorithm not in ("byte_bpe", "bpe", "unigram", "wordpiece", "sentencepiece"):
        raise ValueError("Неизвестный алгоритм токенизации")
    normalize = options.get("normalize", "none")
    if normalize not in ("none", "NFC", "NFKC"):
        raise ValueError("Выберите нормализацию NFC, NFKC или none")
    extra = options.get("special_tokens", [])
    if not isinstance(extra, list) or len(extra) > 256 or any(
            not isinstance(s, str) or not s.strip() or len(s) > 128 for s in extra):
        raise ValueError("Ожидается список специальных токенов длиной до 128 символов")
    special = list(dict.fromkeys(SPECIAL + extra))
    minimum = len(special) + (256 if algorithm in ("byte_bpe", "sentencepiece") else 8)
    vocab = bounded_int(options.get("vocab_size", 4096), minimum, 262_144, "Размер словаря")
    min_freq = bounded_int(options.get("min_frequency", 2), 1, 1_000_000, "Минимальная частота")
    limit = bounded_int(options.get("sample_chars", 20_000_000), 1, 100_000_000, "Размер выборки")
    meta = reviewed(dataset)
    if not meta["train"]:
        raise ValueError("Нет документов для обучения словаря")
    out = output(out)
    checkpoint(control)
    # Native tokenizers may advance this single read-only iterator on a worker thread.
    with closing(readonly(dataset / "documents.sqlite3", check_same_thread=False)) as db:
        samples = _samples(db, meta["train"], limit, normalize, emit, control)
        if algorithm == "sentencepiece":
            import sentencepiece as sp

            # SentencePiece converts exceptions from its Python iterator to RuntimeError.
            interrupted = None

            def sentences():
                nonlocal interrupted
                try:
                    yield from samples
                except Interrupted as exc:
                    interrupted = exc
                    raise

            writer = io.BytesIO()
            try:
                sp.SentencePieceTrainer.train(
                    model_writer=writer, sentence_iterator=sentences(), model_type="bpe", vocab_size=vocab,
                    hard_vocab_limit=False, user_defined_symbols=special[3:], bos_piece="<bos>",
                    eos_piece="<eos>", byte_fallback=True, num_threads=1, minloglevel=2,
                    normalization_rule_name="nfkc" if normalize == "NFKC" else "identity",
                    shuffle_input_sentence=False, max_sentence_length=16384)
            except RuntimeError as exc:
                if interrupted:
                    raise interrupted from None
                if "Vocabulary size" in str(exc):
                    raise ValueError("Увеличьте словарь SentencePiece, чтобы вместить алфавит и байты") from None
                raise ValueError("Проверьте исходные тексты и настройки словаря SentencePiece") from exc
            data = writer.getvalue()
        else:
            data = _train_hf(algorithm, vocab, special, min_freq, normalize, samples)
    checkpoint(control)
    codec = Codec(data, algorithm == "sentencepiece")
    if codec.vocab_size <= len(special):
        raise ValueError("Мало текста для словаря. Добавьте данные или увеличьте выборку")
    progress(emit, "Сохранение словаря", meta["train"], meta["train"])
    return save_tokenizer(out, data, codec)


def _encoded(codec, row):
    if not row["messages"]:
        ids = codec.encode(row["text"]) + [codec.text_eos_id]
        return ids, bytes(len(ids))
    return codec.encode_chat(json.loads(row["messages"]))


def inspect_document(dataset: Path, document_id: int, tokenizer: Path):
    """Count the actual training sequence, including special tokens and every reply."""
    bounded_int(document_id, 1, 2**63 - 1, "Идентификатор документа")
    with closing(readonly(dataset / "documents.sqlite3")) as db:
        row = db.execute("SELECT kind,text,messages FROM docs WHERE id=?", (document_id,)).fetchone()
    if not row:
        raise ValueError("Документ не найден")
    ids, mask = _encoded(load_tokenizer(tokenizer), row)
    targets = sum(mask)
    return dict(kind=row["kind"], count=len(ids), answer_tokens=targets,
                prompt_tokens=len(ids) - targets if row["messages"] else 0)


def _verify(out, vocab_size, counts, emit, control):
    """One sequential pass for hashes, distinct IDs and basic structural integrity."""
    import numpy as np

    checksums = {}
    for i, split in enumerate(SPLITS):
        progress(emit, "Проверка токенов", i, len(SPLITS))
        seen = np.zeros(vocab_size, dtype=bool)
        answers = boundary = 0
        for ext in ("bin", "mask", "idx"):
            path = out / f"{split}.{ext}"
            digest = hashlib.sha256()
            with path.open("rb") as stream:
                while block := stream.read(1 << 20):
                    checkpoint(control)
                    digest.update(block)
                    if ext == "bin":
                        ids = np.frombuffer(block, "<u4")
                        if int(ids.max()) >= vocab_size:
                            raise ValueError("В наборе есть ID вне словаря. Пересоздайте токены")
                        seen[ids] = True
                    elif ext == "mask":
                        mask = np.frombuffer(block, "u1")
                        if mask.max() > 1:
                            raise ValueError("Повреждена маска обучения. Пересоздайте токены")
                        answers += int(mask.sum())
                    else:
                        ends = np.frombuffer(block, "<u8")
                        if ends[0] <= boundary or np.any(ends[1:] <= ends[:-1]):
                            raise ValueError("Повреждён порядок границ документов")
                        boundary = int(ends[-1])
            checksums[path.name] = digest.hexdigest()
        if answers != counts[split + "_answers"] or boundary != counts[split]:
            raise ValueError("Маска или границы документов не совпадают с токенами")
        counts[split + "_unique"] = int(seen.sum())
    return checksums


def tokenize(dataset: Path, tokenizer: Path, out: Path, options=None, emit=None, control=None):
    import numpy as np

    codec = load_tokenizer(tokenizer)
    meta = reviewed(dataset)
    out = output(out)
    identity = dict(tokenizer_hash=codec.fingerprint, dataset_hash=meta["dataset_hash"],
                    dtype="uint32", vocab_size=codec.vocab_size)
    state = out / "packing.json"
    counts = {s + name: 0 for s in SPLITS for name in ("", "_answers", "_documents")}
    last = 0
    if state.exists():
        saved = read_object(state)
        if saved.get("identity") != identity:
            raise ValueError("Версия данных или словарь изменились после паузы")
        last, stored = saved.get("last"), saved.get("counts")
        if (type(last) is not int or not 0 <= last <= meta["count"] or not isinstance(stored, dict)
                or set(stored) != set(counts) or any(type(n) is not int or not 0 <= n < 2**63 for n in stored.values())
                or sum(stored[s + "_documents"] for s in SPLITS) != last):
            raise ValueError("Повреждены счётчики упаковки. Создайте набор заново")
        counts = stored
    elif any((out / f"{s}.{ext}").exists() for s in SPLITS for ext in ("bin", "mask", "idx")):
        raise ValueError("Найдены файлы без отметки продолжения. Выберите другую папку")
    else:
        save_json(state, dict(identity=identity, counts=counts, last=last))
    checkpoint(control)
    with ExitStack() as stack:
        db = stack.enter_context(closing(readonly(dataset / "documents.sqlite3")))
        files = {}
        for split in SPLITS:
            for suffix, width in (("bin", 4), ("mask", 1), ("idx", 8)):
                path = out / f"{split}.{suffix}"
                stream = stack.enter_context(path.open("r+b" if path.exists() else "w+b"))
                expected = counts[split + "_documents" if suffix == "idx" else split] * width
                if stream.seek(0, os.SEEK_END) < expected:
                    raise ValueError("Неполный файл после паузы. Пересоздайте токенизированный набор")
                stream.seek(expected)
                stream.truncate()
                files[split, suffix] = stream

        def flush():
            for stream in files.values():
                stream.flush()
                os.fsync(stream.fileno())
            save_json(state, dict(identity=identity, counts=counts, last=last))

        try:
            rows = db.execute("SELECT id,text,messages,split FROM docs WHERE id>? ORDER BY id", (last,))
            for row in rows:
                if last % 64 == 0:
                    command = checkpoint(control)
                    if command == "save" or (last and last % 8192 == 0):
                        flush()
                    available(out)
                    progress(emit, "Токенизация", last, meta["count"])
                split = row["split"]
                ids, mask = _encoded(codec, row)
                files[split, "bin"].write(np.asarray(ids, dtype="<u4").tobytes())
                files[split, "mask"].write(mask)
                counts[split] += len(ids)
                counts[split + "_answers"] += sum(mask)
                counts[split + "_documents"] += 1
                files[split, "idx"].write(counts[split].to_bytes(8, "little"))
                last = row["id"]
            checkpoint(control)
        except Interrupted:
            flush()
            raise
        flush()
    checksums = _verify(out, codec.vocab_size, counts, emit, control)
    progress(emit, "Токенизация", meta["count"], meta["count"])
    result = save_json(out / "meta.json", {**identity, **counts, "sha256": checksums})
    state.unlink(missing_ok=True)
    return result
