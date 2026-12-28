"""Recovery tests use small generated files and intentionally interrupted local transactions."""
import csv
import gzip
import json
import os
import sqlite3

import numpy as np
import pytest

from forge import data
from forge.data import datasets


def _make(tmp_path, kind):
    path = tmp_path / ("samples." + kind)
    lines = [f"Пример №{n}. Проверка положения в потоке." for n in range(257)]
    opts = {"dedup":False, "near_dedup":False, "split":"line"}
    if kind == "parquet":
        import pyarrow as pa
        import pyarrow.parquet as pq
        pq.write_table(pa.table({"text":lines}), path, row_group_size=45)
    elif kind == "csv":
        with path.open("w", encoding="utf-16", newline="") as out:
            writer = csv.writer(out)
            writer.writerow(["text", "key"])
            for i, text in enumerate(lines):
                writer.writerow([text + "\nВторая, строка", i])
    elif kind == "txt":
        opts["encoding"] = "cp1251"
        path.write_text("\n\n".join(lines), "cp1251")
    else:
        payload = "\n".join(json.dumps({"text":line}, ensure_ascii=False) for line in lines).encode("utf-8-sig")
        path.write_bytes(gzip.compress(payload) if kind.endswith("gz") else payload)
    return path, opts


def _pause(root, path, opts, action="pause"):
    signals = iter(["run", "run", "run", action])
    with pytest.raises(data.Interrupted) as stopped:
        data.prepare([path], root, opts, control=lambda: next(signals, "run"))
    assert stopped.value.action == action
    with sqlite3.connect(root / "working.sqlite3") as db:
        state = json.loads(db.execute("SELECT value FROM state").fetchone()[0])
    db.close()
    assert state["row"] == 128 and state["stats"]["seen"] == 128
    return state


@pytest.mark.parametrize("kind", ["jsonl", "csv", "txt", "parquet", "jsonl.gz"])
def test_resume_at_record_boundary(tmp_path, monkeypatch, kind):
    path, opts = _make(tmp_path, kind)
    baseline = data.prepare([path], tmp_path / "baseline", opts)
    state = _pause(tmp_path / "resumed", path, opts, "stop" if kind == "txt" else "pause")
    direct = kind != "jsonl.gz"
    assert ("cursor" in state) == direct
    seen = []
    extract = datasets.extract

    def capture(*args):
        for record in extract(*args):
            seen.append(record.position)
            yield record

    monkeypatch.setattr(datasets, "extract", capture)
    info = data.prepare([path], tmp_path / "resumed", opts)
    assert seen[0] == (129 if direct else 1) and seen[-1] == 257
    assert info == baseline and info["count"] == 257
    assert data.documents(tmp_path / "resumed", offset=126, limit=5)["items"] == (
        data.documents(tmp_path / "baseline", offset=126, limit=5)["items"])


def test_resume_rejects_replaced_source_even_with_same_time(tmp_path):
    path, opts = _make(tmp_path, "txt")
    _pause(tmp_path / "d", path, opts)
    original = path.stat()
    with path.open("r+b") as source:
        source.write(b"X")
    os.utime(path, ns=(original.st_atime_ns, original.st_mtime_ns))
    with pytest.raises(ValueError, match="изменил"):
        data.prepare([path], tmp_path / "d", opts)


def test_committed_position_survives_unexpected_failure(tmp_path, monkeypatch):
    path, opts = _make(tmp_path, "jsonl")
    original = datasets._insert

    def fail_after_checkpoint(db, item, *args):
        if item["position"] == 145:
            raise OSError("simulated worker failure")
        return original(db, item, *args)

    with monkeypatch.context() as patch:
        patch.setattr(datasets, "_insert", fail_after_checkpoint)
        with pytest.raises(OSError):
            data.prepare([path], tmp_path / "d", opts, control=lambda:"save")
    with sqlite3.connect(tmp_path / "d" / "working.sqlite3") as db:
        assert db.execute("SELECT count(*) FROM docs").fetchone()[0] == 128
    db.close()
    assert data.prepare([path], tmp_path / "d", opts) == data.prepare([path], tmp_path / "ref", opts)


@pytest.mark.parametrize("cause", ["during_split", "before_metadata"])
def test_resume_after_import_without_reopening_source(tmp_path, monkeypatch, cause):
    path, opts = _make(tmp_path, "jsonl")
    expected = data.prepare([path], tmp_path / "baseline", opts)
    phase = None

    def emit(event):
        nonlocal phase
        phase = event["stage"]

    if cause == "during_split":
        with pytest.raises(data.Interrupted):
            data.prepare([path], tmp_path / "d", opts, emit, lambda: "pause" if phase == "Разделение выборок" else "run")
    else:
        with monkeypatch.context() as patch:
            def blocked(*args):
                raise OSError("cannot publish metadata")
            patch.setattr(datasets, "save_json", blocked)
            with pytest.raises(OSError):
                data.prepare([path], tmp_path / "d", opts)
        assert (tmp_path / "d" / "documents.sqlite3").exists()
    assert not (tmp_path / "d" / "meta.json").exists()
    monkeypatch.setattr(datasets, "extract", lambda *_: pytest.fail("input read twice"))
    assert data.prepare([path], tmp_path / "d", opts) == expected


def test_pack_integrity_unique_ids_and_exact_sft_counts(tmp_path):
    src = tmp_path / "qa.jsonl"
    src.write_text("\n".join(json.dumps({"question":f"Сколько {i}+1?", "answer":str(i+1)})
                              for i in range(32)), "utf-8")
    d, t, pack = (tmp_path / k for k in ("d", "t", "pack"))
    data.prepare([src], d)
    data.train_tokenizer(d, t, {"vocab_size":512})
    result = data.tokenize(d, t, pack)
    for split in ("train", "val", "test"):
        ids = np.fromfile(pack / (split + ".bin"), "<u4")
        mask = np.fromfile(pack / (split + ".mask"), "u1")
        end = np.fromfile(pack / (split + ".idx"), "<u8")[0]
        assert result[split + "_unique"] == len(set(ids.tolist()))
        doc = data.documents(d, limit=1, filters={"split":split})["items"][0]
        stats = data.inspect_document(d, doc["id"], t)
        assert stats["count"] == end and stats["answer_tokens"] == int(mask[:end].sum())
        assert stats["prompt_tokens"] + stats["answer_tokens"] == end
    with pytest.raises(ValueError, match="не найден"):
        data.inspect_document(d, 9999, t)


def test_pause_during_integrity_check_and_invalid_mask(tmp_path):
    src, opts = _make(tmp_path, "jsonl")
    d, t, pack = (tmp_path / k for k in ("d","t","pack"))
    data.prepare([src], d, opts)
    data.train_tokenizer(d, t, {"vocab_size":512})
    events = []
    with pytest.raises(data.Interrupted):
        data.tokenize(d, t, pack, emit=lambda e: events.append(e["stage"]),
                      control=lambda:"pause" if events and events[-1] == "Проверка токенов" else "run")
    with (pack / "train.mask").open("r+b") as f:
        f.write(b"\x02")
    with pytest.raises(ValueError, match="маска"):
        data.tokenize(d, t, pack)
    assert not (pack / "meta.json").exists()


def test_processing_suggestions(tmp_path):
    file = tmp_path / "example.jsonl"
    file.write_text(json.dumps({"text":"example@example.org","split":"validation"}), "utf-8")
    response = data.preview([file])
    assert response["formats"] == ["jsonl"] and len(response["suggestions"]) == 2
    assert response["items"][0]["split"] == "val"


@pytest.mark.parametrize("fmt", ["jsonl", "csv", "txt", "parquet"])
def test_export_resume_and_reverify(tmp_path, fmt):
    path, opts = _make(tmp_path, "csv")
    d, out = tmp_path / "d", tmp_path / "out"
    data.prepare([path], d, opts)
    settings = {"format":fmt}
    signals = iter(["run", "pause"])
    with pytest.raises(data.Interrupted):
        data.export_dataset(d, out, settings, control=lambda:next(signals, "run"))
    saved = json.loads((out / "exporting.json").read_text("utf-8"))
    if fmt != "parquet":
        assert saved["last"] == saved["count"] == 256
        with (out / "dataset.partial").open("ab") as f:
            f.write(b"discard after crash")
    resumed = data.export_dataset(d, out, settings)
    assert resumed == data.export_dataset(d, tmp_path / "reference", settings)
    assert data.export_dataset(d, out, settings) == resumed
    with (out / resumed["file"]).open("r+b") as f:
        f.write(b"\x00")
    with pytest.raises(ValueError, match="целостность"):
        data.export_dataset(d, out, settings)


def test_index_resumes_in_the_middle_of_a_document(tmp_path):
    source = tmp_path / "long.txt"
    source.write_text("Проверка восстановления фрагментов большой книги. " * 150, "utf-8")
    d, out, baseline = tmp_path / "d", tmp_path / "index", tmp_path / "ref"
    data.prepare([source], d)
    opts = {"chunk_size":72, "overlap":15}
    expected = data.build_index(d, baseline, opts)
    actions = iter(["run", "run", "pause"])
    with pytest.raises(data.Interrupted):
        data.build_index(d, out, opts, control=lambda: next(actions, "run"))
    def read_chunks(root):
        with sqlite3.connect(root / "index.sqlite3") as db:
            chunks = db.execute("SELECT * FROM chunks ORDER BY id").fetchall()
        db.close()
        return chunks
    assert len(read_chunks(out)) == 16
    assert data.build_index(d, out, opts) == expected
    assert read_chunks(out) == read_chunks(baseline)


def test_revise_cursor_after_exclusions(tmp_path):
    path, opts = _make(tmp_path, "jsonl")
    d, out = tmp_path / "d", tmp_path / "edited"
    data.prepare([path], d, opts)
    change = {"exclude":[1,2,7,10], "find":"Пример", "replace":"Образец"}
    actions = iter(["run","run","pause"])
    with pytest.raises(data.Interrupted):
        data.revise(d, out, change, control=lambda:next(actions,"run"))
    assert data.revise(d, out, change) == data.revise(d, tmp_path / "ref", change)
