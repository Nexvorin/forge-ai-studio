"""Small local trust-boundary checks. No network, pretrained weights or external documents."""
import json
import os
import sqlite3
import zipfile
from contextlib import closing

import pytest

from forge import data
from forge.data import knowledge
from forge.data.common import read_object, readonly


@pytest.mark.parametrize("name,payload", [
    ("bad.jsonl", '{"text":"A","split":"train","split":"test"}'),
    ("bad.json", '[{"text":"A","text":"B"}]'),
    ("bad.json", '{"train":["A"],"train":["B"]}'),
    ("bad.jsonl", '{"text":"A","score":NaN}'),
    ("bad.jsonl", '{"text":"A","score":1e999}'),
    ("bad.xml", "<root>" + "<x>" * 260 + "A" + "</x>" * 260 + "</root>"),
])
def test_unambiguous_import(tmp_path, name, payload):
    src = tmp_path / name
    src.write_text(payload, "utf-8")
    with pytest.raises(ValueError):
        data.prepare([src], tmp_path / "d")
    assert not (tmp_path / "d" / "meta.json").exists()


def test_zip_uses_normalized_unique_names(tmp_path):
    file = tmp_path / "data.zip"
    with zipfile.ZipFile(file, "w") as archive:
        archive.writestr("section/one.txt", "a")
        archive.writestr("section//ONE.txt", "b")
    with pytest.raises(ValueError):
        data.preview([file])
    assert not (tmp_path / "section").exists()


def test_hardlinked_sidecars_and_oversized_metadata(tmp_path):
    src = tmp_path / "db.sqlite3"
    with closing(sqlite3.connect(src)) as db:
        db.execute("CREATE TABLE sample(value)")
    original = tmp_path / "original"
    original.write_bytes(b'{"x":1}')
    os.link(original, tmp_path / "db.sqlite3-wal")
    with pytest.raises(ValueError):
        readonly(src)
    with pytest.raises(ValueError):
        read_object(original)
    clean = tmp_path / "meta.json"
    clean.write_bytes(b'{"x":1}')
    with pytest.raises(ValueError):
        read_object(clean, limit=6)
    clean.write_bytes(b'{"flag":true,"flag":false}')
    with pytest.raises(ValueError):
        read_object(clean)
    assert original.read_bytes() == b'{"x":1}'


@pytest.fixture
def dataset(tmp_path):
    path = tmp_path / "text.txt"
    path.write_text("У реки Волги много притоков. На побережье растут цветы.", "utf-8")
    dataset = tmp_path / "dataset"
    data.prepare([path], dataset)
    return dataset


def test_no_overwriting_unknown_tokenizer_or_pack(tmp_path, dataset):
    tokenizer = tmp_path / "tok"
    data.train_tokenizer(dataset, tokenizer, {"algorithm": "byte_bpe", "vocab_size": 320})
    dest = tmp_path / "existing"
    dest.mkdir()
    (dest / "tokenizer.model").write_bytes(b"original")
    with pytest.raises(ValueError):
        data.import_tokenizer(tokenizer, dest)
    assert (dest / "tokenizer.model").read_bytes() == b"original"
    pack = tmp_path / "pack"
    pack.mkdir()
    (pack / "train.bin").write_bytes(b"original")
    with pytest.raises(ValueError):
        data.tokenize(dataset, tokenizer, pack)
    assert (pack / "train.bin").read_bytes() == b"original"


def test_index_rejects_unmatched_model_before_loading(tmp_path, dataset, monkeypatch):
    index = tmp_path / "index"
    info = data.build_index(dataset, index)
    fake = dict(info, embedding_model=str(tmp_path / "invalid"), model_files={})
    (index / "meta.json").write_text(json.dumps(fake), "utf-8")
    monkeypatch.setattr(knowledge, "_bert", lambda *_: pytest.fail("Unexpected encoder load"))
    with pytest.raises(ValueError, match="различаются"):
        data.retrieve(index, "Волга")


@pytest.mark.parametrize("change,mode", [
    ("vector=x'0000'", "vector"), ("vector=zeroblob(1023)", "hybrid"),
    ("end=start-1", "text"), ("end=end+2", "text"),
])
def test_index_rejects_corrupt_vectors_and_citations(tmp_path, dataset, change, mode):
    index = tmp_path / "index"
    data.build_index(dataset, index)
    with closing(sqlite3.connect(index / "index.sqlite3")) as db:
        db.execute("UPDATE chunks SET " + change)
        db.commit()
    with pytest.raises(ValueError, match="Пересоберите"):
        data.retrieve(index, "притоков", {"mode": mode})
