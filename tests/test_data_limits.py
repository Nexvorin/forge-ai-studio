"""Tiny offline fixtures for limits checked before parsing an archive or constructing an encoder."""
import zipfile

import pytest

from forge import data
from forge.data import extract, knowledge


@pytest.mark.parametrize("suffix", ["zip", "docx", "epub"])
@pytest.mark.parametrize("name,limit", [("_ZIP_DIRECTORY", 64), ("_ZIP_ENTRIES", 1)])
def test_archive_budget_precedes_zipfile(tmp_path, monkeypatch, suffix, name, limit):
    source = tmp_path / f"sample.{suffix}"
    with zipfile.ZipFile(source, "w") as archive:
        archive.writestr("a.txt", "one")
        archive.writestr("b.txt", "two")
    monkeypatch.setattr(extract, name, limit)
    monkeypatch.setattr(zipfile, "ZipFile", lambda *_: pytest.fail("Archive directory already materialized"))
    with pytest.raises(ValueError, match="объём распаковки"):
        data.preview([source])


def test_nested_document_with_zip64_and_archive_comment(tmp_path, monkeypatch):
    doc, source = tmp_path / "chapter.docx", tmp_path / "library.zip"
    with monkeypatch.context() as patch:
        patch.setattr(zipfile, "ZIP64_LIMIT", 24)
        with zipfile.ZipFile(doc, "w") as archive:
            archive.comment = b"example document"
            archive.writestr("word/document.xml", '<w:document xmlns:w="word"><w:p><w:t>Chapter 1</w:t>'
                             '</w:p></w:document>')
        with zipfile.ZipFile(source, "w", compression=zipfile.ZIP_DEFLATED) as archive:
            archive.comment = b"example package"
            archive.write(doc, "book/chapter.docx")
    assert data.preview([source])["items"][0]["text"] == "Chapter 1"
    with monkeypatch.context() as patch:
        # Enough for either container separately, but not for both together.
        patch.setattr(extract, "_ZIP_BYTES", doc.stat().st_size)
        assert data.preview([doc])["items"][0]["text"] == "Chapter 1"
        with pytest.raises(ValueError, match="объём распаковки"):
            data.preview([source])
    monkeypatch.setattr(extract, "_XML_DEPTH", 1)
    with pytest.raises(ValueError, match="вложенность XML"):
        data.preview([doc])


def test_epub_chapter_reuse_counts_towards_expansion(tmp_path, monkeypatch):
    source = tmp_path / "book.epub"
    files = {
        "META-INF/container.xml": '<container><rootfile full-path="book.opf"/></container>',
        "book.opf": '<package><item id="a" href="a.xhtml"/><itemref idref="a"/><itemref idref="a"/></package>',
        "a.xhtml": '<html><body><p>Chapter 1</p></body></html>',
    }
    with zipfile.ZipFile(source, "w") as archive:
        for key, text in files.items():
            archive.writestr(key, text)
    size = sum(map(len, files.values())) + len(files["a.xhtml"])
    monkeypatch.setattr(extract, "_ZIP_BYTES", size)
    assert data.preview([source])["items"][0]["text"] == "Chapter 1"
    monkeypatch.setattr(extract, "_ZIP_BYTES", size - 1)
    with pytest.raises(ValueError, match="объём распаковки"):
        data.preview([source])


@pytest.fixture
def mini_bert(tmp_path):
    from tokenizers import Tokenizer, models
    from transformers import BertConfig, BertModel

    tokenizer = Tokenizer(models.WordPiece({"[PAD]": 0, "[UNK]": 1, "word": 2}))
    tokenizer.save(str(tmp_path / "tokenizer.json"))
    cfg = BertConfig(vocab_size=3, hidden_size=8, num_hidden_layers=1, num_attention_heads=2,
                     intermediate_size=16, max_position_embeddings=32)
    (tmp_path / "config.json").write_text(cfg.to_json_string(use_diff=False), "utf-8")
    return BertModel(cfg, add_pooling_layer=False).state_dict()


def test_index_checks_ram_before_constructing_bert(tmp_path, monkeypatch, mini_bert):
    from safetensors.torch import save_file
    from transformers import BertModel
    from forge.ml import runtime

    save_file(mini_bert, tmp_path / "model.safetensors")
    asked = []

    def unavailable(amount):
        asked.append(amount)
        raise runtime.CapacityError("fixture")

    monkeypatch.setattr(runtime, "require_ram", unavailable)
    monkeypatch.setattr(BertModel, "__init__", lambda *a, **kw: pytest.fail("Encoder already allocated"))
    with pytest.raises(runtime.CapacityError, match="fixture"):
        knowledge._bert(tmp_path)
    assert len(asked) == 1
    assert asked[0] > sum(t.numel() * t.element_size() for t in mini_bert.values()) * 2


@pytest.mark.parametrize("error", ["missing", "ambiguous", "nonfinite"])
def test_bert_validates_weights_before_embedding(tmp_path, mini_bert, error):
    from safetensors.torch import save_file

    key = "embeddings.word_embeddings.weight"
    if error == "missing":
        mini_bert = {key: mini_bert[key]}
    elif error == "ambiguous":
        mini_bert["bert." + key] = mini_bert[key].clone()
    else:
        mini_bert[key][0, 0] = float("nan")
    save_file(mini_bert, tmp_path / "model.safetensors")
    with pytest.raises(ValueError, match="NaN|Веса BERT"):
        knowledge._bert(tmp_path)
