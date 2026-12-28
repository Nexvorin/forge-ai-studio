import json

import pytest

from forge import data
from forge.data.review import assess_answer


def test_passages_offsets_labels_and_seed(tmp_path):
    source = tmp_path / "текст.md"
    source.write_text(
        "# Механика\n"
        "Скорость — это отношение пройденного пути ко времени движения. Формула v = s / t.\n"
        "Автомобиль проехал 50 километров за один час.\n\n"
        "Глава 2. Динамика\n"
        "Постоянная сила F = m × a. На груз действует сила 10 Н.\n"
        "Инерция означает сохранение состояния движения.", "utf-8")
    dataset = tmp_path / "dataset"
    data.prepare([source], dataset)
    text = data.documents(dataset, filters={"id":1})["items"][0]["text"]
    pieces = data.passages(dataset, 20, 92, 42)
    assert pieces == data.passages(dataset, 20, 92, 42)
    assert sum(len(p[field]) for p in pieces for field in ["definitions", "facts", "formulas"]) >= 6
    assert {p["chapter"] for p in pieces} == {"Механика", "Глава 2. Динамика"}
    for p in pieces:
        assert p["text"] == text[p["start"]:p["end"]]
        assert len(p["text"]) <= 92 and p["text"].endswith(".")
        assert p["source"] == str(source) and p["position"] == 1
    result = data.passages(dataset, 1, 92, 77, "скорость")
    assert len(result) == 1 and result[0]["definitions"] and result[0]["formulas"]
    assert not data.passages(dataset, 5, 92, 42, "нефть")


def test_heldout_documents_excluded(tmp_path):
    src = tmp_path / "pages.jsonl"
    src.write_text("\n".join(json.dumps({"text":f"Описание номер {i}. Образцы уроков по разным темам."})
                             for i in range(100)), "utf-8")
    dataset = tmp_path / "docs"
    meta = data.prepare([src], dataset, dict(val_pct=20,test_pct=20,near_dedup=False))
    ids = {r["id"] for r in data.documents(dataset, limit=200, filters={"split": "train"})["items"]}
    assert len(ids) == meta["train"] == 60
    selected = data.passages(dataset, 80, 100, 7)
    assert {r["doc_id"] for r in selected} == ids
    first = data.passages(dataset, 5, 100, 7)
    assert len(set(r["doc_id"] for r in first)) == 5
    assert first != data.passages(dataset, 5, 100, 9)


def test_oversize_sentences_are_skipped_not_truncated(tmp_path):
    path = tmp_path / "lecture.txt"
    path.write_text("Слово " * 500 + "завершено. Второе предложение.", "utf-8")
    data.prepare([path], tmp_path / "d")
    parts = data.passages(tmp_path / "d", 8, 32, 1)
    assert [p["text"] for p in parts] == ["Второе предложение."]


def test_independent_cases_deterministic_and_self_consistent():
    all_cases = data.heldout_cases(31, 264)
    assert len({r["prompt"] for r in all_cases}) == 264
    assert data.heldout_cases(31) == all_cases[:24]
    assert data.heldout_cases(31) != data.heldout_cases(32)
    assert {r["category"] for r in all_cases[:11]} == set(data.CATEGORIES)
    for row in all_cases:
        matched = assess_answer(dict(row, answer=row["expected"]))
        assert matched["verified"] and matched["correct"], row
        wrong = assess_answer(dict(row, answer="Не совпадает"))
        assert not wrong["verified"] and wrong["correct"] is False
    with pytest.raises(ValueError):
        data.heldout_cases(10, 0)
