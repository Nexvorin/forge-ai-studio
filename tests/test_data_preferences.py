"""Only explicitly approved pairs with identical histories can enter DPO."""
import json

import pytest

from forge import data

PROMPT = [{"role":"system","content":"Краткий ответ."}, {"role":"user","content":"Дважды два?"},
          {"role":"assistant","content":"Четыре."}, {"role":"user","content":"А трижды два?"}]
GOOD = {"role":"assistant","content":"Шесть."}
BAD = {"role":"assistant","content":"Семь."}


def _prepare(tmp_path, rows):
    src = tmp_path / "pairs.jsonl"
    src.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows), "utf-8")
    d = tmp_path / "d"
    data.prepare([src], d, {"dedup":False, "near_dedup":False, "val_pct":0, "test_pct":0})
    return d


def test_preference_variants_and_round_trip(tmp_path):
    rows = [
        {"chosen":PROMPT + [GOOD], "rejected":PROMPT + [BAD]},
        {"prompt":PROMPT, "chosen":[GOOD], "rejected":[BAD]},
        {"messages":PROMPT, "chosen":GOOD["content"], "rejected":BAD["content"]},
        {"messages":PROMPT + [GOOD], "rejected":BAD},
        {"prompt":"А трижды два?", "chosen":"Шесть.", "rejected":"Семь."},
    ]
    d = _prepare(tmp_path, rows)
    approved = data.preference_pairs(d, [4,3,2,1,5])
    assert [p["id"] for p in approved] == ["4", "3", "2", "1", "5"]
    for item in approved:
        assert item["messages"] == (PROMPT[-1:] if item["id"] == "5" else PROMPT)
        assert item["chosen"] == "Шесть." and item["rejected"] == "Семь." and item["approved"]
    result = data.export_dataset(d, tmp_path / "out", {"format":"parquet"})
    data.prepare([tmp_path / "out" / result["file"]], tmp_path / "copy", {"dedup":False,"near_dedup":False})
    assert data.preference_pairs(tmp_path / "copy", [4,3,2,1,5]) == approved


def test_mismatched_histories_are_rejected(tmp_path):
    other = [{"role":"user","content":"Другой вопрос"}]
    with pytest.raises(ValueError, match="история"):
        _prepare(tmp_path, [{"chosen":PROMPT + [GOOD], "rejected":other + [BAD]}])


def test_preferences_require_explicit_ids_and_train_only(tmp_path):
    rows = [{"prompt":"Вопрос А", "chosen":"Да", "rejected":"Нет", "split":"train"},
            {"prompt":"Вопрос Б", "chosen":"Нет", "rejected":"Да", "split":"test"},
            {"text":"Обычный документ"}, {"prompt":"Вопрос В", "chosen":"Нет", "rejected":"Нет"}]
    d = _prepare(tmp_path, rows)
    for ids in ([], None, [1,1], [2], [3], [4], [5], [True], [1,2]):
        with pytest.raises(ValueError):
            data.preference_pairs(d, ids)
    assert len(data.preference_pairs(d,[1])) == 1


def test_synthetic_preference_must_be_approved(tmp_path):
    d = _prepare(tmp_path, [{"prompt":"Вопрос", "chosen":"Да", "rejected":"Нет", "synthetic":True,
                             "origin":{"model":"local-fixture", "source_id":17}}])
    with pytest.raises(ValueError, match="подтвердите"):
        data.preference_pairs(d, [1])
    data.revise(d, tmp_path / "ok", {"approve":[1]})
    assert data.preference_pairs(tmp_path / "ok", [1])[0]["chosen"] == "Да"
