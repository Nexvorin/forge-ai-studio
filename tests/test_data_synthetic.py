import json

import pytest

from forge import data


def make_source(tmp_path):
    src = tmp_path / "source.txt"
    src.write_text("Чай делают из листьев.\nСосна растёт в лесу.\nСнег тает весной.", "utf-8")
    dataset = tmp_path / "d"
    data.prepare([src], dataset, {"split": "line", "test_pct": 0, "val_pct": 0})
    return dataset


def test_manual_review_resume_and_origin(tmp_path):
    dataset = make_source(tmp_path)
    generated, approved = tmp_path / "generated", tmp_path / "accepted"
    options = dict(model="local-test", ids=[1, 2], mode="qa", license_confirmed=True,
                   temperature=0.1, seed=10, verify=True)
    calls = []

    def generate(messages, options):
        prompt = messages[-1]["content"]
        calls.append(prompt)
        if options["temperature"] == 0:
            return json.dumps(dict(supported=True, reason="По источнику"))
        if "Чай" in prompt:
            return json.dumps(dict(question="Из чего делают чай?", answer="Из листьев."))
        return json.dumps(dict(question="Где растёт сосна?", answer="В лесу."))

    with pytest.raises(data.Interrupted):
        data.synthesize(dataset, generated, options, generate, control=lambda: "pause" if len(calls) >= 2 else "run")
    result = data.synthesize(dataset, generated, options, generate)
    assert len(calls) == 4
    assert result["review_required"] and result["synthetic"] and result["count"] == 2
    docs = data.documents(generated)["items"]
    assert docs[0]["origin"]["source_id"] == 1 and docs[0]["origin"]["verification"]["independent"] is False
    with pytest.raises(ValueError, match="подтвердите"):
        data.train_tokenizer(generated, tmp_path / "blocked")
    with pytest.raises(ValueError, match="подтвердите"):
        data.build_index(generated, tmp_path / "blocked-rag")
    assert data.revise(generated, tmp_path / "v2", {"exclude": [1]})["review_required"]
    accepted = data.revise(generated, approved, {"approve": [2]})
    assert accepted["synthetic"] and not accepted["review_required"] and accepted["count"] == 1
    assert data.documents(approved)["items"][0]["origin"]["source_id"] == 2
    assert data.train_tokenizer(approved, tmp_path / "ok")["vocab_size"] > 256
    for fmt in ("jsonl", "parquet"):
        out = tmp_path / fmt
        exported = data.export_dataset(approved, out, {"format": fmt})
        clone = tmp_path / ("import-" + fmt)
        assert data.prepare([out / exported["file"]], clone)["review_required"]
        assert data.documents(clone)["items"][0]["origin"]["model"] == "local-test"


def test_review_needed_and_train_only(tmp_path):
    path = tmp_path / "words.txt"
    path.write_text("Раз.\nДва.\nТри.", "utf-8")
    data.prepare([path], tmp_path / "d", {"split": "line"})
    withheld = data.documents(tmp_path / "d", filters={"split": "test"})["items"][0]["id"]
    def unexpected(*args):
        pytest.fail("Генерация не должна запускаться для контрольных данных")
    with pytest.raises(ValueError, match="обучающей"):
        data.synthesize(tmp_path / "d", tmp_path / "g",
                        dict(ids=[withheld], model="test", license_confirmed=True), unexpected)
    with pytest.raises(ValueError, match="условия"):
        data.synthesize(tmp_path / "d", tmp_path / "g", {}, unexpected)


def test_parquet_mixed_plain_and_chat(tmp_path):
    src = tmp_path / "mixed.jsonl"
    src.write_text('{"text": "Звёзды."}\n{"question":"Погода?","answer":"Ясно."}', "utf-8")
    first = data.prepare([src], tmp_path / "d")
    saved = data.export_dataset(tmp_path / "d", tmp_path / "out", {"format": "parquet"})
    reload = data.prepare([tmp_path / "out" / saved["file"]], tmp_path / "again")
    assert reload["dataset_hash"] == first["dataset_hash"] and reload["chats"] == 1
