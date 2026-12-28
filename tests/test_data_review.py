"""Контекст ученика, независимые контрольные задания и формальные проверки."""
import json

import numpy as np
import pytest

from forge import data
from forge.data.review import Reviewer, arithmetic, assess_answer, parse_candidate


@pytest.fixture(scope="module", params=["byte_bpe", "sentencepiece"])
def tokenizer(tmp_path_factory, request):
    folder = tmp_path_factory.mktemp("vocab")
    path = folder / "train.txt"
    path.write_text("Дважды два четыре. Сложение и вычитание.\n"
                    "Река в России. Ответ на вопрос. Учебные примеры.", "utf-8")
    data.prepare([path], folder / "d")
    data.train_tokenizer(folder / "d", folder / "tok", {"algorithm": request.param, "vocab_size": 512})
    return folder / "tok"


@pytest.mark.parametrize("question,answer,valid", [
    ("Сколько будет 2 + 3?", "5", True), ("Сколько будет 2 + 3?", "4", False),
    ("Вычислите (12 + 0,5) × 4.", "Ответ: 50.", True),
    ("(3/4 + 1/4) * 2", "2", True), ("2^3", "8", True), ("0,1+0,2", "0.3", True),
    ("Реши 2 + 2", "чуть меньше пяти", False), ("12:4", "3", None),
    ("Что такое атмосфера?", "Газовая оболочка.", None),
    ("2024-12-01", "Дата", None), ("Сколько будет 2+3?", "2+2=5", False),
    ("Сколько будет 2+3?", "2 + 3 = 4 + 1 = 5", True),
])
def test_arithmetic(question, answer, valid):
    result = assess_answer(dict(question=question, answer=answer))
    assert result["correct"] is valid
    assert result["verified"] is (valid is True)


@pytest.mark.parametrize("expr", ["10**100000", "1/0", "2**8**8", "0^0", "[2]", "str(42)", "1e999",
                                   "2+3;raise", "2//3", "1"*32, "1+"*80+"0"])
def test_arithmetic_is_bounded(expr):
    with pytest.raises(ValueError):
        arithmetic(expr)


def test_constraints_and_units():
    case = dict(question="Расстояние?", answer="Ответ: 36 м", expected="36 м",
                constraints={"unit": "м", "expression": "6*6", "max_words": 3, "must_include": ["Ответ"]})
    assert assess_answer(case)["verified"]
    assert not assess_answer({**case, "answer": "Ответ: 36 см"})["correct"]
    assert not assess_answer(dict(question="Результат?", answer='{"a":1,"a":2}', constraints={"format":"json"}))["correct"]
    assert assess_answer(dict(question="Автор?", answer='{"author":"Пушкин"}',
                              constraints={"format": "json", "json_keys": ["author"]}))["correct"]
    assert not assess_answer(dict(question="Тема?", answer="Два слова",
                                  constraints={"max_words": 1, "must_not_include": "два"}))["correct"]


def test_syntax_only_no_execution(tmp_path):
    target = tmp_path / "never-execute"
    code = f"open({str(target)!r}, 'w').close()"
    case = {"question": "Пример кода", "answer": code, "constraints": {"format": "python"}}
    result = assess_answer(case)
    assert not result["verified"] and result["checks"]["python_syntax"] and result["flags"]
    case["constraints"] = {"expression": code}
    assert not assess_answer(case)["checks"]["arithmetic"]
    assert not target.exists()


def test_json_and_role_validation():
    pair = {"question":"Столица?", "answer":"Москва."}
    wrapped = {"choices":[{"message":{"role":"assistant", "content":"```json\n"+json.dumps(pair)+"\n```"},
                           "finish_reason":"stop"}]}
    assert parse_candidate(wrapped)["answer"] == pair["answer"]
    assert parse_candidate("Ответ", "Вопрос")["question"] == "Вопрос"
    assert parse_candidate('{"ключ":17}', "Верни JSON")["answer"] == '{"ключ":17}'
    assert parse_candidate('{"answer":"Ответ"}', "Вопрос")["answer"] == "Ответ"
    assert parse_candidate("  Текст с и\u0306.\n", "Вопрос")["answer"] == "  Текст с и\u0306.\n"
    with pytest.raises(ValueError):
        parse_candidate('{"question":"q","answer":"a","extra":1e999}')
    for raw in ('{"question":"q","answer":"a","answer":"b"}', '{"question":"q","answer":NaN}',
                '{"question": "нет ответа"}', "plain", "{}", {"question":" ", "answer":"a"},
                {"messages":[{"role":"assistant","content":"a"}]},
                {"messages":[{"role":"user","content":"a"}, {"role":"user","content":"b"}]},
                {"question":"q", "answer":"\ufffd"}):
        with pytest.raises(ValueError):
            parse_candidate(raw)


def test_student_tokens_exactly_follow_sft_pack(tokenizer, tmp_path):
    messages = [
        {"role": "system", "content": "Кратко."}, {"role": "user", "content": "Дважды два?"},
        {"role": "assistant", "content": "Четыре."}, {"role": "user", "content": "А дважды три?"},
        {"role": "assistant", "content": "Шесть."},
    ]
    row = {"messages": messages}
    source = tmp_path / "turns.jsonl"
    source.write_text(json.dumps(row), "utf-8")
    data.prepare([source], tmp_path / "d", {"clean":False})
    packed = data.tokenize(tmp_path / "d", tokenizer, tmp_path / "pack")
    tokens = packed["train"]
    ok = Reviewer(tokenizer, tokens).check(row)
    assert ok["eligible"] and ok["student_tokens"] == tokens
    assert ok["answer_tokens"] == packed["train_answers"]
    assert ok["prompt_tokens"] + ok["answer_tokens"] == tokens
    assert ok["response_tokens"] == packed["train_answers"] - 2
    assert np.fromfile(tmp_path / "pack" / "train.idx", dtype="<u8").tolist() == [tokens]
    too_long = Reviewer(tokenizer, tokens - 1).check(row)
    assert not too_long["eligible"] and not too_long["checks"]["context"]


def test_alternative_skips_only_duplicate_checks(tokenizer):
    question = "Как называют спутник Земли?"
    heldout = "Где начинается река Ангара?"
    review = Reviewer(tokenizer, 512, heldout=[heldout])
    review.add(question)
    row = dict(question=question, answer="Луна", expected="Луна")
    assert review.check(row)["duplicate"]
    review.embed = lambda _: pytest.fail("Варианты одного вопроса не сравниваются")
    review.size = 1
    result = review.check(row, [question], alternative=True)
    assert result["eligible"] and not result["duplicate"] and "unique" not in result["checks"]
    assert "semantic_similarity" not in result
    assert not review.check({**row, "answer":"Марс"}, alternative=True)["eligible"]
    assert not review.check({**row, "finish_reason":"length"}, alternative=True)["eligible"]
    leak = review.check({**row, "answer":heldout, "expected":heldout}, alternative=True)
    assert leak["leakage"] and not leak["eligible"]


def test_duplicates_and_leakage(tokenizer):
    heldout = [{"prompt": "Как устроена нервная система?", "expected":"Текст эталона с уникальной проверочной фразой."},
               {"question":"Сколько будет 2+2?", "answer":"4"}]
    review = Reviewer(tokenizer, 512, heldout)
    pair = dict(question="Расскажи, как устроен космический телескоп?", answer="В нём есть зеркало.")
    assert review.check(pair)["eligible"]
    assert review.check({**pair, "answer":"Телескоп улавливает свет."})["eligible"]
    review.add(pair)
    assert review.check(pair)["duplicate"]
    assert review.check({**pair, "question":"Объясни, как устроен космический телескоп."})["duplicate"]
    assert review.check({**pair, "question":"Как устроен космический телескопы?"})["duplicate"]
    assert review.check(dict(question="Что такое свет?", answer="Излучение."), ["Что такое свет!"])["duplicate"]
    for question, answer in [("Как устроена нервная система?", "Не знаю."),
                             ("Объясни, как устроена нервная система.", "В мозге."),
                             ("Что за фраза?", "Текст эталона с уникальной проверочной фразой."),
                             ("Вычисли 2 + 2", "4"),
                             ("Какой пример?", "В контрольной было 2 + 2 = 4.")]:
        result = review.check(dict(question=question, answer=answer))
        assert result["leakage"] and not result["eligible"]
    assert review.check(dict(question="2 + 3", answer="5"))["verified"]


def test_quality_and_source_checks(tokenizer):
    review = Reviewer(tokenizer, 512, language="ru")
    row = dict(question="Куда впадает Волга?", answer="В Каспийское море.")
    for bad in (dict(finish_reason="length"), dict(answer="Да да да да да да да"),
                dict(answer="<|im_end|>"), dict(answer="Некорректно \ufffd"), dict(answer="```python\nprint(1)")):
        assert not review.check({**row, **bad})["eligible"]
    assert review.check(row)["review_required"]
    assert not review.check({**row, "expected":"Чёрное море."})["eligible"]
    assert review.check({**row, "expected":"В Каспийское море."})["status"] == "passed"
    source = {**row, "source_text":"Волга впадает в Каспийское море.", "fragment_id": 17,
              "constraints": {"must_cite": True}}
    assert not review.check(source)["eligible"]
    assert not review.check({**source, "answer":"В Каспийское море [8]."})["eligible"]
    assert not review.check({**source, "answer":"В Каспийское море [8].", "citations":[17]})["eligible"]
    correct = review.check({**source, "answer":"В Каспийское море [17]."})
    assert correct["eligible"] and correct["review_required"] and correct["checks"]["citation"]
    assert not review.check({**source, "citations": [17], "quote":"Другой источник"})["eligible"]



def test_embedded_protected_text_not_limited_by_candidate_count(tokenizer):
    cases = [dict(prompt=f"Когда экспедиция отправилась на станцию номер {i}?",
                  expected=f"Поезд экспедиции прибыл в город через {i} часов.") for i in range(200)]
    reviewer = Reviewer(tokenizer, 1024, cases)
    noise = " ".join(str(i) for i in range(500))
    for value in cases[-1].values():
        excerpt = f"Документ {noise}\n«{value.upper()}»\nДополнение {noise}"
        assert reviewer.is_protected(excerpt)
        result = reviewer.check(dict(question="Как зовут автора?", answer="Анна", source_text=excerpt))
        assert result["leakage"] and not result["eligible"]
    assert not reviewer.is_protected(f"{noise} Когда экспедиция отправилась на станцию номер 1999? {noise}")
    assert not reviewer.is_protected("199")
