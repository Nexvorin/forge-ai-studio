"""Chat retrieval must fit the actual template without losing the user's question."""
from types import SimpleNamespace

import pytest

from forge import conversation
from forge.locale import english
from forge.ml.inference import prompt_ids


class Characters:
    """One id per codepoint, plus known template overhead for each role."""
    text_eos_id = 1

    def encode(self, text):
        return [ord(c) for c in text]

    def encode_chat(self, messages, add_generation_prompt):
        return [i for m in messages for i in [2, *self.encode(m["content"]), 3]] + [4] * add_generation_prompt, []


def user(text):
    return {"role": "user", "content": text}


@pytest.fixture
def kb(tmp_path, monkeypatch):
    docs, hits = {}, []
    store = SimpleNamespace(
        item=lambda key, kind: {"path": tmp_path, "meta": {"dataset_id": "data"}},
        path_for=lambda key, kind: tmp_path,
    )
    session = SimpleNamespace(codec=Characters(), options={"chat": True, "system": "Check.", "max_tokens": 64},
                              manifest={"config": {"context": 64}})
    monkeypatch.setattr(conversation.data, "retrieve", lambda path, query, options: {"items": hits})
    monkeypatch.setattr(conversation.data, "documents", lambda path, filters: {"items": docs.get(filters["id"], [])})

    def add(text, prefix=""):
        identifier = len(hits) + 1
        doc = {"id": identifier, "source": "cities.txt", "position": identifier * 3, "text": prefix + text}
        docs[identifier] = [doc]
        hits.append({**doc, "doc_id": identifier, "start": len(prefix), "end": len(prefix + text), "text": text})
        return doc

    def ask(text, previous=(), **options):
        meta = {}
        turns = [*previous, user(text)]
        prompt, citations = conversation.ground(store, "kb", turns, options, session, details=meta)
        assert meta["included"] == len(citations)
        assert prompt[-1]["content"].endswith(text)
        assert turns == [*previous, user(text)]
        if session.codec:
            settings = session.options | options
            context = settings.get("context") or session.manifest["config"]["context"]
            ids, removed = prompt_ids(session.codec, prompt, settings, context)
            assert not removed
            existing = len(settings.get("prefix_ids", ()))
            assert meta["reply_tokens"] == min(settings["max_tokens"], context - len(ids) - existing)
            if settings["system"]:
                offset = 1 if settings["chat"] else 0
                assert ids[offset:offset+len(settings["system"])] == list(map(ord, settings["system"]))
        for number, citation in enumerate(citations, 1):
            original = docs[citation["doc_id"]][0]
            assert original["text"][citation["start"]:citation["end"]] == citation["text"]
            assert f'[{number}] {citation["text"]}\n' in prompt[-1]["content"]
            assert citation["dataset_id"] == "data" and citation["knowledge"] == "kb"
        return prompt, citations, meta

    return SimpleNamespace(ask=ask, add=add, hits=hits, session=session, docs=docs)


@pytest.mark.parametrize("chat", [False, True])
def test_one_complete_quote_can_use_part_of_reply_budget(kb, chat):
    kb.add("Отправка в Рязань — красный", prefix="⌘ ")
    kb.add("Необязательный материал")
    prompt, quotes, report = kb.ask("Рязань?", chat=chat)
    assert prompt == [user("[1] Отправка в Рязань — красный\n\nРязань?")]
    assert len(quotes) == 1 and quotes[0]["start"] == 2
    assert report["found"] == 2 and not report["shortened"]
    assert 8 <= report["reply_tokens"] < 32


def test_excerpt_points_to_the_correct_span_in_the_original_document(kb):
    kb.add(("Склад " * 60) + "Самара — зелёный. " + ("Отправка " * 100), prefix="Начало: 🌐 ")
    prompt, quotes, report = kb.ask("Самара?")
    assert len(quotes) == report["shortened"] == 1
    assert "Самара" in quotes[0]["text"] and quotes[0]["start"] > 330
    assert prompt[-1]["content"].endswith("\n\nСамара?")


@pytest.mark.parametrize("fault", ["wrong_path", "different_text", "wrong_position", "missing",
                                   "bad_span", "wrong_id", "invalid_id"])
def test_stale_index_records_never_become_citations(kb, fault):
    doc = kb.add("Устаревший фрагмент")
    if fault == "wrong_path":
        doc["source"] = "other.txt"
    elif fault == "different_text":
        doc["text"] = "Обновлённый документ"
    elif fault == "wrong_position":
        doc["position"] += 1
    elif fault == "missing":
        kb.docs.clear()
    elif fault == "wrong_id":
        doc["id"] = 4
    elif fault == "invalid_id":
        kb.hits[0]["doc_id"] = False
    else:
        kb.hits[0]["end"] -= 1
    kb.add("Тула — синий")
    prompt, quotes, report = kb.ask("Тула?")
    assert report["invalid"] == 1 and report["found"] == 2
    assert [q["doc_id"] for q in quotes] == [2]
    assert prompt[-1]["content"] == "[1] Тула — синий\n\nТула?"


def test_context_pressure_drops_complete_turns_after_quotes(kb):
    kb.add("Казань — жёлтый")
    old = [user("Ранний вопрос " * 50), {"role": "assistant", "content": "Старый ответ"}]
    recent = [user("Город?"), {"role": "assistant", "content": "Казань."}]
    prompt, quotes, report = kb.ask("Цвет?", previous=old + recent, context=96, max_tokens=8)
    assert prompt[:-1] == recent and report["dropped"] == len(old)
    assert len(quotes) == 1 and report["reply_tokens"] == 8


def test_no_space_for_quotes_keeps_the_question_and_distinguishes_no_hits(kb):
    question = "Which exact shade of yellow?"
    prompt, quotes, report = kb.ask(question, context=42)
    assert not quotes and not report["found"] and prompt == [user(question)]
    kb.add("Golden yellow.")
    prompt, quotes, report = kb.ask(question, context=42)
    assert not quotes and report["found"] and prompt == [user(question)]
    assert not report["invalid"] and 0 < report["reply_tokens"] < 8


def test_system_and_question_must_fit_even_without_evidence(kb):
    kb.add("Yellow")
    with pytest.raises(ValueError, match="Вопрос и системная инструкция") as error:
        kb.ask("A" * 53)
    assert english(str(error.value)).startswith("The question and system instruction")


def test_prefilled_reply_tokens_are_reserved_before_choosing_excerpts(kb):
    kb.add("Tula uses the blue crate, not the yellow one.")
    prompt, quotes, report = kb.ask("Tula?", prefix_ids=[40] * 19)
    assert len(quotes) == report["shortened"] == 1
    assert prompt[-1]["content"].endswith("Tula?")
    assert report["reply_tokens"] >= 8


def test_local_endpoint_marks_its_estimate_and_retains_the_question(kb):
    kb.session.codec = None
    kb.add("Москва")
    prompt, quotes, report = kb.ask("цвет?", context=2048)
    assert report["estimated"] and len(quotes) == 1
    assert prompt == [user("[1] Москва\n\nцвет?")]
    prompt, quotes, report = kb.ask("Город?" * 10, context=64)
    assert report["estimated"] and not quotes
    assert prompt == [user("Город?" * 10)]
