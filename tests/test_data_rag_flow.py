"""CPU integration with a real tokenizer, tiny student, FTS5, worker and persisted citations."""
import json
from pathlib import Path

from forge import data, ml, queue, storage
from forge.conversation import chat_action
from forge.store import Store, dump, new_id
from forge.worker import run_job


def _run(store, kind, **params):
    submitted = queue.submit(store, dict(kind=kind, name="Проверка " + kind, params=params), {}, None)
    task = queue.Dispatcher(store).claim({}, None)
    assert task["id"] == submitted["id"] and task["device"] == "cpu"
    run_job(store, task["id"], task["attempt"])
    finished = store.job(task["id"])
    assert finished["status"] == "completed", finished["error"]
    return finished["result"]


def _question(station):
    return f"Какой сигнал у станции {station}?"


def _statement(station, color):
    return f"Сигнал станции {station} — {color}."


def _train(store, colors):
    # Every training name appears with BOTH answers. The held-out name never appears in training.
    examples = store.root.parent / "обучение.jsonl"
    with examples.open("w", encoding="utf-8") as stream:
        for station in range(30):
            for color in colors:
                question = f"[1] {_statement(station, color)}\n\n{_question(station)}"
                stream.write(dump(dict(question=question, answer=f"{color} [1]")) + "\n")
    dataset = _run(store, "prepare", paths=[str(examples)],
                   options=dict(near_dedup=False, test_pct=0, val_pct=0, clean=False, html=False))
    assert dataset["train"] == 60
    token = _run(store, "train_tokenizer", dataset=dataset["item_id"],
                 options=dict(algorithm="byte_bpe", vocab_size=352))
    pack = store.directory("pack", new_id())
    data.tokenize(Path(dataset["path"]), Path(token["path"]), pack)
    config = dict(ml.presets(token["vocab_size"])["tiny"], context=128, dropout=0)
    settings = dict(steps=120, device="cpu", threads=1, batch_size=4, warmup_steps=5, sequence_length=64,
                    mode="sft", whole_examples=True, lr=.007, sample_interval=0, eval_interval=0,
                    save_interval=0, seed=42, prefetch=False)
    uid = new_id()
    run = store.directory("run", uid)
    result = ml.train(run, config, settings, [dict(path=pack, weight=1, id=dataset["item_id"])], Path(token["path"]))
    assert result["status"] == "completed" and result["peak_vram_bytes"] is None
    meta = ml.describe(result["checkpoint"])
    meta.update(job_id=uid, draft=False, tokenizer_id=token["item_id"])
    return store.register("model", "Малый ученик", run, meta)


def test_same_question_changes_answer_with_evidence_and_keeps_citation(tmp_path):
    store = Store(tmp_path / "Библиотека").initialize()
    colors = ["синий", "красный"]
    model = _train(store, colors)
    prompt = _question(74)
    options = dict(threads=1, temperature=0, repetition_penalty=1.0, max_tokens=12, device="cpu")
    saved = []
    for color in colors:
        raw_id = new_id()
        folder = store.directory("download", raw_id)
        folder.mkdir()
        material = folder / "справочник.txt"
        quote = _statement(74, color)
        original = ("Маршруты хранятся в каталоге.\n" + quote).encode()
        material.write_bytes(original)
        store.register("download", "Справочник", folder, {"files": [{"path": material.name}]}, key=raw_id)
        dataset = _run(store, "prepare", paths=[str(material)], options=dict(split="line", test_pct=0, val_pct=0))
        kb = _run(store, "build_index", dataset=dataset["item_id"], options=dict(mode="text", chunk_size=64))
        assert not data.retrieve(Path(kb["path"]), "Метеорология")["items"]
        chat = chat_action(store, "chat_create", dict(model=model, knowledge=kb["item_id"], options=options))
        answer = _run(store, "generate", chat=chat["id"], prompt=prompt)
        assert answer["device"] == "cpu" and answer["process_ram"] > 0
        assert answer["text"] == f"{color} [1]" and answer["finish_reason"] == "eos"
        assert 0 < answer["output_tokens"] < 12 and answer["truncated"] == 0
        assert len(answer["sources"]) == 1
        citation = answer["sources"][0]
        assert citation["dataset_id"] == dataset["item_id"] and citation["knowledge"] == kb["item_id"]
        assert citation["source"] == str(material) and citation["position"] == 2
        doc = data.documents(Path(dataset["path"]), filters={"id": citation["doc_id"]})["items"][0]
        assert doc["text"][citation["start"]:citation["end"]] == citation["text"] == quote
        history = chat_action(store, "chat", {"id": chat["id"]})["messages"]
        assert [m["content"] for m in history] == [prompt, answer["text"]]
        assert history[-1]["meta"]["sources"] == answer["sources"]
        exported = chat_action(store, "chat_export", {"id": chat["id"], "format": "json"})
        saved_chat = json.loads(Path(exported["path"]).read_text("utf-8"))
        assert saved_chat["messages"][-1]["meta"]["sources"] == [citation]
        assert material.read_bytes() == original
        saved.append((chat["id"], material, original, citation))
    dest = tmp_path / "Проверенная копия"
    plan = storage.preview_move(store, dest)
    assert plan["possible"], plan["blocked"]
    assert storage.move_library(store, dest, plan["digest"], confirmed=True)["verified"]
    copied = Store(dest)
    for chat_id, original_path, raw, citation in saved:
        material = dest / original_path.relative_to(store.root)
        history = chat_action(copied, "chat", {"id": chat_id})["messages"]
        assert history[-1]["meta"]["sources"] == [dict(citation, source=str(material))]
        assert material.read_bytes() == raw == original_path.read_bytes()
        regenerated = _run(copied, "generate", chat=chat_id, action="regenerate")
        assert regenerated["text"] == history[-1]["content"]
        assert regenerated["sources"] == history[-1]["meta"]["sources"]
