"""End-to-end path using the very same detached process entry point as the desktop."""
import json
import time
from pathlib import Path

from forge import ml, queue
from forge.conversation import chat_action, rate
from forge.planning import create_model
from forge.store import Store


def await_end(store, job, seconds=90):
    dispatch = queue.Dispatcher(store)
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        dispatch.tick({}, None)
        current = store.job(job["id"])
        if current["status"] not in ("queued", "running"):
            for proc in dispatch.children.values():
                assert proc.wait(10) == 0
            assert current["status"] in ("completed", "paused"), (current["error"], current["kind"])
            return current
        time.sleep(.08)
    raise AssertionError("Превышено время ожидания задачи " + job["kind"])


def dialogues(path):
    with path.open("w", encoding="utf-8") as stream:
        for i in range(120):
            question = f"Сколько будет {i} плюс пять?"
            answer = f"Получится {i+5}. Чтобы получить ответ, прибавь к {i} ещё пять единиц."
            print(json.dumps({"question": question, "answer": answer}, ensure_ascii=False), file=stream)


def test_cycle(tmp_path):
    store = Store(tmp_path / "Studio").initialize()
    path = tmp_path / "диалоги.jsonl"
    dialogues(path)

    def submit(kind, **params):
        return queue.submit(store, {"kind": kind, "name": "Проверка " + kind, "params": params}, {}, None)

    def run(kind, **params):
        return await_end(store, submit(kind, **params))["result"]

    dataset = run("prepare", paths=[str(path)], options={"near_dedup": False, "val_pct": 15})["item_id"]
    tok = run("train_tokenizer", dataset=dataset, options={"vocab_size": 320, "algorithm": "byte_bpe"})
    draft = create_model(store, {"name": "Модель", "tokenizer": tok["item_id"],
        "sources": [{"id": dataset}], "config": ml.presets(tok["vocab_size"])["tiny"]})
    train = {"steps": 16, "batch_size": 2, "save_interval": 6, "eval_interval": 6, "threads": 1,
             "prompts": ["Сколько будет 9 плюс пять?"], "sample_tokens": 5, "sample_interval": 8}
    trained = run("train", model=draft["id"], train=train)
    assert trained["step"] == 16 and trained["tokens"] > 0 and trained["metrics"]["loss"] > 0
    model = trained["item_id"]
    item = store.item(model)
    versions = ml.list_checkpoints(Path(item["path"]))
    assert len(versions) >= 2
    exported = run("export_model", model=model)
    assert exported["verified"]
    imported = run("import_model", path=exported["path"])
    reopened = Store(store.root).initialize()
    chat = chat_action(reopened, "chat_create", {"model": model})
    opts = {"max_tokens": 8, "temperature": 0.7, "seed": 731}
    question = "Сколько будет 2 плюс пять?"
    answer = run("generate", chat=chat["id"], prompt=question, options=opts)
    assert answer["input_tokens"] and answer["probabilities"]
    messages = chat_action(reopened, "chat", {"id": chat["id"]})["messages"]
    assert len(messages) == 2
    assert messages[-1]["meta"]["process_ram"] == answer["process_ram"] > 0
    assert answer.get("energy_kwh") is None
    from forge.reports import history
    assert history(store, item["meta"]["job_id"])["environment"]["versions"]["torch"]
    arena = run("arena", models=[{"model": model}, {"model": imported["item_id"]}],
                prompt=question, options=opts)
    assert arena["answers"][0]["text"] == arena["answers"][1]["text"] == answer["text"]
    assert all(a["process_ram"] > 0 and a.get("energy_kwh") is None for a in arena["answers"])
    assert rate(store, {"id": arena["answers"][0]["id"], "score": 4})["score"] == 4
    tuned = run("train", base=imported["item_id"], sources=[{"id": dataset}],
                train={"mode": "lora_sft", "steps": 3, "threads": 1, "rank": 2})
    assert tuned["supervised_tokens"] > 0 and tuned["item_id"] != model
    print(json.dumps({"step": trained["step"], "tokens": trained["tokens"],
                      "loss": trained["metrics"]["loss"], "versions": len(versions),
                      "answer_tokens": answer["output_tokens"], "sft": tuned["supervised_tokens"]}))
