"""Queue orchestration, crash recovery, real CPU data, training and evaluation."""
import json
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from forge import pipeline, queue
from forge.service import collection
from forge.store import Store, new_id


def reopen(root):
    store = Store(root).initialize()
    pipeline.initialize(store)
    return SimpleNamespace(store=store, monitor=SimpleNamespace(current={}), external=None)


@pytest.fixture
def lab(tmp_path):
    source = tmp_path / "слова и числа.jsonl"
    lines = (dict(question=f"Что получится, если к {n} прибавить семь?", answer=f"Получится {n + 7}.")
             for n in range(40))
    source.write_text("\n".join(json.dumps(row, ensure_ascii=False) for row in lines), encoding="utf-8")
    spec = dict(name="Следующий опыт", paths=[str(source)], vocab_size=320,
                train=dict(device="cpu", threads=1, steps=6, eval_interval=3, save_interval=3),
                prep=dict(near_dedup=False, val_pct=10), seconds=40, priority=3)
    return reopen(tmp_path / "Лаборатория"), spec


def first(studio):
    return pipeline.action(studio, "pipeline_list", {})["items"][0]


def test_cpu_pipeline_and_report_recovery(lab, monkeypatch):
    studio, spec = lab
    suite = collection(studio.store, "suite", {"name": "Пара вопросов", "cases": [
        {"prompt": "<script>Один</script>", "expected": "1"}, {"prompt": "Семь плюс восемь?"}]})
    chain = pipeline.action(studio, "pipeline_new", {**spec, "suite": suite["id"], "max_tokens": 3,
                                                     "auto_batch": True})
    assert pipeline.busy(studio.store)
    assert [s["kind"] for s in chain["steps"]] == [
        "prepare", "train_tokenizer", "benchmark", "train", "evaluate", "report"]
    dispatcher = queue.Dispatcher(studio.store)
    deadline = time.monotonic() + 120
    # Interrupt once after the final report reaches disk, before committing 'completed'.
    update = pipeline._update

    def power_loss(store, record, status, **kw):
        if status == "completed":
            raise RuntimeError("сбой записи статуса")
        update(store, record, status, **kw)

    with monkeypatch.context() as patch:
        patch.setattr(pipeline, "_update", power_loss)
        with pytest.raises(RuntimeError, match="сбой записи"):
            while time.monotonic() < deadline:
                dispatcher.tick({}, None)
                pipeline.tick(studio)
                info = first(studio)
                if info["status"] != "active":
                    errors = [studio.store.job(s["id"])["error"] for s in info["steps"] if s["id"]]
                    pytest.fail(f"{info['message']} {errors}")
                time.sleep(.08)
    for proc in dispatcher.children.values():
        assert proc.wait(10) == 0
    studio = reopen(studio.store.root)
    pipeline.tick(studio)
    info = first(studio)
    assert not pipeline.busy(studio.store)
    assert info["status"] == "completed" and info["id"] == chain["id"]
    stages = [studio.store.job(s["id"]) for s in info["steps"] if s["id"]]
    assert all(s["status"] == "completed" and s["priority"] == 3 and s["device"] == "cpu" for s in stages)
    assert all(cur["after"] == [prev["id"]] for prev, cur in zip(stages, stages[1:]))
    _, tokenizer, benchmark, training, evaluation = stages
    assert training["params"]["config"]["vocab_size"] == tokenizer["result"]["vocab_size"]
    assert training["params"]["train"]["batch_size"] == benchmark["result"]["batch_size"]
    assert training["params"]["train"]["max_seconds"] == 40
    assert training["result"]["step"] == 6 and training["result"]["checkpoint"]
    assert evaluation["result"]["total"] == 2
    assert evaluation["params"]["model"] == training["result"]["item_id"]
    assert len(list(studio.store.root.glob("reports/*/pipeline.html"))) == 1
    html = Path(info["report"]).read_text(encoding="utf-8")
    assert "<script>" not in html and "&lt;script&gt;" in html
    with pytest.raises(ValueError):
        pipeline.action(studio, "pipeline_control", dict(id=chain["id"], action="resume"))
    # Continue from a finished run without replaying the training.
    branch = pipeline.action(studio, "pipeline_new", dict(job=training["id"], name="Выгрузка"))
    pipeline.tick(studio)
    assert first(studio)["id"] == branch["id"] and Path(first(studio)["report"]).is_file()
    with studio.store.connection() as db:
        assert db.execute("SELECT count(*) FROM jobs").fetchone()[0] == 5


def test_pipeline_recover_after_submit(lab, monkeypatch):
    studio, spec = lab
    planned = time.time() + 1000
    chain = pipeline.action(studio, "pipeline_new", {**spec, "run_at": planned})
    original = queue.submit

    def crash(*args, **kw):
        original(*args, **kw)
        raise RuntimeError("оборвано")

    with monkeypatch.context() as patch:
        patch.setattr(queue, "submit", crash)
        with pytest.raises(RuntimeError, match="оборвано"):
            pipeline.tick(studio)
    again = reopen(studio.store.root)
    pipeline.tick(again)
    pipeline.tick(again)
    step = first(again)["steps"][0]
    assert step["status"] == "queued"
    assert again.store.job(step["id"])["run_at"] == planned
    with again.store.connection() as db:
        assert db.execute("SELECT count(*) FROM jobs").fetchone()[0] == 1
    queue.control(again.store, step["id"], "pause", {}, None)
    pipeline.tick(again)
    assert first(again)["status"] == "paused"
    assert not pipeline.busy(again.store)
    queue.control(again.store, step["id"], "resume", {}, None)
    pipeline.action(again, "pipeline_control", dict(id=chain["id"], action="resume"))
    assert pipeline.busy(again.store)
    pipeline.tick(again)
    assert first(again)["steps"][0]["id"] == step["id"]


def test_queue_and_chain_are_independent(lab):
    studio, spec = lab
    queue.pause_queue(studio.store, True)
    chain = pipeline.action(studio, "pipeline_new", spec)
    pipeline.tick(studio)
    assert first(studio)["steps"][0]["status"] == "pending"
    pipeline.action(studio, "pipeline_control", dict(id=chain["id"], action="pause"))
    queue.pause_queue(studio.store, False)
    pipeline.tick(studio)
    assert not pipeline.busy(studio.store)
    pipeline.action(studio, "pipeline_control", dict(id=chain["id"], action="resume"))
    pipeline.tick(studio)
    job = first(studio)["steps"][0]["id"]
    pipeline.action(studio, "pipeline_control", dict(id=chain["id"], action="stop"))
    pipeline.tick(studio)
    assert not pipeline.busy(studio.store)
    assert studio.store.job(job)["status"] == "queued"
    assert first(studio)["status"] == "stopped"


def test_download_paths_are_confined(lab):
    studio, _ = lab
    key = new_id()
    folder = studio.store.directory("download", key)
    folder.mkdir()
    studio.store.register("download", "Локальный образец", folder, {}, key=key)
    result = {"download": {"item_id": key, "files": [{"path": "part/text.txt"}]}}
    params = pipeline._params(studio.store, {"prep": {}}, "prepare", result)
    assert params["paths"] == [str(folder / "part" / "text.txt")]
    result["download"]["files"][0]["path"] = "../other.txt"
    with pytest.raises(ValueError):
        pipeline._params(studio.store, {"prep": {}}, "prepare", result)


@pytest.mark.parametrize("invalid", [
    {"command": "demo"}, {"preset": "bad"}, {"seconds": 0}, {"dataset": "a" * 32},
    {"train": {"threads": 0}}, {"priority": 11}, {"benchmark": False, "auto_batch": True},
    {"train": {"mode": "lora"}}, {"prep": {"val_pct": 50, "test_pct": 50}},
    {"after": [new_id()]}, {"report": "yes"}, {"vocab_size": 50},
])
def test_validation_does_not_enqueue(lab, invalid):
    studio, spec = lab
    with pytest.raises(ValueError):
        pipeline.action(studio, "pipeline_new", {**spec, **invalid})
    assert pipeline.action(studio, "pipeline_list", {})["items"] == []
    assert not pipeline.busy(studio.store)
