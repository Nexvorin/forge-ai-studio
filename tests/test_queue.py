import json
import os
import time
from pathlib import Path

import pytest

from forge import queue
from forge.monitor import Monitor
from forge.planning import GB, check_resources, limits_for
from forge.store import Store, new_id


@pytest.fixture()
def lab(tmp_path):
    root = tmp_path / "Лаборатория с пробелом"
    store = Store(root).initialize()
    source = tmp_path / "диалоги.jsonl"
    with source.open("w", encoding="utf-8") as f:
        for i in range(48):
            msg = {"question": f"Вопрос {i}: сколько будет {i} плюс 7?", "answer": f"Получится {i+7}."}
            print(json.dumps(msg, ensure_ascii=False), file=f)
    return store, {"kind": "prepare", "name": "Учебные диалоги", "params": {"paths": [str(source)]}}


def await_job(dispatcher, key, seconds=30):
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        dispatcher.tick({}, None)
        current = dispatcher.store.job(key)
        if current["status"] not in ("running", "queued"):
            return current
        time.sleep(0.05)
    raise AssertionError(f"Задача не завершилась: {dispatcher.store.job(key)}")


def test_priority_dependencies_and_pause(lab):
    store, spec = lab
    first = queue.submit(store, spec, {}, None)
    second = queue.submit(store, {**spec, "after": [first["id"]], "priority": 4}, {}, None)
    third = queue.submit(store, {**spec, "priority": 3}, {}, None)
    with pytest.raises(ValueError, match="цикл"):
        queue.schedule(store, {"id": first["id"], "after": [second["id"]]})
    with pytest.raises(ValueError):
        queue.schedule(store, {"id": first["id"], "after": [new_id()]})
    dispatcher = queue.Dispatcher(store)
    queue.pause_queue(store, True)
    assert dispatcher.claim({}, None) is None
    queue.pause_queue(store, False)
    assert dispatcher.claim({}, None)["id"] == third["id"]
    assert dispatcher.claim({}, None) is None
    queue.finish(store, store.job(third["id"]), "completed")
    assert queue.control(store, first["id"], "pause", {}, None)["status"] == "paused"
    assert dispatcher.claim({}, None) is None
    queue.control(store, first["id"], "resume", {}, None)
    assert dispatcher.claim({}, None)["id"] == first["id"]
    queue.finish(store, store.job(first["id"]), "completed")
    assert dispatcher.claim({}, None)["id"] == second["id"]
    with store.connection() as db:
        db.execute("UPDATE jobs SET pid=?,birth=? WHERE id=?", (os.getpid(), 1, second["id"]))
    dispatcher.recover()
    assert store.job(second["id"])["status"] == "interrupted"
    queue.control(store, second["id"], "resume", {}, None)
    queue.schedule(store, {"id": second["id"], "run_at": time.time() + 60})
    assert dispatcher.claim({}, None) is None
    assert queue.control(store, second["id"], "stop", {}, None)["status"] == "stopped"


def test_real_process_data_and_reconnect(lab):
    store, spec = lab
    worker = queue.Dispatcher(store)
    key = queue.submit(store, spec, {}, None)["id"]
    worker.tick({}, None)
    detached = queue.Dispatcher(Store(store.root).initialize())
    result = await_job(detached, key)
    assert result["status"] == "completed", result
    item = store.item(result["result"]["item_id"])
    assert item["meta"]["count"] == 48
    job = queue.submit(store, {"kind": "train_tokenizer", "name": "Словарь",
        "params": {"dataset": item["id"], "options": {"vocab_size": 300}}}, {}, None)
    tokenized = await_job(detached, job["id"])
    assert tokenized["status"] == "completed", tokenized
    assert tokenized["result"]["vocab_size"] <= 300
    assert (Path(tokenized["result"]["path"]) / "tokenizer.json").is_file()
    assert Path(spec["params"]["paths"][0]).is_file()
    for process in list(worker.children.values()) + list(detached.children.values()):
        assert process.wait(10) == 0


def test_preflight_rejects_unsafe_limits(lab):
    store, _ = lab
    limits = limits_for(store.settings(), {"ram_gb": 1, "vram_gb": 1})
    plan = dict(checkpoint_bytes=1, disk_bytes=GB, ram_bytes=GB // 2, vram_bytes=0)
    check_resources(store, plan, limits, disk_free=10 * GB, available=2 * GB)
    with pytest.raises(ValueError, match="диске"):
        check_resources(store, plan, limits, disk_free=2 * GB)
    with pytest.raises(ValueError, match="оперативной"):
        check_resources(store, plan, limits, available=200)
    with pytest.raises(ValueError, match="видеопамяти"):
        check_resources(store, dict(plan, vram_bytes=2 * GB), limits, {"free": 8 * GB})
    with pytest.raises(ValueError, match="Неизвестное задание"):
        queue.submit(store, {"kind": "anything", "name": "тест"}, {}, None)
    with pytest.raises(ValueError, match="Место|лиценз|подтвердите"):
        queue.submit(store, {"kind": "download", "name": "тест"}, {}, None)
