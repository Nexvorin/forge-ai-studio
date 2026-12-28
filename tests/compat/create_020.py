"""Build a tiny library using the previous release, for isolated migration QA only.

Run with the development environment from a separate, clean 0.2.0 source checkout
by passing this file on standard input to python -B -s -. Never open a live library.
"""
import json
import os
from pathlib import Path

import forge
from forge import ml, pipeline, queue, worker
from forge.conversation import chat_action
from forge.paths import HOME, PROJECT
from forge.planning import create_model
from forge.store import Store

assert forge.__version__ == "0.2.0"
assert PROJECT == Path.cwd() and PROJECT.parent.name == "compat" and (PROJECT / ".forge-fixture").is_file()
assert HOME == PROJECT / "private" / "library" and not HOME.exists()
assert os.environ.get("CUDA_VISIBLE_DEVICES") == "-1"
store = Store(HOME).initialize()
pipeline.initialize(store)
dispatch = queue.Dispatcher(store)
source = PROJECT / "private" / "synthetic.jsonl"
source.write_text("\n".join(json.dumps(dict(question=f"Какое число больше {n} на три?",
                                            answer=f"{n} плюс три будет {n+3}."))
                             for n in range(120)), encoding="utf-8")


def submit(kind, **params):
    return queue.submit(store, dict(kind=kind, name=f"Forge 0.2 · {kind}", params=params), {}, None)


def calculate(kind, **params):
    job = submit(kind, **params)
    current = dispatch.claim({}, None)
    assert current["id"] == job["id"] and current["device"] == "cpu"
    worker.run_job(store, job["id"], current["attempt"])
    raw = store.job(job["id"])
    assert raw["status"] in ("paused", "completed"), raw["error"]
    return raw["result"]


dataset = calculate("prepare", paths=[str(source)], options=dict(near_dedup=False, val_pct=15))
vocab = calculate("train_tokenizer", dataset=dataset["item_id"], options=dict(algorithm="byte_bpe", vocab_size=320))
draft = create_model(store, dict(name="Тест 0.2", tokenizer=vocab["item_id"], sources=[dict(id=dataset["item_id"])],
                                 config=dict(ml.presets(vocab["vocab_size"])["tiny"], context=32)))
original = worker.Progress.emit


def pause_after_step(ctx, event):
    value = original(ctx, event)
    if event.get("type") == "metric" and event.get("step") == 3:
        queue.control(store, ctx.key, "pause", {}, None)
    return value


worker.Progress.emit = pause_after_step
train = calculate("train", model=draft["id"], train=dict(steps=8, batch_size=2, threads=1, save_interval=2,
                  eval_interval=2, sample_interval=4, sample_tokens=3, prompts=["Сколько?"], warmup_steps=2))
assert train["status"] == "paused" and train["step"] < 8, train["step"]
chat = chat_action(store, "chat_create", dict(model=train["item_id"]))
prediction = calculate("generate", chat=chat["id"], prompt="Сколько?", options=dict(max_tokens=4, seed=103))
submit("export_model", model=train["item_id"])
print(json.dumps(dict(version=forge.__version__, rows=dataset["count"], step=train["step"],
                      tokens=train["tokens"], predicted=prediction["output_tokens"], queued=1)))
