"""Exercise the desktop API and real workers. No remote model or user dataset is needed."""
import json
import os
import time
from pathlib import Path

import pytest

from forge import ml, queue
from forge.data.common import sha256
from forge.distill.budget import totals
from forge.distill.studies import get_study
from forge.planning import checkpoint_for
from forge.service import Studio
from forge.store import Store
from test_cycle import await_end, dialogues


def run(studio, kind, **params):
    task = studio.call("submit", dict(kind=kind, name="Проверка " + kind, params=params))
    return await_end(studio.store, task)["result"]


def student(studio, tmp_path):
    path = tmp_path / "ученик.jsonl"
    dialogues(path)
    data = run(studio, "prepare", paths=[str(path)], options={"near_dedup": False, "val_pct": 12})
    tok = run(studio, "train_tokenizer", dataset=data["item_id"], options={"algorithm": "byte_bpe", "vocab_size": 370})
    model = studio.call("create_model", dict(name="Ученик", tokenizer=tok["item_id"],
        sources=[{"id": data["item_id"]}], config=ml.presets(tok["vocab_size"])["tiny"] | {"context": 256}))
    return run(studio, "train", model=model["id"], train={"steps": 6, "threads": 1, "batch_size": 1})["item_id"]


def teacher(studio, model):
    return studio.call("teacher_save", dict(name="Локальная проверка", model=model, options=dict(
        context=1024, threads=1, temperature=0, max_tokens=64, repetition_penalty=1)))


def study(studio, learner, teacher_id, **extra):
    return studio.call("distill_create", dict(
        name="Проверка передачи", student=learner, teachers=[teacher_id], goal="Краткие русские ответы.",
        count=4, seed=243, test_count=4, final_count=5, license_confirmed=True, fixed=[
            "Назови столицу России одним словом.", "Назови цвет чистого неба днём.",
            "Какое число идёт после семи?", "Сколько колёс у обычного велосипеда?"
        ]) | extra)


def select(studio, key, item):
    result = studio.call("distill_decide", dict(study=key, id=item["id"], updated=item["updated"], action="accept"))
    assert result["status"] == "accepted"
    with pytest.raises(ValueError, match="уже изменён"):
        studio.call("distill_decide", dict(study=key, id=item["id"], updated=item["updated"], action="reject"))


@pytest.mark.skipif(not os.getenv("FORGE_SMALL_GGUF"), reason="Optional local CPU GGUF teacher")
def test_real_offline(tmp_path):
    studio = Studio(Store(tmp_path / "lab"))
    learner = student(studio, tmp_path)
    original = checkpoint_for(studio.store, learner) / "model.safetensors"
    checksum = sha256(original)
    source = studio.call("link_gguf", dict(path=os.environ["FORGE_SMALL_GGUF"]))
    t = teacher(studio, source["id"])
    probe = run(studio, "distill_probe", teacher=t["id"])
    assert probe["api"] and probe["request"]["output_tokens"] and probe["capabilities"]["json"]
    with pytest.raises(ValueError, match="лицензии"):
        study(studio, learner, t["id"], license_confirmed=False)
    with pytest.raises(ValueError, match="Сумма"):
        study(studio, learner, t["id"], plan=[dict(topic="x", count=1)])
    s = study(studio, learner, t["id"])
    key = s["id"]
    private = get_study(studio.store, key, private=True)
    assert s["tests"] == 4 and not {c["prompt"] for c in private["tests"]} & {c["prompt"] for c in private["final"]}
    first = run(studio, "distill_generate", study=key, limit=2)
    assert first["generated"] == 2
    studio = Studio(Store(studio.store.root))
    second = run(studio, "distill_generate", study=key)
    assert second["generated"] == second["reused"] == 2
    usage = totals(studio.store, key)
    assert usage["tokens"] > 0 and usage["requests"] == 4 and usage["reserved"] == 0
    assert run(studio, "distill_generate", study=key)["reused"] == 4
    assert totals(studio.store, key)["requests"] == 4
    rows = studio.call("distill_rows", {"study": key, "status": "all"})
    assert rows["total"] == 4
    approved = 0
    for item in rows["items"]:
        if item["status"] == "pending":
            select(studio, key, item)
            approved += 1
    assert approved >= 2, [(c["candidate"], c["validation"]) for c in rows["items"]]
    projected = studio.call("distill_estimate", {"study": key, "seconds": 10_800})
    assert projected["duration"] > 0 and projected["partial"] and projected["feasible"] > 0
    assert projected["training"] is None and projected["price"] is None
    version = run(studio, "distill_pack", study=key)
    assert version["count"] == approved and version["base"] != learner
    records = studio.call("documents", dict(dataset=version["datasets"][0]["id"]))
    assert records["total"] == approved
    assert all(r["kind"] == "chat" and r["split"] == "train" for r in records["items"])
    assert all(r["synthetic"] and r["origin"]["study"] == key for r in records["items"])
    assert studio.store.item(version["datasets"][0]["id"])["meta"]["review_required"] is False
    calibration = studio.call("distill_benchmark", dict(study=key, sources=[{"id": v["id"]} for v in version["datasets"]],
                                                       train={"mode":"sft", "batch_size":1, "threads":1}))
    assert await_end(studio.store, calibration)["result"]["tps"] > 0
    assert studio.call("distill_estimate", {"study": key})["training"] > 0
    task = studio.call("distill_train", dict(study=key, sources=[{"id": v["id"]} for v in version["datasets"]],
        train={"mode": "sft", "steps": 4, "threads": 1, "batch_size": 1, "save_interval": 2}))
    tuned = await_end(studio.store, task)["result"]
    assert tuned["supervised_tokens"] > 0 and tuned["item_id"] not in (learner, version["base"])
    assert sha256(original) == checksum and sha256(Path(tuned["checkpoint"]) / "model.safetensors") != checksum
    assert sha256(checkpoint_for(studio.store, version["base"]) / "model.safetensors") == checksum
    assert studio.store.item(tuned["item_id"])["meta"]["distill_id"] == key
    assert totals(studio.store, key)["bytes"] > 1000
    params = dict(study=key, options={"max_tokens": 6})
    comparison = run(studio, "distill_compare", **params, model=tuned["item_id"], prompt="Привет!", blind=True)
    assert {a["role"] for a in comparison["answers"]} == {"before", "after", "teacher"}
    winner = comparison["answers"][0]["id"]
    job = next(j for j in studio.call("state", {})["jobs"] if j["kind"] == "distill_compare")
    assert studio.call("rate", dict(id=winner, score=4, winner=job["id"]))["score"] == 4
    result = next(j for j in studio.call("state", {})["jobs"] if j["id"] == job["id"])["result"]
    assert result["winner"] == winner and result["answers"][0]["score"] == 4
    with pytest.raises(ValueError, match="сравнению"):
        studio.call("rate", dict(id=winner, score=1, winner=key))
    before = run(studio, "distill_eval", **params)
    after = run(studio, "distill_eval", **params, model=tuned["item_id"])
    assert before["total"] == after["total"] == 4
    assert [v["prompt"] for v in before["cases"]] == [v["prompt"] for v in after["cases"]]
    final = run(studio, "distill_eval", **params, model=tuned["item_id"], final=True)
    assert final["total"] == 5 and not any("prompt" in r for r in final["cases"])
    distribution = run(studio, "compare_logits", teacher=version["base"], student=tuned["item_id"], prompt="Привет!")
    assert distribution["aligned"] and distribution["kl"] > 0
    assert not next(j for j in studio.call("state", {})["jobs"] if j["kind"] == "compare_logits")["result"]
    print(json.dumps(dict(first=first["elapsed"], second=second["elapsed"], approved=approved,
         requests=usage["requests"], generated_tokens=usage["tokens"], steps=tuned["step"],
         targets=tuned["supervised_tokens"], objective_before=before["accuracy"], objective_after=after["accuracy"],
         final=final["accuracy"], teacher_tps=probe["request"]["tps"], kl=distribution["kl"])))
