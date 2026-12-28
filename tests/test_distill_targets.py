"""Run each advanced objective through the same desktop queue, without a GPU."""
import pytest

from forge.distill.targets import target_dir
from forge.service import Studio
from forge.store import Store
from test_cycle import await_end
from test_distill import student, study, run


def call(studio, kind, **p):
    task = studio.call("submit", dict(kind=kind, name="Проверка", params=p))
    return await_end(studio.store, task)


def rows(studio,key):
    return studio.call("distill_rows", dict(study=key, status="all"))["items"]


@pytest.fixture(scope="module")
def verified(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("targets")
    studio = Studio(Store(tmp/"lab"))
    learner = student(studio, tmp)
    teacher = studio.call("teacher_save", dict(name="Учитель",model=learner,
                  options=dict(context=256, threads=1, temperature=.6, max_tokens=8)))
    questions = ["Напиши число семь.", "Сколько дней в неделе?", "Дай ответ семь цифрой."]
    key = study(studio, learner, teacher["id"], count=len(questions), fixed=questions,
                variants=2, method="multi", budget={"failures":8})["id"]
    run(studio,"distill_generate",study=key)
    for c in rows(studio,key):
        item = studio.call("distill_decide",dict(study=key, action="edit", id=c["id"], updated=c["updated"],
                candidate=dict(question=questions[c["slot"]],answer="8" if c["variant"] else "7")))
        assert item["status"] != "error"
        studio.call("distill_decide",dict(study=key, action="reject" if c["variant"] else "accept",
                                          id=c["id"], updated=item["updated"]))
    dataset = run(studio,"distill_pack",study=key)
    return studio, dict(study=key, sources=[dict(id=dataset["datasets"][0]["id"])]), teacher["id"]


@pytest.mark.parametrize("method",["logits","topk","dpo"])
def test_cache_plan_provenance_and_training(verified,method):
    studio, p, teacher = verified
    key = p["study"]
    if method == "dpo":
        candidates = rows(studio,key)
        for slot in range(3):
            a,b = sorted([c for c in candidates if c["slot"]==slot], key=lambda r:r["variant"])
            request = dict(study=key, chosen=a["id"], rejected=b["id"], updated=[a["updated"],b["updated"]])
            with pytest.raises(ValueError, match="Подтвердите"):
                studio.call("distill_preference",request)
            pair = studio.call("distill_preference",request | dict(confirmed=True))
        assert studio.call("distill_preferences",dict(study=key))["total"]==3
    settings = dict(mode="sft",objective=method,steps=4,save_interval=2,batch_size=1,threads=1)
    with pytest.raises(ValueError,match="кэш"):
        studio.call("distill_train",{**p,"train":settings})
    plan = call(studio, "distill_cache", **p, teacher=teacher, method=method, temperature=1.5,k=8)
    assert plan["result"]["compatible"] and plan["result"]["cache_bytes"]>0
    assert not target_dir(studio.store,key,plan["id"]).exists()
    with pytest.raises(ValueError,match="подтвердите"):
        call(studio,"distill_cache",study=key,plan_id=plan["id"])
    cache = call(studio,"distill_cache",study=key,plan_id=plan["id"],confirmed=True)
    assert cache["result"]["verified"] and cache["result"]["documents"]==3
    params = dict(**p, cache_job=cache["id"],train=settings)
    with pytest.raises(ValueError,match="смеси"):
        studio.call("distill_train",params | dict(sources=[dict(id=p["sources"][0]["id"],weight=3)]))
    job = await_end(studio.store, studio.call("distill_train",params))
    assert job["result"]["step"]==4 and job["params"]["cache_job"]==cache["id"]
    assert job["latest"]["objective"]==method
    print(method, cache["result"]["cache_data_bytes"],job["latest"]["loss"])
    if method=="dpo":
        assert job["latest"]["preference_accuracy"]>=0
        studio.call("distill_preference",dict(study=key,revoke=pair["id"]))
        with pytest.raises(ValueError,match="изменился"):
            studio.call("distill_train",params)
    else:
        assert job["latest"]["kl_loss"]>=-1e-6
        if method=="topk":
            assert 0<job["latest"]["tail_mass"]<1
            wrong = call(studio,"distill_cache",**p, teacher=teacher, method=method,k=1000)
            assert not wrong["result"]["compatible"]
            with pytest.raises(ValueError):
                call(studio,"distill_cache",study=key,plan_id=wrong["id"],confirmed=True)
