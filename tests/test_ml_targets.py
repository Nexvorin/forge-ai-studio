"""Mathematical and offline end-to-end checks for cached transfer on CPU."""
import gc
import json
import math
import os
import weakref
from pathlib import Path

import numpy as np
import pytest
import torch
from safetensors.torch import load_file

from forge import data, ml
from forge.data.common import Interrupted, readonly, save_json, sha256
from forge.ml import distillation
from forge.ml.corpus import Corpus
from forge.ml.model import Decoder
from forge.ml.preferences import dpo_loss
from forge.ml.storage import load_bundle, write_bundle
from forge.ml.targets import grouped_log_probs, kd_loss


def _examples(root, tokenizer=None, algorithm="byte_bpe"):
    root.mkdir()
    raw = root / "examples.jsonl"
    rows = [{"messages": [{"role": "system", "content": "Короткий ответ."},
                          {"role": "user", "content": f"Что идёт после {i}?"},
                          {"role": "assistant", "content": f"Число {i+1}." + " Да." * (i % 4)}]}
            for i in range(8)]
    rows.append({"question": "Длинный ответ?", "answer": "Предложение с продолжением. " * 300})
    raw.write_text("\n".join(json.dumps(row, ensure_ascii=False) for row in rows), encoding="utf-8")
    data.prepare([raw], root / "docs", dict(near_dedup=False, val_pct=0, test_pct=0, remove_repeated_lines=False))
    if tokenizer is None:
        tokenizer = root / "tokenizer"
        data.train_tokenizer(root / "docs", tokenizer, dict(algorithm=algorithm, vocab_size=384))
    meta = data.tokenize(root / "docs", tokenizer, root / "pack")
    c = dict(ml.presets(meta["vocab_size"])["tiny"], context=128)
    return c, [{"path": root / "pack", "id": root.name}], tokenizer, rows


def _save_random(where, config, tokenizer, seed=123):
    torch.manual_seed(seed)
    write_bundle(where, Decoder(config), tokenizer, {}, step=0, tokens=0, metrics={},
                 tokenizer_hash=data.load_tokenizer(tokenizer).fingerprint)


@pytest.fixture
def transfer(tmp_path):
    c, sources, tok, rows = _examples(tmp_path / "docs")
    teacher, student = tmp_path / "teacher", tmp_path / "student"
    _save_random(teacher, {**c, "width": 48}, tok)
    _save_random(student, c, tok, seed=77)
    trainer = dict(steps=4, threads=1, whole_examples=True, mode="sft", batch_size=2,
                   accumulation=2, save_interval=2, eval_interval=0, prefetch=True, ce_weight=0.3)
    return c, trainer, sources, tok, teacher, student, rows


@pytest.mark.parametrize("k", [None, 1, 2, 4])
@pytest.mark.parametrize("temperature", [0.5, 1.0, 2.5])
def test_distillation_loss_matches_independent_probabilities(temperature, k):
    teacher = torch.tensor([[1.4, 3.1, -0.5, -2.8, 0.7]], requires_grad=True)
    student = torch.tensor([[-0.1, 2.0, 2.7, 0.9, -1.0]], requires_grad=True)
    target = torch.tensor([3])
    ids = teacher.topk(k).indices if k else None
    labels = grouped_log_probs(teacher, ids, temperature) if k else teacher
    loss, metrics = kd_loss(student, target, labels, temperature, 0.4, ids)

    def reference(x):
        weights = [math.exp(v / temperature) for v in x[0].tolist()]
        probs = [v / sum(weights) for v in weights]
        if k:
            selected = ids[0].tolist()
            return [probs[i] for i in selected] + [sum(v for i, v in enumerate(probs) if i not in selected)]
        return probs

    p, q = reference(teacher), reference(student)
    expected = sum(a * math.log(a / b) for a, b in zip(p, q))
    ce = math.log(sum(math.exp(v) for v in student[0].tolist())) - student[0, 3].item()
    assert metrics["ce_loss"].item() == pytest.approx(ce, abs=1e-6)
    assert metrics["kl_loss"].item() == pytest.approx(expected, abs=1e-6)
    assert loss.item() == pytest.approx(0.4 * ce + 0.6 * temperature**2 * expected, abs=2e-6)
    loss.backward()
    assert teacher.grad is None and student.grad.isfinite().all() and student.grad.abs().sum() > 0
    equal, _ = kd_loss(teacher, target, labels, temperature, 0, ids)
    assert equal.item() == pytest.approx(0, abs=1e-6)


def test_tail_keeps_missing_mass_and_gradients_for_extreme_logits():
    teacher = torch.tensor([[1000.0, 999, -1000, -1100]])
    ids = torch.tensor([[0, 1]])
    labels = grouped_log_probs(teacher, ids, 1.0)
    assert labels.isfinite().all() and labels[0, -1] < -1800
    student = torch.tensor([[2.0, 1.0, 0.0, 0.0]], requires_grad=True)
    loss, _ = kd_loss(student, torch.tensor([0]), labels, 1.0, 0.0, ids)
    loss.backward()
    assert loss.item() > 0 and (student.grad[0, 2:] > 0).all()


@pytest.mark.parametrize("method", ["logits", "topk"])
def test_cached_training_mask_alignment_immutability_resume(tmp_path, transfer, method, monkeypatch):
    c, train, sources, tok, teacher, student, _ = transfer
    sources += _examples(tmp_path / "extra", tok)[1]
    originals = [sha256(folder / "model.safetensors") for folder in (teacher, student)]
    cache = tmp_path / "cache"
    settings = dict(method=method, k=8, temperature=1.5)
    plan = ml.estimate_distillation(teacher, student, sources, settings)
    assert plan["compatible"] and plan["documents"] == 16 and plan["excluded"] == 2
    ref = []
    original = distillation.frozen_model

    def remember(*args):
        model = original(*args)
        assert not any(p.requires_grad for p in model.parameters())
        ref.append(weakref.ref(model))
        return model

    monkeypatch.setattr(distillation, "frozen_model", remember)
    result = ml.prepare_distillation(cache, teacher, student, sources, settings)
    gc.collect()
    assert ref[0]() is None  # No hidden resident teacher when the student starts.
    assert result["verified"] and result["cache_data_bytes"] == sum((cache / k).stat().st_size for k in result["files"])
    assert sum(f.stat().st_size for f in cache.iterdir()) <= plan["cache_bytes"]
    assert result["supervised_tokens"] > plan["documents"]
    if method == "topk":
        assert 0 < result["tail_mass"] < 1
        train.update(mode="lora_sft", rank=4, train_layers=[2])

    # An independent pass over the selected answer positions is the loss oracle.
    net, codec, _ = load_bundle(student)
    oracle, _, _ = load_bundle(teacher)
    corpus = Corpus(sources, codec, c, ml.estimate(c, train)["train"])
    sums = [0.0, 0.0]
    count = 0
    with torch.no_grad():
        for _ in range(train["accumulation"]):
            x, y, valid = corpus.batch(train["batch_size"], "cpu")
            active = y != -100
            s, t = net(x)[active].double(), oracle(x)[active].double()
            sums[0] += torch.nn.functional.cross_entropy(s, y[active], reduction="sum").item()
            p, q = [(values / settings["temperature"]).softmax(-1) for values in (t, s)]
            if method == "topk":
                ids = t.topk(settings["k"]).indices
                p, q = [torch.cat((v, 1 - v.sum(-1, keepdim=True)), dim=-1)
                        for v in (p.gather(-1, ids), q.gather(-1, ids))]
            sums[1] += (p * (p.log() - q.log())).sum().item()
            count += valid
    del net, oracle
    events = []
    idle = lambda: "pause" if any(e.get("type") == "metric" for e in events) else "run"
    run = tmp_path / "run"
    first = ml.train(run, c, train, sources, tok, events.append, idle, base=student, distillation=cache)
    assert first["step"] == 1 and first["status"] == "paused" and first["supervised_tokens"] == count
    assert first["metrics"]["ce_loss"] == pytest.approx(sums[0] / count, abs=1e-6)
    assert first["metrics"]["kl_loss"] == pytest.approx(sums[1] / count, abs=1e-6)
    assert first["metrics"]["distill_temperature"] == 1.5 and "temperature" not in first["metrics"]
    assert first["metrics"]["perplexity"] == pytest.approx(math.exp(sums[0] / count), rel=2e-6)
    assert first["metrics"]["loss"] == pytest.approx((0.3 * sums[0] + 0.7 * 1.5**2 * sums[1]) / count, abs=2e-6)
    resumed = ml.train(run, c, train, sources, tok, resume=Path(first["checkpoint"]), distillation=cache)
    direct = ml.train(tmp_path / "direct", c, {**train, "prefetch": False}, sources, tok,
                      base=student, distillation=cache)
    file = "adapter.safetensors" if method == "topk" else "model.safetensors"
    a, b = [load_file(Path(r["checkpoint"]) / file) for r in (resumed, direct)]
    assert all(torch.equal(v, b[k]) for k, v in a.items())
    if method == "topk":
        assert all(k.startswith("layers.1.") for k in a)
        assert any(v.abs().sum() > 0 for k, v in a.items() if k.endswith("lora_b"))
        assert sha256(Path(resumed["checkpoint"]) / "model.safetensors") == originals[1]
    else:
        assert sha256(Path(resumed["checkpoint"]) / file) != originals[1]
    assert [sha256(p / "model.safetensors") for p in (teacher, student)] == originals
    assert ml.benchmark(tmp_path / "benchmark", c, train, sources, tok, base=student,
                        distillation=cache)["steps"] == 6


def test_reject_incompatible_or_stale_teacher_data_and_cancel(tmp_path, transfer):
    c, t, sources, tok, teacher, student, _ = transfer
    other, _, tok2, _ = _examples(tmp_path / "foreign", algorithm="sentencepiece")
    _save_random(tmp_path / "other", other, tok2)
    plan = ml.estimate_distillation(tmp_path / "other", student, sources)
    assert not plan["compatible"] and "текст" in plan["reason"]
    with pytest.raises(ValueError, match="словари"):
        ml.prepare_distillation(tmp_path / "bad", tmp_path / "other", student, sources)
    assert not ml.estimate_distillation(teacher, student, sources, {"max_cache_bytes": 8})["compatible"]
    assert not ml.estimate_distillation(teacher, student, sources, {"method": "topk", "k": c["vocab_size"]})["compatible"]
    cache = tmp_path / "cache"
    events = []
    with pytest.raises(Interrupted):
        ml.prepare_distillation(cache, teacher, student, sources, {"method": "topk"}, events.append,
                                lambda: "stop" if len(events) > 2 else "run")
    assert not cache.exists() and not list(tmp_path.glob(".forge-part-*"))
    ml.prepare_distillation(cache, teacher, student, sources)
    with pytest.raises(ValueError, match="источников"):
        ml.train(tmp_path / "bad", c, t, [{**sources[0], "weight": 2}], tok, base=student, distillation=cache)
    (cache / "logits.bin").write_bytes(b"broken")
    with pytest.raises(ValueError, match="целостность"):
        ml.train(tmp_path / "bad", c, t, sources, tok, base=student, distillation=cache)


def test_cache_rejects_malformed_metadata_even_after_rehash(tmp_path, transfer):
    _, _, sources, _, teacher, student, _ = transfer
    cache = tmp_path / "cache"
    ml.prepare_distillation(cache, teacher, student, sources, dict(method="topk", k=2))
    original = json.loads((cache / "meta.json").read_text("utf8"))
    for key, value in (("temperature", False), ("k", "2"), ("documents", [0]), ("compatible", 1),
                       ("student_hash", None), ("cache_bytes", 4), ("tail_mass", -1)):
        save_json(cache / "meta.json", {**original, key: value})
        save_json(cache / "meta.sha256", {"sha256": sha256(cache / "meta.json")})
        with pytest.raises(ValueError):
            distillation.cache_metadata(cache)


@pytest.mark.parametrize("corruption", ["duplicate", "normalization", "nonfinite"])
def test_cache_rejects_invalid_rows_after_rehash(tmp_path, transfer, corruption):
    c, t, sources, tok, teacher, student, _ = transfer
    cache = tmp_path / "cache"
    ml.prepare_distillation(cache, teacher, student, sources, dict(method="topk", k=2))
    meta = json.loads((cache / "meta.json").read_text("utf8"))
    file = "indices.bin" if corruption == "duplicate" else "log_probs.bin"
    values = np.fromfile(cache / file, dtype="<u4" if corruption == "duplicate" else "<f4")
    values.fill(float("nan") if corruption == "nonfinite" else 0)
    values.tofile(cache / file)
    meta["files"][file] = sha256(cache / file)
    save_json(cache / "meta.json", meta)
    save_json(cache / "meta.sha256", {"sha256": sha256(cache / "meta.json")})
    with pytest.raises(ValueError, match="Top-K|нечисловые"):
        ml.train(tmp_path / "bad", c, t, sources, tok, base=student, distillation=cache)


def _pair(messages, index=0):
    return {"id": str(index), "messages": messages[:-1], "chosen": messages[-1]["content"],
            "rejected": "Я не знаю.", "approved": True}


def test_dpo_matches_independent_log_ratio_and_has_no_reference_gradient():
    policy = torch.tensor([[-3.0, -6.3], [-9.5, -8.7]], requires_grad=True)
    reference = torch.tensor([[-4.0, -6.8], [-4.5, -7.7]], requires_grad=True)
    loss, metrics = dpo_loss(policy, reference, 0.3)
    margins = [0.3 * (a - b - c + d) for (a, b), (c, d) in zip(policy.tolist(), reference.tolist())]
    assert loss.item() == pytest.approx(sum(math.log1p(math.exp(-m)) for m in margins) / 2)
    assert metrics["reward_margin"].item() == pytest.approx(sum(margins) / 2)
    assert metrics["preference_accuracy"].item() == 0.5
    loss.backward()
    assert (policy.grad[:, 0] < 0).all() and (policy.grad[:, 1] > 0).all()
    assert reference.grad is None


@pytest.mark.parametrize("lora", [False, True])
def test_dpo_reference_masks_epoch_budget_and_resume(tmp_path, transfer, lora):
    c, t, sources, tok, _, student, rows = transfer
    original = sha256(student / "model.safetensors")
    pairs = [_pair(row["messages"], i) for i, row in enumerate(rows[:6])]
    pairs.append({**_pair(rows[6]["messages"], 6), "rejected": "Очень длинный ответ " * 128})
    plan = ml.estimate_dpo(student, pairs, {"sequence_length": 128})
    assert plan["compatible"] and plan["documents"] == 6 and plan["excluded"] == 1
    cache = tmp_path / "cache"
    result = ml.prepare_dpo(cache, student, pairs)
    assert result["verified"] and result["cache_bytes"] == plan["cache_bytes"]
    ids = np.fromfile(cache / "tokens.bin", dtype="<u4")
    bounds = np.fromfile(cache / "pairs.bin", dtype="<u8").reshape(-1, 4)
    refs = np.fromfile(cache / "reference.bin", dtype="<f8").reshape(-1, 2)
    net, codec, _ = load_bundle(student)
    net.eval()
    count = 0
    with torch.no_grad():
        for pair, limits, ref in zip(pairs, bounds, refs):
            a, b, end, prefix = map(int, limits)
            prompt, _ = codec.encode_chat(pair["messages"], add_generation_prompt=True)
            assert ids[a:a + prefix].tolist() == ids[b:b + prefix].tolist() == prompt
            for branch, value in zip((ids[a:b], ids[b:end]), ref):
                tokens = torch.tensor(branch.astype(np.int64))
                assert tokens[-1] == codec.eos_id
                scores = net(tokens[None, :-1])[0].double().log_softmax(-1)
                manual = sum(scores[i - 1, tokens[i]].item() for i in range(prefix, len(tokens)))
                assert value == pytest.approx(manual, abs=1e-5)
                count += len(tokens) - prefix
    del net
    assert plan["supervised_tokens"] == count
    t.update(objective="dpo", dpo_beta=0.25, max_epochs=1, steps=20, accumulation=2, batch_size=1)
    if lora:
        t.update(mode="lora_sft", rank=4, train_layers=[1])
    assert ml.estimate(c, t)["tokens_per_step"] == 4 * c["context"]
    run = tmp_path / "run"
    events = []
    stop = lambda: "pause" if any(e.get("type") == "metric" for e in events) else "run"
    first = ml.train(run, c, t, sources, tok, events.append, stop, base=student, distillation=cache)
    assert first["step"] == 1 and first["metrics"]["loss"] == pytest.approx(math.log(2), abs=3e-6)
    assert first["metrics"]["perplexity"] is None
    resumed = ml.train(run, c, t, sources, tok, resume=Path(first["checkpoint"]), distillation=cache)
    direct = ml.train(tmp_path / "normal", c, {**t, "prefetch": False}, sources, tok,
                      base=student, distillation=cache)
    assert resumed["step"] == 3 and resumed["reason"] == "epochs"
    assert resumed["supervised_tokens"] == count and resumed["metrics"]["pairs"] == 6
    assert resumed["metrics"]["epoch"] == 1 and resumed["tokens"] == len(ids) - 12
    assert resumed["metrics"]["objective"] == "dpo"
    assert 0 <= resumed["metrics"]["preference_accuracy"] <= 1
    assert sha256(student / "model.safetensors") == original
    file = "adapter.safetensors" if lora else "model.safetensors"
    assert sha256(Path(resumed["checkpoint"]) / file) == sha256(Path(direct["checkpoint"]) / file)
    if lora:
        assert sha256(Path(resumed["checkpoint"]) / "model.safetensors") == original
        adapter = load_file(Path(resumed["checkpoint"]) / file)
        assert all(k.startswith("layers.0.") for k in adapter)
        assert any(v.abs().sum() for k, v in adapter.items() if k.endswith(".lora_b"))
    else:
        assert sha256(Path(resumed["checkpoint"]) / file) != original
    assert ml.benchmark(tmp_path / "bench", c, t, sources, tok, base=student,
                        distillation=cache)["status"] == "completed"


def test_dpo_rejects_unapproved_duplicate_unknown_and_heldout_prompts(tmp_path, transfer):
    c, t, sources, tok, _, student, rows = transfer
    pair = _pair(rows[0]["messages"])
    for invalid in ({"approved": False}, {"approved": 1}, {"split": "val"}, {"split": "test"},
                    {"rejected": pair["chosen"]}, {"messages": rows[0]["messages"]}):
        with pytest.raises(ValueError):
            ml.estimate_dpo(student, [{**pair, **invalid}])
    with pytest.raises(ValueError, match="противоречивая"):
        ml.estimate_dpo(student, [pair, {**pair, "id": 44, "chosen": pair["rejected"], "rejected": pair["chosen"]}])
    invalid = {**pair, "messages": [{"role": "user", "content": "Неизвестный запрос."}]}
    ml.prepare_dpo(tmp_path / "unknown", student, [invalid])
    with pytest.raises(ValueError, match="не найден"):
        ml.train(tmp_path / "bad", c, t, sources, tok, base=student, distillation=tmp_path / "unknown")

    raw = tmp_path / "more.jsonl"
    examples = [dict(question=f"Вопрос {i}", answer=f"Ответ {i}") for i in range(100)]
    raw.write_text("\n".join(map(json.dumps, examples)), "utf8")
    folder = tmp_path / "other"
    data.prepare([raw], folder, dict(near_dedup=False, val_pct=25, test_pct=20))
    data.tokenize(folder, tok, tmp_path / "packed")
    db = readonly(folder / "documents.sqlite3")
    try:
        for name in ("val", "test"):
            messages = json.loads(db.execute("SELECT messages FROM docs WHERE split=? LIMIT 1", (name,)).fetchone()[0])
            ml.prepare_dpo(tmp_path / name, student, [_pair(messages)])
            with pytest.raises(ValueError, match="проверочной"):
                ml.train(tmp_path / "bad", c, t, [{"path": tmp_path / "packed"}], tok,
                         base=student, distillation=tmp_path / name)
    finally:
        db.close()


@pytest.mark.skipif(not os.environ.get("FORGE_LLAMA_SNAPSHOT"), reason="Нужна локальная копия Aurelius")
def test_pretrained_teacher_to_smaller_student_and_preference_copy(tmp_path):
    teacher, student = tmp_path / "teacher", tmp_path / "student"
    ml.import_model(Path(os.environ["FORGE_LLAMA_SNAPSHOT"]), teacher)
    net, codec, _ = load_bundle(teacher)
    del net
    tok = teacher / "tokenizer"
    raw = tmp_path / "examples.jsonl"
    rows = [dict(question=f"What comes after {i}?", answer=f"Number {i + 1}.") for i in range(6)]
    raw.write_text("\n".join(map(json.dumps, rows)), encoding="utf-8")
    data.prepare([raw], tmp_path / "docs", dict(near_dedup=False, val_pct=0, test_pct=0))
    data.tokenize(tmp_path / "docs", tok, tmp_path / "pack")
    c = dict(ml.presets(codec.vocab_size)["tiny"], context=96)
    _save_random(student, c, tok)
    paths = [p / "model.safetensors" for p in (teacher, student)]
    fingerprints = [sha256(p) for p in paths]
    params = dict(steps=2, threads=1, batch_size=1, mode="sft", whole_examples=True, eval_interval=0)
    sources = [{"path": tmp_path / "pack"}]
    for method in ("logits", "topk", "dpo"):
        cache = tmp_path / (method + "-cache")
        if method == "dpo":
            pairs = [dict(id=str(i), messages=[{"role": "user", "content": r["question"]}],
                          chosen=r["answer"], rejected="I do not know.", approved=True) for i, r in enumerate(rows)]
            ready = ml.prepare_dpo(cache, student, pairs)
        else:
            ready = ml.prepare_distillation(cache, teacher, student, sources, dict(method=method, k=32))
        assert ready["verified"] and ready["documents"] == 6
        result = ml.train(tmp_path / method, c, params, sources, tok, base=student, distillation=cache)
        assert result["step"] == 2 and math.isfinite(result["metrics"]["loss"])
        assert sha256(Path(result["checkpoint"]) / "model.safetensors") != fingerprints[1]
    assert fingerprints == [sha256(p) for p in paths]
