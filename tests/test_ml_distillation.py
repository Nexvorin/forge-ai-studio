"""P0 text transfer and P1 display checks. No model quality claim is inferred from these runs."""
import json
import math
import os
from pathlib import Path

import pytest
import torch
from safetensors.torch import load_file

from forge import data, ml
from forge.data.common import sha256
from forge.ml.corpus import Corpus


def _pack(root, rows, algorithm="sentencepiece", tokenizer=None):
    root.mkdir()
    raw = root / "examples.jsonl"
    raw.write_text("\n".join(map(json.dumps, rows)), encoding="utf8")
    source = root / "corpus"
    settings = dict(near_dedup=False, val_pct=0, test_pct=0, remove_repeated_lines=False)
    data.prepare([raw], source, settings)
    if tokenizer is None:
        tokenizer = root / "tokenizer"
        data.train_tokenizer(source, tokenizer, dict(algorithm=algorithm, vocab_size=384))
    meta = data.tokenize(source, tokenizer, root / "packed")
    config = dict(ml.presets(meta["vocab_size"])["tiny"], context=128)
    options = dict(steps=4, threads=1, whole_examples=True, mode="sft", batch_size=1,
                   save_interval=2, eval_interval=0, prefetch=True)
    return config, options, [dict(path=root / "packed", id=root.name)], tokenizer


def _rows():
    return [
        {"messages":[{"role":"system","content":"Ответь кратко."},
                     {"role":"user","content":"Что такое свет?"},
                     {"role":"assistant","content":"Электромагнитное излучение."},
                     {"role":"user","content":"А вода?"},
                     {"role":"assistant","content":"Вещество с формулой H₂O."}]},
        {"question":"Какой город столица России?", "answer":"Москва."},
        {"question":"Что такое вектор?", "answer":"Направленный отрезок."},
        {"question":"Придумай текст", "answer":"Этот полный ответ слишком длинный. " * 150},
    ]


def test_whole_example_padding_eos_roles_and_no_clipping(tmp_path):
    c, t, sources, tokenizer = _pack(tmp_path / "student", _rows())
    codec = data.load_tokenizer(tokenizer)
    corpus = Corpus(sources, codec, c, ml.estimate(c, t)["train"])
    assert corpus.documents == 3 and corpus.excluded["train"] == 1
    x, y, count = corpus.batch(3, torch.device("cpu"))
    expected = []
    for row in _rows()[:3]:
        turns = row.get("messages") or [{"role":"user","content":row["question"]},
                                         {"role":"assistant","content":row["answer"]}]
        tokens, mask = [], []
        for turn in turns:
            role = turn["role"]
            if role != "system":
                tokens.append(codec.bot_id if role == "assistant" else codec.user_id)
                mask.append(False)
            block = codec.encode(turn["content"])
            if role != "user":
                block.append(codec.eos_id)
            tokens += block
            mask += [role == "assistant"] * len(block)
        expected.append((tokens[:-1], [v if keep else -100 for v, keep in zip(tokens[1:], mask[1:])]))
    for row, labels in zip(x, y):
        item = next(pair for pair in expected if row[:len(pair[0])].tolist() == pair[0])
        inputs, targets = item
        assert labels[:len(targets)].tolist() == targets
        assert labels[len(targets) - 1] == codec.eos_id
        assert (labels[len(inputs):] == -100).all()
        expected.remove(item)
    assert not expected and count == (y != -100).sum().item()
    logits = torch.randn(*y.shape, codec.vocab_size)
    reference = torch.nn.functional.cross_entropy(logits.flatten(0,1), y.flatten())
    logits[y == -100] += torch.randn_like(logits[y == -100]) * 100
    torch.testing.assert_close(torch.nn.functional.cross_entropy(logits.flatten(0,1), y.flatten()), reference)
    with pytest.raises(ValueError, match="целых ответов"):
        ml.train(tmp_path / "bad", c, {**t, "sequence_length":2}, sources, tokenizer)


def test_whole_prefetch_pause_resume_and_no_teacher_mutation(tmp_path):
    c, t, sources, tokenizer = _pack(tmp_path / "student", _rows())
    c["dropout"] = 0.15
    base = ml.train(tmp_path / "base", c, t, sources, tokenizer)
    weights = Path(base["checkpoint"]) / "model.safetensors"
    digest = sha256(weights)
    t.update(mode="lora_sft", rank=4, train_layers=[2], steps=6)
    other = _pack(tmp_path / "teacher-text", [
        dict(question=f"Какой следующий номер после {i}?", answer=f"После него идёт {i + 1}.")
        for i in range(5)], tokenizer=tokenizer)
    sources += other[2]
    controls = iter(["run", "run", "run", "pause"])
    run = tmp_path / "student-run"
    first = ml.train(run, c, t, sources, tokenizer, control=lambda:next(controls), base=base["checkpoint"])
    assert first["status"] == "paused" and first["step"] == 3
    resumed = ml.train(run, c, t, sources, tokenizer, resume=ml.resolve_checkpoint(run))
    direct = ml.train(tmp_path / "other", c, {**t,"prefetch":False}, sources, tokenizer, base=base["checkpoint"])
    assert 0 < resumed["supervised_tokens"] < resumed["tokens"] < 6 * c["context"]
    assert resumed["metrics"]["padded_tokens"] == 6 * c["context"] - resumed["tokens"]
    assert resumed["positions"] == direct["positions"] and all(resumed["draws"])
    assert sha256(weights) == digest
    a, b = [load_file(Path(r["checkpoint"]) / "adapter.safetensors") for r in (resumed, direct)]
    assert all(k.startswith("layers.1.") and torch.equal(v, b[k]) for k, v in a.items())
    assert any(torch.count_nonzero(v) for k,v in a.items() if k.endswith("lora_b"))
    assert sha256(Path(resumed["checkpoint"]) / "model.safetensors") == digest
    assert ml.export_model(resumed["checkpoint"], tmp_path / "adapter", "adapter")["verified"]
    wrong = ml.train(tmp_path / "other-base", c, {**t,"mode":"sft","seed":100}, sources, tokenizer)
    with pytest.raises(ValueError, match="других весах"):
        ml.attach_adapter(wrong["checkpoint"], tmp_path / "adapter", tmp_path / "wrong")


def test_visual_distributions_entropy_kl_and_incompatibility(tmp_path):
    settings = _pack(tmp_path / "a", _rows())
    run = tmp_path / "run"
    result = ml.train(run, *settings)
    cp = Path(result["checkpoint"])
    other = Path(ml.list_checkpoints(run)[-1]["path"])
    assert other != cp
    prompt = "Столица России —"
    equal = ml.compare_logits(cp, cp, prompt)
    assert equal["aligned"] and abs(equal["kl"]) < 1e-12
    assert all(row["delta"] == 0 for row in equal["differences"])
    entropies = []
    for temperature in (0.1, 0.5, 1, 2, 5):
        comparison = ml.compare_logits(cp, other, prompt, {"temperature":temperature, "top_k":8})
        assert comparison["aligned"]
        p, q = [], []
        for key, probabilities in (("teacher", p), ("student", q)):
            model = comparison[key]
            logits = model["logits"]
            values = [math.exp((v - max(logits)) / temperature) for v in logits]
            probabilities.extend(v / sum(values) for v in values)
            entropy = -sum(x * math.log(x) for x in probabilities)
            assert model["entropy"] == pytest.approx(entropy, abs=1e-10)
            assert len(model["rows"]) == 8
            for i, row in enumerate(model["rows"], start=1):
                assert row["rank"] == i and row["logit"] == logits[row["id"]]
                assert row["probability"] == pytest.approx(probabilities[row["id"]], abs=1e-10)
        entropies.append(comparison["teacher"]["entropy"])
        kl = sum(x * math.log(x/y) for x, y in zip(p,q))
        assert comparison["kl"] == pytest.approx(kl, abs=1e-10)
    assert entropies == sorted(entropies)
    variant = ml.train(tmp_path / "run2", *_pack(tmp_path / "b", _rows(), "byte_bpe"))
    report = ml.compare_logits(cp, variant["checkpoint"], prompt)
    assert not report["aligned"] and report["kl"] is None and report["differences"] == []
    assert report["warning"] and report["student"]["rows"]
    with pytest.raises(ValueError):
        ml.compare_logits(cp, cp, prompt, {"temperature":0})
    with pytest.raises(data.Interrupted):
        ml.compare_logits(cp, cp, prompt, control=lambda:"stop")


@pytest.mark.skipif(not os.environ.get("FORGE_LLAMA_SNAPSHOT"), reason="Нужна копия открытой Llama")
def test_text_from_real_teacher_to_distinct_sentencepiece_student(tmp_path):
    teacher = tmp_path / "teacher"
    ml.import_model(Path(os.environ["FORGE_LLAMA_SNAPSHOT"]), teacher)
    teacher_hash = sha256(teacher / "model.safetensors")
    session = ml.Session(teacher, dict(chat=False, temperature=0, max_tokens=56, stop=["\n"], threads=1))
    rows = []
    for question in ("Once upon a time", "In a forest", "A little bird", "One sunny day"):
        reply = session.generate(question)
        if reply["finish_reason"] in ("stop", "eos") and reply["text"].strip():
            rows.append({"question":question, "answer":reply["text"].strip()})
    del session
    assert len(rows) >= 2
    c, t, sources, tokenizer = _pack(tmp_path / "a", _rows())
    base = ml.train(tmp_path / "base", c, t, sources, tokenizer)
    base_hash = sha256(Path(base["checkpoint"]) / "model.safetensors")
    distilled = _pack(tmp_path / "converted", rows, tokenizer=tokenizer)
    output = ml.train(tmp_path / "distill", c, t, distilled[2], tokenizer, base=base["checkpoint"])
    assert output["supervised_tokens"] > 0 and output["eligible_documents"] >= 1
    assert sha256(Path(output["checkpoint"]) / "model.safetensors") != base_hash
    assert sha256(Path(base["checkpoint"]) / "model.safetensors") == base_hash
    assert sha256(teacher / "model.safetensors") == teacher_hash
    report = ml.compare_logits(teacher, output["checkpoint"], rows[0]["question"])
    assert not report["aligned"] and report["kl"] is None
