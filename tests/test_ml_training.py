"""End-to-end checks run on CPU only and use temporary local input files."""
import json
import math
import shutil
from pathlib import Path

import pytest
import torch
from safetensors.torch import load_file, save_file

from forge import data, ml
from forge.data.common import save_json, sha256
from forge.ml import runtime
from forge.ml.checkpoints import LEGACY_TRAINER, TRAINER, TRAINERS, read_json
from forge.ml.corpus import Corpus
from forge.ml.inference import OPTIONS, _top, distribution
from forge.ml.storage import load_bundle, read_trainer
from forge.ml.trainer_state import inspect_trainer_header, save_trainer
from forge.ml.training import Trainer, learning_rate


@pytest.fixture()
def experiment(tmp_path):
    tok = tmp_path / "tokenizer"
    sources = []
    for index in range(2):
        dataset, pack = tmp_path / f"docs-{index}", tmp_path / f"pack-{index}"
        path = tmp_path / f"input-{index}.jsonl"
        rows = [dict(question=f"Какое число следует за {x}?", answer=f"Следующее число {x + 1}.")
                for x in range(128 * index, 128 * (index + 1))]
        path.write_text("\n".join(map(json.dumps, rows)), encoding="utf8")
        meta = data.prepare([path], dataset, dict(near_dedup=False, val_pct=20, test_pct=10))
        assert meta["train"] and meta["val"] and meta["test"]
        if index == 0:
            vocab = data.train_tokenizer(dataset, tok, dict(algorithm="byte_bpe", vocab_size=320))
        data.tokenize(dataset, tok, pack)
        sources.append(dict(path=pack, weight=1 + index, id=f"source-{index}"))
    config = dict(ml.presets(vocab["vocab_size"])["tiny"], context=32, dropout=0.1)
    settings = dict(steps=10, batch_size=2, threads=1, accumulation=2, eval_interval=4,
                    save_interval=4, sample_interval=5, sample_tokens=5, warmup_steps=2,
                    prompts=["Какое число?"], keep=6, gradient_checkpointing=True)
    return config, settings, sources, tok


def _interrupt(events, until=3, command="pause"):
    return lambda: command if sum(e["type"] == "metric" for e in events) >= until else "run"


def _replace_state(point, manifest, name):
    manifest["files"][name] = sha256(point / name)
    save_json(point / "manifest.json", manifest)
    save_json(point / "manifest.sha256", {"sha256": sha256(point / "manifest.json")})


@pytest.mark.parametrize("optimizer,step", [("adamw", 0), ("adamw", 2), ("sgd", 2)])
def test_legacy_resume_preserves_sampling_and_publishes_only_safetensors(tmp_path, experiment, optimizer, step,
                                                                       monkeypatch):
    _, settings, _, _ = experiment
    settings.update(steps=4, optimizer=optimizer, eval_interval=0, save_interval=2, prompts=[])
    run, events = tmp_path / "legacy", []
    paused = ml.train(run, *experiment, events.append, _interrupt(events, step))
    point = Path(paused["checkpoint"])
    manifest = ml.describe(point)
    assert manifest["step"] == step
    saved = read_trainer(point, manifest)
    torch.save(saved, point / LEGACY_TRAINER, pickle_protocol=2)
    (point / TRAINER).unlink()
    del manifest["files"][TRAINER]
    _replace_state(point, manifest, LEGACY_TRAINER)
    original = sha256(point / LEGACY_TRAINER)
    monkeypatch.setattr(torch, "load", lambda *a, **k: pytest.fail("unexpected unpickler"))
    assert ml.resolve_checkpoint(run) == point
    legacy = read_trainer(point, manifest)
    assert legacy["sampler"] == saved["sampler"] and legacy["best_loss"] == math.inf
    assert torch.equal(legacy["cpu_rng"], saved["cpu_rng"])
    assert legacy["optimizer"]["param_groups"] == saved["optimizer"]["param_groups"]
    assert all(type(index) is int for index in legacy["optimizer"]["state"])
    if optimizer == "adamw":
        assert type(legacy["optimizer"]["param_groups"][0]["betas"]) is tuple
    resumed = ml.train(run, *experiment, resume=point)
    full = ml.train(tmp_path / "full", *experiment)
    assert resumed["positions"] == full["positions"]
    target = Path(resumed["checkpoint"])
    assert (target / TRAINER).is_file() and not (target / LEGACY_TRAINER).exists()
    assert original == sha256(point / LEGACY_TRAINER)
    assert sha256(target / "model.safetensors") == sha256(Path(full["checkpoint"]) / "model.safetensors")


def test_ambiguous_trainer_or_nonmatching_structure_falls_back(tmp_path, experiment):
    _, t, _, _ = experiment
    t.update(steps=3, prompts=[], save_interval=1, eval_interval=0)
    run = tmp_path / "versions"
    ml.train(run, *experiment)
    point = ml.resolve_checkpoint(run)
    manifest = ml.describe(point)
    torch.save({"unknown": torch.ones(3)}, point / LEGACY_TRAINER)
    _replace_state(point, manifest, LEGACY_TRAINER)
    with pytest.raises(ValueError):
        ml.describe(point)
    del manifest["files"][TRAINER]
    _replace_state(point, manifest, LEGACY_TRAINER)
    assert ml.describe(ml.resolve_checkpoint(run))["step"] == 2
    # A model-only export still works without inspecting the unusable optimizer.
    assert ml.export_model(point, tmp_path / "weights")["verified"]


@pytest.mark.parametrize("corrupt", ["tuple", "slot", "step", "rng", "duplicate", "dangling", "header"])
def test_reject_unsafe_trainer_before_tensor_mapping(tmp_path, experiment, monkeypatch, corrupt):
    import safetensors
    _, settings, _, _ = experiment
    settings.update(steps=2, prompts=[], eval_interval=0)
    point = Path(ml.train(tmp_path / "run", *experiment)["checkpoint"])
    manifest = ml.describe(point)
    path = point / TRAINER
    values = read_trainer(point, manifest)
    if corrupt in {"duplicate", "dangling"}:
        _, _, metadata = inspect_trainer_header(path, manifest)
        tensors = {k: v.clone() for k, v in load_file(path).items()}
        text = metadata["tree"]
        metadata["tree"] = text.replace('"t0"', '"t1"' if corrupt == "duplicate" else '"t100000"')
        assert metadata["tree"] != text
        save_file(tensors, path, metadata=metadata)
    elif corrupt == "header":
        path.write_bytes((2**44).to_bytes(8, "little") + b"{}")
    else:
        if corrupt == "tuple":
            values["optimizer"]["param_groups"][0]["betas"] = [0.9, 0.95]
        elif corrupt == "slot":
            slot = values["optimizer"]["state"][0]
            slot["exp_avg"] = slot["exp_avg"].flatten()
        elif corrupt == "step":
            values["optimizer"]["state"][0]["step"] = torch.ones(1)
        else:
            values["sampler"]["state"]["inc"] = 2
        save_trainer(path, values)
    monkeypatch.setattr(safetensors, "safe_open", lambda *a, **kw: pytest.fail("unexpected native mapping"))
    with pytest.raises(ValueError):
        read_trainer(point, manifest)


@pytest.mark.parametrize("precision", ["fp32", "bf16", "fp16"])
def test_pytorch_export_uses_checked_reader(tmp_path, experiment, precision, monkeypatch):
    _, settings, _, _ = experiment
    settings.update(steps=2, prompts=[], eval_interval=0)
    point = Path(ml.train(tmp_path / "run", *experiment)["checkpoint"])
    monkeypatch.setattr(torch, "load", lambda *a, **k: pytest.fail("unexpected unpickler"))
    result = ml.export_model(point, tmp_path / "pt", format="pytorch", precision=precision)
    assert result["verified"] and result["probes"] == 3 and "model.pt" in result["files"]


def test_resume_equals_uninterrupted_and_updates_weights(tmp_path, experiment):
    run = tmp_path / "run"
    events = []
    paused = ml.train(run, *experiment, events.append, _interrupt(events))
    assert paused["status"] == "paused" and paused["step"] == 3
    assert paused["tokens"] == 3 * 2 * 2 * 32 == sum(paused["positions"])
    initial = load_file(Path(events[0]["path"]) / "model.safetensors")
    saved = ml.resolve_checkpoint(run)
    assert (saved / TRAINER).is_file() and not (saved / LEGACY_TRAINER).exists()
    state = read_trainer(saved, ml.describe(saved))
    assert state["optimizer"]["state"] and state["scheduler"] == {"step": 3, "steps": 10}
    assert all(v["step"].item() == 3 for v in state["optimizer"]["state"].values())
    torch.randn(11)
    resumed = ml.train(run, *experiment, events.append, resume=saved)
    other = []
    full = ml.train(tmp_path / "full", *experiment, other.append)
    assert full["status"] == resumed["status"] == "completed"
    assert full["tokens"] == resumed["tokens"] == 1280
    assert resumed["positions"] == full["positions"] and all(resumed["positions"])
    assert ml.resolve_checkpoint(run, "best").is_dir()
    data_events = lambda rows: [(e["step"], e["loss"], e.get("val_loss"), e.get("text"))
                                for e in rows if e["type"] in ("sample", "metric")]
    assert data_events(events) == data_events(other)
    assert [e["step"] for e in events if e["type"] == "sample"] == [0, 5, 10]
    net = load_file(Path(resumed["checkpoint"]) / "model.safetensors")
    expected = load_file(Path(full["checkpoint"]) / "model.safetensors")
    assert all(torch.equal(net[k], expected[k]) for k in net)
    assert not torch.equal(initial["embed.weight"], net["embed.weight"])
    assert full["metrics"]["perplexity"] == pytest.approx(math.exp(full["metrics"]["loss"]))
    assert full["metrics"]["val_loss"] is not None
    assert full["peak_vram_bytes"] is None


def test_first_loss_matches_per_target_cross_entropy(tmp_path, experiment):
    c, t, sources, tok = experiment
    c["dropout"] = 0
    t.update(mode="sft", steps=1, warmup_steps=0)
    events = []
    result = ml.train(tmp_path / "run", c, t, sources, tok, events.append)
    net, codec, m = load_bundle(events[0]["path"])
    corpus = Corpus(sources, codec, c, m["train"])
    numerator, denominator = 0, 0
    for _ in range(t["accumulation"]):
        x, y, count = corpus.batch(t["batch_size"], torch.device("cpu"))
        assert count == int((y >= 0).sum())
        assert (y == -100).any()
        logits = net(x)[y != -100].double().log_softmax(-1)
        numerator -= logits.gather(-1, y[y != -100].view(-1, 1)).sum().item()
        denominator += count
    assert result["supervised_tokens"] == denominator < result["tokens"]
    assert result["metrics"]["loss"] == pytest.approx(numerator / denominator, abs=1e-5)


def test_lora_branch_chat_and_exports(tmp_path, experiment):
    c, t, sources, tok = experiment
    t.update(steps=4, prompts=[], warmup_steps=0, save_interval=1, eval_interval=0)
    base = Path(ml.train(tmp_path / "base", c, t, sources[:1], tok)["checkpoint"])
    source_hash = sha256(base / "model.safetensors")
    t.update(mode="lora_sft", rank=4, alpha=8)
    tuned = Path(ml.train(tmp_path / "tune", c, t, sources[1:], tok, base=base)["checkpoint"])
    assert sha256(base / "model.safetensors") == source_hash
    assert (tuned / "adapter.safetensors").is_file()
    base_weights, trained = [load_file(p / "model.safetensors") for p in (base, tuned)]
    assert all(torch.equal(trained[k], base_weights[k]) for k in trained)
    cfg = dict(max_tokens=5, seed=83, threads=1)
    prompt = "Какое число?"
    original = ml.generate(base, prompt, cfg)
    disabled = ml.generate(tuned, prompt, {**cfg, "adapter": False})
    assert original["probabilities"] == disabled["probabilities"]
    session = ml.Session(tuned, cfg)
    events = []
    answer = session.generate(prompt, emit=events.append)
    assert answer["probabilities"] != original["probabilities"]
    assert answer["text"] == session.generate(prompt)["text"]
    assert len(events) == answer["output_tokens"]
    if events:
        assert events[-1]["text"] == answer["text"]
    assert session.generate(prompt, control=lambda: "stop")["finish_reason"] == "stopped"
    report = session.diagnose(prompt)
    assert report["probabilities"] == answer["probabilities"]
    for layer in report["layers"]:
        assert all(sum(row) == pytest.approx(1, abs=1e-5) and not any(row[i+1:])
                   for i, row in enumerate(layer["attention"]))
    for precision in ("bf16", "fp16", "fp32"):
        m = ml.export_model(tuned, tmp_path / precision, precision=precision)
        assert m["verified"] and m["relative_error"] <= m["tolerance"]
        assert not any((Path(m["path"]) / name).exists() for name in TRAINERS)
    copy = ml.import_model(tmp_path / "fp32", tmp_path / "copy")
    assert ml.generate(copy["path"], prompt, cfg)["probabilities"] == answer["probabilities"]
    merged = ml.export_model(tuned, tmp_path / "merged", merge=True)
    assert merged["adapter"] is None
    merged_session = ml.Session(merged["path"], cfg)
    ids = torch.tensor([report["ids"]])
    torch.testing.assert_close(session.net(ids), merged_session.net(ids), rtol=1e-4, atol=1e-6)
    with pytest.raises(ValueError):
        ml.export_model(base, tmp_path / "merged")
    with pytest.raises(ValueError):
        ml.export_model(base, tmp_path / "bad", format="gguf")


def test_retention_corruption_and_fallback(tmp_path, experiment):
    c, t, sources, tok = experiment
    t.update(steps=5, keep=1, prompts=[], save_interval=1, eval_interval=0)
    commands = iter(["run", "save", "run", "run", "run"])
    run = tmp_path / "run"
    ml.train(run, c, t, sources, tok, control=lambda: next(commands, "run"))
    rows = ml.list_checkpoints(run)
    assert [r["step"] for r in rows] == [5, 4, 1]
    assert rows[-1]["manual"] and rows[0]["last"]
    current = ml.resolve_checkpoint(run)
    (current / TRAINER).write_bytes(b"bad")
    assert ml.resolve_checkpoint(run) == Path(rows[1]["path"])
    with pytest.raises(ValueError, match=TRAINER):
        ml.train(run, c, t, sources, tok, resume=current)
    (current / "model.safetensors").write_bytes(b"broken")
    with pytest.raises(ValueError, match="model.safetensors"):
        ml.generate(current, "Привет", {})
    (run / "last.json").write_text('{"name":"../../secret"}')
    assert ml.resolve_checkpoint(run) == Path(rows[1]["path"])
    with pytest.raises(ValueError):
        ml.resolve_checkpoint(run, "../bad")
    bad = Path(rows[-1]["path"])
    manifest = ml.describe(bad)
    manifest["files"]["../test"] = "fake"
    save_json(bad / "manifest.json", manifest)
    save_json(bad / "manifest.sha256", {"sha256":sha256(bad / "manifest.json")})
    with pytest.raises(ValueError):
        ml.describe(bad)


def test_corrupt_data_rejected_and_source_identity_bound(tmp_path, experiment):
    c, t, sources, tok = experiment
    t.update(steps=3)
    run = tmp_path / "run"
    events = []
    interrupted = ml.train(run, *experiment, events.append, _interrupt(events, 1, "stop"))
    assert interrupted["status"] == "stopped"
    resume = ml.resolve_checkpoint(run)
    with pytest.raises(ValueError, match="версии"):
        ml.train(run, c, t, list(reversed(sources)), tok, resume=resume)
    with pytest.raises(ValueError, match="параметры"):
        ml.train(run, c, {**t, "seed":123}, sources, tok, resume=resume)
    (sources[0]["path"] / "train.bin").write_bytes(b"broken")
    with pytest.raises(ValueError, match="train.bin"):
        ml.train(run, *experiment, resume=resume)


def test_time_tokens_epochs_and_validation(tmp_path, experiment):
    c, t, sources, tok = experiment
    t.update(prompts=[], eval_interval=1, max_tokens=3 * 128 + 10)
    limited = ml.train(tmp_path / "tokens", *experiment)
    assert limited["tokens"] == 384 and limited["reason"] == "tokens"
    t.update(max_tokens=0, target_loss=100)
    target = ml.train(tmp_path / "target", *experiment)
    assert target["step"] == 1 and target["reason"] == "target_loss"
    tokens = sum(json.loads((s["path"] / "meta.json").read_text())["train"] for s in sources)
    t.update(target_loss=0, max_epochs=300 / tokens)
    epoch = ml.train(tmp_path / "epoch", *experiment)
    assert epoch["step"] == 2 and epoch["reason"] == "epochs"
    t.update(max_epochs=0, max_seconds=0.0000001)
    timed = ml.train(tmp_path / "timed", *experiment)
    assert timed["reason"] == "time" and Path(timed["checkpoint"]).is_dir()


def test_benchmark_measures_real_steps_and_removes_scratch(tmp_path, experiment):
    run = tmp_path / "bench"
    results = []
    metrics = ml.benchmark(run, *experiment, results.append)
    assert metrics["steps"] == 6 and metrics["warmup_steps"] == 2
    assert metrics["peak_vram_bytes"] is None and metrics["device"] == "cpu"
    assert metrics["tps"] == pytest.approx(128 * 1000 / metrics["step_ms"])
    assert metrics["save_seconds"] > 0 and metrics["data_ms"] > 0
    assert len([m for m in results if m["type"] == "metric"]) == 8
    assert not list(run.iterdir())


def test_injected_nan_oom_and_disk_failure(tmp_path, experiment, monkeypatch):
    c, t, sources, tok = experiment
    t.update(prompts=[], save_interval=1)
    run = tmp_path / "run"
    events = []
    ready = ml.train(run, *experiment, events.append, _interrupt(events, 1))
    point = Path(ready["checkpoint"])
    from forge.ml.model import Decoder
    forward = Decoder.forward
    with monkeypatch.context() as patch:
        patch.setattr(Decoder, "forward", lambda *a, **kw: forward(*a, **kw) * math.nan)
        with pytest.raises(ValueError, match="NaN"):
            ml.train(run, *experiment, resume=point)
    assert ml.resolve_checkpoint(run) == point

    def oom(_):
        raise torch.cuda.OutOfMemoryError("injected")

    with monkeypatch.context() as patch:
        patch.setattr(Trainer, "_step", oom)
        with pytest.raises(ValueError, match="видеопамяти"):
            ml.train(run, *experiment, resume=point)
    with monkeypatch.context() as patch:
        patch.setattr(shutil, "disk_usage", lambda path: type("Disk", (), {"free": 1})())
        with pytest.raises(ValueError, match="диске"):
            ml.train(run, *experiment, resume=point)
    with monkeypatch.context() as patch:
        patch.setattr(runtime.psutil, "virtual_memory", lambda: type("Ram", (), {"available": 1})())
        with pytest.raises(ValueError, match="ОЗУ"):
            ml.train(run, *experiment, resume=point)
    assert ml.resolve_checkpoint(run) == point


def test_probability_table_includes_selected_tokens_after_penalties():
    logits = torch.arange(24, 12, -1, dtype=torch.float32)
    probs = distribution(logits, list(range(10)), {**OPTIONS, "temperature": 0, "repetition_penalty": 10})
    codec = type("Codec", (), {"display_piece": str})
    rows = _top(logits, probs, codec)
    assert rows[0]["id"] == 10 and rows[0]["probability"] == 1
    assert rows[1]["id"] == 0 and rows[1]["raw_probability"] > rows[0]["raw_probability"]
    assert len({row["id"] for row in rows}) == 10


def test_distribution_and_schedules():
    logits = torch.tensor([1.0, 2.0, -1.0])
    for kw, support in (({"temperature":0}, 1), ({"top_k":2}, 2), ({"top_p":0.2}, 1), ({"min_p":1}, 1)):
        probs = distribution(logits, [], {**OPTIONS, **kw})
        assert probs.sum().item() == pytest.approx(1)
        assert torch.count_nonzero(probs).item() == support and probs.argmax().item() == 1
    t = dict(lr=0.1, warmup_steps=2, schedule="linear")
    assert [learning_rate(t, i, 5) for i in range(1, 6)] == pytest.approx([.05, .1, .1, .1*2/3, .1/3])


def test_automatic_batch_capacity_and_bounded_retry(tmp_path, experiment, monkeypatch):
    from forge.ml import training
    config, t, _, _ = experiment
    t.update(auto_batch=True, batch_size=16, prefetch=True)
    four = ml.estimate(config, {**t, "batch_size":4})
    with monkeypatch.context() as patch:
        patch.setattr(training, "memory_budget", lambda *_: (four["ram_bytes"], 0))
        result = ml.benchmark(tmp_path / "smaller", *experiment)
    assert result["batch_size"] == 4 and result["attempts"] == [4]
    assert result["requested_batch_size"] == 16
    with pytest.raises(ValueError, match="15%"):
        ml.benchmark(tmp_path / "low", *experiment, limits={"ram_gb":0.001})

    run = training._measure
    attempts = []

    def sometimes(root, config, values, *args):
        attempts.append(values["batch_size"])
        if len(attempts) < 3:
            raise torch.cuda.OutOfMemoryError("injected")
        return run(root, config, values, *args)

    monkeypatch.setattr(training, "_measure", sometimes)
    result = ml.benchmark(tmp_path / "retry", *experiment)
    assert result["batch_size"] == 4 and result["attempts"] == [16, 8, 4]
    attempts.clear()

    def never(root, config, values, *args):
        attempts.append(values["batch_size"])
        raise MemoryError()

    monkeypatch.setattr(training, "_measure", never)
    with pytest.raises(ValueError, match="памяти"):
        ml.benchmark(tmp_path / "limit", *experiment)
    assert attempts == [16, 8, 4, 2]


def test_changing_tokenizer_during_run_does_not_publish_bad_checkpoint(tmp_path, experiment):
    _, t, _, tok = experiment
    t.update(save_interval=1, prompts=[])
    run = tmp_path / "run"

    def change(event):
        if event.get("type") == "checkpoint" and event.get("step") == 1:
            # Whitespace keeps the JSON and vocabulary valid but changes the frozen fingerprint.
            with (tok / "tokenizer.json").open("ab") as f:
                f.write(b" ")

    with pytest.raises(ValueError, match="Токенизатор изменился"):
        ml.train(run, *experiment, emit=change)
    assert ml.describe(ml.resolve_checkpoint(run))["step"] == 1
    assert not list((run / "checkpoints").glob(".forge-part-*"))


def test_pause_inside_accumulation_rolls_back_rng_and_sampler(tmp_path, experiment, monkeypatch):
    _, settings, _, _ = experiment
    settings.update(steps=4, prefetch=True, accumulation=3, prompts=[])
    run = tmp_path / "run"
    original = Trainer._batch
    signal = "run"

    def pause_in_second_step(trainer):
        nonlocal signal
        batch = original(trainer)
        if trainer.step == 1:
            signal = "pause"
            trainer.last_poll = 0
        return batch

    with monkeypatch.context() as patch:
        patch.setattr(Trainer, "_batch", pause_in_second_step)
        paused = ml.train(run, *experiment, control=lambda: signal)
    assert paused["status"] == "paused" and paused["step"] == 1 and sum(paused["draws"]) == 6
    resumed = ml.train(run, *experiment, resume=ml.resolve_checkpoint(run))
    direct = ml.train(tmp_path / "direct", *experiment)
    assert resumed["positions"] == direct["positions"]
    assert sha256(Path(direct["checkpoint"]) / "model.safetensors") == sha256(
        Path(resumed["checkpoint"]) / "model.safetensors")


def test_cancel_before_any_sample_does_not_generate(tmp_path, experiment):
    events = []
    result = ml.train(tmp_path / "early", *experiment, events.append, lambda: "stop")
    assert result["step"] == 0 and result["status"] == "stopped"
    assert not any(e["type"] == "sample" for e in events)


def test_token_prefix_retains_partial_utf8_and_sampling_position(tmp_path, experiment):
    _, settings, _, _ = experiment
    settings.update(steps=2, prompts=[])
    model = ml.train(tmp_path / "run", *experiment)["checkpoint"]
    session = ml.Session(model, {"threads": 1, "seed": 277, "chat": False, "temperature": 0.95})
    full = session.generate("x", {"max_tokens": 6})
    assert full["output_tokens"] >= 2
    prefix = []
    for token in full["output_ids"]:
        opts = {"max_tokens": 1, "prefix_ids": prefix}
        result = session.generate("x", opts)
        assert result["prefix_tokens"] == len(prefix) and result["output_tokens"] == 1
        assert result["output_ids"] == [*prefix, token]
        assert result["probabilities"] == session.diagnose("x", opts)["probabilities"]
        prefix = result["output_ids"]
    assert result["text"] == full["text"]
    ids = session.codec.encode("🧪")
    assert len(ids) > 1 and session.codec.encode(session.codec.decode(ids[:1])) != ids[:1]
    report = session.diagnose("x", {"prefix_ids": ids[:1]})
    assert report["ids"][-1] == ids[0]
    for invalid in ([-1], [True], [session.codec.vocab_size], [session.codec.eos_id], [1] * 64):
        with pytest.raises(ValueError):
            session.generate("x", {"prefix_ids": invalid})


def test_sgd_can_resume_from_first_step_without_an_optimizer_update(tmp_path, experiment):
    _, settings, _, _ = experiment
    settings.update(steps=3, optimizer="sgd", prompts=[])
    run = tmp_path / "run"
    stopped = ml.train(run, *experiment, control=lambda: "stop")
    events = []
    paused = ml.train(run, *experiment, events.append, _interrupt(events, 1), resume=stopped["checkpoint"])
    resumed = ml.train(run, *experiment, resume=paused["checkpoint"])
    full = ml.train(tmp_path / "normal", *experiment)
    assert sha256(Path(resumed["checkpoint"]) / "model.safetensors") == sha256(
        Path(full["checkpoint"]) / "model.safetensors")


@pytest.mark.parametrize("change", ["modified", "extra", "hardlink", "unknown", "during_check"])
def test_retention_preserves_user_changes(tmp_path, experiment, monkeypatch, change):
    import os
    from forge.ml import checkpoints

    _, settings, _, _ = experiment
    settings.update(steps=4, prompts=[], eval_interval=0, save_interval=1, keep=5)
    run = tmp_path / "run"
    ml.train(run, *experiment)
    latest, fallback, ordinary, keep = [Path(row["path"]) for row in ml.list_checkpoints(run)]
    weights = keep / "model.safetensors"
    note = keep / "tokenizer" / "note.txt"
    if change == "modified":
        stamp = weights.stat().st_mtime_ns
        raw = weights.read_bytes()
        weights.write_bytes(raw[:-1] + bytes([raw[-1] ^ 1]))
        os.utime(weights, ns=(stamp, stamp))
    elif change == "extra":
        note.write_bytes(b"keep")
    elif change == "hardlink":
        os.link(weights, tmp_path / "linked")
    elif change == "unknown":
        meta = ml.describe(keep)
        del meta["manual"]
        _replace_state(keep, meta, TRAINER)
    else:
        verify = checkpoints.verify_files

        def verify_then_edit(folder, **kwargs):
            manifest = verify(folder, **kwargs)
            if Path(folder) == keep:
                note.write_bytes(b"keep")
            return manifest

        monkeypatch.setattr(checkpoints, "verify_files", verify_then_edit)
    before = {path: sha256(path) for path in keep.rglob("*") if path.is_file()}
    assert checkpoints.publish(run, latest, False, keep=2) == [ordinary.name]
    assert all(sha256(path) == digest for path, digest in before.items())
    if change in {"extra", "during_check"}:
        assert note.read_bytes() == b"keep"
    assert latest.is_dir() and fallback.is_dir() and not ordinary.exists()


def test_retention_checks_content_of_previous_version(tmp_path, experiment):
    _, t, _, _ = experiment
    t.update(steps=3, prompts=[], eval_interval=0, save_interval=1, keep=1)
    run = tmp_path / "run"

    def damage_previous(event):
        if event["type"] == "checkpoint" and event["step"] == 2:
            (Path(event["path"]) / TRAINER).write_bytes(b"broken")

    ml.train(run, *experiment, emit=damage_previous)
    current = ml.resolve_checkpoint(run)
    assert ml.describe(current)["step"] == 3
    assert any(row["step"] == 1 for row in ml.list_checkpoints(run))
    (current / TRAINER).write_bytes(b"broken too")
    assert ml.describe(ml.resolve_checkpoint(run))["step"] == 1


@pytest.mark.parametrize("corrupt", ["moments", "draws", "weight_decay"])
def test_resume_rejects_inconsistent_state_even_with_matching_hashes(tmp_path, experiment, corrupt):
    _, t, _, _ = experiment
    t.update(steps=3, prompts=[])
    run, events = tmp_path / "run", []
    ml.train(run, *experiment, events.append, _interrupt(events, 1))
    point = ml.resolve_checkpoint(run)
    manifest = ml.describe(point)
    state = read_trainer(point, manifest)
    if corrupt == "moments":
        layout, _, metadata = inspect_trainer_header(point / TRAINER, manifest)
        tensors = {k: v.clone() for k, v in load_file(point / TRAINER).items()}
        key = layout["optimizer"]["state"][0]["exp_avg"].key
        tensors[key].flatten()[0] = math.inf
        save_file(tensors, point / TRAINER, metadata=metadata)
    elif corrupt == "draws":
        state["draws"].append(0)
    else:
        state["optimizer"]["param_groups"][0]["weight_decay"] = 0.9
    if corrupt != "moments":
        save_trainer(point / TRAINER, state)
    manifest["files"][TRAINER] = sha256(point / TRAINER)
    save_json(point / "manifest.json", manifest)
    save_json(point / "manifest.sha256", {"sha256": sha256(point / "manifest.json")})
    with pytest.raises(ValueError, match="оптимизатор"):
        ml.train(run, *experiment, resume=point)


@pytest.mark.parametrize("raw", ['{"n":NaN}', '{"n":1e9999}', '{"n":0,"n":1}', '{"n":Infinity}'])
def test_metadata_rejects_nonfinite_and_duplicate_keys(tmp_path, raw):
    path = tmp_path / "meta.json"
    path.write_text(raw, encoding="utf-8")
    with pytest.raises(ValueError):
        read_json(path)


@pytest.mark.parametrize("prefetch,accumulation", [(False, 1), (True, 3)])
def test_scaler_overflow_retries_identical_data_and_dropout(tmp_path, experiment, prefetch, accumulation):
    _, t, _, _ = experiment
    t.update(steps=2, accumulation=accumulation, prefetch=prefetch, prompts=[], eval_interval=0)
    events = []
    runner = Trainer(tmp_path / "retry", *experiment, events.append, None, resume=None, base=None)
    runner.scaler = torch.amp.GradScaler("cpu", init_scale=16.0)
    first = True

    def inject_once(grad):
        nonlocal first
        if first:
            first = False
            return grad * math.inf
        return grad

    runner.params[0].register_hook(inject_once)
    retried = runner.loop()
    clean = Trainer(tmp_path / "clean", *experiment, None, None, resume=None, base=None)
    clean.scaler = torch.amp.GradScaler("cpu", init_scale=8.0)
    expected = clean.loop()
    assert runner.scaler.get_scale() == 8.0
    assert retried["draws"] == expected["draws"] and retried["positions"] == expected["positions"]
    assert [r["retries"] for r in events if r.get("type") == "metric"] == [1, 0]
    assert all(torch.equal(a, b) for a, b in zip(runner.params, clean.params))


def test_scaler_backoff_aborts_permanent_overflow_without_updates(tmp_path, experiment):
    _, t, _, _ = experiment
    t.update(steps=2, accumulation=1, prompts=[])
    runner = Trainer(tmp_path / "retry", *experiment, None, None, resume=None, base=None)
    runner.scaler = torch.amp.GradScaler("cpu", init_scale=65536.0)
    runner.params[0].register_hook(lambda grad: grad * math.inf)
    with pytest.raises(ValueError, match="после снижения масштаба"):
        runner.loop()
    assert runner.step == sum(runner.data.positions) == 0
    assert not runner.optimizer.state and not ml.list_checkpoints(runner.run)


def test_diagnostic_preserves_probabilities_across_long_input(tmp_path, experiment):
    c, t, _, _ = experiment
    c["context"] = 128
    t.update(steps=2, prompts=[])
    point = ml.train(tmp_path / "run", *experiment)["checkpoint"]
    session = ml.Session(point, {"threads": 1, "chat": False, "max_tokens": 1})
    ids = session.codec.encode("x" * 73)
    opts = {"prefix_ids": ids}
    answer = session.generate("x", opts)
    diag = session.diagnose("x", opts)
    assert diag["input_tokens"] == answer["input_tokens"] > 64
    assert diag["hidden_tokens"] == diag["input_tokens"] - 64
    assert len(diag["pieces"]) == 64
    assert diag["probabilities"] == answer["probabilities"]
