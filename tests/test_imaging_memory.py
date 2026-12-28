"""Only virtual counts in the extreme preflight. Real training stays tiny and CPU-only."""
from array import array
import random
from types import SimpleNamespace

import pytest

from forge import imaging, queue
from forge.imaging import designer, engine, settings
from forge.progress import Progress
from forge.reports import history
from test_imaging import claim, lab, task


def test_large_index_and_batch_are_only_arithmetic_before_resource_check(lab, monkeypatch):
    maximum = settings.MAX_RECORDS
    dataset = "1" * 32

    def virtual(key, kind):
        assert key == dataset and kind == settings.DATA
        return dict(meta=dict(count=maximum, captioned=maximum))

    def unexpected(*args, **kwargs):
        pytest.fail("Neither tensors, index arrays nor data readers belong in the memory preflight")

    monkeypatch.setattr(lab, "item", virtual)
    monkeypatch.setattr(engine, "array", unexpected)
    monkeypatch.setattr(engine, "build_stream", unexpected)
    monkeypatch.setattr(engine.bundle, "new_model", unexpected)
    limits = dict(ram_gb=1, vram_gb=1, disk_gb=0)
    monkeypatch.setattr(lab, "settings", lambda: limits)
    hw = dict(ram={"free": 1 << 30}, gpus=[])
    studio = SimpleNamespace(store=lab, monitor=SimpleNamespace(current=hw))
    params = dict(dataset=dataset, validation_percent=50, validation_examples=maximum, batch_size=1,
                  architecture=designer.DIT, width=16, height=16, hidden=16, steps=1)
    estimate = lambda p: imaging.action(studio, "imaging_estimate", params | p)
    first = estimate({})
    assert first["index_bytes"] == 12 * maximum
    assert first["ram_bytes"] > 23 << 30
    assert first == estimate({"validation_examples": 1, "validation_percent": 0})
    assert first == estimate({"batch_size": maximum, "automatic": True})
    assert estimate({"batch_size": maximum})["input_batch_bytes"] == first["input_batch_bytes"] * maximum
    gpu = estimate({"device": "cuda:0"})
    assert gpu["index_bytes"] == first["index_bytes"] and gpu["vram_bytes"] > 0
    assert gpu["vram_bytes"] == estimate(dict(device="cuda:0", validation_examples=1))["vram_bytes"]
    ctx = SimpleNamespace(store=lab, limits=limits, stage=lambda *_: None)
    with pytest.raises(ValueError, match="памяти"):
        engine.train(ctx, settings.validate_train(lab, params))


def test_large_order_matches_python_shuffle_across_epochs_and_after_interruption():
    length, seed = 65_551, 27
    train = array("I", range(length))
    calls = []

    def monitor():
        calls.append(True)
        if len(calls) == 2:
            raise engine._StepCancelled

    # Pause inside Fisher-Yates. Retrying must refill the whole buffer.
    choose = engine._batch_order(train, seed, monitor)
    with pytest.raises(engine._StepCancelled):
        choose(0, 7)
    reference = []
    for epoch in range(2):
        chunk = list(range(length))
        random.Random(seed+epoch).shuffle(chunk)
        reference.extend(chunk)
    values = choose(0, length+9)
    assert values.typecode == "I" and values.itemsize == 4
    assert list(values) == reference[:length+9]
    assert list(choose(2*length-10, 10)) == reference[-10:]
    assert train[0] == 0 and train[-1] == length-1 and len(calls) >= 6


@pytest.mark.parametrize("when", ("decoding", "validation"))
def test_resume_inside_batch_or_last_validation_is_exact(lab, monkeypatch, when):
    data = task(lab, "import", source="demo")
    params = dict(dataset=data["id"], width=16, height=16, hidden=64, steps=2, threads=1,
                  validation_percent=50, validation_examples=settings.MAX_RECORDS,
                  preview_every=2, sample_steps=2, seed=13, batch_size=10)
    expected = task(lab, "train", **params)
    last = history(lab, expected["meta"]["job_id"])["metrics"][-1]
    job = claim(lab, "train", **params)
    ctx = Progress(lab, job)
    status = "run"
    ctx.control = lambda: status
    build, loss = engine.build_stream, engine._loss
    accessed = []

    def guarded_stream(*args):
        stream = build(*args)
        held_out = stream.validation_indices

        class Lazy:
            def __len__(self):
                return len(held_out)

            def __getitem__(self, _):
                pytest.fail("The validation index must not be copied or sliced")

            def __iter__(self):
                for i in held_out:
                    assert len(accessed) < 2
                    accessed.append(i)
                    yield i

        stream.validation_indices = Lazy()
        original = stream.batch

        def batch(indices):
            nonlocal status
            if len(indices) == 10 and ctx.last_metric.get("step") == 1 and when == "decoding":
                status = "pause"
            return original(indices)
        stream.batch = batch
        return stream

    def measure(*args, **kwargs):
        nonlocal status
        if not kwargs.get("training", True):
            assert len(args[4]) == 1
            if when == "validation":
                status = "pause"
        return loss(*args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(engine, "build_stream", guarded_stream)
        patch.setattr(engine, "_loss", measure)
        result = imaging.run(ctx)
    assert result["status"] == "paused"
    assert result["step"] == (2 if when == "validation" else 1)
    assert result["validation_seen"] == (1 if when == "validation" else 0)
    assert ctx.last_metric["val_loss"] is None
    assert len(accessed) == (2 if when == "validation" else 0)
    queue.finish(lab, job, "paused", result)
    queue.control(lab, job["id"], "resume", {}, None)
    resumed = queue.Dispatcher(lab).claim({}, None)
    final = imaging.run(Progress(lab, resumed))
    queue.finish(lab, resumed, final["status"], final)
    assert final["sha256"] == expected["meta"]["sha256"]
    assert final["validation_seen"] == final["validation"] == data["meta"]["count"] // 2
    metrics = history(lab, job["id"])["metrics"]
    assert [row["step"] for row in metrics] == [1, 2]
    assert metrics[-1]["val_loss"] == last["val_loss"]
    assert metrics[-1]["validation_seen"] == last["validation_seen"]
