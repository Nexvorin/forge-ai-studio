"""Offline data path for configurable denoisers. No external weights or images."""
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from PIL import Image

from forge import imaging, queue
from forge.imaging import index, stream
from forge.imaging.settings import BAD_DATA
from forge.store import Store
from forge.worker import run_job


def submit(store, **params):
    job = queue.submit(store, dict(kind="imaging_import", name="Corpus", params=params), {}, None)
    owned = queue.Dispatcher(store).claim({}, None)
    assert job["id"] == owned["id"]
    run_job(store, job["id"], owned["attempt"])
    return store.job(job["id"])


def import_images(store, **params):
    job = submit(store, **params)
    assert job["status"] == "completed", job.get("error")
    return store.item(job["result"]["item_id"])


def make_images(folder, count):
    folder.mkdir()
    for i in range(count):
        color = (i // 256, i % 256, 200)
        file = folder / f"{i:04d}.png"
        size = (24, 16) if i % 2 else (12, 16)
        Image.new("RGB", size, color).save(file)
        file.with_suffix(".txt").write_text(f"sample {i}", encoding="utf-8")


@pytest.fixture()
def ctx(tmp_path):
    return SimpleNamespace(store=Store(tmp_path / "i").initialize(), control=lambda: None, emit=None)


def test_large_index_stream_batch_and_tamper(ctx, tmp_path):
    source = tmp_path / "x"
    make_images(source, 521)
    # Include an overlapping source path, then a different file with duplicate pixels.
    (source / "copy.png").write_bytes((source / "0004.png").read_bytes())
    item = import_images(ctx.store, source="files", paths=[str(source), str(source / "0010.png")], sidecars=True)
    key, root = item["id"], Path(item["path"])
    assert item["meta"]["count"] == 521 and item["meta"]["duplicates"] == 1
    assert item["meta"]["indexed"] and (root / "frames.sqlite").is_file()
    assert not (root / ".sources.sqlite").exists()
    assert str(source).encode() not in (root / "frames.sqlite").read_bytes()
    first = imaging.action(ctx, "imaging_dataset", dict(id=key))
    assert len(first["rows"]) == 54 and first["total"] == 521
    subset = imaging.action(ctx, "imaging_dataset", dict(id=key, offset=255, limit=12, group="12×16"))
    assert [row["index"] for row in subset["rows"]] == [510, 512, 514, 516, 518, 520]
    assert subset["total"] == 261 and subset["groups"]["24×16"] == 260
    with pytest.raises(ValueError):
        imaging.action(ctx, "imaging_dataset", dict(id=key, offset=-1, limit=10000))
    with pytest.raises(ValueError):
        imaging.action(ctx, "imaging_dataset", dict(id=key, group="invalid"))
    cfg = dict(architecture="test", width=16, height=16)
    with stream.build_stream(ctx, {"dataset": key}, cfg) as samples:
        assert len(samples.train_indices) == 469 and len(samples.validation_indices) == 52
        assert not set(samples.validation_indices).intersection(samples.train_indices)
        assert not samples.cache
        tensors, captions = samples.batch(torch.tensor([520, 3, 520]))
        assert tensors.shape == (3, 3, 16, 16)
        assert tensors.dtype == torch.float32 and tensors.device.type == "cpu"
        assert -1 <= float(tensors.min()) <= float(tensors.max()) <= 1
        assert len(samples.cache) == 2 and torch.equal(tensors[0], tensors[-1])
        assert captions == ["sample 520", "sample 3", "sample 520"]
    assert samples.closed and not samples.cache
    with pytest.raises(ValueError):
        samples.batch([0])
    # Pixels must match the imported digest even after a valid index was read.
    frame = root / index.frame_name(512)
    Image.new("RGB", (12,16), "white").save(frame)
    with stream.build_stream(ctx, {"dataset": key}, cfg) as opened:
        with pytest.raises(ValueError, match=BAD_DATA):
            opened.batch([512])
    with (root / "frames.sqlite").open("ab") as f:
        f.write(b"x")
    with pytest.raises(ValueError, match=BAD_DATA):
        stream.build_stream(ctx, {"dataset": key}, cfg)


def test_no_caption_limit_and_batch_edit_across_pages(ctx, tmp_path, monkeypatch):
    folder = tmp_path / "src"
    make_images(folder, 28)
    failed = submit(ctx.store, source="files", paths=[str(folder)], max_images=27)
    assert failed["status"] == "failed"
    monkeypatch.setattr(index, "INLINE_ROWS", 4)
    item = import_images(ctx.store, source="files", paths=[str(folder)], max_images=28)
    assert not item["meta"]["captioned"]
    with stream.build_stream(ctx, {"dataset": item["id"]}, dict(architecture="test", width=32, height=16)) as ds:
        assert ds.prompt == "" and ds.batch([1, 23])[1] == ["", ""]
        saved_split = list(ds.validation_indices)
    second = import_images(ctx.store, source="edit", dataset=item["id"],
                           changes=[dict(index=24, caption="new caption")],
                           groups=[dict(group="12×16", caption="group", tags=["portrait"]),
                                   dict(group="", tags=["color"])])
    with index.catalog(ctx.store, second["id"]) as ds:
        assert ds[0]["caption"] == "group" and ds[2]["tags"] == ["portrait","color"]
        assert ds[3]["caption"] == "" and ds[3]["tags"] == ["color"]
        assert ds[24]["caption"] == "new caption" and ds[26]["caption"] == "group"
    with stream.build_stream(ctx, {"dataset": second["id"]}, dict(architecture="test", width=32, height=16)) as ds:
        assert list(ds.validation_indices) == saved_split
    with index.catalog(ctx.store, item["id"]) as ds:
        assert ds[24]["caption"] == ""
