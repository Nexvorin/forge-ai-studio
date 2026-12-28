"""All inputs including BLIP weights are synthetic, local and small enough for a CPU."""
from pathlib import Path
import json
import shutil
import socket
from types import SimpleNamespace

from PIL import Image
import pytest

from forge import queue
from forge.data.common import Interrupted
from forge.imaging.captions import MEAN, STD, _decode, iter_captions, validate_caption
from forge.imaging.index import catalog
from forge.store import Store
from forge.worker import run_job


VOCAB = "[PAD] [CLS] [UNK] [SEP] [MASK] [x] [DEC] [ENC] red blue square green circle dog cat white".split()


def write_tiny_blip(folder):
    """Fit a real vision encoder and autoregressive decoder only to two solid squares."""
    import torch
    from transformers.models.blip.configuration_blip import BlipConfig, BlipVisionConfig, BlipTextConfig
    from transformers.models.blip.modeling_blip import BlipForConditionalGeneration

    torch.set_num_threads(1)
    torch.manual_seed(42)
    vision = BlipVisionConfig(hidden_size=32, intermediate_size=64, image_size=32, patch_size=8,
                              num_hidden_layers=1, num_attention_heads=4, initializer_range=.02)
    language = BlipTextConfig(hidden_size=32, intermediate_size=64, num_hidden_layers=1, num_attention_heads=4,
                              vocab_size=len(VOCAB), max_position_embeddings=48, bos_token_id=6,
                              sep_token_id=3, pad_token_id=0, eos_token_id=3)
    model = BlipForConditionalGeneration(BlipConfig(vision_config=vision, text_config=language)).train()
    colors = torch.tensor([[1., 0., 0.], [0., 0., 1.]]).view(2, 3, 1, 1).expand(2, 3, 32, 32)
    pixels = ((colors-torch.tensor(MEAN)[:, None, None])/torch.tensor(STD)[:, None, None]).contiguous()
    ids = torch.tensor([[6, 8, 10, 3], [6, 9, 10, 3]])
    optim = torch.optim.AdamW(model.parameters(), lr=.004)
    for step in range(81):
        optim.zero_grad()
        loss = model(pixel_values=pixels, input_ids=ids, labels=ids).loss
        loss.backward()
        optim.step()
        if step % 10 == 0 and torch.equal(model.generate(pixel_values=pixels, max_new_tokens=5), ids):
            break
    else:
        raise AssertionError("Synthetic training did not reach both captions.")
    model.save_pretrained(folder)
    (folder / "vocab.txt").write_text("\n".join(VOCAB), encoding="utf-8")
    return folder


@pytest.fixture(scope="module")
def original(tmp_path_factory):
    return write_tiny_blip(tmp_path_factory.mktemp("blip"))


@pytest.fixture
def store(tmp_path):
    return Store(tmp_path / "data").initialize()


def execute(store, expected="completed", **params):
    req = dict(kind="imaging_import", name="BLIP", params=params)
    job = queue.submit(store, req, {}, None)
    claim = queue.Dispatcher(store).claim({}, None)
    assert claim["id"] == job["id"]
    run_job(store, claim["id"], claim["attempt"])
    record = store.job(job["id"])
    assert record["status"] == expected, record["error"]
    return record


def imported(store, **params):
    return execute(store, **params)["result"]["item_id"]


@pytest.fixture
def dataset(store, tmp_path):
    files = tmp_path / "colors"
    files.mkdir()
    for name in ("red", "blue"):
        Image.new("RGB", (42, 42), name).save(files / (name+".png"))
    (files / "red.txt").write_text("hand-written caption", encoding="utf-8")
    return imported(store, source="files", paths=[str(files)], sidecars=True, max_images=4)


@pytest.fixture
def params(dataset, original, tmp_path):
    model = shutil.copytree(original, tmp_path / "protected-local")
    return dict(source="caption", dataset=dataset, path=str(model), only_empty=True, max_tokens=8, threads=1)


def inspect(store, key):
    with catalog(store, key) as data:
        return {row["name"]: row for row in data}


def test_conditional_offline_copy_and_manual_correction(store, dataset, params, monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("No external connection is allowed")

    monkeypatch.setattr(socket.socket, "connect", forbidden)
    initial = inspect(store, dataset)
    first = imported(store, **params)
    rows = inspect(store, first)
    assert rows["red.png"]["caption"] == "hand-written caption"
    assert rows["blue.png"]["caption"] == "blue square"
    assert inspect(store, dataset) == initial
    tagged = imported(store, source="edit", dataset=first, changes=[
        dict(index=rows["red.png"]["index"], tags=["original tag"])])
    all_photos = imported(store, **(params | dict(dataset=tagged, only_empty=False)))
    rows = inspect(store, all_photos)
    assert rows["red.png"]["caption"] == "red square"
    assert rows["blue.png"]["caption"] == "blue square"
    assert rows["red.png"]["tags"] == ["original tag"]
    assert store.item(all_photos)["meta"]["parent"] == tagged
    assert all(row["digest"] == initial[name]["digest"] for name, row in rows.items())
    corrected = imported(store, source="edit", dataset=all_photos, changes=[
        dict(index=rows["red.png"]["index"], caption="красный квадрат")])
    assert inspect(store, corrected)["red.png"]["caption"] == "красный квадрат"
    assert inspect(store, all_photos) == rows
    failure = execute(store, expected="failed", **(params | dict(dataset=corrected)))
    assert not failure["result"].get("item_id")


def context(store, control=lambda: None, ram=0):
    return SimpleNamespace(store=store, control=control, stage=lambda label: None, limits={"ram_gb": ram})


def pairs():
    return [({"caption": ""}, Image.new("RGB", (38, 38), "red"))]


def test_tokenizer_wordpiece_and_generation_bound(store, params):
    path = Path(params["path"])
    vocab = {token: i for i, token in enumerate(VOCAB)}
    settings = dict(model=dict(type="WordPiece", vocab=vocab))
    (path / "vocab.txt").unlink()
    (path / "tokenizer.json").write_text(json.dumps(settings))
    result = list(iter_captions(context(store), params | dict(max_tokens=1), pairs()))
    assert result[0][2] == "red"
    assert _decode([0, 1, 2, 3], ["[DEC]", "sun", "##set", "."]) == "sunset."
    settings["model"]["type"] = "BPE"
    (path / "tokenizer.json").write_text(json.dumps(settings))
    with pytest.raises(ValueError):
        validate_caption(store, params)


@pytest.mark.parametrize("change", [{"only_empty": 0}, {"max_tokens": 0}, {"max_tokens": 48},
                                   {"threads": 10}, {"threads": True}, {"remote_code": True}])
def test_configuration_bounds(store, params, change):
    with pytest.raises(ValueError):
        validate_caption(store, params | change)


@pytest.mark.parametrize("field,bad", [("auto_map", {"Class": "module"}), ("architectures", ["BlipModel"]),
                                      ("patch_size", 0), ("num_hidden_layers", 100), ("hidden_size", 65999),
                                      ("vocab_size", 999999), ("bos_token_id", 9)])
def test_reject_unsafe_configuration(store, params, field, bad):
    path = Path(params["path"]) / "config.json"
    cfg = json.loads(path.read_text())
    block = cfg if field in ("auto_map", "architectures") else (
        cfg["text_config"] if field in ("bos_token_id", "vocab_size") else cfg["vision_config"])
    block[field] = bad
    path.write_text(json.dumps(cfg))
    with pytest.raises(ValueError):
        validate_caption(store, params)


def test_no_pickle_and_invalid_header(store, params):
    folder = Path(params["path"])
    weights = folder / "model.safetensors"
    weights.rename(folder / "pytorch_model.bin")
    with pytest.raises(ValueError):
        validate_caption(store, params)
    weights.write_bytes((10**15).to_bytes(8, "little"))
    with pytest.raises(ValueError):
        validate_caption(store, params)


@pytest.mark.parametrize("fault", ["shape", "nan", "unexpected"])
def test_verify_tensor_values(store, params, fault):
    import torch
    from safetensors.torch import load_file, save

    weights = Path(params["path"]) / "model.safetensors"
    state = load_file(str(weights))
    key = next(iter(state))
    if fault == "shape":
        state[key] = torch.zeros(7)
    elif fault == "unexpected":
        state["rogue.layer"] = torch.zeros(7)
    else:
        state[key] = torch.full_like(state[key], float("nan"))
    raw = save(state)
    del state
    weights.write_bytes(raw)
    with pytest.raises(ValueError):
        list(iter_captions(context(store), params, pairs()))


def test_preflight_memory_and_stop(store, params):
    with pytest.raises(ValueError, match="памяти"):
        list(iter_captions(context(store, ram=.1), params, pairs()))
    with pytest.raises(Interrupted):
        list(iter_captions(context(store, control=lambda: "stop"), params, pairs()))
