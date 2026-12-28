"""Legacy and typed trainer records, using small local CPU-only fixtures."""
import io
import json
import math
import struct
import zipfile

import pytest
import torch

from forge.ml.legacy_state import read_legacy
from forge.ml.model import Decoder, load_myai_state
from forge.ml.storage import MYAI, _validate_myai
from forge.ml.trainer_state import TensorSpec, _decode, _encode


def test_numeric_tree_keeps_ids_precision_and_tuple_types():
    source = {"best_loss": math.inf, "sampler": {"state": 2**128 - 1},
              "optimizer": {3: (0.9, math.nextafter(0.9, 0)), "3": [False, True, None, -0.0, 5e-324]}}
    raw = _encode(source, pytest.fail)
    assert "Infinity" not in raw and "NaN" not in raw and json.loads(raw)[0] == "dict"
    state = _decode(raw, {})
    assert state == source and len(state["optimizer"]) == 2
    assert type(state["optimizer"][3]) is tuple and type(state["optimizer"]["3"]) is list
    assert math.copysign(1, state["optimizer"]["3"][3]) < 0


@pytest.mark.parametrize("value", [math.nan, math.inf, -math.inf, 2**128, -(2**127) - 1,
                                    {True: 1}, {-1: 0}, "x" * 2048])
def test_numeric_tree_refuses_unrepresentable_values(value):
    with pytest.raises(ValueError):
        _encode({"value": value}, pytest.fail)


@pytest.mark.parametrize("raw", [
    '["dict",[["x",0],["x",1]]]', '["dict",[[true,1]]]', '["dict",[[1,2],[1,3]]]',
    '["dict",[["weight",["unevaluated"]]]]', '["tensor","t0"]', '["tuple",null]',
    '{"x":null}', '["unknown","x"]', 'Infinity', '1e9999',
])
def test_typed_tree_does_not_infer_arbitrary_types(raw):
    with pytest.raises(ValueError):
        _decode(raw, {})


def _records(data):
    raw = io.BytesIO()
    torch.save(data, raw, pickle_protocol=2)
    with zipfile.ZipFile(raw) as source:
        return {entry.filename: source.read(entry) for entry in source.infolist()}


def _save(path, records, compression=zipfile.ZIP_STORED):
    with zipfile.ZipFile(path, "w", compression=compression) as dest:
        for name, value in records.items():
            dest.writestr(name, value)


@pytest.mark.parametrize("change", ["endian", "version", "format", "alignment", "foreign", "path", "trailing",
                                    "orphan", "truncated", "protocol", "length", "compressed", "cd", "marker",
                                    "no_data", "overlap", "flags", "central_count", "bad_local_name", "name"])
def test_malformed_records_are_rejected_before_tensor_creation(tmp_path, monkeypatch, change):
    path = tmp_path / "legacy.pt"
    entries = _records({"weight": torch.arange(20, dtype=torch.float32).reshape(4, 5)})
    data = entries["archive/data.pkl"]
    if change == "endian":
        entries["archive/byteorder"] = b"big"
    elif change == "version":
        entries["archive/version"] = b"4\n"
    elif change == "format":
        entries["archive/.format_version"] = b"2"
    elif change == "alignment":
        entries["archive/.storage_alignment"] = b"17"
    elif change == "foreign":
        entries["archive/text"] = b"plain"
    elif change == "path":
        entries["../data/0"] = entries.pop("archive/data/0")
    elif change == "trailing":
        entries["archive/data.pkl"] = data + b"extra"
    elif change == "orphan":
        entries["archive/data/1"] = b"x"
    elif change == "truncated":
        entries["archive/data/0"] = entries["archive/data/0"][:-1]
    elif change == "protocol":
        entries["archive/data.pkl"] = b"\x80\x05" + data[2:]
    elif change == "length":
        entries["archive/data.pkl"] = b"\x80\x02X" + b"\xff" * 4
    elif change == "marker":
        entries["archive/data.pkl"] = data.replace(b"FloatStorage", b"OtherStorage")
    elif change == "no_data":
        del entries["archive/data/0"]
    elif change == "name":
        entries["archive/data/00"] = entries.pop("archive/data/0")
    _save(path, entries, zipfile.ZIP_DEFLATED if change == "compressed" else zipfile.ZIP_STORED)
    raw = bytearray(path.read_bytes())
    if change == "cd":
        struct.pack_into("<I", raw, len(raw) - 10, 0x7FFFFFFF)
    elif change == "overlap":
        struct.pack_into("<I", raw, raw.index(b"PK\x01\x02") + 42, 1)
    elif change == "flags":
        struct.pack_into("<H", raw, 6, 1)
    elif change == "central_count":
        struct.pack_into("<HH", raw, len(raw) - 14, 1, 1)
    elif change == "bad_local_name":
        raw[30] = ord("x")
    path.write_bytes(raw)
    monkeypatch.setattr(torch, "frombuffer", lambda *a, **k: pytest.fail("unexpected materialization"))
    with pytest.raises(ValueError):
        read_legacy(path, 1 << 20, lambda _: None)


@pytest.mark.parametrize("kind", ["shared", "strided", "view", "integer", "unsupported", "recursive", "rank"])
def test_reject_unsupported_data_shapes(tmp_path, kind):
    path = tmp_path / "legacy.pt"
    weights = torch.randn(4, 3)
    if kind == "shared":
        data = {"x": weights, "y": weights}
    elif kind == "strided":
        data = {"x": weights.T}
    elif kind == "view":
        data = {"x": weights[1:]}
    elif kind == "integer":
        data = {"x": weights.long()}
    elif kind == "unsupported":
        data = {"x": weights, "y": complex(1, 0)}
    elif kind == "rank":
        data = {"x": weights.reshape(2, 2, 3)}
    else:
        data = {"x": weights}
        data["loop"] = data
    torch.save(data, path)
    with pytest.raises(ValueError):
        read_legacy(path, 1 << 20, lambda _: None)


def test_archive_limit_and_corrupt_payload(tmp_path):
    path = tmp_path / "legacy.pt"
    entries = _records({"w": torch.arange(20, dtype=torch.float32)})
    _save(path, entries)
    with pytest.raises(ValueError):
        read_legacy(path, path.stat().st_size - 1, pytest.fail)
    raw = bytearray(path.read_bytes())
    raw[raw.index(entries["archive/data/0"])] ^= 1
    path.write_bytes(raw)
    with pytest.raises(ValueError):
        read_legacy(path, 1 << 20, lambda _: None)


def _myai_layout(net):
    src = net.state_dict()
    weights = {k: src[k] for k in ("embed.weight", "position")}
    for i in range(12):
        prefix = f"layers.{i}."
        weights[prefix + "qkv.weight"] = torch.cat([src[prefix + key + ".weight"] for key in ("q", "k", "v")])
        for old, new in (("norm", "norm1"), ("ff.0", "norm2")):
            for suffix in (".weight", ".bias"):
                weights[prefix + old + suffix] = src[prefix + new + suffix]
        for old, new in (("out", "out"), ("ff.1", "up"), ("ff.3", "down")):
            weights[prefix + old + ".weight"] = src[prefix + new + ".weight"]
    for suffix in (".weight", ".bias"):
        weights["layers.12" + suffix] = src["norm" + suffix]
    return weights


def test_myai_original_shapes_on_meta_device():
    with torch.device("meta"):
        src = _myai_layout(Decoder(MYAI))
    assert len(src) == 100 and sum(w.numel() for w in src.values()) == 69_827_840
    state = {"net": {k: TensorSpec(k, "F16", tuple(w.shape)) for k, w in src.items()},
             "step": 248, "chat": 1.15, "wiki": 2.71}
    _validate_myai(state)
    state["net"]["layers.0.qkv.weight"] = TensorSpec("1", "F16", (640, 1920))
    with pytest.raises(ValueError):
        _validate_myai(state)


def test_myai_small_packed_qkv_parity_without_external_snapshot(tmp_path, monkeypatch):
    for k, v in dict(vocab_size=128, context=16, width=8, ffn=16, heads=2, kv_heads=2).items():
        monkeypatch.setitem(MYAI, k, v)
    reference = Decoder(MYAI).eval()
    src = _myai_layout(reference)
    path = tmp_path / "best.pt"
    torch.save({"net": src, "step": 4, "chat": 1.24, "wiki": 1.68}, path)
    monkeypatch.setattr(torch, "load", lambda *a, **k: pytest.fail("unexpected unpickler"))
    state = read_legacy(path, 1 << 20, _validate_myai, maximum=256)
    copy = Decoder(MYAI).eval()
    load_myai_state(copy, state["net"])
    ids = torch.arange(12)[None, :]
    with torch.inference_mode():
        assert torch.equal(reference(ids), copy(ids))
    assert state["step"] == 4 and state["chat"] == 1.24 and state["wiki"] == 1.68
