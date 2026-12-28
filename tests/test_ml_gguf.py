"""Additional offline integration tests. These use only a public tokenizer and CPU models."""
import os
from pathlib import Path

import pytest
import torch

from forge import data, ml
from forge.data.common import Interrupted, sha256
from forge.gguf import read_header
from forge.ml.config import architecture
from forge.ml.gguf_export import TYPES
from forge.ml.install_gguf import converter
from forge.ml.model import Decoder
from forge.ml.storage import write_bundle


pytestmark = pytest.mark.skipif(not os.environ.get("FORGE_QWEN_TOKENIZER"),
                                reason="Нужны локальный tokenizer.json Qwen, конвертер и llama.cpp на CPU")


@pytest.fixture(scope="module")
def codec():
    source = Path(os.environ["FORGE_QWEN_TOKENIZER"])
    tok = data.load_tokenizer(source)
    assert tok.fingerprint == "c0382117ea329cdf097041132f6d735924b697924d6f6fc3945713e96ce87539"
    assert (tok.text_eos_id, tok.im_start_id, tok.eos_id, tok.bos_id) == (151643, 151644, 151645, None)
    return source, tok


def _base(folder, codec, family):
    source, tok = codec
    torch.manual_seed(419)
    config = architecture(dict(family=family, vocab_size=tok.vocab_size, width=64, heads=4, kv_heads=2,
                               context=128, layers=1, ffn=128, rope_theta=1e6))
    write_bundle(folder, Decoder(config), source, {}, step=0, tokens=0, metrics={}, tokenizer_hash=tok.fingerprint)


@pytest.mark.parametrize("family,precision", [("llama", "fp32"), ("llama", "fp16"), ("qwen2", "int8"),
                                               ("qwen3", "int4")])
def test_llama_cpp_cpu_conversion_and_readback(tmp_path, family, precision, codec):
    assert all(path.is_file() for path in converter())
    base, out = tmp_path / "base", tmp_path / "out"
    _base(base, codec, family)
    digest = sha256(base / "model.safetensors")
    events = []
    result = ml.export_model(base, out, format="gguf", precision=precision, emit=events.append)
    assert result["verified"] and result["verifier"] == "llama-server CPU"
    assert result["probes"] == 3 and result["logprob_max_abs_error"] <= result["tolerance"]
    assert result["argmax_matches"] >= 1
    file = out / result["file"]
    assert list(out.iterdir()) == [file]
    assert sha256(file) == result["files"][file.name]
    header = read_header(file)
    assert header["config"]["architecture"] == family
    assert set(header["matrix_types"]) == {str(TYPES[precision][1])}
    assert sha256(base / "model.safetensors") == digest
    assert any("llama.cpp" in e["stage"] for e in events)
    print(f"{family} {precision} {header['bytes']} B, max logp error {result['logprob_max_abs_error']:.6g}, "
          f"argmax {result['argmax_matches']}/{result['probes']}")


def test_cancel_gguf_does_not_publish_intermediate_artifacts(tmp_path, codec):
    base, out = tmp_path / "base", tmp_path / "out"
    _base(base, codec, "qwen2")
    running = False
    checks = 0

    def capture(event):
        nonlocal running
        if event.get("done") == 2:
            running = True

    def control():
        nonlocal checks
        checks += int(running)
        return "stop" if checks > 1 else "run"

    with pytest.raises(Interrupted):
        ml.export_model(base, out, format="gguf", precision="int4", emit=capture, control=control)
    assert not out.exists() and not list(tmp_path.glob(".forge-part-*"))
