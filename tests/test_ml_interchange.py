"""Numerical parity against installed Transformers classes, including one optional pretrained model."""
import json
import os
import shutil
from pathlib import Path

import pytest
import torch
import transformers

from forge import data, ml
from forge.data.common import save_json, sha256
from forge.ml.interchange import CLASSES
from forge.ml.storage import load_bundle


@pytest.fixture()
def tokenizer(tmp_path):
    text = tmp_path / "corpus.txt"
    text.write_text("Once upon a time, a small engine learned to read.\n" * 20, "utf8")
    ds = tmp_path / "dataset"
    data.prepare([text], ds, {"val_pct": 0, "test_pct": 0})
    output = tmp_path / "tokenizer"
    data.train_tokenizer(ds, output, {"algorithm": "byte_bpe", "vocab_size": 320})
    return output


def _source(root, tokenizer, family):
    torch.manual_seed(87)
    codec = data.load_tokenizer(tokenizer)
    cls = getattr(transformers, CLASSES[family])
    extra = {"sliding_window": 7} if family == "mistral" else {}
    params = dict(vocab_size=codec.vocab_size + 4, hidden_size=32, num_hidden_layers=2,
                  intermediate_size=68, num_attention_heads=4, num_key_value_heads=2,
                  max_position_embeddings=64, bos_token_id=1, eos_token_id=2, pad_token_id=0,
                  tie_word_embeddings=family in ("gemma", "qwen3"), rms_norm_eps=1e-6)
    if family in ("gemma", "qwen3"):
        extra["head_dim"] = 12
    reference = cls(cls.config_class(**params, **extra)).eval()
    reference.save_pretrained(root, max_shard_size="32KB" if family == "mistral" else "20MB")
    shutil.copyfile(tokenizer / "tokenizer.json", root / "tokenizer.json")
    return reference


@pytest.mark.parametrize("family", list(CLASSES))
def test_family_parity_generation_and_training(tmp_path, tokenizer, family):
    src = tmp_path / "hf"
    reference = _source(src, tokenizer, family)
    if family == "mistral":
        assert (src / "model.safetensors.index.json").is_file()
    model = tmp_path / "model"
    imported = ml.import_model(src, model)
    assert imported["verified"] and imported["config"]["family"] == family
    assert imported["parameters"] == reference.num_parameters()
    net, codec, _ = load_bundle(model)
    net.eval()
    ids = torch.tensor([codec.encode("Once upon a time, a small engine learned to read.")[:40]])
    with torch.no_grad():
        expected = reference(ids).logits
        output = net(ids)
        torch.testing.assert_close(output, expected, rtol=1e-4, atol=1e-5)
        cache = []
        net(ids[:, :-1], cache=cache)
        torch.testing.assert_close(net(ids[:, -1:], cache=cache, last=True), expected[:, -1], rtol=1e-4, atol=1e-5)
    packed = tmp_path / "packed"
    data.tokenize(tmp_path / "dataset", tokenizer, packed)
    settings = dict(steps=2, sequence_length=16, train_layers=[1], threads=1, optimizer="sgd")
    result = ml.train(tmp_path / "run", imported["config"], settings, [{"path":packed}], tokenizer, base=model)
    trained, _, m = load_bundle(result["checkpoint"])
    assert m["trainable"] == sum(p.numel() for p in trained.layers[0].parameters())
    assert not torch.equal(net.layers[0].v.weight, trained.layers[0].v.weight)
    assert torch.equal(net.layers[1].v.weight, trained.layers[1].v.weight)
    assert torch.equal(net.embed.weight, trained.embed.weight)
    exported = ml.export_model(result["checkpoint"], tmp_path / "again", format="transformers")
    assert exported["verified"] and exported["relative_error"] < 1e-5
    session = ml.Session(model, {"threads": 1})
    answer = session.generate("Once", dict(chat=False, max_tokens=5))
    assert all(p["id"] < codec.vocab_size for p in answer["probabilities"])


@pytest.mark.parametrize("family", list(CLASSES))
def test_peft_adapter_loads_on_original_transformers_base(tmp_path, tokenizer, family):
    import peft

    src, base, adapter = tmp_path / "hf", tmp_path / "model", tmp_path / "adapter"
    reference = _source(src, tokenizer, family)
    m = ml.import_model(src, base)
    data.tokenize(tmp_path / "dataset", tokenizer, tmp_path / "pack")
    settings = dict(steps=2, mode="lora", rank=4, alpha=9, train_layers=[2], sequence_length=16,
                    targets=["q", "k", "v", "out", "up", "gate", "down"], threads=1)
    point = ml.train(tmp_path / "run", m["config"], settings, [{"path": tmp_path / "pack"}],
                     tokenizer, base=base)["checkpoint"]
    exported = ml.export_model(point, adapter, "adapter", precision="fp16")
    assert exported["verified"] and exported["peft"]["verified"]
    assert {"adapter.safetensors", "adapter.json", "adapter_model.safetensors", "adapter_config.json"} == set(
        exported["files"])
    assert json.loads((adapter / "adapter_config.json").read_text())["layers_to_transform"] == [1]
    loaded = peft.PeftModel.from_pretrained(reference, adapter, local_files_only=True, torch_device="cpu").eval()
    ml.attach_adapter(base, adapter, tmp_path / "attached")
    net, codec, _ = load_bundle(tmp_path / "attached")
    ids = torch.tensor([codec.encode("Once upon a time, a small engine learned to read.")[:40]])
    with torch.no_grad():
        torch.testing.assert_close(loaded(ids).logits, net.eval()(ids), rtol=1e-4, atol=1e-5)


def test_no_custom_code_or_outside_weights(tmp_path, tokenizer):
    src = tmp_path / "hf"
    _source(src, tokenizer, "llama")
    original = json.loads((src / "config.json").read_text())
    for override in ({"auto_map":{"AutoModel":"bad.Model"}}, {"trust_remote_code":True},
                     {"model_type":"gemma3"}, {"quantization_config":{"bits":4}},
                     {"rope_parameters":{"rope_type":"yarn"}}):
        save_json(src / "config.json", {**original, **override})
        with pytest.raises(ValueError):
            ml.import_model(src, tmp_path / "out")
    save_json(src / "config.json", original)
    save_json(src / "model.safetensors.index.json", {"weight_map":{"key":"../other.safetensors"}})
    with pytest.raises(ValueError, match="индекс"):
        ml.import_model(src, tmp_path / "out")
    assert not (tmp_path / "out").exists()


@pytest.mark.skipif(not os.environ.get("FORGE_LLAMA_SNAPSHOT"), reason="Нужна открытая копия Aurelius")
@pytest.mark.parametrize("qlora", [False, True])
def test_pretrained_llama_snapshot_lora(tmp_path, qlora):
    src = Path(os.environ["FORGE_LLAMA_SNAPSHOT"])
    assert sha256(src / "model.safetensors") == "4db301479019442b9bd06ae006f2d4d00cc3fc7f3b643f93ba5cb39130ecf861"
    model = tmp_path / "base"
    m = ml.import_model(src, model)
    net, codec, _ = load_bundle(model)
    reference = transformers.LlamaForCausalLM.from_pretrained(
        src, local_files_only=True, use_safetensors=True, attn_implementation="eager"
    ).eval()
    ids = torch.tensor([codec.encode("Once upon a time in a little village")])
    with torch.no_grad():
        torch.testing.assert_close(net.eval()(ids), reference(ids).logits, atol=2e-5, rtol=1e-4)
    assert ml.generate(model, "Once upon a time", {"chat":False, "max_tokens":18, "temperature":0})["text"]
    path = tmp_path / "examples.jsonl"
    rows = [dict(question=f"What follows {i}?", answer=f"The number {i+1}.") for i in range(48)]
    path.write_text("\n".join(map(json.dumps, rows)), encoding="utf8")
    data.prepare([path], tmp_path / "docs", {"near_dedup":False, "val_pct":12, "test_pct":5})
    data.tokenize(tmp_path / "docs", model / "tokenizer", tmp_path / "data")
    sources = [{"path":tmp_path / "data", "weight":1, "id":"test"}]
    params = dict(steps=4, sequence_length=32, mode="lora_sft", rank=4, train_layers=[5,6], qlora=qlora,
                  lr=0.001, batch_size=2, threads=1, eval_interval=2)
    result = ml.train(tmp_path / "run", m["config"], params, sources, model / "tokenizer", base=model)
    plan = ml.estimate(m["config"], params)
    assert result["resident_weights_bytes"] == plan["weights_bytes"]
    assert result["nf4_weights_bytes"] == (plan["nf4"]["packed_bytes"] if qlora else 0)
    benchmark = ml.benchmark(tmp_path / "bench", m["config"], params, sources, model / "tokenizer", base=model)
    assert benchmark["resident_weights_bytes"] == result["resident_weights_bytes"]
    print(json.dumps(dict(qlora=qlora, loss=result["metrics"]["val_loss"],
                          layout=plan["nf4"], benchmark=benchmark)))
    checkpoint = Path(result["checkpoint"])
    assert ml.describe(checkpoint)["trainable"] == 10240
    assert result["tokens"] == 256 and 0 < result["supervised_tokens"] < result["tokens"]
    exported = ml.export_model(checkpoint, tmp_path / "adapter", "adapter")
    assert exported["verified"] and exported["peft"]["verified"]
    assert ml.attach_adapter(model, tmp_path / "adapter", tmp_path / "attached")["verified"]
    assert ml.export_model(checkpoint, tmp_path / "torch", "pytorch")["verified"]
    assert ml.export_model(checkpoint, tmp_path / "hf", "transformers", merge=True)["verified"]
    assert ml.import_model(tmp_path / "hf", tmp_path / "again")["verified"]
    assert sha256(src / "model.safetensors") == "4db301479019442b9bd06ae006f2d4d00cc3fc7f3b643f93ba5cb39130ecf861"
