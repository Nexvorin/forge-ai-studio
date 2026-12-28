"""Tiny, newly initialized local fixtures. Never download weights or open a personal library."""
import hashlib
import io
import json
from pathlib import Path

import pytest
import torch
from safetensors.torch import load_file, save_file
from tokenizers import Tokenizer, models, pre_tokenizers

from forge import imaging
from forge.data.codec import load_tokenizer
from forge.imaging import bundle, designer, encoders, settings
from forge.ml.config import TRAIN, architecture
from forge.ml.model import Decoder
from forge.ml.storage import write_bundle
from forge.store import new_id
from forge.worker import run_job
from test_imaging import claim, lab, query, task
from test_imaging_designer import options, pictures


def source(folder, kind):
    from transformers import BertConfig, BertModel, CLIPTextConfig, CLIPTextModel, T5Config, T5EncoderModel

    torch.manual_seed(321)
    folder.mkdir()
    charset = list("abcdefghijklmnopqrstuvwxyz")
    if kind == "clip":
        tokens = ["<pad>", "<unk>", "<|startoftext|>", "<|endoftext|>", *charset]
        tok = Tokenizer(models.BPE({t:i for i,t in enumerate(tokens)}, [], unk_token="<unk>"))
    elif kind == "t5":
        tokens = ["<pad>", "</s>", "<unk>", *charset]
        tok = Tokenizer(models.Unigram([(word, -1.0) for word in tokens], unk_id=2))
    else:
        tokens = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "red", "circle", "green", "square", *charset]
        tok = Tokenizer(models.WordPiece({t:i for i,t in enumerate(tokens)}, unk_token="[UNK]"))
    tok.pre_tokenizer = pre_tokenizers.Whitespace()
    tok.add_special_tokens(tokens[:3] if kind == "t5" else tokens[:4])
    tok.save(str(folder / "tokenizer.json"))
    dims = dict(vocab_size=len(tokens), hidden_size=16, num_hidden_layers=1,
                num_attention_heads=2, intermediate_size=32, max_position_embeddings=32, pad_token_id=0)
    if kind == "clip":
        model = CLIPTextModel(CLIPTextConfig(**dims, bos_token_id=2, eos_token_id=3))
        state = {"text_model."+k:v for k,v in model.state_dict().items()}
    elif kind == "t5":
        model = T5EncoderModel(T5Config(vocab_size=len(tokens), d_model=16, d_kv=8, d_ff=32, num_layers=1,
                                        num_heads=2, feed_forward_proj="gated-gelu"))
        state = {k:v for k,v in model.state_dict().items() if k != "encoder.embed_tokens.weight"}
    elif kind == "bert":
        model = BertModel(BertConfig(**dims))
        state = model.state_dict()
    else:
        raise ValueError
    config = json.loads(model.config.to_json_string(use_diff=False))
    config["architectures"] = [model.__class__.__name__]
    (folder / "config.json").write_text(json.dumps(config), encoding="utf-8")
    save_file(state, str(folder / "model.safetensors"))
    return model.eval()


def forge_source(store, folder, **overrides):
    source(folder, "bert")
    codec = load_tokenizer(folder)
    cfg = architecture(dict(width=16, context=32, vocab_size=codec.vocab_size, ffn=32,
                            heads=2, layers=1, tie_weights=False) | overrides)
    model = Decoder(cfg)
    # This fixture is a real native LM checkpoint after two short optimization steps.
    optim = torch.optim.AdamW(model.parameters(), lr=.005)
    ids = torch.tensor([[2,4,5,3],[2,6,7,3]])
    for _ in range(2):
        optim.zero_grad()
        hidden = model.features(ids[:,:-1])
        logits = model.project(hidden)
        loss = torch.nn.functional.cross_entropy(logits.flatten(0,1), ids[:,1:].flatten())
        loss.backward()
        optim.step()
    key = new_id()
    dest = store.directory("model", key)
    write_bundle(dest, model, folder, TRAIN, step=2, tokens=12, metrics={"loss":float(loss.detach())},
                 tokenizer_hash=codec.fingerprint)
    store.register("model", "Native", dest, dict(config=cfg), key=key)
    return store.item(key), model.eval()


def load_external(lab, folder, kind):
    if kind == "forge":
        return forge_source(lab, folder)
    upstream = source(folder, kind)
    summary = query(lab, "encoder_preview", path=str(folder))
    assert summary["kind"] == kind and summary["width"] == 16
    assert summary["source_bytes"] == summary["bytes"] + (folder / "config.json").stat().st_size
    assert summary["disk"] > summary["bytes"] > summary["tokenizer_bytes"]
    assert summary["reserve"] >= (128 << 20) and summary["fits"]
    assert summary["ram"] < summary["ram_limit"] and summary["disk"] + summary["reserve"] <= summary["free"]
    item = task(lab, "encoder_import", path=str(folder), source_key=summary["source_key"])
    assert item["kind"] == "imaging_encoder"
    assert item["meta"]["parameters"] == summary["parameters"]
    return item, upstream


@pytest.mark.parametrize("kind", ["bert","clip","t5","forge"])
def test_mapping_reference_freeze_export_and_portability(lab, tmp_path, kind):
    torch.set_num_threads(1)
    item, upstream = load_external(lab, tmp_path / "tok", kind)
    spec = query(lab, "encoder_info", id=item["id"])
    assert spec == encoders.validate_encoder(spec) and "path" not in spec
    adapter = encoders.build_encoder(spec, Path(item["path"]), pretrained=True, store=lab, encoder_id=item["id"])
    adapter.eval()
    ids, mask = adapter.tokenize(["red circle", "green square", ""])
    with torch.no_grad():
        actual = adapter(ids, mask)
        expected = upstream.features(ids) if kind == "forge" else upstream(
            input_ids=ids, attention_mask=mask, return_dict=True).last_hidden_state
    assert actual.shape == (3, spec["context"], 16)
    torch.testing.assert_close(actual[mask], expected[mask], rtol=0, atol=0)
    assert not torch.equal(actual[0], actual[1])
    plain = pictures(lab, tmp_path / "none")
    pairs = pictures(lab, tmp_path / "pairs", captions=True)
    opts = options(plain, designer.DIT, text_encoder="none", steps=2, sample_steps=2)
    base = task(lab, "train", **opts)
    opts.update(mode="condition", dataset=pairs["id"], text_encoder="external", encoder_id=item["id"],
                encoder_sha256=spec["sha256"], bridge="attention", freeze_text=True, freeze_vae=True,
                backbone_mode="frozen", base=base["id"])
    with pytest.raises(ValueError):
        imaging.prepare(lab, "imaging_train", dict(opts, encoder_sha256="0"*64))
    new = task(lab, "train", **opts)
    report = new["meta"]["training"]
    assert report["frozen_before"] == report["frozen_after"]
    net, _ = bundle.from_library(lab, new["id"])
    assert all(torch.equal(value, net.text.encoder.state_dict()[key]) for key, value in adapter.state_dict().items())
    assert torch.count_nonzero(net.bridge.out.weight) > 0
    export = task(lab, "export", item=new["id"])
    preview = query(lab,"model_preview",path=export["path"])
    assert preview["source_bytes"] == preview["size"] + spec["tokenizer_bytes"] + (
        Path(export["path"]) / "manifest.json").stat().st_size
    transferred = task(lab, "import", source="model", path=export["path"])
    restored, _ = bundle.from_library(lab, transferred["id"])
    assert all(torch.equal(value, restored.state_dict()[key]) for key, value in net.state_dict().items())
    restored.eval()
    with torch.no_grad():
        torch.testing.assert_close(actual, restored.text.encoder(ids, mask), rtol=0, atol=0)
    sample = dict(prompt="green square", steps=3, seed=29, width=32, height=32)
    a = task(lab, "generate", model=new["id"], **sample)
    b = task(lab, "generate", model=transferred["id"], **sample)
    assert a["meta"]["digest"] == b["meta"]["digest"]
    if kind == "bert":
        saved = Path(export["path"])
        extra = saved / "encoder" / "vocab.txt"
        extra.write_text("unexpected", encoding="utf-8")
        with pytest.raises(ValueError):
            bundle.assets(saved, restored.config)
        extra.rename(saved / "extra.txt")
        path = saved / "encoder" / "tokenizer.json"
        path.write_bytes(path.read_bytes().replace(b"red", b"RED"))
        with pytest.raises(ValueError):
            encoders.build_encoder(spec, saved / "encoder", pretrained=False)


def test_reject_unsafe_missing_or_corrupted_assets(lab, tmp_path):
    item, _ = load_external(lab, tmp_path / "valid", "bert")
    spec = query(lab, "encoder_info", id=item["id"])
    for bad in [dict(parameters=1), dict(width=-1), dict(tokenizer="../other"),dict(config=dict(spec["config"],auto_map={"x":"module.entry"}))]:
        with pytest.raises(ValueError):
            encoders.validate_encoder(spec | bad)
    folder = Path(item["path"])
    (folder / "tokenizer.json").write_bytes(b"{}")
    with pytest.raises(ValueError):
        encoders.build_encoder(spec, folder, pretrained=True)
    original = tmp_path / "valid"
    (original / "model.safetensors").rename(original / "pytorch_model.bin")
    with pytest.raises(ValueError):
        query(lab,"encoder_preview",path=str(original))


def _bytes_spec(path):
    kind, cfg, dictionary, weights = encoders._source(path)
    digest = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
    return encoders._spec(kind, cfg, dictionary.name, digest(dictionary), digest(weights), dictionary.stat().st_size)


@pytest.mark.parametrize(("kind", "dtype"), (("clip",torch.float16), ("bert",torch.bfloat16), ("t5",torch.float16)))
def test_half_precision_and_input_boundaries(lab, tmp_path, kind, dtype):
    torch.set_num_threads(1)
    folder = tmp_path / "weights"
    upstream = source(folder, kind).to(dtype).float().eval()
    file = folder / "model.safetensors"
    state = load_file(str(file))
    # Exercise other accepted names while converting the tiny synthetic weights.
    if kind == "t5":
        state["encoder.embed_tokens.weight"] = state.pop("shared.weight")
    if kind == "bert":
        state = {"bert."+k:t for k,t in state.items() if not k.startswith("pooler.")}
    if kind == "clip":
        state = {k.removeprefix("text_model."):t for k,t in state.items()}
    save_file({k:t.to(dtype) for k,t in state.items()}, str(folder / "converted.safetensors"))
    del state
    file.rename(folder / "original.safetensors")
    (folder / "converted.safetensors").rename(file)
    item = task(lab, "encoder_import", path=str(folder))
    spec = item["meta"]["spec"]
    adapter = encoders.build_encoder(spec, Path(item["path"]), pretrained=True).eval()
    assert all(t.dtype == torch.float32 for t in adapter.parameters())
    ids, mask = adapter.tokenize(["", "red circle", "red "*700])
    assert ids.shape == mask.shape == (3, spec["context"])
    assert mask[0].sum() == (1 if kind == "t5" else 2) and mask[-1].all()
    assert all(ids[i, n-1] == adapter.eos for i, n in enumerate(mask.sum(dim=1)))
    assert torch.all(ids[~mask] == spec["config"]["pad_token_id"])
    with torch.no_grad():
        actual = adapter(ids, mask)
        expected = upstream(input_ids=ids, attention_mask=mask, return_dict=True).last_hidden_state
    torch.testing.assert_close(actual[mask], expected[mask], rtol=0, atol=0)
    with pytest.raises(ValueError):
        adapter.tokenize(["x"*4097])


def test_sentencepiece_t5_unigram_roundtrip_and_training(lab, tmp_path):
    import sentencepiece as spm

    torch.set_num_threads(1)
    folder = tmp_path / "spm"
    upstream = source(folder, "t5")
    (folder / "tokenizer.json").rename(folder / "tokenizer.original.json")
    writer = io.BytesIO()
    spm.SentencePieceTrainer.train(
        sentence_iterator=iter(["red circle", "blue square", "green triangle"]*10),
        model_writer=writer, vocab_size=28, hard_vocab_limit=False, model_type="unigram",
        pad_id=0, eos_id=1, bos_id=-1, unk_id=2, num_threads=1, minloglevel=2, shuffle_input_sentence=False)
    raw = writer.getvalue()
    (folder / "spiece.model").write_bytes(raw)
    preview = query(lab, "encoder_preview", path=str(folder))
    assert preview["tokenizer"] == "spiece.model" and preview["tokenizer_bytes"] == len(raw)
    item = task(lab, "encoder_import", path=str(folder))
    spec = item["meta"]["spec"]
    assert spec["tokenizer"] == "tokenizer.model"
    model = encoders.build_encoder(spec, Path(item["path"]), pretrained=True).eval()
    ids, mask = model.tokenize(["red circle", "blue square", ""])
    assert model.eos == 1 and model.bos is None
    reference = spm.SentencePieceProcessor(model_proto=raw)
    assert ids[0,mask[0]].tolist() == reference.encode("red circle")+[1]
    with torch.no_grad():
        expected = upstream(input_ids=ids, attention_mask=mask, return_dict=True).last_hidden_state
        torch.testing.assert_close(model(ids, mask)[mask], expected[mask], rtol=0, atol=0)
    pairs = pictures(lab, tmp_path / "pairs", captions=True)
    job = options(pairs, designer.UNET, steps=2, sample_steps=2, text_encoder="external", encoder_id=item["id"],
                  encoder_sha256=spec["sha256"], freeze_text=False, bridge="tokens", cross_heads=2,
                  lr_text=.0003, lr_bridge=.003)
    built = task(lab, "train", **job)
    net, _ = bundle.from_library(lab, built["id"])
    assert any(not torch.equal(p, net.text.encoder.state_dict()[k]) for k,p in model.state_dict().items())
    saved = task(lab, "export", item=built["id"])
    assert (Path(saved["path"]) / "encoder" / "tokenizer.model").read_bytes() == raw
    restored = task(lab, "import", source="model", path=saved["path"])
    replica, _ = bundle.from_library(lab, restored["id"])
    assert all(torch.equal(value, replica.state_dict()[k]) for k,value in net.state_dict().items())
    assert torch.equal(ids, replica.text.encoder.tokenize(["red circle", "blue square", ""])[0])


@pytest.mark.parametrize("changes", [
    dict(context=600, kv_heads=1, family="qwen3", head_dim=12, tie_weights=True, vocab_padding=3),
    dict(context=40, activation="gelu", position="learned", norm="layernorm", bias=True),
])
def test_native_lm_variants_and_rotary_cost(lab, tmp_path, changes):
    torch.set_num_threads(1)
    item, upstream = forge_source(lab, tmp_path / "native", **changes)
    spec = query(lab, "encoder_info", id=item["id"])
    net = encoders.build_encoder(spec, Path(item["path"]), pretrained=True, store=lab, encoder_id=item["id"]).eval()
    assert not hasattr(net.net, "head")
    ids, mask = net.tokenize(["red circle", "green square"])
    with torch.no_grad():
        torch.testing.assert_close(net(ids,mask), upstream.features(ids), rtol=0, atol=0)
    cfg = dict(text_encoder="external", encoder=spec)
    ram, vram, disk = settings._assets_budget(cfg)
    assert disk == spec["tokenizer_bytes"] and ram >= disk*24
    if changes.get("context") == 600:
        assert net.net.cos.shape[0] == spec["context"] == 512
        assert vram == 4*512*changes["head_dim"]
    else:
        assert vram == 0


def test_preview_change_detection_and_worker_resource_rejection(lab, tmp_path):
    directory = tmp_path / "controlled"
    source(directory, "bert")
    plan = query(lab, "encoder_preview", path=str(directory))
    assert not encoders._resources(plan, lab.root, {"ram_gb":.1})["fits"]
    assert not encoders._resources(plan, lab.root, {"disk_gb":1 << 30})["fits"]
    prepared, _ = imaging.prepare(lab, "imaging_encoder_import", dict(path=str(directory)))
    assert prepared["source_key"] == plan["source_key"]
    with (directory / "tokenizer.json").open("ab") as stream:
        stream.write(b" ")
    with pytest.raises(ValueError, match="изменились"):
        imaging.prepare(lab, "imaging_encoder_import", prepared)
    job = claim(lab, "encoder_import", path=str(directory), limits={"ram_gb":.1})
    run_job(lab, job["id"], job["attempt"])
    assert lab.job(job["id"])["status"] == "failed"
    with pytest.raises(ValueError):
        lab.item(job["params"]["output_id"])


def test_invalid_config_and_tokenizer_data_only_profile(lab, tmp_path):
    from forge.imaging.text_runtime import read_vocabulary

    directory = tmp_path / "codec"
    source(directory, "bert")
    config = directory / "config.json"
    original = json.loads(config.read_text(encoding="utf-8"))
    for override in (dict(model_type=[]), dict(architectures=["BertForMaskedLM"]), dict(auto_map={"a":"b"}),
                     dict(trust_remote_code=True),dict(is_decoder=True), dict(quantization_config={"bits":4}),
                     dict(num_attention_heads=3), dict(max_position_embeddings=2), dict(position_embedding_type="relative_key")):
        config.write_text(json.dumps(original | override), encoding="utf-8")
        with pytest.raises(ValueError):
            query(lab, "encoder_preview", path=str(directory))
    config.write_text(json.dumps(original), encoding="utf-8")
    path = directory / "tokenizer.json"
    tok = json.loads(path.read_text(encoding="utf-8"))
    for changes in (dict(normalizer=dict(type="Replace", pattern={"String":"a"}, content="aa")),
                    dict(pre_tokenizer=dict(type="Split", pattern={"Regex":"unknown"})),
                    dict(normalizer=dict(type="Sequence", normalizers=[dict(type="Lowercase")]*20)),
                    dict(added_tokens=tok["added_tokens"]+[tok["added_tokens"][0]]),
                    dict(added_tokens=[t | {"id":5} if t["id"]==1 else t for t in tok["added_tokens"]]),
                    dict(model=tok["model"] | {"vocab":tok["model"]["vocab"] | {"red":0}}),
                    dict(model=tok["model"] | {"unk_token":"absent"}),
                    dict(model=tok["model"] | {"type":"BPE"})):
        path.write_text(json.dumps(tok | changes), encoding="utf-8")
        with pytest.raises(ValueError):
            read_vocabulary(_bytes_spec(directory), directory)
    # Padding, truncation and post-processor templates are deliberately inert.
    path.write_text(json.dumps(tok | dict(padding={"strategy":{"Fixed":1000000000}},
                                         post_processor={"type":"unknown"})), encoding="utf-8")
    _, codec, bos, eos = read_vocabulary(_bytes_spec(directory), directory)
    assert codec.encode("red circle") == [4,5] and (bos,eos)==(2,3)


def test_unexpected_and_nonfinite_tensors_including_pooler(tmp_path):
    from forge.imaging.text_runtime import _hf, _read_weights

    folder = tmp_path / "tensor"
    source(folder, "bert")
    path = folder / "model.safetensors"
    tensors = {k:v.clone() for k,v in load_file(str(path)).items()}
    cfg = _bytes_spec(folder)["config"]
    for change in ({"unexpected":torch.ones(1)}, {"pooler.dense.bias":torch.full((16,),float("inf"))},
                   {"pooler.dense.bias":torch.zeros(16,dtype=torch.int64)}, {"pooler.dense.bias":torch.zeros(14)},
                   {"embeddings.word_embeddings.weight":torch.full((34,16),float("nan"))}):
        save_file(tensors | change, str(path))
        with pytest.raises(ValueError):
            _read_weights(_bytes_spec(folder), folder, _hf("bert", cfg), None)
