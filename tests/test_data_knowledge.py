import json

import pytest

from forge import data


def corpus(tmp):
    a = tmp / "География.txt"
    a.write_text("Волга впадает в Каспийское море. По длине это крупнейшая река Европы.", "utf-8")
    b = tmp / "Физика.md"
    b.write_text("Вода закипает при нагреве до температуры кипения. Из неё образуется пар.", "utf-8")
    data.prepare([a, b], tmp / "d")
    return tmp / "d", tmp / "index"


@pytest.mark.parametrize("mode", ["text", "vector", "hybrid"])
def test_source_offsets_and_search(tmp_path, mode):
    d, index = corpus(tmp_path)
    info = data.build_index(d, index, {"mode": mode, "chunk_size": 48, "overlap": 8})
    assert info["documents"] == 2 and info["chunks"] > 2
    found = data.retrieve(index, 'Куда впадает Волга? (" * : - OR)', {"limit": 1, "rerank": True})
    item = found["items"][0]
    assert "Волга" in item["text"]
    assert item["source"].endswith("География.txt")
    original = data.documents(d, filters={"id": item["doc_id"]})["items"][0]
    assert original["text"][item["start"]:item["end"]] == item["text"]
    assert data.retrieve(index, "Волга", {"source": "другой источник"})["items"] == []
    if mode == "text":
        with pytest.raises(ValueError):
            data.retrieve(index, "Волга", {"mode": "vector"})


def test_index_rebuild_and_cancel(tmp_path):
    d, index = corpus(tmp_path)
    with pytest.raises(ValueError):
        data.build_index(d, index, {"chunk_size": 50, "overlap": 50})
    with pytest.raises(data.Interrupted):
        data.build_index(d, index, {}, control=lambda: "pause")
    assert not (index / "meta.json").exists()
    data.build_index(d, index, {"exclude": [1], "mode": "text"})
    assert not data.retrieve(index, "Волга")["items"]
    assert data.retrieve(index, "кипения")["items"][0]["doc_id"] == 2
    assert data.documents(d)["total"] == 2


def test_local_bert_cpu(tmp_path, monkeypatch):
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "-1")
    import torch
    from safetensors.torch import save_file
    from transformers import BertConfig, BertModel

    d, index = corpus(tmp_path)
    model = tmp_path / "tiny-bert"
    tok = data.train_tokenizer(d, model, {"vocab_size": 512})
    config = BertConfig(vocab_size=tok["vocab_size"], hidden_size=16, num_hidden_layers=1,
                        num_attention_heads=2, intermediate_size=32, max_position_embeddings=128)
    (model / "config.json").write_text(config.to_json_string(use_diff=False), "utf-8")
    with torch.device("cpu"):
        encoder = BertModel(config)
    save_file(encoder.state_dict(), model / "model.safetensors")
    info = data.build_index(d, index, {"mode": "vector", "embedding_model": str(model)})
    assert "BERT" in info["embedding"]
    query = data.documents(d, filters={"id": 2})["items"][0]["text"]
    assert data.retrieve(index, query)["items"][0]["doc_id"] == 2
    (model / "config.json").write_text(json.dumps({}), "utf-8")
    with pytest.raises(ValueError, match="изменились"):
        data.retrieve(index, query)
