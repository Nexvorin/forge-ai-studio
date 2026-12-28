"""Checked local text feature extraction. Workers instantiate known architectures by class."""
import base64
import hashlib
import json
import math
from pathlib import Path

import psutil
import torch
from safetensors import SafetensorError, safe_open
from torch import nn

from forge.data.codec import Codec
from forge.data.common import checkpoint, sha256, strict_loads
from forge.images import atomic_bytes
from forge.ml.config import architecture
from forge.paths import managed

from .encoders import FORGE, INPUT, MIB, SPACE, VOCAB, WEIGHTS, _file
from .settings import require


_SPACE_PATTERNS = (r"\s+", r" {2,}", r" {2,}|^ | $", r"\s{2,}")
_CLIP_SPLIT = r"'s|'t|'re|'ve|'m|'ll|'d|[\p{L}]+|[\p{N}]|[^\s\p{L}\p{N}]+"
_SPLITS = _SPACE_PATTERNS + (_CLIP_SPLIT, r"<\|startoftext\|>|<\|endoftext\|>|"+_CLIP_SPLIT)
_NORMALIZERS = ("BertNormalizer", "NFC", "NFD", "NFKC", "NFKD", "Strip", "StripAccents",
                "Lowercase", "Nmt", "Precompiled", "Replace", "Prepend")
_PRETOKENIZERS = ("BertPreTokenizer", "Whitespace", "WhitespaceSplit", "ByteLevel", "Metaspace",
                  "Digits", "Punctuation", "UnicodeScripts", "CharDelimiterSplit", "Split")


def _word(value):
    return isinstance(value, str) and 0 < len(value) <= 4096


def _pipeline(node, *, normalize):
    """Bound the native preprocessing graph and exclude expandable replacement rules."""
    if node is None:
        return
    require(isinstance(node, dict), VOCAB)
    key = "normalizers" if normalize else "pretokenizers"
    operations = node.get(key) if node.get("type") == "Sequence" else [node]
    require(isinstance(operations, list) and 0 < len(operations) <= 16, VOCAB)
    seen = set()
    for entry in operations:
        require(isinstance(entry, dict), VOCAB)
        kind = entry.get("type")
        require(kind in (_NORMALIZERS if normalize else _PRETOKENIZERS), VOCAB)
        require(kind not in seen or kind in ("Replace", "Split"), VOCAB)
        seen.add(kind)
        if kind in ("Replace", "Split"):
            pattern = entry.get("pattern")
            require(isinstance(pattern, dict) and len(pattern) == 1, VOCAB)
            literal = pattern.get("String")
            if literal is not None:
                require(isinstance(literal, str) and 0 < len(literal) <= 64, VOCAB)
            else:
                require(pattern.get("Regex") in (_SPACE_PATTERNS if normalize else _SPLITS), VOCAB)
            if normalize:
                content = entry.get("content")
                require(isinstance(content, str) and
                        (len(content) <= len(literal) if literal else content in ("", " ")), VOCAB)
        elif kind == "Prepend":
            require(isinstance(entry.get("prepend"), str) and len(entry["prepend"]) <= 64, VOCAB)
        elif kind == "Precompiled":
            data = entry.get("precompiled_charsmap")
            require(isinstance(data, str) and 0 < len(data) <= 2*MIB and
                    len(base64.b64decode(data, validate=True)) >= 8, VOCAB)


def _tokenizer_json(raw, spec):
    parsed = strict_loads(raw)
    require(isinstance(parsed, dict) and isinstance(parsed.get("model"), dict), VOCAB)
    model = parsed["model"]
    size = spec["config"]["vocab_size"]
    family = {"bert": ("WordPiece",), "clip": ("BPE",), "t5": ("Unigram",),
              "forge": ("BPE", "WordPiece", "WordLevel", "Unigram")}[spec["kind"]]
    require(model.get("type") in family and model.get("dropout") in (0, None), VOCAB)
    vocab = model.get("vocab")
    require(isinstance(vocab, (dict,list)) and 0 < len(vocab) <= size, VOCAB)
    if model["type"] == "Unigram":
        require(type(model.get("unk_id")) is int and 0 <= model["unk_id"] < len(vocab), VOCAB)
        require(isinstance(vocab, list) and all(
            isinstance(t, list) and len(t) == 2 and _word(t[0]) and type(t[1]) in (int, float)
            and math.isfinite(t[1]) for t in vocab), VOCAB)
        require(len({t[0] for t in vocab}) == len(vocab), VOCAB)
    else:
        require(isinstance(vocab, dict) and all(
            _word(t) and type(i) is int and 0 <= i < len(vocab) for t, i in vocab.items()), VOCAB)
        require(len(set(vocab.values())) == len(vocab), VOCAB)
        if model["type"] in ("WordPiece", "WordLevel") or model.get("unk_token") is not None:
            require(model.get("unk_token") in vocab, VOCAB)
        if model["type"] == "BPE":
            merges = model.get("merges")
            require(isinstance(merges, list) and len(merges) <= size*4 and all(
                isinstance(t, list) and len(t) == 2 and all(_word(x) for x in t)
                or isinstance(t, str) and 2 <= len(t) <= 8193 for t in merges), VOCAB)
        for key in ("continuing_subword_prefix", "end_of_word_suffix"):
            marker = model.get(key)
            require(marker is None or isinstance(marker, str) and len(marker) <= 64, VOCAB)
    added = parsed.get("added_tokens", [])
    require(isinstance(added, list) and len(added) <= size and all(
        isinstance(t, dict) and type(t.get("id")) is int and 0 <= t["id"] < size and
        _word(t.get("content")) for t in added), VOCAB)
    require(len({t["id"] for t in added}) == len({t["content"] for t in added}) == len(added), VOCAB)
    _pipeline(parsed.get("normalizer"), normalize=True)
    _pipeline(parsed.get("pre_tokenizer"), normalize=False)
    # The encoder alone sets boundaries and padding. No post-processor templates,
    # truncation rules, decoders or upstream padding allocations are instantiated.
    parsed.update(padding=None, truncation=None, post_processor=None, decoder=None)
    checked = json.dumps(parsed, ensure_ascii=False, allow_nan=False).encode("utf-8")
    return checked, [(t["content"],t["id"]) for t in added]


def read_vocabulary(spec, folder):
    name = spec["tokenizer"]
    file = _file(folder, name, 64*MIB)
    expected = spec.get("tokenizer_bytes", file.stat().st_size)
    require(file.stat().st_size == expected, VOCAB)
    with file.open("rb") as stream:
        raw = stream.read(expected+1)
    require(len(raw) == expected and hashlib.sha256(raw).hexdigest() == spec["tokenizer_hash"], VOCAB)
    sentencepiece = file.suffix == ".model"
    try:
        checked, added = (raw, []) if sentencepiece else _tokenizer_json(raw, spec)
        codec = Codec(checked, sentencepiece)
        require(all(codec._codec.token_to_id(t) == i for t, i in added), VOCAB)
    except Exception as exc:
        raise ValueError(VOCAB) from exc
    cfg = spec["config"]
    require(codec.vocab_size <= cfg["vocab_size"], VOCAB)
    kind = spec["kind"]
    if kind == "forge":
        require(codec.vocab_size == cfg["vocab_size"], VOCAB)
        first, last = codec.bos_id, codec.eos_id
    elif kind == "t5":
        first, last = None, cfg["eos_token_id"]
        pad = codec._codec.pad_id() if sentencepiece else codec._codec.token_to_id("<pad>")
        require(codec.eos_id == last and pad == cfg["pad_token_id"], VOCAB)
    elif kind == "bert":
        first, last, pad = (codec._codec.token_to_id(t) for t in ("[CLS]", "[SEP]", "[PAD]"))
        require(first is not None and last is not None and pad == cfg["pad_token_id"], VOCAB)
    else:
        first, last = (codec._codec.token_to_id(t) for t in ("<|startoftext|>", "<|endoftext|>"))
        require(first == cfg["bos_token_id"] and last == cfg["eos_token_id"], VOCAB)
    require(0 <= last < codec.vocab_size and (first is None or 0 <= first < codec.vocab_size), VOCAB)
    require(first != last and spec["context"] >= 2 + (first is not None), VOCAB)
    return raw, codec, first, last


def _hf(kind, config):
    if kind == "bert":
        from transformers import BertConfig, BertModel
        return BertModel(BertConfig(**config), add_pooling_layer=False)
    if kind == "clip":
        from transformers import CLIPTextConfig, CLIPTextModel
        return CLIPTextModel(CLIPTextConfig(**config))
    if kind == "t5":
        from transformers import T5Config, T5EncoderModel
        # The embedding is shared in upstream T5. Register it only once for export.
        return T5EncoderModel(T5Config(**config)).encoder
    raise ValueError(INPUT)


def _key(kind, key):
    if kind == "forge":
        return key
    if kind == "clip":
        return key.removeprefix("text_model.")
    if kind == "bert":
        return key.removeprefix("bert.")
    if key == "shared.weight":
        return "embed_tokens.weight"
    return key.removeprefix("encoder.")


def _unique(values):
    cleaned = dict(values)
    require(len(cleaned) == len(values), WEIGHTS)
    return cleaned


def _read_weights(spec, folder, module, control):
    expected = module.state_dict()
    kind = spec["kind"]
    d = spec["width"]
    cfg = spec["config"]
    ignored = {}
    if kind == "bert":
        ignored = {"pooler.dense.weight": (d, d), "pooler.dense.bias": (d,)}
    if kind == "forge" and not cfg["tie_weights"]:
        ignored = {"head.weight": (cfg["vocab_size"] + cfg["vocab_padding"], d)}
    limit = spec["parameters"] + sum(math.prod(shape) for shape in ignored.values())
    file = _file(folder, "model.safetensors", 4*limit + 16*MIB)
    require(sha256(file, control) == spec["weight_hash"], WEIGHTS)
    try:
        with file.open("rb") as f:
            length = int.from_bytes(f.read(8), "little")
            require(1 < length <= min(16*MIB, 65536+len(expected)*768), WEIGHTS)
            header = json.loads(f.read(length), object_pairs_hook=_unique)
            require(isinstance(header, dict), WEIGHTS)
        with safe_open(str(file), framework="pt", device="cpu") as source, torch.no_grad():
            mapped, extras = {}, {}
            for name in source.keys():
                key = _key(kind, name)
                entry = source.get_slice(name)
                require(entry.get_dtype() in ("F32", "F16", "BF16") and key not in mapped and key not in extras, WEIGHTS)
                shape = tuple(entry.get_shape())
                if key in expected:
                    require(shape == tuple(expected[key].shape), WEIGHTS)
                    mapped[key] = name
                else:
                    extras[key] = shape
            require(set(mapped) == set(expected), WEIGHTS)
            require(extras == ignored or (kind == "bert" and not extras), WEIGHTS)
            for name in source.keys():
                key = _key(kind, name)
                checkpoint(control)
                raw = source.get_tensor(name)
                for chunk in raw.reshape(-1).split(1 << 20):
                    require(torch.isfinite(chunk).all().item(), WEIGHTS)
                if key in expected:
                    expected[key].copy_(raw)
        require(sha256(file, control) == spec["weight_hash"], WEIGHTS)
    except (OSError, KeyError, TypeError, RecursionError, RuntimeError, SafetensorError, ValueError) as exc:
        from forge.data.common import Interrupted
        if isinstance(exc, Interrupted):
            raise
        raise ValueError(WEIGHTS) from exc


class TextFeatures(nn.Module):
    def __init__(self, spec, folder, *, pretrained, control):
        super().__init__()
        self.spec = spec
        self.forge = spec["kind"] == "forge"
        directory = managed(folder, "tokenizer") if self.forge and pretrained else folder
        if torch.empty(()).device.type != "meta":
            size = _file(directory, spec["tokenizer"], 64*MIB).stat().st_size
            require(spec["parameters"]*4 + size*24 + 128*MIB < psutil.virtual_memory().available*.9, SPACE)
        self.raw, self.codec, self.bos, self.eos = read_vocabulary(spec, directory)
        c = spec["config"]
        if self.forge:
            from forge.ml.model import Decoder

            # Do not instantiate the LM projection, unused RoPE positions or a
            # second copy of the unsanitized native tokenizer.
            decoder = c | {"tie_weights": True}
            if c["position"] == "rope":
                decoder["context"] = spec["context"]
            self.net = Decoder(architecture(decoder))
            if pretrained:
                from forge.ml.checkpoints import verify_files
                manifest = verify_files(folder)
                require(not manifest.get("adapter") and not manifest.get("quantization") and
                        manifest["config"] == c and manifest["files"]["model.safetensors"] == spec["weight_hash"]
                        and manifest["tokenizer_hash"] == spec["tokenizer_hash"], FORGE)
                _read_weights(spec, folder, self.net, control)
        else:
            self.net = _hf(spec["kind"], c)
            if pretrained:
                _read_weights(spec, folder, self.net, control)
        require(len(self.net.state_dict()) == spec["tensors"] and
                sum(p.numel() for p in self.net.parameters()) == spec["parameters"], WEIGHTS)
        # Exercise the actual tokenizer before an import is published. Unknown
        # input can map to UNK but must not result in IDs outside the embedding.
        self.tokenize(["", "Forge 123"])

    def export_assets(self, folder):
        target = managed(Path(folder), self.spec["tokenizer"])
        require(not target.exists(), VOCAB)
        atomic_bytes(target, self.raw)

    def tokenize(self, captions):
        limit, cfg = self.spec["context"], self.spec["config"]
        prefix = [] if self.bos is None else [self.bos]
        ids, mask = [], []
        for value in captions:
            require(isinstance(value, str) and len(value) <= 4096, VOCAB)
            try:
                pieces = prefix + self.codec.encode(value)[:limit-len(prefix)-1] + [self.eos]
            except Exception as exc:
                raise ValueError(VOCAB) from exc
            require(all(type(i) is int and 0 <= i < cfg["vocab_size"] for i in pieces), VOCAB)
            pad = limit-len(pieces)
            ids.append(pieces+[cfg.get("pad_token_id", 0)]*pad)
            mask.append([True]*len(pieces)+[False]*pad)
        return torch.tensor(ids, dtype=torch.long, device="cpu"), torch.tensor(mask, dtype=torch.bool, device="cpu")

    def forward(self, ids, mask):
        # Causal Forge models see right padding only after every valid token.
        if self.forge:
            return self.net.features(ids)
        return self.net(input_ids=ids, attention_mask=mask, return_dict=True).last_hidden_state
