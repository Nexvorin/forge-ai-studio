"""One vocabulary for tokenizer previews, dataset packing and model inference."""
import hashlib
from pathlib import Path

from .common import atomic, local, metadata, output, save_json, sha256, strict_loads


def _byte_table():
    # ByteLevel maps every non-printable byte to a distinct codepoint starting at U+0100.
    table = {chr(i): i for i in range(256) if 33 <= i <= 126 or 161 <= i <= 172 or i >= 174}
    missing = (i for i in range(256) if chr(i) not in table)
    table.update({chr(256 + n): value for n, value in enumerate(missing)})
    return table


_BYTES = _byte_table()


class Codec:
    def __init__(self, data, sentencepiece):
        self.fingerprint = hashlib.sha256(data).hexdigest()
        if sentencepiece:
            import sentencepiece as sp

            self.kind = "sentencepiece"
            self.algorithm = "sentencepiece"
            self._codec = sp.SentencePieceProcessor(model_proto=data)
            self.vocab_size = self._codec.get_piece_size()
            self.bos_id = self._codec.bos_id()
            self.eos_id = self._codec.eos_id()
            self.bos_id = self.bos_id if self.bos_id >= 0 else None

            def lookup(name):
                i = self._codec.piece_to_id(name)
                return i if i >= 0 and self._codec.id_to_piece(i) == name else None
        else:
            from tokenizers import Tokenizer

            self.kind = "tokenizers"
            spec = strict_loads(data)
            vocab = spec["model"]["vocab"]
            if (not isinstance(vocab, (dict, list)) or not 0 < len(vocab) <= 1_048_576
                    or isinstance(vocab, dict) and any(type(i) is not int or not 0 <= i < 1_048_576
                                                       for i in vocab.values())):
                raise ValueError("Неверный размер или идентификаторы словаря")
            self._codec = Tokenizer.from_str(data.decode("utf-8"))
            self._codec.no_padding()
            self._codec.no_truncation()
            self.vocab_size = self._codec.get_vocab_size()
            if set(self._codec.get_vocab().values()) != set(range(self.vocab_size)):
                raise ValueError("У токенизатора пропуски или повторы идентификаторов")
            self.algorithm = spec["model"]["type"].lower()
            pre = spec.get("pre_tokenizer") or {}
            if self.algorithm == "bpe" and (pre.get("type") == "ByteLevel" or
                    any(p.get("type") == "ByteLevel" for p in pre.get("pretokenizers", ()))):
                self.algorithm = "byte_bpe"
            special = {t["id"] for t in spec.get("added_tokens", ()) if t.get("special") is True}

            def lookup(name):
                # Some vocabularies also contain ordinary strings like "<eos>" or "<bos>".
                token = self._codec.token_to_id(name)
                return token if not special or token in special else None

            self.eos_id = next((lookup(t) for t in ("<eos>", "</s>", "<|endoftext|>", "<|im_end|>",
                                                   "<|end_of_text|>", "[SEP]") if lookup(t) is not None), None)
            self.bos_id = next((lookup(t) for t in ("<bos>", "<s>", "<|begin_of_text|>", "[CLS]")
                                if lookup(t) is not None), None)

        if not 1 <= self.vocab_size <= 1_048_576 or self.eos_id is None or not 0 <= self.eos_id < self.vocab_size:
            raise ValueError("Нет токена конца текста EOS. Проверьте совместимость словаря")
        self.text_eos_id = self.eos_id
        self.im_start_id = lookup("<|im_start|>")
        im_end = lookup("<|im_end|>")
        self.chatml = self.im_start_id is not None and im_end is not None
        if self.chatml:
            self.eos_id = im_end
            end_of_text = lookup("<|endoftext|>")
            if end_of_text is not None:
                self.text_eos_id = end_of_text
        self.user_id, self.bot_id, self.nl_id = (lookup(k) for k in ("<user>", "<bot>", "<nl>"))
        self._myai = sentencepiece and self.nl_id is not None
        self._markers = tuple(dict.fromkeys(self.piece(token) for token in (
            self.user_id, self.bot_id, self.nl_id, self.bos_id, self.eos_id, self.im_start_id, self.text_eos_id
        ) if token is not None))

    def info(self):
        return {k: v for k, v in vars(self).items() if not k.startswith("_")}

    def encode(self, text):
        if self._myai:
            text = text.replace("<user>", "＜ user ＞").replace("<bot>", "＜ bot ＞").replace("\n", "<nl>")
        if self.kind == "sentencepiece":
            return self._codec.encode(text)
        return self._codec.encode(text, add_special_tokens=False).ids

    def decode(self, ids):
        if self.kind == "sentencepiece":
            text = self._codec.decode(list(ids))
            return text.replace("<nl>", "\n") if self._myai else text
        return self._codec.decode(list(ids), skip_special_tokens=False)

    def encode_chat(self, messages, add_generation_prompt=False):
        """One fixed, local serialization for SFT, token budgets and generation."""
        ids, mask = [], bytearray()

        def emit(tokens, train=False):
            ids.extend(tokens)
            mask.extend(bytes([int(train)]) * len(tokens))

        def header(role):
            marker = {"assistant": self.bot_id, "user": self.user_id}.get(role)
            if self.chatml:
                if ids:
                    emit(self.encode("\n"))
                emit([self.im_start_id])
                emit(self.encode(role + "\n"))
            elif marker is not None:
                emit([marker])
            elif role != "system":
                emit(self.encode(f"{role}: "))
            return marker

        for turn in messages:
            role, content = turn["role"], turn["content"]
            if role not in {"system", "user", "assistant"} or not isinstance(content, str):
                raise ValueError("Неверная роль или текст сообщения")
            marker = header(role)
            answer = role == "assistant"
            for name in self._markers:
                content = content.replace(name, "＜ " + name[1:-1] + " ＞")
            emit(self.encode(content), answer)
            if self.chatml or answer or marker is None:
                emit([self.eos_id], answer)
        if add_generation_prompt:
            header("assistant")
        elif not ids or ids[-1] != self.eos_id:
            emit([self.eos_id])
        return ids, bytes(mask)

    def piece(self, token):
        if self.kind == "sentencepiece":
            return self._codec.id_to_piece(token)
        return self._codec.id_to_token(token)

    def display_piece(self, token):
        raw = self.piece(token)
        if self.algorithm == "byte_bpe" and all(ch in _BYTES for ch in raw):
            return bytes(_BYTES[ch] for ch in raw).decode("utf-8", errors="backslashreplace")
        return raw


def _read(source):
    path = local(source)
    if path.is_dir():
        files = (local(path / n) for n in ("tokenizer.json", "tokenizer.model", "ru.model"))
        path = next((file for file in files if file.is_file()), None)
    if not path or not path.is_file() or path.suffix.lower() not in {".json", ".model"}:
        raise ValueError("Выберите tokenizer.json или токенизатор SentencePiece .model")
    size = path.stat().st_size
    if not 1 <= size <= (64 << 20):
        raise ValueError("Файл токенизатора пуст или больше 64 МиБ")
    with path.open("rb") as stream:
        data = stream.read(size + 1)
    if len(data) != size:
        raise ValueError("Файл токенизатора изменился во время чтения")
    try:
        codec = Codec(data, path.suffix.lower() == ".model")
    except Exception as exc:
        raise ValueError("Не удалось прочитать токенизатор. Проверьте формат, словарь и EOS") from exc
    return data, codec


def load_tokenizer(tokenizer: Path):
    _, codec = _read(tokenizer)
    tokenizer = Path(tokenizer)
    if tokenizer.is_dir() and local(tokenizer / "meta.json").is_file():
        expected = metadata(tokenizer).get("fingerprint")
        if expected and codec.fingerprint != expected:
            raise ValueError("Содержимое токенизатора изменилось. Восстановите исходную версию")
    return codec


def save_tokenizer(out, data, codec):
    dest = local(out / ("tokenizer.model" if codec.kind == "sentencepiece" else "tokenizer.json"))
    # A crash between the two writes may leave exactly the intended tokenizer without its metadata.
    for name in ("tokenizer.model", "tokenizer.json", "ru.model"):
        current = local(out / name)
        if current.exists() and (current != dest or not current.is_file() or sha256(current) != codec.fingerprint):
            raise ValueError("В папке назначения уже есть другой словарь")
    if not dest.exists():
        atomic(dest, data)
    return save_json(out / "meta.json", codec.info())


def import_tokenizer(source: Path, out: Path):
    data, codec = _read(source)
    return save_tokenizer(output(out), data, codec)


def inspect_tokenizer(tokenizer, text):
    if not isinstance(text, str) or len(text) > 65_536:
        raise ValueError("Для проверки укажите не больше 65 536 символов")
    codec = load_tokenizer(tokenizer)
    ids = codec.encode(text)
    decoded = codec.decode(ids)
    return dict(ids=ids, pieces=[codec.piece(i) for i in ids],
                display_pieces=[codec.display_piece(i) for i in ids], decoded=decoded,
                reversible=decoded == text, count=len(ids), chars=len(text),
                chars_per_token=len(text) / len(ids) if ids else None,
                vocab_size=codec.vocab_size, fingerprint=codec.fingerprint)
