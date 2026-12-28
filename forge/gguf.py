"""Read bounded GGUF metadata without mapping weights or evaluating a chat template."""
import math
import re
import struct

from .paths import local_path
from .store import dump, new_id, title

NUMBERS = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}


def read_header(source):
    path = local_path(source)
    if not path.is_file() or path.suffix.lower() != ".gguf":
        raise ValueError("Укажите файл весов с расширением .gguf.")
    stat = path.stat()
    with path.open("rb") as file:
        # Cap header work separately from the (potentially multi-GB) tensor data.
        end = min(64 << 20, stat.st_size)

        def take(n):
            if n < 0 or file.tell() + n > end:
                raise ValueError("Заголовок GGUF обрезан или превышает 64 МиБ.")
            raw = file.read(n)
            if len(raw) != n:
                raise ValueError("Файл GGUF изменился во время чтения.")
            return raw

        def num(fmt):
            return struct.unpack("<" + fmt, take(struct.calcsize("<" + fmt)))[0]

        def string(limit):
            size = num("Q")
            if size > limit:
                raise ValueError("Слишком длинная строка метаданных GGUF.")
            try:
                return take(size).decode("utf-8")
            except UnicodeError as exc:
                raise ValueError("Недопустимая кодировка метаданных GGUF.") from exc

        if take(4) != b"GGUF" or num("I") not in (2, 3):
            raise ValueError("Ожидался GGUF версии 2 или 3 в little-endian.")
        tensors, count = num("Q"), num("Q")
        if not (1 <= tensors <= 100_000 and 1 <= count <= 10_000):
            raise ValueError("Недопустимое число тензоров или свойств GGUF.")
        fields, arrays = {}, {}
        for _ in range(count):
            key, tag = string(512), num("I")
            if key in fields or key in arrays:
                raise ValueError("В заголовке GGUF повторяется ключ.")
            if tag == 8:
                fields[key] = string(4 << 20)[:512]
            elif tag == 9:
                tag, length = num("I"), num("Q")
                if length > 2_000_000 or tag not in (*NUMBERS, 8):
                    raise ValueError("Неподдерживаемый массив в GGUF.")
                arrays[key] = length
                if tag == 8:
                    for _ in range(length):
                        take(num("Q"))
                else:
                    take(length * struct.calcsize("<" + NUMBERS[tag]))
            elif tag in NUMBERS:
                fields[key] = num(NUMBERS[tag])
            else:
                raise ValueError("Неизвестный тип значения в GGUF.")
        params = 0
        matrix_types = {}
        max_offset = 0
        for _ in range(tensors):
            string(512)
            dims = num("I")
            if not 1 <= dims <= 4:
                raise ValueError("Неожиданная размерность тензора GGUF.")
            n = math.prod(num("Q") for _ in range(dims))
            if not 0 < n <= 10**13:
                raise ValueError("Некорректная форма тензора GGUF.")
            params += n
            kind = str(num("I"))
            if dims >= 2:
                matrix_types[kind] = matrix_types.get(kind, 0) + 1
            max_offset = max(max_offset, num("Q"))
        if file.tell() + max_offset >= stat.st_size or params > stat.st_size * 16:
            raise ValueError("Файл GGUF не содержит заявленных весов.")
    arch = fields.get("general.architecture")
    context = fields.get(f"{arch}.context_length")
    if not isinstance(arch, str) or not arch or type(context) is not int or not 1 < context <= 2**31:
        raise ValueError("В GGUF нет архитектуры или допустимой длины контекста.")
    if fields.get("split.count", 1) != 1:
        raise ValueError("Сначала объедините все части многотомного файла GGUF.")
    quant = re.search(r"(?:^|[-.])((?:I?Q|BF|F)\d+[A-Z0-9_]*)\.gguf$", path.name, re.I)
    return dict(backend="llama.cpp", format="GGUF", inference_only=True, draft=False, sources=[],
                source_path=str(path), bytes=stat.st_size, mtime_ns=str(stat.st_mtime_ns),
                family=fields.get("general.name"), parameters=params, tensors=tensors, matrix_types=matrix_types,
                quantization=quant[1] if quant else None, file_type=fields.get("general.file_type"),
                license=fields.get("general.license"), has_template=bool(fields.get("tokenizer.chat_template")),
                eos_id=fields.get("tokenizer.ggml.eos_token_id"), bos_id=fields.get("tokenizer.ggml.bos_token_id"),
                config=dict(architecture=arch, context=context, vocab_size=arrays.get("tokenizer.ggml.tokens"),
                            layers=fields.get(f"{arch}.block_count"), dim=fields.get(f"{arch}.embedding_length"),
                            heads=fields.get(f"{arch}.attention.head_count")))


def link_gguf(store, params):
    path = local_path(params["path"])
    name = title(params.get("name") or path.stem)
    meta = read_header(path)
    key = new_id()
    folder = store.directory("model", key)
    folder.mkdir()
    (folder / "link.json").write_text(dump(meta), encoding="utf-8")
    store.register("model", name, folder, meta, key=key)
    return store.item(key)
