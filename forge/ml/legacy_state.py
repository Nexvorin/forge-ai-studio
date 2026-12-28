"""Read the *data* subset emitted by the original Forge and MyAI writers.

There is deliberately no unpickler, import by name or callable dispatch here.
Names in the legacy stream denote a few literals in a closed grammar. The
resulting tree contains only primitives and tensor descriptions until the
caller has verified the entire layout against the intended model.
"""
import io
import math
import re
import struct
import sys
import zipfile
from dataclasses import dataclass

from .trainer_state import TensorSpec


_HEADER_LIMIT = 8 << 20
_MAX_FILES = 32_768
_MAX_NODES = 200_000
_ALIGNMENT = b"64"
_STORAGE = {b"FloatStorage": "F32", b"ByteStorage": "U8",
            b"HalfStorage": "F16", b"BFloat16Storage": "BF16"}
_ELEMENT_BYTES = {"F32": 4, "U8": 1, "F16": 2, "BF16": 2}
_ORDERED = (b"collections", b"OrderedDict")
_TENSOR = (b"torch._utils", b"_rebuild_tensor_v2")


@dataclass(frozen=True)
class _Symbol:
    name: tuple


@dataclass(frozen=True)
class _Storage:
    key: str
    dtype: str
    elements: int


def _check(condition):
    if not condition:
        raise ValueError("Архив состояния обучения не соответствует формату Forge.")


def _directory(stream, size, maximum):
    """Bound ZIP and ZIP64 directory allocations before constructing ZipFile."""
    _check(size >= 22)
    stream.seek(size - 22)
    sig, disk, first, here, count, length, offset, comment = struct.unpack("<4s4H2LH", stream.read(22))
    _check(sig == b"PK\x05\x06" and disk == first == comment == 0 and here == count)
    end = size - 22
    if end >= 76:
        stream.seek(end - 20)
        locator, disk, record, disks = struct.unpack("<4sLQL", stream.read(20))
        if locator == b"PK\x06\x07":
            _check(disk == 0 and disks == 1 and record == end - 76)
            stream.seek(record)
            sig, length64, _, version, disk, first, here, count64, span, start = struct.unpack(
                "<4sQ2H2L4Q", stream.read(56))
            _check(sig == b"PK\x06\x06" and length64 == 44 and version <= 45 and disk == first == 0
                   and here == count64 == count and length == span and offset in (start, 0xFFFFFFFF))
            end, offset = record, start
    _check(1 <= count <= maximum and offset + length == end and 46 * count <= length <= _HEADER_LIMIT)
    # A falsified small count must not allow many tiny central directory records.
    stream.seek(offset)
    for _ in range(count):
        raw = stream.read(46)
        _check(raw[:4] == b"PK\x01\x02" and len(raw) == 46)
        name, extra, comment, disk = struct.unpack_from("<4H", raw, 28)
        _check(1 <= name <= 256 and extra <= 128 and comment == disk == 0)
        stream.seek(name + extra, 1)
        _check(stream.tell() <= end)
    _check(stream.tell() == end)
    return count, offset


def _entries(archive, stream, count, offset, limit):
    rows = archive.infolist()
    _check(len(rows) == count and archive.start_dir == offset)
    entries, root, size = {}, None, 0
    boundary = offset
    for row in sorted(rows, key=lambda x: x.header_offset, reverse=True):
        _check(0 <= row.header_offset <= boundary - 30)
        stream.seek(row.header_offset)
        header = stream.read(30)
        _check(header[:4] == b"PK\x03\x04" and len(header) == 30)
        flags, method = struct.unpack_from("<2H", header, 6)
        name, extra = struct.unpack_from("<2H", header, 26)
        _check(1 <= name <= 256 and extra <= 256 and flags == row.flag_bits
               and method == row.compress_type == zipfile.ZIP_STORED
               and stream.tell() + name + extra + row.file_size <= boundary
               and stream.read(name).decode("utf8" if flags & 0x800 else "ascii") == row.filename)
        boundary = row.header_offset
    _check(boundary == 0)
    for row in rows:
        prefix, sep, name = row.filename.partition("/")
        _check(sep and prefix not in ("", ".", "..") and not re.search(r"[\\:\x00-\x1f]", prefix)
               and row.filename == row.orig_filename and (root is None or prefix == root)
               and name not in entries and row.flag_bits in (0, 8, 0x800, 0x808)
               and row.compress_type == zipfile.ZIP_STORED and row.compress_size == row.file_size
               and row.extract_version <= 45 and row.external_attr >> 28 in (0, 8)
               and 0 <= row.header_offset < offset)
        size += row.file_size
        _check(size <= limit)
        entries[name], root = row, prefix
    required = {"data.pkl", "version", "byteorder"}
    optional = {".format_version", ".storage_alignment", ".data/serialization_id"}
    files = set(entries) - optional - required
    _check(required <= entries.keys() and 0 < entries["data.pkl"].file_size <= _HEADER_LIMIT
           and files and files == {f"data/{i}" for i in range(len(files))})
    for name, value in (("version", b"3\n"), ("byteorder", b"little"),
                        (".format_version", b"1"), (".storage_alignment", _ALIGNMENT)):
        if name in entries:
            _check(entries[name].file_size == len(value) and archive.read(entries[name]) == value)
    serial = entries.get(".data/serialization_id")
    if serial:
        _check(serial.file_size == 40 and archive.read(serial).isdigit())
    return entries, {name[5:]: entries[name].file_size for name in files}


class _Layout:
    """Bounded protocol-2 data reader. No executable expressions are accepted."""

    def __init__(self, data, sizes):
        self.input = io.BytesIO(data)
        self.sizes = sizes
        self.used = set()
        self.stack = []
        self.marks = []
        self.memo = []

    def _read(self, n):
        value = self.input.read(n)
        _check(len(value) == n)
        return value

    def _number(self, n, signed=False):
        return int.from_bytes(self._read(n), "little", signed=signed)

    def _top(self):
        _check(len(self.stack) > (self.marks[-1] if self.marks else 0))
        return self.stack[-1]

    def _pop(self):
        self._top()
        return self.stack.pop()

    def _group(self):
        _check(self.marks)
        start = self.marks.pop()
        values = self.stack[start:]
        del self.stack[start:]
        return values

    def _symbol(self):
        words = []
        for _ in range(2):
            line = self.input.readline(64)
            _check(line.endswith(b"\n"))
            words.append(line[:-1])
        name = tuple(words)
        _check(name in (_ORDERED, _TENSOR) or name[0] == b"torch" and name[1] in _STORAGE)
        return _Symbol(name)

    def _storage(self, args):
        _check(type(args) is tuple and len(args) == 5)
        tag, kind, key, location, count = args
        _check(tag == "storage" and isinstance(kind, _Symbol) and kind.name[0] == b"torch"
               and type(key) is str and key in self.sizes and key not in self.used
               and type(location) is str and re.fullmatch(r"cpu|cuda:[0-9]{1,3}", location)
               and type(count) is int and count > 0)
        dtype = _STORAGE[kind.name[1]]
        _check(count * _ELEMENT_BYTES[dtype] == self.sizes[key])
        self.used.add(key)
        return _Storage(key, dtype, count)

    def _record(self):
        args, token = self._pop(), self._pop()
        _check(isinstance(token, _Symbol) and type(args) is tuple)
        if token.name == _ORDERED:
            _check(not args)
            return {}
        _check(token.name == _TENSOR and len(args) == 6)
        store, offset, shape, stride, gradients, hooks = args
        _check(isinstance(store, _Storage) and type(offset) is int and offset == 0
               and type(shape) is tuple and len(shape) <= 2
               and all(type(n) is int and 1 <= n <= 2**42 for n in shape)
               and math.prod(shape) == store.elements and type(stride) is tuple
               and all(type(n) is int for n in stride)
               and stride == tuple(math.prod(shape[i + 1:]) for i in range(len(shape)))
               and gradients is False and type(hooks) is dict and not hooks)
        return TensorSpec(store.key, store.dtype, shape)

    def _metadata(self):
        # OrderedDict's state_dict() metadata only describes module versions.
        attrs = self._pop()
        _check(type(self._top()) is dict and type(attrs) is dict and set(attrs) == {"_metadata"})
        modules = attrs["_metadata"]
        _check(type(modules) is dict and all(
            type(k) is str and type(v) is dict and set(v) == {"version"} and
            type(v["version"]) is int and 0 <= v["version"] <= 100 for k, v in modules.items()))

    def parse(self):
        _check(self._read(2) == b"\x80\x02")
        for _ in range(2_000_000):
            op = self._read(1)
            if op == b".":
                _check(not self.input.read(1) and not self.marks and len(self.stack) == 1
                       and self.used == self.sizes.keys())
                return self.stack[0]
            if op == b"(":
                _check(len(self.marks) < 32)
                self.marks.append(len(self.stack))
            elif op == b"}":
                self.stack.append({})
            elif op == b"]":
                self.stack.append([])
            elif op == b")":
                self.stack.append(())
            elif op in (b"N", b"\x88", b"\x89"):
                self.stack.append({b"N": None, b"\x88": True, b"\x89": False}[op])
            elif op in (b"K", b"M", b"J"):
                self.stack.append(self._number({b"K": 1, b"M": 2, b"J": 4}[op], op == b"J"))
            elif op == b"\x8a":
                size = self._number(1)
                _check(size <= 17)
                self.stack.append(self._number(size, True))
            elif op == b"G":
                self.stack.append(struct.unpack(">d", self._read(8))[0])
            elif op == b"X":
                size = self._number(4)
                _check(size <= 1024)
                self.stack.append(self._read(size).decode("utf-8"))
            elif op in (b"q", b"r"):
                index = self._number(1 if op == b"q" else 4)
                _check(index == len(self.memo) < _MAX_NODES)
                self.memo.append(self._top())
            elif op in (b"h", b"j"):
                index = self._number(1 if op == b"h" else 4)
                _check(index < len(self.memo))
                value = self.memo[index]
                # Shared strings and numeric hyperparameter tuples are sufficient.
                # Mutable aliases, storage aliases, recursive graphs are forbidden.
                _check(type(value) in (str, _Symbol) or type(value) is tuple and len(value) <= 3
                       and all(type(x) in (int, float) for x in value))
                self.stack.append(value)
            elif op in (b"t", b"\x85", b"\x86", b"\x87"):
                if op == b"t":
                    values = self._group()
                    _check(len(values) <= 6)
                else:
                    values = [self._pop() for _ in range(op[0] - 0x84)][::-1]
                self.stack.append(tuple(values))
            elif op in (b"s", b"u"):
                values = self._group() if op == b"u" else [self._pop(), self._pop()][::-1]
                dest = self._top()
                _check(type(dest) is dict and len(values) % 2 == 0 and len(dest) + len(values) // 2 <= _MAX_FILES)
                for k, v in zip(values[::2], values[1::2]):
                    _check((type(k) is str or type(k) is int and 0 <= k < _MAX_FILES) and k not in dest)
                    dest[k] = v
            elif op in (b"a", b"e"):
                values = self._group() if op == b"e" else [self._pop()]
                dest = self._top()
                _check(type(dest) is list and len(dest) + len(values) <= _MAX_FILES)
                dest.extend(values)
            elif op == b"c":
                self.stack.append(self._symbol())
            elif op == b"Q":
                self.stack.append(self._storage(self._pop()))
            elif op == b"R":
                self.stack.append(self._record())
            elif op == b"b":
                self._metadata()
            else:
                raise ValueError
            _check(len(self.stack) < _MAX_NODES)
        raise ValueError


def _tree(value, tensor, depth=0):
    _check(depth <= 24)
    if type(value) is TensorSpec:
        return tensor(value)
    if type(value) is dict:
        return {k: _tree(v, tensor, depth + 1) for k, v in value.items()}
    if type(value) in (list, tuple):
        return type(value)(_tree(v, tensor, depth + 1) for v in value)
    _check(value is None or type(value) in (str, int, float, bool))
    return value


def read_legacy(path, limit, validate, *, maximum=_MAX_FILES, inspect_only=False):
    """Check all records before allocating CPU tensors. No extraction to disk."""
    try:
        with path.open("rb") as stream:
            size = stream.seek(0, 2)
            _check(0 < size <= limit and sys.byteorder == "little")
            count, offset = _directory(stream, size, maximum)
            with zipfile.ZipFile(stream) as archive:
                entries, sizes = _entries(archive, stream, count, offset, limit)
                layout = _Layout(archive.read(entries["data.pkl"]), sizes).parse()
                seen = set()

                def inspect(spec):
                    _check(spec.key not in seen)
                    seen.add(spec.key)
                    return spec

                _check(type(layout) is dict)
                _tree(layout, inspect)
                _check(seen == sizes.keys())
                validate(layout)
                if inspect_only:
                    return layout
                import torch
                from .runtime import require_ram

                dtypes = {"F32": torch.float32, "U8": torch.uint8, "F16": torch.float16, "BF16": torch.bfloat16}
                require_ram(sum(sizes.values()) + (16 << 20))

                def materialize(spec):
                    buffer = bytearray(sizes[spec.key])
                    view = memoryview(buffer)
                    with archive.open(entries["data/" + spec.key]) as source:
                        for first in range(0, len(view), 1 << 20):
                            part = view[first:first + (1 << 20)]
                            _check(source.readinto(part) == len(part))
                        _check(not source.read(1))
                    return torch.frombuffer(buffer, dtype=dtypes[spec.dtype]).reshape(spec.shape)

                return _tree(layout, materialize)
    except (OSError, EOFError, KeyError, TypeError, RecursionError, struct.error,
            NotImplementedError, RuntimeError, zipfile.BadZipFile) as exc:
        raise ValueError("Архив состояния обучения не соответствует формату Forge.") from exc
