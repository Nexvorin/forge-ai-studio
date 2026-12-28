"""Single-use WASI worker and offline installer. Only pinned, local release files are loaded."""
import ast
import functools
import hashlib
import io
import json
import math
import os
from pathlib import Path
import re
import stat
import struct
import sys
import tempfile
from threading import Timer, get_ident, main_thread
import zipfile


_MAX_SOURCE = 4096
_MAX_CASES = 8

# The allowlist defines the teaching subset. Isolation is provided separately by Wasmtime.
_NODES = (
    ast.Module, ast.FunctionDef, ast.arguments, ast.arg, ast.Return, ast.Expr, ast.Assign, ast.AnnAssign,
    ast.AugAssign, ast.If, ast.IfExp, ast.For, ast.While, ast.Break, ast.Continue, ast.Pass, ast.BoolOp,
    ast.BinOp, ast.UnaryOp, ast.Compare, ast.Call, ast.Name, ast.Load, ast.Store, ast.Constant, ast.List,
    ast.Tuple, ast.Dict, ast.Set, ast.Subscript, ast.Slice, ast.ListComp, ast.GeneratorExp, ast.comprehension,
    ast.And, ast.Or, ast.Not, ast.Add, ast.Sub, ast.Mult, ast.Div, ast.FloorDiv, ast.Mod, ast.Pow,
    ast.UAdd, ast.USub, ast.Eq, ast.NotEq, ast.Lt, ast.LtE, ast.Gt, ast.GtE, ast.In, ast.NotIn,
    ast.Is, ast.IsNot, ast.Attribute,
)
_BUILTINS = {
    "len", "sum", "min", "max", "abs", "sorted", "range", "str", "int", "float", "bool", "all", "any",
    "enumerate", "zip", "round", "reversed", "list", "tuple", "set", "dict", "ord", "chr", "divmod",
}
_METHODS = {
    "append", "extend", "split", "lower", "upper", "join", "strip", "count", "replace", "startswith",
    "endswith", "reverse", "sort", "index", "isdigit", "isalpha",
}


def _value(value, depth=0):
    if value is None or type(value) is bool:
        return True
    if type(value) is str:
        return len(value.encode("utf-8")) <= 1024
    if type(value) is int:
        return value.bit_length() <= 63
    if type(value) is float:
        return math.isfinite(value)
    return (type(value) is list and depth < 2 and len(value) <= 32
            and all(_value(v, depth + 1) for v in value))


def _validated(code, function, tests):
    if (type(code) is not str or not 1 <= len(code.encode("utf-8")) <= _MAX_SOURCE
            or type(function) is not str or not function.isidentifier() or len(function) > 64
            or function.startswith("_") or function in _BUILTINS | {"print", "ascii", "open", "input"}
            or type(tests) is not list or not 1 <= len(tests) <= _MAX_CASES):
        raise ValueError
    code = code.strip()
    fenced = re.fullmatch(r"\x60{3}(?:python|py)?[ \t]*\r?\n(.*?)\r?\n\x60{3}", code, re.I | re.S)
    if fenced:
        code = fenced.group(1)
    tree = ast.parse(code)
    if len(tree.body) != 1 or not isinstance(tree.body[0], ast.FunctionDef):
        raise ValueError
    entry = tree.body[0]
    args = entry.args
    if (entry.name != function or entry.decorator_list or entry.type_params or args.defaults or args.kwonlyargs
            or args.kwarg or args.vararg or any(a.arg.startswith("__") for a in args.posonlyargs + args.args)):
        raise ValueError
    for count, node in enumerate(ast.walk(tree), 1):
        if count > 256 or type(node) not in _NODES:
            raise ValueError
        if isinstance(node, ast.FunctionDef) and node is not entry:
            raise ValueError
        if isinstance(node, ast.Name) and node.id.startswith("__"):
            raise ValueError
        if isinstance(node, ast.Attribute) and node.attr not in _METHODS:
            raise ValueError
        if isinstance(node, ast.Call):
            call = node.func
            if not (isinstance(call, ast.Attribute)
                    or isinstance(call, ast.Name) and (call.id in _BUILTINS or call.id == function)):
                raise ValueError
    for case in tests:
        if type(case) is not dict or case.keys() != {"args", "expected"}:
            raise ValueError
        values = case["args"]
        if (type(values) is not list or len(values) != len(args.args) + len(args.posonlyargs) or len(values) > 8
                or not all(_value(v) for v in values) or not _value(case["expected"])
                or len(ascii(case["expected"])) > 4000 or len(ascii(values)) > 8192):
            raise ValueError
    return {"code":code, "function":function, "tests":tests}


def _runtime_root():
    configured = os.environ.get("FORGE_WASI_ROOT")
    if configured:
        return Path(configured)
    if __package__:
        from forge.paths import AI
    else:
        # Standalone offline installer and isolated worker cannot import project modules.
        AI = Path(os.environ.get("FORGE_AI_ROOT") or
                  Path(os.environ.get("LOCALAPPDATA", Path.home())) / "ForgeAIStudio" / "Data")
    return AI / "Runtimes" / "ForgeStudio-WASI"


_ROOT = _runtime_root()
_WHEEL = "wasmtime-51.0.0-py3-none-win_amd64.whl"
_GUEST = "python-3.15.3-wasi_sdk-33.zip"
_DIGESTS = {
    _WHEEL:(8013557, "ee0f1c5da515e1b8caaeb755102421a610704777830771d06290fb1e37a9cc49"),
    _GUEST:(15567881, "5c16423350e8ea3fc91d197ba17a3bff79e3ff17e4378c8e47f8f69be277ae09"),
}
_MEMORY = 64 << 20
_OUTPUT = 4096
_FUEL = 240_000_000
_PYTHON_WASM = (32_520_953, "2b7e7e868a882c0ab926ff1c08ac0928c1185764267a56076588e6bdbac7c091")


def _plain(path, *, missing_ok=False):
    import ctypes

    if (os.name != "nt" or not path.is_absolute() or path.drive.startswith("\\") or ".." in path.parts
            or any(":" in p or p.endswith((" ", ".")) or Path(p).is_reserved() for p in path.parts[1:])
            or ctypes.windll.kernel32.GetDriveTypeW(path.anchor) == 4):
        raise ValueError("Для WASI нужен локальный путь Windows")
    for p in [*reversed(path.parents), path]:
        try:
            info = p.lstat()
        except FileNotFoundError:
            if missing_ok:
                break
            raise
        if (info.st_file_attributes & stat.FILE_ATTRIBUTE_REPARSE_POINT
                or not stat.S_ISDIR(info.st_mode) and (not stat.S_ISREG(info.st_mode) or info.st_nlink != 1)):
            raise ValueError("Недопустимый путь к среде WASI")
    return path


def _archive(path, size, digest):
    if os.name != "nt" or _plain(path).stat().st_size != size:
        raise ValueError("Не найдена подходящая версия WASI для Windows x64")
    with path.open("rb") as stream:
        data = stream.read(size + 1)
    if len(data) != size or hashlib.sha256(data).hexdigest() != digest:
        raise ValueError("Нарушена целостность архива WASI")
    return data


def _files(root):
    """Deny extra Python modules, bytecode, native libraries and links in the import tree."""
    pending = [_plain(root)]
    count = 0
    while pending:
        for item in pending.pop().iterdir():
            count += 1
            if count > 8192 or len(item.relative_to(root).parts) > 24:
                raise ValueError("Недопустимый размер структуры Wasmtime")
            if _plain(item).is_dir():
                pending.append(item)
            else:
                yield item


def _wheel_entries(wheel):
    """Preflight the pinned wheel before creating any directories or loading native code."""
    entries = wheel.infolist()
    if not 1 <= len(entries) <= 4096 or sum(item.file_size for item in entries) > 96 << 20:
        raise ValueError("Недопустимый размер пакета Wasmtime")
    files, seen = {}, set()
    for item in entries:
        name = item.filename.removesuffix("/")
        parts = name.split("/")
        if (item.orig_filename != item.filename or name.casefold() in seen or len(parts) > 24
                or item.flag_bits & 1 or item.file_size > 64 << 20
                or stat.S_IFMT(item.external_attr >> 16) not in (0, stat.S_IFDIR, stat.S_IFREG)
                or item.external_attr & 0x400 or any(not re.fullmatch(r"[a-zA-Z0-9._+-]{1,160}", part)
                    or part.endswith(".") or re.match(r"^(?:CON|PRN|AUX|NUL|(?:COM|LPT)[0-9])(?:\.|$)",
                                                      part, re.IGNORECASE) for part in parts)):
            raise ValueError("Недопустимая структура пакета Wasmtime")
        seen.add(name.casefold())
        if not item.is_dir():
            files[name] = item
    if "wasmtime/__init__.py" not in files:
        raise ValueError("Не найден модуль Wasmtime")
    return files


def _guest_wasm(guest):
    """Only this exact CPython core module is eligible for compilation."""
    size, sha = _PYTHON_WASM
    members = guest.infolist()
    if (len(members) > 24_000 or sum(item.file_size for item in members) > 192 << 20
            or sum(entry.filename == "python.wasm" for entry in members) != 1
            or guest.getinfo("python.wasm").file_size != size):
        raise ValueError("Недопустимый архив Python для WASI")
    data = guest.read("python.wasm")
    if (len(data) != size or data[:8] != b"\0asm\x01\0\0\0"
            or hashlib.sha256(data).hexdigest() != sha):
        raise ValueError("Не удалось проверить модуль Python для WASI")
    return data


def verify(root=None):
    root = _ROOT if root is None else root
    archives = {name:_archive(root / name, *spec) for name, spec in _DIGESTS.items()}
    packages = root / "packages"
    with zipfile.ZipFile(io.BytesIO(archives[_WHEEL])) as wheel:
        expected = _wheel_entries(wheel)
        if {path.relative_to(packages).as_posix() for path in _files(packages)} != set(expected):
            raise ValueError("Состав пакета Wasmtime изменён")
        for name, info in expected.items():
            path = packages / name
            if path.stat().st_size != info.file_size or path.read_bytes() != wheel.read(info):
                raise ValueError("Файл Wasmtime отличается от проверенного выпуска")
    with zipfile.ZipFile(io.BytesIO(archives[_GUEST])) as guest:
        _guest_wasm(guest)
    return archives[_GUEST]


def _install(source):
    """One-time offline installation in a new directory, without pip or scripts from the downloaded files."""
    if os.name != "nt" or not source.is_absolute() or source.drive.startswith("\\"):
        raise ValueError("Нужен абсолютный путь к локальному каталогу архивов Windows")
    archives = {name:_archive(source / name, *spec) for name, spec in _DIGESTS.items()}
    _plain(_ROOT, missing_ok=True)
    if _ROOT.exists():
        raise FileExistsError("Папка WASI уже существует")
    _ROOT.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=_plain(_ROOT.parent), prefix="wasi-") as scratch:
        stage = Path(scratch) / "runtime"
        stage.mkdir()
        for name, content in archives.items():
            with (stage / name).open("xb") as fh:
                fh.write(content)
        with zipfile.ZipFile(io.BytesIO(archives[_WHEEL])) as wheel:
            for name, info in _wheel_entries(wheel).items():
                target = _plain(stage / "packages" / name, missing_ok=True)
                target.parent.mkdir(parents=True, exist_ok=True)
                with target.open("xb") as fh:
                    fh.write(wheel.read(info))
        with zipfile.ZipFile(io.BytesIO(archives[_GUEST])) as guest:
            _guest_wasm(guest)
            if guest.getinfo("LICENSE").file_size > 2 << 20:
                raise ValueError("Недопустимый размер лицензии Python")
            with (stage / "LICENSE-Python.txt").open("xb") as fh:
                fh.write(guest.read("LICENSE"))
        verify(stage)
        stage.rename(_ROOT)


def _encodings(guest):
    # CPython's bootstrap needs encodings. A tiny virtual archive avoids all host directory preopens.
    memory = io.BytesIO()
    with zipfile.ZipFile(memory, "w") as package:
        for module in ("__init__", "aliases", "ascii", "utf_8", "latin_1", "cp437"):
            path = f"encodings/{module}.py"
            package.writestr(path, guest.read("lib/python3.15/" + path))
    return memory.getvalue()


class _Bootstrap:
    """WASIp1 callbacks: fd 3 is a synthetic directory, fd 4 is its only read-only in-memory file.

    Neither fd points to an OS handle. Before the first submitted statement, close(3)
    permanently revokes access. Only capped writes to stdout/stderr then succeed.
    """

    _PREFIX = b"/usr/local/lib"
    _NATIVE = {
        "args_get", "args_sizes_get", "environ_get", "environ_sizes_get", "clock_res_get",
        "clock_time_get", "random_get", "proc_exit", "sched_yield",
    }

    def __init__(self, library, engine):
        self.owner = get_ident()
        self.library = library
        self.engine = engine
        self.position = None
        self.started = False
        self.limited = False
        self.stdout = bytearray()
        self.stderr = bytearray()

    def install(self, linker, module):
        if self.owner != get_ident():
            raise RuntimeError("Нарушена изоляция работника WASI")
        linker.allow_shadowing = True
        for imp in module.imports:
            if imp.module != "wasi_snapshot_preview1":
                raise ValueError("Неподдерживаемый системный интерфейс")
            if imp.name not in self._NATIVE:
                linker.define_func(imp.module, imp.name, imp.type,
                                   functools.partial(self._call, imp.name), access_caller=True)

    def _call(self, op, caller, fd, *args):
        if self.owner != get_ident():
            raise RuntimeError("Недопустимая смена потока WASI")
        memory = caller["memory"]

        def read(ptr, size):
            if ptr < 0 or not 0 <= size <= _OUTPUT or ptr + size > memory.data_len(caller):
                raise IndexError
            return memory.read(caller, ptr, ptr + size)

        def write(ptr, data):
            if ptr < 0 or ptr + len(data) > memory.data_len(caller):
                raise IndexError
            if data:
                memory.write(caller, data, ptr)
            return 0

        def filestat(kind):
            return struct.pack("<QQB7xQQQQQ", 1, 2, kind, 1, len(self.library), 0, 0, 0)

        if op == "fd_write" and fd in (1, 2):
            vector, count, written = args
            if not 0 <= count <= 64:
                return 28   # EINVAL
            total = 0
            for ptr, size in struct.iter_unpack("<II", read(vector, count * 8)):
                if size > _OUTPUT - len(self.stdout) - len(self.stderr):
                    self.limited = True
                    self.engine.increment_epoch()
                    return 29
                (self.stdout if fd == 1 else self.stderr).extend(read(ptr, size))
                total += size
            return write(written, struct.pack("<I", total))
        if self.started:
            return 8        # EBADF, also for socket and path operations
        if op == "fd_fdstat_get" and fd in (0, 1, 2):
            return write(args[0], struct.pack("<B7xQQ", 2, 64 if fd else 0, 0))
        if op == "fd_filestat_get" and fd in (0, 1, 2):
            return write(args[0], filestat(2))
        if fd == 3:
            if op == "fd_fdstat_get":
                return write(args[0], struct.pack("<B7xQQ", 3, (1 << 13) | (1 << 18), 38 | (1 << 21)))
            if op == "fd_prestat_get":
                return write(args[0], struct.pack("<II", 0, len(self._PREFIX)))
            if op == "fd_prestat_dir_name":
                return write(args[0], self._PREFIX[:args[1]])
            if op == "fd_close":
                self.library = b""
                self.position = None
                self.started = True
                self.stderr.clear()   # Bootstrap warns about deliberately absent site directories.
                return 0
            if op in ("path_open", "path_filestat_get"):
                if read(args[1], args[2]) != b"python315.zip":
                    return 44   # ENOENT
                if op == "path_filestat_get":
                    return write(args[-1], filestat(4))
                if args[3] or self.position is not None:
                    return 76   # ENOTCAPABLE
                self.position = 0
                return write(args[-1], struct.pack("<I", 4))
        if fd != 4 or self.position is None:
            return 8
        if op == "fd_filestat_get":
            return write(args[0], filestat(4))
        if op == "fd_seek":
            offset, whence, result = args
            if whence not in (0, 1, 2):
                return 28
            pos = (0, self.position, len(self.library))[whence] + offset
            if pos < 0:
                return 28
            self.position = pos
            return write(result, struct.pack("<Q", pos))
        if op == "fd_tell":
            return write(args[0], struct.pack("<Q", self.position))
        if op == "fd_read" and args[1] == 1:
            ptr, count = struct.unpack("<II", read(args[0], 8))
            block = self.library[self.position:self.position + count]
            write(ptr, block)
            self.position += len(block)
            return write(args[-1], struct.pack("<I", len(block)))
        if op == "fd_close":
            self.position = None
            return 0
        return 8


_PROBE = """
import posix
assert not posix.environ
for action in (lambda: open('/usr/local/lib/python315.zip','rb'), lambda: posix.listdir('/'),
               lambda: posix.read(0, 1), lambda: posix.stat('.'), lambda: posix.fstat(3)):
    try:
        action()
    except OSError:
        continue
    raise AssertionError
try:
    import socket
except ImportError:
    print('closed')
"""


def _case(wt, engine, module, library, code, expected):
    gate = _Bootstrap(library, engine)
    terminated = False
    with wt.Linker(engine) as linker, wt.Store(engine) as store:
        linker.define_wasi()
        gate.install(linker, module)
        wasi = wt.WasiConfig()
        # No inherit_* or preopen_dir. The only file ever visible lives in memory.
        wasi.argv = ["python", "-I", "-S", "-B", "-c", "import posix\nposix.close(3)\ndel posix\n" + code]
        store.set_limits(memory_size=_MEMORY, table_elements=100000, instances=1, memories=1, tables=2)
        store.set_wasi(wasi)
        store.set_fuel(_FUEL)
        store.set_epoch_deadline(1)
        timer = Timer(1.0, engine.increment_epoch)
        timer.start()
        try:
            instance = linker.instantiate(store, module)
            instance.exports(store)["_start"](store)
        except wt.ExitTrap as exc:
            terminated = exc.code != 0
        except wt.Trap:
            gate.limited = True
        finally:
            timer.cancel()
            timer.join()
    if gate.limited or b"MemoryError" in gate.stderr:
        return "limit", gate.started
    if not gate.started:
        return "error", False
    if terminated or gate.stderr or gate.stdout != expected:
        return "failed", True
    return "passed", True


def _configuration(wt):
    """Require the reviewed synchronous core-module profile. No component linker or Winch."""
    cfg = wt.Config()
    required = ("strategy", "consume_fuel", "epoch_interruption", "parallel_compilation",
                "cranelift_opt_level", "wasm_threads", "shared_memory", "wasm_memory64",
                "wasm_multi_memory", "wasm_component_model", "wasm_component_model_map",
                "wasm_component_model_implements", "wasm_stack_switching", "wasm_exceptions",
                "wasm_gc", "wasm_function_references")
    for name in required:
        descriptor = getattr(type(cfg), name, None)
        if not isinstance(descriptor, property) or descriptor.fset is None:
            raise ValueError("Нет обязательного параметра Wasmtime")
    cfg.strategy = "cranelift"
    cfg.consume_fuel = True
    cfg.epoch_interruption = True
    cfg.parallel_compilation = False
    cfg.cranelift_opt_level = "none"
    cfg.wasm_threads = False
    cfg.shared_memory = False
    cfg.wasm_memory64 = False
    cfg.wasm_multi_memory = False
    cfg.wasm_component_model_map = False
    cfg.wasm_component_model_implements = False
    cfg.wasm_component_model = False
    cfg.wasm_stack_switching = False
    cfg.wasm_exceptions = False
    cfg.wasm_gc = False
    cfg.wasm_function_references = False
    return cfg


def _core_api(wt, module):
    """The pinned Python guest uses the synchronous WASI preview 1 API only."""
    imports = module.imports
    if not 1 <= len(imports) <= 128 or any(
            item.module != "wasi_snapshot_preview1" or not isinstance(item.type, wt.FuncType)
            for item in imports):
        raise ValueError("Недопустимый интерфейс модуля WASI")
    exports = {item.name: item.type for item in module.exports}
    memory, start = exports.get("memory"), exports.get("_start")
    if (not isinstance(memory, wt.MemoryType) or memory.is_64 or memory.is_shared
            or not isinstance(start, wt.FuncType) or start.params or start.results):
        raise ValueError("Не удалось проверить точку входа WASI")


def _worker(request, probe=False):
    if probe:
        if request != {}:
            raise ValueError("Неверный запрос проверки WASI")
    else:
        if type(request) is not dict or set(request) != {"code", "tests", "function"}:
            raise ValueError("Неверная структура задания WASI")
        # Revalidate at the process boundary, even when invoked independently of Studio.
        request = _validated(request["code"], request["function"], request["tests"])
    archive = verify()
    with zipfile.ZipFile(io.BytesIO(archive)) as guest:
        wasm = _guest_wasm(guest)
        library = _encodings(guest)
    if "wasmtime" in sys.modules:
        raise ValueError("Для WASI нужен отдельный процесс")
    packages = _plain(_ROOT / "packages")
    sys.path.insert(0, str(packages))
    import wasmtime as wt

    if Path(wt.__file__) != packages / "wasmtime/__init__.py":
        raise ValueError("Недопустимый источник Wasmtime")
    cfg = _configuration(wt)
    result = {"status":"passed", "executed":False, "cases":[]}
    with wt.Engine(cfg) as engine:
        wt.Module.validate(engine, wasm)
        with wt.Module(engine, wasm) as module:
            _core_api(wt, module)
            return _evaluate(wt, engine, module, library, request, probe, result)


def _evaluate(wt, engine, module, library, request, probe, result):
    # Store, Caller and guest functions never leave this thread. The epoch
    # deadline timer has access only to the engine's thread-safe epoch counter.
    if get_ident() != main_thread().ident:
        raise RuntimeError("Для WASI нужен главный поток")
    if probe:
        status, executed = _case(wt, engine, module, library, _PROBE, b"closed\n")
        return {"status":status, "executed":executed}
    for index, case in enumerate(request["tests"], 1):
        arguments = ", ".join(ascii(value) for value in case["args"])
        # Expected values remain outside the guest and results never enter logs.
        body = request["code"] + "\nprint(ascii(" + request["function"] + "(" + arguments + ")))"
        expected = (ascii(case["expected"]) + "\n").encode("ascii")
        status, executed = _case(wt, engine, module, library, body, expected)
        result["executed"] |= executed
        result["cases"].append({"index":index, "passed":status == "passed"})
        if status != "passed":
            result["status"] = status
        if status in ("limit", "error"):
            break
    return result


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--install":
        _install(Path(sys.argv[2]))
        print("WASI OK")
    elif (sys.argv[1:] in (["--worker"], ["--probe"]) and sys.flags.isolated and sys.flags.no_site
          and sys.flags.dont_write_bytecode):
        data = sys.stdin.buffer.read(256 * 1024 + 1)
        if len(data) > 256 * 1024:
            sys.exit(2)
        payload = json.loads(data)
        print(json.dumps(_worker(payload, sys.argv[1] == "--probe")))
    else:
        sys.exit(2)
