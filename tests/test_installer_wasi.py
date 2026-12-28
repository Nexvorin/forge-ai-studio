"""Static and synthetic WASI checks. No Wasmtime, guest or external download is used."""
import hashlib
from io import BytesIO
import os
from types import SimpleNamespace
import zipfile

import pytest

from forge.data import _wasi


def archive(entries):
    data = BytesIO()
    with zipfile.ZipFile(data, "w") as out:
        for name, value in entries.items():
            out.writestr(name, value)
    return data.getvalue()


def pin(data):
    return len(data), hashlib.sha256(data).hexdigest()


def test_explicit_sync_cranelift_profile():
    written = {}
    supported = {
        "strategy", "consume_fuel", "epoch_interruption", "parallel_compilation",
        "cranelift_opt_level", "wasm_threads", "shared_memory", "wasm_memory64",
        "wasm_multi_memory", "wasm_component_model", "wasm_component_model_map",
        "wasm_component_model_implements", "wasm_stack_switching", "wasm_exceptions",
        "wasm_gc", "wasm_function_references",
    }
    settings = {key: property(fset=lambda self, value, k=key: written.update({k: value})) for key in supported}
    _wasi._configuration(SimpleNamespace(Config=type("Config", (), settings)))
    expected = dict.fromkeys(supported, False)
    expected.update(strategy="cranelift", cranelift_opt_level="none", consume_fuel=True, epoch_interruption=True)
    assert written == expected
    for missing in ("strategy", "wasm_threads", "wasm_component_model", "wasm_gc"):
        partial = {k: v for k, v in settings.items() if k != missing}
        with pytest.raises(ValueError):
            _wasi._configuration(SimpleNamespace(Config=type("Config", (), partial)))


@pytest.mark.parametrize("bad", ["../outside", "wasmtime/../other", "wasmtime:stream", "wasmtime/CON.txt",
                                 "wasmtime//abc", "wasmtime/...", "WASMTIME/__init__.py"])
def test_wheel_paths_are_preflighted(bad):
    blob = archive({"wasmtime/__init__.py": b"", bad: b""})
    with zipfile.ZipFile(BytesIO(blob)) as wheel, pytest.raises(ValueError):
        _wasi._wheel_entries(wheel)


def test_guest_pin_and_core_module_header(monkeypatch):
    core = b"\0asm\x01\0\0\0"
    monkeypatch.setattr(_wasi, "_PYTHON_WASM", pin(core))
    with zipfile.ZipFile(BytesIO(archive({"python.wasm": core}))) as guest:
        assert _wasi._guest_wasm(guest) == core
    for other in (core + b"x", b"\0asm\r\0\x01\0", b"unexpect", b""):
        with zipfile.ZipFile(BytesIO(archive({"python.wasm": other}))) as guest, pytest.raises(ValueError):
            _wasi._guest_wasm(guest)
    monkeypatch.setattr(_wasi, "_PYTHON_WASM", pin(b"\0asm\r\0\x01\0"))
    with zipfile.ZipFile(BytesIO(archive({"python.wasm": b"\0asm\r\0\x01\0"}))) as guest, pytest.raises(ValueError):
        _wasi._guest_wasm(guest)


def test_only_core_wasi_functions_and_unshared_memory():
    class Func:
        params = ()
        results = ()

    class Memory:
        is_64 = False
        is_shared = False

    api = SimpleNamespace(FuncType=Func, MemoryType=Memory)
    item = SimpleNamespace(module="wasi_snapshot_preview1", type=Func())
    memory = SimpleNamespace(name="memory", type=Memory())
    start = SimpleNamespace(name="_start", type=Func())
    module = SimpleNamespace(imports=[item], exports=[start, memory])
    _wasi._core_api(api, module)
    for obj, key, value in ((item, "module", "external"), (item, "type", Memory()),
                            (memory.type, "is_shared", True), (memory.type, "is_64", True),
                            (start.type, "params", ["value"])):
        old = getattr(obj, key)
        setattr(obj, key, value)
        with pytest.raises(ValueError):
            _wasi._core_api(api, module)
        setattr(obj, key, old)


def test_no_cross_thread_caller_and_no_external_payload(monkeypatch):
    gate = _wasi._Bootstrap(b"", object())
    original = gate.owner
    monkeypatch.setattr(_wasi, "get_ident", lambda: original + 1)
    with pytest.raises(RuntimeError):
        gate.install(None, None)
    with pytest.raises(RuntimeError):
        gate._call("fd_read", None, 0)
    monkeypatch.setattr(_wasi, "verify", lambda: pytest.fail("A bad request must stop before loading Wasmtime"))
    for data in ({}, {"wasm": "unknown"}, {"code": "import os", "tests": [], "function": "sample"}):
        with pytest.raises(ValueError):
            _wasi._worker(data)
    with pytest.raises(ValueError):
        _wasi._worker({"unexpected": True}, probe=True)


@pytest.mark.skipif(os.name != "nt", reason="Windows path validation")
def test_wasi_synthetic_install_is_atomic_and_refuses_existing_folder(tmp_path, monkeypatch):
    source = tmp_path / "input"
    source.mkdir()
    target = tmp_path / "sandbox"
    monkeypatch.setattr(_wasi, "_ROOT", target)
    core = b"\0asm\x01\0\0\0"
    monkeypatch.setattr(_wasi, "_PYTHON_WASM", pin(core))
    wheel = archive({"wasmtime/__init__.py": b"# intentionally empty"})
    guest = archive({"python.wasm": core, "LICENSE": b"synthetic"})
    (source / _wasi._WHEEL).write_bytes(wheel)
    (source / _wasi._GUEST).write_bytes(guest)
    monkeypatch.setattr(_wasi, "_DIGESTS", {_wasi._WHEEL: pin(wheel), _wasi._GUEST: pin(guest)})
    with monkeypatch.context() as tx:
        tx.setattr(_wasi, "_PYTHON_WASM", pin(b"changed"))
        with pytest.raises(ValueError):
            _wasi._install(source)
        assert not target.exists() and not list(tmp_path.glob("wasi-*"))
    _wasi._install(source)
    assert _wasi.verify() == guest
    with pytest.raises(FileExistsError):
        _wasi._install(source)
    (target / "packages/wasmtime/__init__.py").write_bytes(b"modified")
    with pytest.raises(ValueError):
        _wasi.verify()
