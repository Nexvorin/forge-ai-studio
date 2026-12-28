"""Only dummy, test-pinned ZIPs are used. No network or execution."""
import hashlib
import os
from io import BytesIO
from types import SimpleNamespace
import zipfile

import pytest

from forge import optional_runtime as runtime, runners
from forge.ml import install_gguf as converter
from forge.store import Store

pytestmark = pytest.mark.skipif(os.name != "nt", reason="Forge provisions the components for Windows")


@pytest.fixture
def local(tmp_path, monkeypatch):
    folder = tmp_path / "offline"
    monkeypatch.setattr(runners, "LLAMA_FOLDER", folder)
    monkeypatch.setattr(converter, "HOME", folder)
    monkeypatch.setattr(converter, "EMBEDDED", True)
    def deny(*args, **kwargs):
        pytest.fail("Provisioning must not invoke programs or use the network")
    monkeypatch.setattr(runners.subprocess, "Popen", deny)
    monkeypatch.setattr(converter.urllib.request, "build_opener", deny)
    monkeypatch.setattr(converter.runpy, "run_path", deny)
    store = Store(tmp_path/"lab").initialize()
    data = {n:b"synthetic component" for n in converter.FILES}
    contents = hashlib.sha256()
    buf = BytesIO()
    with zipfile.ZipFile(buf,"w") as archive:
        for name,value in sorted(data.items()):
            contents.update(name.encode("ascii") + b"\0" + hashlib.sha256(value).digest())
            archive.writestr(f"llama.cpp-{converter.REVISION}/{name}",value)
        archive.writestr("not-allowed.txt", b"unrelated")
    blob = buf.getvalue()
    monkeypatch.setattr(converter, "SOURCE_SHA256", contents.hexdigest())
    monkeypatch.setattr(converter, "ARCHIVE_SHA256", hashlib.sha256(blob).hexdigest())
    monkeypatch.setattr(runners, "LLAMA_SHA256", hashlib.sha256(blob).hexdigest())
    monkeypatch.setattr(runners, "LLAMA_BYTES", len(blob))
    path = tmp_path / "supplied.zip"
    path.write_bytes(blob)
    return store, path, folder


@pytest.mark.parametrize("kind", ["llama","converter"])
def test_explicit_and_verified(local, kind):
    store, path, folder = local
    before = path.read_bytes()
    assert {row["status"] for row in runtime.describe()["components"]} == {"missing"}
    request = dict(kind=kind,path=str(path))
    with pytest.raises(ValueError):
        runtime.install(store,request)
    with pytest.raises(ValueError):
        runtime.install(store,request|dict(confirmed=True, target="new"))
    assert not folder.exists()
    result = runtime.install(store,request|dict(confirmed=True))
    assert next(r["status"] for r in result["components"] if r["kind"] == kind) == "ready"
    assert not list(folder.rglob("not-allowed.txt"))
    if kind == "llama":
        assert (folder / runners.LLAMA_ARCHIVE).read_bytes() == before
    else:
        assert converter._check_source(folder/"source")["LICENSE"] == b"synthetic component"
    with pytest.raises(ValueError,match="Перезапись"):
        runtime.install(store,request|dict(confirmed=True))
    assert path.read_bytes() == before


@pytest.mark.parametrize("kind", ["llama","converter"])
def test_changed_and_capacity(local, monkeypatch, kind):
    store, path, folder = local
    request = dict(kind=kind,path=str(path),confirmed=True)
    data = path.read_bytes()
    path.write_bytes(data[:-1]+bytes([data[-1]^16]))
    with pytest.raises(ValueError,match="SHA-256"):
        runtime.install(store,request)
    assert not folder.exists()
    path.write_bytes(data)
    with monkeypatch.context() as m:
        m.setattr(runtime.psutil, "virtual_memory",lambda:SimpleNamespace(available=123))
        with pytest.raises(ValueError,match="памяти"):
            runtime.install(store,request)
    assert not folder.exists()
    monkeypatch.setattr(runtime.shutil,"disk_usage",lambda _:SimpleNamespace(free=123))
    with pytest.raises(ValueError,match="места"):
        runtime.install(store,request)
    assert not list(folder.iterdir())
