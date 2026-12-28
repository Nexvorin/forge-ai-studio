"""Synthetic, offline runtime policy tests. No third-party programs are run."""
from contextlib import contextmanager
import hashlib
from io import BytesIO
import json
import os
from pathlib import Path
import stat
from types import SimpleNamespace
import zipfile

import pytest

from forge import gguf, runners
from forge.distill import teachers
from forge.ml import install_gguf as converter


@pytest.fixture(autouse=True)
def forbid_external(monkeypatch, tmp_path):
    def forbidden(*args, **kwargs):
        pytest.fail("No network or external processes are permitted")

    monkeypatch.setattr(runners.subprocess, "Popen", forbidden)
    monkeypatch.setattr(converter.urllib.request, "build_opener", forbidden)
    monkeypatch.setattr(converter.runpy, "run_path", forbidden)
    monkeypatch.setattr(runners, "port_number", forbidden)
    monkeypatch.setattr(runners, "LLAMA_FOLDER", tmp_path / "offline")
    monkeypatch.setattr(runners, "CACHE", tmp_path / "cache")
    monkeypatch.setattr(converter, "HOME", tmp_path / "offline")


def archive(entries):
    buf = BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        for name, value in entries:
            z.writestr(name, value)
    return buf.getvalue()


def sha(data):
    return hashlib.sha256(data).hexdigest()


@pytest.fixture
def bundle(monkeypatch):
    expected = {"llama-server.exe": b"synthetic server", "llama-quantize.exe": b"synthetic quantizer",
                "engine.dll": b"synthetic library"}
    samples = list(expected.items()) + [("other.exe", b"unrelated")]
    monkeypatch.setattr(runners, "LLAMA_MEMBERS", {n: sha(v) for n, v in expected.items()})
    blob = archive(samples)
    monkeypatch.setattr(runners, "LLAMA_SHA256", sha(blob))
    monkeypatch.setattr(runners, "LLAMA_BYTES", len(blob))
    return samples, blob


def test_fixed_archive_and_no_legacy_discovery(tmp_path, monkeypatch, bundle):
    _samples, blob = bundle
    # Arbitrary executables on PATH and loose files in Runtimes grant no permission.
    (tmp_path / "llama-server.exe").write_text("unexpected")
    monkeypatch.setenv("PATH", str(tmp_path))
    runners.LLAMA_FOLDER.mkdir()
    (runners.LLAMA_FOLDER / "llama-server.exe").write_text("unexpected")
    status = runners.installation()
    assert not status["strata"] and status["llama"] is None
    with pytest.raises(ValueError):
        with runners.llama_binary():
            pytest.fail("A loose executable is never trusted")
    if os.name != "nt":
        assert status["llama_status"] == "unsupported"
        return
    assert status["llama_status"] == "missing"
    file = runners.LLAMA_FOLDER / status["llama_archive"]
    file.write_bytes(blob[:-1] + bytes([blob[-1] ^ 1]))
    assert runners.installation()["llama_status"] == "unverified"
    file.write_bytes(blob)
    assert runners.installation()["llama_status"] == "ready"
    with runners.llama_binary("quantize") as tool:
        assert tool.name == "llama-quantize.exe"
        assert {p.name for p in tool.parent.iterdir()} == set(runners.LLAMA_MEMBERS)
        assert tool.parent != file.parent
    assert file.read_bytes() == blob and not tool.exists()
    os.link(file, tmp_path / "hardlink")
    assert runners.installation()["llama_status"] == "unverified"


@pytest.mark.parametrize("kind", ["changed", "extra", "deleted", "alias"])
def test_changed_runtime_after_unpack_is_refused(tmp_path, bundle, kind):
    _samples, blob = bundle
    dest = tmp_path / "runtime"
    runners._unpack_tool(blob, dest)
    file = dest / "engine.dll"
    if kind == "changed":
        file.write_text("changed")
    elif kind == "extra":
        (dest / "unmanaged.dll").write_text("extra")
    elif kind == "alias":
        os.link(file, tmp_path / "linked")
    else:
        file.unlink()
    with pytest.raises(ValueError):
        with runners.server_process([dest / "llama-server.exe"], dest, {}):
            pytest.fail("A modified installation is never executed")


def test_tool_archive_paths_links_and_duplicates(tmp_path, bundle):
    samples, _blob = bundle
    link = zipfile.ZipInfo("link")
    link.external_attr = (stat.S_IFLNK | 0o777) << 16
    for i, bad in enumerate(["../escape", "folder/escape", "ENGINE.dll", "data:stream", link]):
        with pytest.raises(ValueError):
            runners._unpack_tool(archive(samples + [(bad, b"blocked")]), tmp_path / str(i))
    with pytest.raises(ValueError):
        runners._unpack_tool(archive(samples[1:]), tmp_path / "missing")
    with pytest.raises(ValueError):
        runners._unpack_tool(archive([(samples[0][0], b"changed"), *samples[1:]]), tmp_path / "bad")
    assert not (tmp_path / "escape").exists()


def test_legacy_strata_record_cannot_launch(tmp_path):
    with pytest.raises(ValueError, match="API"):
        teachers.profile(None, {"backend": "strata"})
    with pytest.raises(ValueError, match="API"):
        with teachers.connect(SimpleNamespace(control=None), {"backend": "strata", "options": {}}):
            pytest.fail("A legacy Strata profile must request the local API instead")
    valid = teachers.profile(None, {"backend": "api", "endpoint": "http://127.0.0.1:18124/v1", "model": "strata"})
    assert valid["backend"] == "api" and valid["model"] == "strata"
    with pytest.raises(ValueError):
        teachers.profile(None, {"backend": "api", "endpoint": "http://example.invalid:8000", "model": "other"})


def test_only_the_child_receives_transient_credentials(tmp_path, monkeypatch, bundle):
    _samples, blob = bundle
    monkeypatch.setenv("LLAMA_API_KEY", "synthetic-parent-value")
    monkeypatch.setenv("GGML_BACKEND_PATH", str(tmp_path))
    monkeypatch.setenv("NODE_OPTIONS", "synthetic")
    monkeypatch.setenv("PYTHONPATH", str(tmp_path))
    monkeypatch.setenv("PATH", str(tmp_path))
    monkeypatch.setattr(runners, "checked_llama_archive", lambda: blob)
    monkeypatch.setattr(runners, "port_number", lambda: 31007)
    monkeypatch.setattr(runners.psutil, "virtual_memory", lambda: SimpleNamespace(available=8 << 30))
    path = tmp_path / "model & (sample).gguf"
    path.write_text("unused")
    meta = {"source_path": str(path), "bytes": 6, "mtime_ns": "1", "config": {"context": 1024}}
    monkeypatch.setattr(gguf, "read_header", lambda _: meta)
    seen = []

    @contextmanager
    def fake(cmd, cwd, env, client, control, timeout):
        assert cmd[cmd.index("--model") + 1] == str(path)
        assert cmd[cmd.index("--host") + 1] == "127.0.0.1"
        assert "--offline" in cmd and "--no-webui" in cmd
        assert not any("--api-key" in arg for arg in cmd)
        assert env["LLAMA_API_KEY"] == client.token and client.token not in cmd
        assert "GGML_BACKEND_PATH" not in env and "PYTHONPATH" not in env and "NODE_OPTIONS" not in env
        assert str(tmp_path) not in env["PATH"]
        assert not list(tmp_path.rglob("*.key"))
        seen.append((client, env))
        yield client

    monkeypatch.setattr(runners, "ready", fake)
    with runners.llama_session(meta, {"device": "cpu"}) as client:
        assert client.token != os.environ["LLAMA_API_KEY"]
    assert seen[0][0].token is None and "LLAMA_API_KEY" not in seen[0][1]
    assert os.environ["LLAMA_API_KEY"] == "synthetic-parent-value"
    assert not list((runners.CACHE / "Temp").iterdir())


def test_no_credentials_to_unverified_listener(monkeypatch):
    listeners = []
    proc = SimpleNamespace(net_connections=lambda kind: listeners)
    monkeypatch.setattr(runners.psutil, "Process", lambda pid: proc if pid == 88 else None)
    assert not runners._owns_loopback(88, 1234)
    listeners.append(SimpleNamespace(status="LISTEN", laddr=SimpleNamespace(ip="127.0.0.1", port=1234)))
    assert runners._owns_loopback(88, 1234)
    assert not runners._owns_loopback(88, 2222)
    listeners[0].laddr.ip = "0.0.0.0"
    assert not runners._owns_loopback(88, 1234)


def test_converter_installs_only_immutable_whitelist_and_ignores_external_env(tmp_path, monkeypatch):
    monkeypatch.setattr(converter, "EMBEDDED", True)
    files = {name: b"synthetic" for name in converter.FILES}
    digest = hashlib.sha256()
    for name in sorted(files):
        digest.update(name.encode("ascii") + b"\0" + hashlib.sha256(files[name]).digest())
    monkeypatch.setattr(converter, "SOURCE_SHA256", digest.hexdigest())
    entries = [(f"llama.cpp-{converter.REVISION}/{n}", b) for n, b in files.items()]
    blob = archive([*entries, ("../unexpected", b"not materialized")])
    monkeypatch.setattr(converter, "ARCHIVE_SHA256", sha(blob))
    with pytest.raises(ValueError):
        converter._bundle(blob[:-1] + bytes([blob[-1] ^ 1]))
    folder = converter.HOME
    folder.mkdir()
    with pytest.raises(ValueError):
        converter._install_source(offline=True)
    file = folder / f"llama.cpp-{converter.REVISION}.zip"
    file.write_bytes(blob)
    converter._install_source(offline=True)
    assert converter._check_source(folder / "source") == files
    assert not (tmp_path / "unexpected").exists()
    if os.name == "nt":
        (folder / "env").mkdir()
        (folder / "env/python.exe").write_text("unused")
        exe, _script = converter.converter()
        assert exe == Path(converter.sys.executable)
    (folder / "source/unused.pth").write_text("unused")
    with pytest.raises(ValueError):
        converter._check_source(folder / "source")
    (folder / "source/unused.pth").unlink()
    (folder / "source/convert_hf_to_gguf.py").write_text("changed")
    with pytest.raises(ValueError):
        converter._check_source(folder / "source")


def test_status_is_translatable():
    translations = json.loads(Path(runners.__file__).with_name("runners.messages.json").read_text("utf8"))
    for value in (runners.LLAMA_REQUIRED, runners.LLAMA_BAD, runners.STRATA_DISABLED,
                  runners.LLAMA_UNSUPPORTED, converter.MISSING, converter.UNVERIFIED):
        assert value in translations and translations[value].isascii()
