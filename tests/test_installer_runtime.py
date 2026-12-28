"""Packaged runtime policy. Only inert fixture bytes are read by the trusted local Node.js tool."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import pytest

from desktop import runtime_setup
from forge import server


ROOT = Path(__file__).resolve().parents[1]
# This program receives folder names only. None of the fixture files are executed.
CHECK = """
const fs = require('node:fs/promises')
const p = require('node:path')
const {chooseRuntime} = require('./desktop/runtime.cjs')
const [root,profile,proof] = process.argv.slice(1)
;(async()=>{
  const pins = JSON.parse(await fs.readFile(proof, 'utf8'))
  try {
    const {cuda, warning, metrics} = await chooseRuntime(root,pins,profile)
    console.log(JSON.stringify({cuda,warning,...metrics}))
  } catch {
    console.log(JSON.stringify({blocked:true}))
  }
})()
"""


@pytest.fixture
def runtime(tmp_path):
    exe = shutil.which("node.exe" if os.name == "nt" else "node")
    if not exe:
        pytest.skip("Node.js is required for the packaged-runtime policy test")
    if not Path(exe).is_absolute() or Path(exe).resolve().is_relative_to(ROOT):
        pytest.fail("Use the existing external Node.js build tool")
    env = {k: os.environ[k] for k in ("SystemRoot", "SystemDrive", "WINDIR") if k in os.environ}
    env.update(HOME=str(tmp_path), LOCALAPPDATA=str(tmp_path), TEMP=str(tmp_path), TMP=str(tmp_path))
    root = tmp_path / "synthetic package"
    cpu, gpu, backend = root / "runtime", root / "runtime-cuda", root / "studio/forge"
    profile = tmp_path / "profile"
    proof = tmp_path / "pins.json"
    profile.mkdir()
    backend.mkdir(parents=True)
    (backend / "server.pyc").write_bytes(b"fixture only")
    for folder in (cpu, gpu):
        (folder / "Lib/site-packages").mkdir(parents=True)
        (folder / "python.exe").write_bytes(b"inert fixture")
        (folder / "python312._pth").write_text("cpu" if folder == cpu else "cuda")
    (gpu / "Lib/site-packages/torch").mkdir()
    (gpu / "Lib/site-packages/torch/__init__.py").write_bytes(b"# inert fixture")
    with (gpu / "Lib/site-packages/torch/unused.dll").open("xb") as file:
        file.truncate(9 << 20)
    index = runtime_setup.hashes(gpu)
    (gpu / ".installed").write_text(json.dumps(index))
    proof.write_text(json.dumps({
        "bootstrap": runtime_setup.hashes(cpu),
        "backend": runtime_setup.hashes(backend),
        "cuda": runtime_setup.cuda_content(index),
        "cudaPaths": hashlib.sha256(b"cuda").hexdigest(),
        "cudaMetadata": ["torch.fixture.dist-info"],
    }))

    def select(folder=root):
        result = subprocess.run([exe, "-e", CHECK, folder, profile, proof], cwd=ROOT, env=env, shell=False,
                                stdin=subprocess.DEVNULL, capture_output=True, timeout=15, check=True)
        return json.loads(result.stdout)

    return root, gpu, select


def test_runtime_move_invalidates_cache_and_changed_dll_falls_back(runtime, tmp_path):
    root, gpu, select = runtime
    first = select()
    assert first["cuda"] and not first["warning"] and first["reused"] == 0
    second = select()
    assert second["cuda"] and second["reused"] == 9 << 20
    moved = tmp_path / "Копия с пробелами"
    shutil.copytree(root, moved)
    third = select(moved)
    assert third["cuda"] and third["reused"] == 0
    dll = moved / "runtime-cuda/Lib/site-packages/torch/unused.dll"
    with dll.open("r+b") as file:
        file.seek(40000)
        file.write(b"changed")
    changed = select(moved)
    assert not changed["cuda"] and changed["warning"]
    # Replacing the install-time record does not change the pinned inventory.
    manifest = moved / "runtime-cuda/.installed"
    contents = json.loads(manifest.read_text())
    contents["Lib/site-packages/torch/unused.dll"] = runtime_setup.digest(dll)
    manifest.write_text(json.dumps(contents))
    assert select(moved)["warning"]


def test_runtime_ignores_unverified_add_on_and_stops_on_cpu_or_backend_changes(runtime):
    root, gpu, select = runtime
    marker = gpu / ".installed"
    original = marker.read_bytes()
    marker.write_bytes(b"{}")
    assert select()["warning"]
    marker.write_bytes(original)
    (gpu / "side.dll").write_bytes(b"inert extra file")
    assert select()["warning"]
    (gpu / "side.dll").unlink()
    (gpu / "python312._pth").write_text("changed")
    assert select()["warning"]
    gpu.rename(root / "removed")
    result = select()
    assert not result["cuda"] and not result["warning"]
    (root / "studio/forge/server.pyc").write_bytes(b"altered fixture")
    assert select() == {"blocked": True}
    (root / "studio/forge/server.pyc").write_bytes(b"fixture only")
    (root / "runtime/python.exe").write_bytes(b"wrong file")
    assert select() == {"blocked": True}


@pytest.mark.skipif(os.name != "nt", reason="Windows desktop driver check")
def test_driver_probe_runs_only_for_packaged_cuda_before_server_lock(tmp_path, monkeypatch):
    import ctypes

    monkeypatch.setattr(server, "PROJECT", tmp_path / "studio")
    monkeypatch.setattr(ctypes, "WinDLL", lambda *args, **kwargs: pytest.fail("No real driver lookup"))
    monkeypatch.setattr(sys, "executable", str(tmp_path / "runtime-cuda/python.exe"))
    assert server._packaged_driver_available()
    monkeypatch.setattr(server, "__file__", str(tmp_path / "studio/forge/server.pyc"))
    for value in ("", "-1"):
        monkeypatch.setenv("CUDA_VISIBLE_DEVICES", value)
        assert not server._packaged_driver_available()
    monkeypatch.setattr(sys, "executable", str(tmp_path / "runtime/python.exe"))
    assert server._packaged_driver_available()
