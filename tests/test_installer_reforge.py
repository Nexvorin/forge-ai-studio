"""Fault-injection tests use only temporary files and synthetic archives."""
import hashlib
from io import BytesIO
import json
import os
from pathlib import Path
import stat
import struct
import zipfile

import pytest

from desktop import runtime_setup as setup
from desktop.audit import affected


@pytest.mark.parametrize("name", [
    "../outside", "pkg/../../outside", "/absolute", "C:/bad", "a\\b", "foo:stream",
    "pkg/COM1.log", "AUX", "nul.bin", "pkg/lpt².txt", "pkg/trailing.", "pkg/end ",
    "a//b", "pkg/./data", r"\\server\share", "a/b?c", "dir/\nfile", "x" * 201,
])
def test_bad_windows_member_names(tmp_path, name):
    file = tmp_path / "example.whl"
    with zipfile.ZipFile(file, "w") as archive:
        archive.writestr("first", b"uncommitted")
        # zipfile normalizes backslashes at write time on Windows.
        archive.writestr(name.replace("\\", "!"), b"unsafe")
    if "\\" in name:
        file.write_bytes(file.read_bytes().replace(name.replace("\\", "!").encode(), name.encode()))
    out = tmp_path / "target"
    with pytest.raises(ValueError):
        setup.unpack(file, setup.digest(file), out)
    assert not out.exists()


@pytest.mark.parametrize("kind", ["wheel", "core", "electron"])
def test_symlinks_and_casefold_duplicates_are_rejected(tmp_path, kind):
    file = tmp_path / "input.zip"
    out = tmp_path / "target"
    link = zipfile.ZipInfo("alias")
    link.external_attr = (stat.S_IFLNK | 0o777) << 16
    for members in (["Foo", "foo"], [link]):
        with zipfile.ZipFile(file, "w") as archive:
            for name in members:
                archive.writestr(name, "f")
        with pytest.raises(ValueError):
            setup.unpack(file, setup.digest(file), out, kind=kind)
        assert not out.exists()


def test_size_member_count_and_no_overwrite(tmp_path, monkeypatch):
    file = tmp_path / "data.whl"
    with zipfile.ZipFile(file, "w") as archive:
        archive.writestr("data", "new")
        archive.writestr("more", "a")
    out = tmp_path / "target"
    with monkeypatch.context() as m:
        m.setattr(setup, "MAX_FILES", 1)
        with pytest.raises(ValueError):
            setup.unpack(file, setup.digest(file), out)
    with monkeypatch.context() as m:
        m.setattr(setup, "MAX_UNPACKED", 3)
        with pytest.raises(ValueError):
            setup.unpack(file, setup.digest(file), out)
    assert not out.exists()
    out.mkdir()
    (out / "data").write_text("keep")
    with pytest.raises(FileExistsError):
        setup.unpack(file, setup.digest(file), out)
    assert (out / "data").read_text() == "keep"


def test_distribution_exclusions(tmp_path):
    file = tmp_path / "data.whl"
    with zipfile.ZipFile(file, "w") as archive:
        for name in ["foo.pth", "foo.data/scripts/launch.py", "helper.exe", "symbols.pdb",
                     "PIL/ImageMath.py", "PIL/_imagingmath.cp312-win_amd64.pyd", "PIL/Image.py",
                     "PIL/_avif.cp312-win_amd64.pyd", "PIL/_imagingft.cp312-win_amd64.pyd",
                     "PIL/_imaging.cp312-win_amd64.pyd", "PIL/_webp.cp312-win_amd64.pyd",
                     "pkg.dist-info/licenses/LICENSE", "other/tests/debug.py"]:
            archive.writestr(name, "text")
    out = tmp_path / "target"
    setup.unpack(file, setup.digest(file), out)
    assert set(setup.hashes(out)) == {"PIL/Image.py", "pkg.dist-info/licenses/LICENSE",
                                      "PIL/_imaging.cp312-win_amd64.pyd", "PIL/_webp.cp312-win_amd64.pyd"}


@pytest.mark.parametrize("profile", ["qa", "release"])
def test_fixed_electron_profile_only_fresh_known_unsigned_input(tmp_path, monkeypatch, profile):
    app = tmp_path / "staging"
    (app / "resources").mkdir(parents=True)
    (app / ".forge-build").write_text("fixture")
    (app / "resources/app.asar").write_text("fixture")
    exe = app / "Forge AI Studio.exe"
    data = bytearray(600)
    pe, offset = 80, 512
    data[:2] = b"MZ"
    struct.pack_into("<I", data, 60, pe)
    data[pe:pe + 6] = b"PE\0\0\x64\x86"
    data[pe + 24:pe + 26] = b"\x0b\x02"
    data[offset - len(setup.ELECTRON_WIRE):offset] = setup.ELECTRON_WIRE
    data[offset:offset + 9] = setup.ELECTRON_ORIGINAL_STATE
    monkeypatch.setattr(setup, "ELECTRON_STATE_OFFSET", offset)
    original = hashlib.sha256(data).hexdigest()
    monkeypatch.setattr(setup, "ELECTRON_ORIGINAL", original)
    state = setup.ELECTRON_PROFILES[profile][0]
    assert state == (b"000101001" if profile == "qa" else b"000001001")
    expected = data[:offset] + state + data[offset + 9:]
    monkeypatch.setitem(setup.ELECTRON_PROFILES, profile, (state, hashlib.sha256(expected).hexdigest()))

    for kind in ("different", "certificate", "layout", "installed"):
        candidate = data.copy()
        if kind == "different":
            candidate[1] = 0
        elif kind == "certificate":
            candidate[pe + 24 + 112 + 8 * 4] = 1
        elif kind == "layout":
            candidate[offset - 1] = 10
        else:
            (app / "Uninstall.exe").write_text("fixture")
        exe.write_bytes(candidate)
        with monkeypatch.context() as m:
            if kind != "different":
                m.setattr(setup, "ELECTRON_ORIGINAL", setup.digest(exe))
            with pytest.raises(ValueError):
                setup.configure_electron(app, profile)
        assert exe.read_bytes() == candidate
    (app / "Uninstall.exe").unlink()
    exe.write_bytes(data)
    setup.configure_electron(app, profile)
    assert exe.read_bytes() == expected


def test_runtime_probe_cancellation_stops_only_its_child(tmp_path, monkeypatch):
    class Child:
        stopped = False

        def __enter__(self):
            return self

        def __exit__(self, *_):
            pass

        def poll(self):
            return None

        def terminate(self):
            self.stopped = True

    class Cancel:
        def phase(self, *args):
            pass

        def check(self):
            raise setup.Cancelled()

    child = Child()
    monkeypatch.setattr(setup.subprocess, "Popen", lambda *args, **kwargs: child)
    with pytest.raises(setup.Cancelled):
        setup.import_test(tmp_path / "mock-runtime", progress=Cancel())
    assert child.stopped


def test_no_mixed_or_remote_package_sources(tmp_path):
    for url in [
        "http://github.com/x/a.whl", "https://github.com@other.invalid/a.whl",
        "https://other.invalid/a.whl", "https://files.pythonhosted.org/path/a%2Fb.whl",
        "https://github.com/x/b.whl?x=1", "https://github.com/x/a%3Astream.whl",
    ]:
        with pytest.raises(ValueError):
            setup.package_name(url, "0" * 64, 10)
    path = tmp_path / "upstream.json"
    path.write_text("[]")
    with pytest.raises(ValueError, match="Unexpected download manifest"):
        setup.verify_download_manifest(path)
    for name in ("upstream.json", "cuda.json"):
        assert setup.verify_download_manifest(Path(setup.__file__).resolve().with_name(name))


def test_offline_preflight_requires_each_original_archive(tmp_path):
    original = b"abc"
    source = tmp_path / "a.whl"
    pins = [["https://files.pythonhosted.org/a.whl", hashlib.sha256(original).hexdigest(), len(original)]]
    ui = setup.Progress(silent=True)
    with pytest.raises(setup.InstallFailure) as failure:
        setup.preflight_packages(pins, tmp_path, ui, offline=True)
    assert failure.value.code == 14
    source.write_bytes(b"xyz")
    with pytest.raises(ValueError):
        setup.preflight_packages(pins, tmp_path, ui, offline=False)
    source.write_bytes(original)
    setup.preflight_packages(pins, tmp_path, ui, offline=True)


def test_no_network_if_offline(tmp_path, monkeypatch):
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps([["https://github.com/a.whl", "0" * 64, 3]]))
    monkeypatch.setattr(setup, "download", lambda *args: pytest.fail("No network allowed"))
    with pytest.raises(setup.InstallFailure) as error:
        setup.install_packages(manifest, tmp_path, tmp_path / "site", tmp_path, offline=True)
    assert error.value.code == 14


def test_space_guard_and_atomic_cancellation(tmp_path, monkeypatch):
    # pytest's unique temp path can itself exceed the supported installation prefix.
    monkeypatch.setattr(setup, "MAX_TARGET", 512)
    sample = tmp_path / "core.zip"
    with zipfile.ZipFile(sample, "w") as archive:
        archive.writestr("resources/first.txt", "first")
        archive.writestr("resources/second.txt", "second")
    pins = {"core": setup.digest(sample), "python": [], "upstream": []}
    target = tmp_path / "new"

    class Cancelling(setup.Progress):
        def check(self, done=None, total=None, **kw):
            if done == 1:
                raise setup.Cancelled()

    with monkeypatch.context() as m:
        m.setattr(setup.shutil, "disk_usage", lambda path: type("Usage", (), {"free": 1})())
        with pytest.raises(setup.InstallFailure) as failure:
            setup.install(target, tmp_path, pins, tmp_path, setup.Progress(silent=True))
        assert failure.value.code == 12
    monkeypatch.setattr(setup, "ensure_disk", lambda *args: None)
    with pytest.raises(setup.Cancelled):
        setup.install(target, tmp_path, pins, tmp_path, Cancelling(silent=True))
    assert not target.exists() and not list(tmp_path.glob(".fg-*"))
    target.mkdir()
    (target / "project").write_text("do not touch")
    with pytest.raises(setup.InstallFailure) as failure:
        setup.install(target, tmp_path, pins, tmp_path, setup.Progress(silent=True))
    assert failure.value.code == 10 and (target / "project").read_text() == "do not touch"


def test_cancel_download_after_first_chunk(tmp_path):
    class Cancel:
        def check(self, done, total, **kwargs):
            if done:
                raise setup.Cancelled()

    data = b"x" * (setup.BLOCK + 10)
    with pytest.raises(setup.Cancelled):
        setup.checked_write(tmp_path / "part", BytesIO(data), len(data), Cancel())
    assert (tmp_path / "part").stat().st_size == setup.BLOCK


def test_tampered_install_and_no_user_data_loss(tmp_path):
    app = tmp_path / "app"
    app.mkdir()
    (app / ".forge-build").write_text("forge-ai-studio/0.3.0")
    for item in ["original", "custom"]:
        (app / item).write_text("shipped")
    index = {"files": setup.hashes(app)}
    (app / "custom").write_text("modified")
    (app / "user-data").write_text("keep")
    with pytest.raises(ValueError):
        setup.verify_tree(app, index["files"])
    setup.uninstall(app, index, setup.Progress(silent=True))
    assert sorted(p.name for p in app.iterdir()) == ["custom", "user-data"]
    assert (app / "custom").read_text() == "modified"


def test_hardlink_rejected_and_uninstall_preflight_is_atomic(tmp_path):
    app = tmp_path / "app"
    app.mkdir()
    for item in [".forge-build", "original", "link"]:
        (app / item).write_text("shipped")
    index = {"files": setup.hashes(app)}
    os.link(app / "link", tmp_path / "sibling")
    with pytest.raises(ValueError):
        setup.uninstall(app, index, setup.Progress(silent=True))
    assert all((app / name).exists() for name in index["files"])


def test_cuda_marker_cannot_reference_the_user_library(tmp_path):
    app = tmp_path / "app"
    gpu = app / "resources/runtime-cuda"
    gpu.mkdir(parents=True)
    (app / ".forge-build").write_text("forge-ai-studio/0.3.0")
    index = {"files": setup.hashes(app), "python": []}
    user = tmp_path / "library.txt"
    user.write_text("private")
    (gpu / ".installed").write_text(json.dumps({"../../../library.txt": setup.digest(user)}))
    with pytest.raises(ValueError):
        setup.uninstall(app, index, setup.Progress(silent=True))
    assert user.read_text() == "private"


def test_osv_intervals_and_prereleases():
    item = {"ranges": [{"type": "SEMVER", "events": [{"introduced": "1.1.0-beta.2"}, {"fixed": "1.1.0"},
                                                       {"introduced": "2.0.0"}, {"last_affected": "2.1.0"}]}]}
    assert affected(item, "1.1.0-beta.3", "npm")
    assert not affected(item, "1.1.0", "npm")
    assert affected(item, "2.1.0", "npm")
    assert not affected(item, "2.1.1", "npm")
    item = {"package": {"name": "torch"}, "ranges": [{"type": "ECOSYSTEM",
            "events": [{"introduced": "0"}, {"last_affected": "2.6.0-cu124"}]}]}
    assert affected(item, "2.6.0", "PyPI")
    assert not affected(item, "2.16.0", "PyPI")


def _base_for_cuda(tmp_path):
    app = tmp_path / "app"
    studio = app / "resources/studio"
    rt = app / "resources/runtime"
    studio.mkdir(parents=True)
    rt.mkdir()
    (app / ".forge-build").write_text("forge-ai-studio/0.3.0")
    (app / "Forge AI Studio.exe").write_bytes(b"fixture")
    (rt / "python.exe").write_bytes(b"fixture")
    (rt / "python312._pth").write_text("mock")
    (studio / "python.json").write_text(json.dumps(["python.exe", "python312._pth"]))
    (studio / "cuda.json").write_bytes(Path(setup.__file__).with_name("cuda.json").read_bytes())
    return app, {"files": setup.hashes(app), "python": ["python.exe", "python312._pth"]}


def test_no_cuda_device_avoids_download_and_keeps_cpu(tmp_path, monkeypatch):
    app, index = _base_for_cuda(tmp_path)
    monkeypatch.setattr(setup, "ensure_disk", lambda *args: None)
    monkeypatch.setattr(setup, "cuda_available", lambda: False)
    monkeypatch.setattr(setup, "download", lambda *args: pytest.fail("No network permitted"))
    with pytest.raises(setup.InstallFailure) as failure:
        setup.attach_cuda(app, index, tmp_path, setup.Progress(silent=True))
    assert failure.value.code == 20
    assert setup.hashes(app) == index["files"]


@pytest.mark.skipif(os.name != "nt", reason="Windows exclusive sharing check")
def test_locked_application_prevents_change_before_any_removal(tmp_path):
    app, index = _base_for_cuda(tmp_path)
    ui = setup.Progress(silent=True)
    with (app / "Forge AI Studio.exe").open("rb"):
        for action in (lambda: setup.attach_cuda(app, index, tmp_path, ui, offline=True),
                       lambda: setup.uninstall(app, index, ui)):
            with pytest.raises(setup.InstallFailure) as failure:
                action()
            assert failure.value.code == 19
            assert setup.hashes(app) == index["files"]
    setup.check_exclusive(app / "Forge AI Studio.exe")


@pytest.mark.parametrize("required", [3, 10, 13])
def test_exact_free_space_preflight_boundaries(tmp_path, monkeypatch, required):
    monkeypatch.setattr(setup, "MAX_TARGET", 512)
    app, index = _base_for_cuda(tmp_path)
    ui = setup.Progress(silent=True)
    monkeypatch.setattr(setup, "cuda_available", lambda: pytest.fail("No real device lookup"))
    monkeypatch.setattr(setup, "download", lambda *args: pytest.fail("No downloads allowed"))
    monkeypatch.setattr(setup.shutil, "disk_usage", lambda _: type("Usage", (), {"free": required * setup.GB - 1})())
    with pytest.raises(setup.InstallFailure) as failure:
        if required == 10:
            setup.attach_cuda(app, index, tmp_path, ui, offline=True)
        else:
            setup.install(tmp_path / "new", tmp_path, index, tmp_path, ui, gpu=required == 13, offline=True)
    assert failure.value.code == 12 and not (tmp_path / "new").exists()
    assert setup.hashes(app) == index["files"]


@pytest.mark.parametrize("changed", ["resources/runtime/sitecustomize.py", "Forge AI Studio.exe",
                                     "resources/app.asar", "extra.dll"])
def test_cuda_add_on_refuses_modified_cpu_installation(tmp_path, monkeypatch, changed):
    app, index = _base_for_cuda(tmp_path)
    (app / changed).write_text("unmanaged")
    monkeypatch.setattr(setup, "cuda_available", lambda: pytest.fail("No device check permitted"))
    with pytest.raises(ValueError):
        setup.attach_cuda(app, index, tmp_path, setup.Progress(silent=True))
    assert not (app / "resources/runtime-cuda").exists()


def test_cuda_offline_missing_wheel_cleans_staging_tree(tmp_path, monkeypatch):
    app, index = _base_for_cuda(tmp_path)
    monkeypatch.setattr(setup, "ensure_disk", lambda *args: None)
    monkeypatch.setattr(setup, "cuda_available", lambda: True)
    monkeypatch.setattr(setup, "download", lambda *args: pytest.fail("No network permitted"))
    with pytest.raises(setup.InstallFailure) as failure:
        setup.attach_cuda(app, index, tmp_path, setup.Progress(silent=True), offline=True)
    assert failure.value.code == 14
    assert setup.hashes(app) == index["files"]
    assert sorted(p.name for p in (app / "resources").iterdir()) == ["runtime", "studio"]


def test_add_on_activation_only_after_import_check(tmp_path, monkeypatch):
    app, index = _base_for_cuda(tmp_path)
    cpu = app / "resources/runtime"
    addon = app / "resources/runtime-cuda"
    ui = setup.Progress(silent=True)
    monkeypatch.setattr(setup, "ensure_disk", lambda *args: None)
    monkeypatch.setattr(setup, "cuda_available", lambda: True)

    def packages(manifest, scratch, site, local_files, **kwargs):
        assert kwargs["pinned"] and kwargs["offline"]
        (site / "torch").mkdir(parents=True)
        (site / "torch/__init__.py").write_text("fixture")

    def denied_check(*args, **kwargs):
        assert not addon.exists()
        raise setup.InstallFailure(16)

    monkeypatch.setattr(setup, "install_packages", packages)
    monkeypatch.setattr(setup, "import_test", denied_check)
    with pytest.raises(setup.InstallFailure):
        setup.attach_cuda(app, index, tmp_path, ui, offline=True)
    assert not addon.exists() and setup.hashes(app) == index["files"]
    monkeypatch.setattr(setup, "import_test", lambda *args, **kwargs: None)
    with pytest.raises(setup.InstallFailure) as failure:
        setup.attach_cuda(app, index, tmp_path, ui, offline=True)
    assert failure.value.code == 13 and not addon.exists()
    sample = {"Lib/site-packages/torch/__init__.py": hashlib.sha256(b"fixture").hexdigest()}
    monkeypatch.setattr(setup, "CUDA_CONTENT", setup.cuda_content(sample))
    assert setup.attach_cuda(app, index, tmp_path, ui, offline=True) == 0
    assert (addon / ".installed").is_file() and (cpu / "python312._pth").read_text() == "mock"
    assert "..\\runtime\\Lib\\site-packages" in (addon / "python312._pth").read_text()
    with pytest.raises(setup.InstallFailure):
        setup.attach_cuda(app, index, tmp_path, ui, offline=True)
    setup.uninstall(app, index, ui)
    assert not list(app.rglob("*"))
