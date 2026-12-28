import json
import os
import zipfile

import pytest

from desktop.runtime_setup import clean, dependencies, digest, download, record, unpack, ReleaseRedirect
from forge.data import heldout_cases
from forge.distill.generation import instruction
from forge.locale import localized
from forge.planning import device_guard
from forge.service import Studio
from forge.store import Store


def test_demo_and_localization(tmp_path):
    studio = Studio(Store(tmp_path).initialize())
    for lang in ("ru", "en"):
        demo = studio.call("demo_info", {"language": lang})
        assert demo["count"] == 192
        with open(demo["path"], encoding="utf8") as f:
            assert all(json.loads(s)["answer"] for s in f)
    raw = {"stage":"Завершено", "name":"Завершено", "text":"Завершено", "activity":[{"text":"В очереди · Данные"}]}
    en = localized(raw, "state")
    assert en["stage"] == "Completed" and raw["stage"] == en["name"] == en["text"] == "Завершено"
    assert en["activity"][0]["text"] == "Queued · Данные"


def test_english_study():
    rows = heldout_cases(8, 220, "en")
    assert len({r["prompt"] for r in rows}) == 220
    p = dict(language="en", seed=42, goal="Chat", context=128, style="", template="", diversity=1, short_pct=80)
    r = dict(length="", topic="Travel", skill="", subtopic="", level=1, task="Multi-turn dialogue", criterion="Clear")
    prompt, _ = instruction(p, 1, r, 0, 0, None, None)
    assert '"messages"' in prompt and "English" in prompt and "Цель" not in prompt


def test_block_gpu_only_for_cpu_torch():
    card = dict(index=0, processes_known=True, processes=[], util=0, free=20000, temp=30,
                training_blocked="CPU only")
    device_guard("cuda", {"gpus":[card]}, None, {})
    with pytest.raises(ValueError, match="CPU only"):
        device_guard("cuda", {"gpus":[card]}, None, {}, pytorch=True)


def test_reject_database_link(tmp_path):
    store = Store(tmp_path).initialize()
    os.link(store.path, tmp_path/"another.sqlite3")
    with pytest.raises(ValueError), store.connection():
        pass


def test_runtime_archive_and_removal(tmp_path):
    package = tmp_path / "test.whl"
    with zipfile.ZipFile(package, "w") as z:
        z.writestr("../outside", "x")
    with pytest.raises(ValueError, match="Checksum"):
        unpack(package, "invalid", tmp_path)
    with pytest.raises(ValueError, match="path"):
        unpack(package, digest(package), tmp_path)
    private = tmp_path / "test.txt"
    record(tmp_path)
    private.write_text("keep")
    clean(tmp_path)
    assert not package.exists() and private.read_text() == "keep"


def test_pinned_desktop_sources(tmp_path):
    resources = tmp_path / "resources"
    studio = resources / "studio"
    studio.mkdir(parents=True)
    pool = tmp_path / "Forge-Packages"
    pool.mkdir()
    archive = pool / "electron.zip"
    wheel = pool / "example.whl"
    with zipfile.ZipFile(archive, "w") as z:
        z.writestr("electron.exe", b"test desktop")
        z.writestr("resources/default_app.asar", b"skip")
    with zipfile.ZipFile(wheel, "w") as z:
        z.writestr("example/__init__.py", b"")
    entries = [["https://github.com/example/" + p.name, digest(p), p.stat().st_size]
               for p in (archive, wheel)]
    manifest = studio / "upstream.json"
    manifest.write_text(json.dumps(entries))
    dependencies(resources, pool)
    assert (tmp_path / "Forge AI Studio.exe").read_bytes() == b"test desktop"
    assert not (resources / "default_app.asar").exists()
    assert (resources / "runtime/Lib/site-packages/example/__init__.py").is_file()
    entries[0][1] = "0" * 64
    manifest.write_text(json.dumps(entries))
    with pytest.raises(ValueError, match="checksum"):
        dependencies(resources, pool)
    entries[0][0] = "https://untrusted.invalid/electron.zip"
    manifest.write_text(json.dumps(entries))
    with pytest.raises(ValueError, match="host"):
        dependencies(resources, pool)


def test_unexpected_redirect_and_wrong_download_size(tmp_path):
    from io import BytesIO
    from urllib.request import Request
    req = Request("https://github.com/example/app.zip")
    with pytest.raises(ValueError, match="release host"):
        ReleaseRedirect().redirect_request(req, None, 302, "", {}, "https://other.invalid/file")

    class Stub:
        def open(self, url, timeout):
            return BytesIO(b"two")

    for size in [2, 4]:
        with pytest.raises(ValueError):
            download(Stub(), req.full_url, tmp_path / str(size), size)


def test_refresh_runtime_manifest_before_uninstall(tmp_path):
    lib = tmp_path / "Lib"
    lib.mkdir()
    (lib / "first").write_text("embedded")
    record(lib)
    (lib / "second").write_text("downloaded")
    record(lib)
    assert (lib / ".installed").read_text().splitlines() == ["first", "second"]
    (lib / "keep").write_text("personal")
    clean(lib)
    assert [p.name for p in lib.iterdir()] == ["keep"]
