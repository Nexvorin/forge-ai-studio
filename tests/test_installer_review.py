"""Local-only review tests. Inputs are synthetic and never go to external services."""
from __future__ import annotations

import hashlib
import importlib
import json
import os
from pathlib import Path
import struct
import zipfile
import zlib

import pytest

from desktop import runtime_setup


@pytest.fixture
def review(monkeypatch):
    # Packaging tools are independent Python CLI scripts under desktop/.
    monkeypatch.syspath_prepend(str(Path(runtime_setup.__file__).resolve().parent))
    return importlib.import_module("review_sources")


def test_review_does_not_open_or_display_unapproved_locations(review):
    for name in (".env", "desktop/node_modules/test.py", "docs/.env.md", "forge/__pycache__/x.py",
                 "tests/secrets/example.py", "docs/screenshots/credentials.json", "docs/user.pdf",
                 ".github/workflows/upload.yml", "examples/pets/cats/photo.jpg", "docs/../README.md"):
        assert not review.approved(name)
        assert name not in review.masked_location(name)
    for name in ("README.md", "desktop/build.mjs", "docs/RELEASE-REVIEW-2.md", "tests/ui/release.mjs",
                 "docs/screenshots/vision/editor.png", "forge/reforge/hardware.messages.json"):
        assert review.approved(name)


def test_masked_source_findings_and_no_raw_values(review):
    sample = b"q" * 50
    rows = {
        "GitHub token": b"ghp_" + sample,
        "service key": b"hf_" + sample,
        "assigned secret": b'password=' + b'"' + sample + b'"',
        "URL with credentials": b"https://" + sample + b":" + sample + b"@example.invalid/",
        "cookie": b"Cookie:" + b" sid=" + sample,
        "local account": sample,
        "plain credential setting": b"TEST_API_KEY=" + sample,
        "private key": b"-----BEGIN OPENSSH " + b"PRIVATE KEY-----",
    }
    for kind, data in rows.items():
        alerts = list(review.content_alerts("README.md", b"first\n" + data, sample))
        assert (kind, 2) in alerts
        assert sample.decode() not in str(alerts)
    # A previously reviewed example cannot obscure any subsequent match.
    label = ("secret: " + "'Тестовая подпись'").encode()
    assert not list(review.content_alerts("frontend/src/documents.tsx", label, b""))
    assert ("assigned secret", 2) in list(review.content_alerts(
        "frontend/src/documents.tsx", label + b"\n" + rows["assigned secret"], b""))


def test_source_archive_matches_only_reviewed_worktree_files(review, tmp_path, monkeypatch):
    monkeypatch.setattr(review, "MANDATORY", {"README.md"})
    payload = b"synthetic release"
    files = {"README.md": hashlib.sha256(payload).hexdigest()}
    path = tmp_path / "source.zip"
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr(review.SOURCE_PREFIX + "README.md", payload)
    review.verify_source_archive(path, files)
    with pytest.raises(ValueError):
        review.verify_source_archive(path, {**files, "docs/INSTALL.md": files["README.md"]})
    for metadata in ("archive comment", "file comment", "extra directory"):
        with zipfile.ZipFile(path, "w") as archive:
            item = zipfile.ZipInfo(review.SOURCE_PREFIX + "README.md")
            if metadata == "file comment":
                item.comment = b"unexpected"
            elif metadata == "archive comment":
                archive.comment = b"unexpected"
            else:
                archive.writestr(review.SOURCE_PREFIX + "private/", b"")
            archive.writestr(item, payload)
        with pytest.raises(ValueError):
            review.verify_source_archive(path, files)
    for bad_name in ("../README.md", "other.md", "extras/.env", "README.md"):
        with zipfile.ZipFile(path, "w") as archive:
            archive.writestr(bad_name, b"changed")
        with pytest.raises(ValueError):
            review.verify_source_archive(path, files)


def test_screenshot_metadata_and_reports(review, tmp_path, monkeypatch):
    def chunk(tag, data):
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data))

    header = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">II5B", 1, 1, 8, 2, 0, 0, 0))
    pixels = chunk(b"IDAT", zlib.compress(b"\0\0\0\0")) + chunk(b"IEND", b"")
    image = "docs/screenshots/home.png"
    assert review.checked_media(image, header + pixels)
    for bad in (header, pixels, header + pixels + b"extra", header + pixels[:-2] + b"ab",
                header + chunk(b"tEXt", b"unexpected") + pixels, header + chunk(b"eXIf", b"unexpected") + pixels):
        assert not review.checked_media(image, bad)
    assert review.checked_media("docs/screenshots/report.json", b"[]")
    assert not review.checked_media("docs/screenshots/report.json", b"false")
    webp = b"RIFF" + struct.pack("<I", 14) + b"WEBPVP8 " + struct.pack("<I", 2) + b"xx"
    assert review.checked_media("frontend/public/home.webp", webp)
    assert not review.checked_media("frontend/public/home.webp", webp + b"extra")
    monkeypatch.setattr(review, "ROOT", tmp_path)
    (tmp_path / "docs/screenshots").mkdir(parents=True)
    (tmp_path / image).write_bytes(header + pixels)
    (tmp_path / "docs/screenshots/report.json").write_bytes(b"[]")
    assert review.screenshot_inventory() == {image, "docs/screenshots/report.json"}


def test_animated_demo_excludes_embedded_metadata(review):
    image = "docs/screenshots/v030/startup.gif"
    gif = bytes.fromhex("47494638396101000100800000000000ffffff2c00000000010001000002024401003b")
    assert review.checked_media(image, gif)
    assert not review.approved("docs/screenshots/v030/other.gif")
    assert not review.checked_media(image, gif[:-1] + b"!\xfe\x03abc\x00;")
    assert not review.checked_media(image, gif + b"trailing")
    for i in range(len(gif)):
        assert not review.checked_media(image, gif[:i])


def test_checksum_list_is_plain_data(review):
    sha = "a" * 64
    assert review.checksum_list(sha + "  setup.exe\n") == {"setup.exe": sha}
    for bad in (sha + " ../setup.exe", sha + " *setup.exe\n" + sha + "  setup.exe", sha + "  setup.exe | other"):
        with pytest.raises(ValueError):
            review.checksum_list(bad)


@pytest.mark.skipif(os.name != "nt", reason="Uses Windows non-overwriting rename")
def test_assemble_links_unchanged_sources_and_artifacts(review, tmp_path, monkeypatch):
    build = tmp_path / "build"
    work = build / "build-mock"
    release = tmp_path / "release"
    work.mkdir(parents=True)
    release.mkdir()
    monkeypatch.setattr(review, "ROOT", tmp_path)
    monkeypatch.setattr(review, "BUILD", build)
    monkeypatch.setattr(review, "RELEASE", release)
    monkeypatch.setattr(review, "MANDATORY", {"README.md", "forge/server.py"})
    monkeypatch.setattr(review, "verify_ffmpeg", lambda path: None)
    monkeypatch.setattr(review, "unsigned_pe", lambda path: True)
    monkeypatch.setattr(review, "verified_application", lambda path: (path / "verified", "release"))
    sources = {"README.md": b"readme", "INSTALL.md": b"setup help", "forge/server.py": b"# synthetic",
               "desktop/upstream.json": b"[]", "desktop/cuda.json": b"[]"}
    for name, payload in sources.items():
        file = tmp_path / name
        file.parent.mkdir(exist_ok=True)
        file.write_bytes(payload)
    files = {name: hashlib.sha256(payload).hexdigest() for name, payload in sources.items()}
    monkeypatch.setattr(review, "git", lambda *args: set(files))
    inputs = review.build_inputs()
    assert inputs == review.build_inputs(files) and "README.md" not in inputs
    for name in review.STAGED:
        (release / name).write_bytes(sources.get("desktop/" + name, b"inert fixture"))
    (work / review.INSTALLER).write_bytes(b"inert fixture")
    (work / "release.json").write_bytes(b"{}")
    evidence = {"inputs": inputs, "artifacts": {name: review.digest(release / name) for name in review.STAGED},
                "index": review.digest(work / "release.json")}
    (work / "delivery.json").write_text(json.dumps(evidence))
    with pytest.raises(ValueError):
        review.assemble(work, {**files, "forge/server.py": "a" * 64})
    (work / review.INSTALLER).write_bytes(b"changed")
    with pytest.raises(ValueError):
        review.assemble(work, files)
    (work / review.INSTALLER).write_bytes(b"inert fixture")
    (tmp_path / "README.md").write_bytes(b"revised")
    with pytest.raises(ValueError):
        review.assemble(work, files)
    assert {path.name for path in release.iterdir()} == review.STAGED
    files["README.md"] = review.digest(tmp_path / "README.md")
    review.assemble(work, files)
    review.review_release(files)
    repeated = work / "repeat.zip"
    review.write_source_archive(repeated, files)
    assert review.digest(repeated) == review.digest(release / review.SOURCE_ZIP)
    with pytest.raises(ValueError):
        review.assemble(work, files)
    (release / "upstream.json").write_bytes(b"updated")
    with pytest.raises(ValueError):
        review.review_release(files)


def test_language_specific_wizard_license(review, tmp_path):
    stage = importlib.import_module("stage")
    stage.wizard_licenses(tmp_path)
    en, ru = [(tmp_path / f"license-ui-{lang}.txt").read_text("utf-16") for lang in ("en", "ru")]
    assert "Free binary license" in en and "Бесплатная лицензия" not in en
    assert "Бесплатная лицензия" in ru and "Free binary license" not in ru
    assert all("https://ffmpeg.org/legal.html" in page and "https://docs.nvidia.com/cuda/eula/" in page
               for page in (en, ru))
    source = (stage.HERE / "installer.nsi").read_text("utf8")
    assert "MUI_LANGDLL_DISPLAY" in source and "MUI_LANGDLL_REGISTRY" not in source
    assert "RequestExecutionLevel user" in source
    assert not any(token in source for token in ("WriteReg", "ReadReg", "DeleteReg", "CreateShortCut", "RMDir /r"))


def test_cuda_uninstall_file_ownership_rules(tmp_path, monkeypatch):
    manifest = tmp_path / ".installed"
    pins = runtime_setup.verify_download_manifest(Path(runtime_setup.__file__).with_name("cuda.json"))
    index = {"python": ["python.exe"], "cuda": pins}
    sha = "a" * 64
    valid = {"python.exe": sha, "Lib/site-packages/torch/__init__.py": sha,
             "Lib/site-packages/torch-2.16.0+cu132.dist-info/METADATA": sha}
    monkeypatch.setattr(runtime_setup, "CUDA_CONTENT", runtime_setup.cuda_content(valid))
    manifest.write_text(json.dumps(valid))
    assert runtime_setup.cuda_inventory(manifest, index) == valid
    for name, value in (("Lib/site-packages/private/weights.gguf", sha), ("Lib/site-packages/torch/user.pt", sha),
                        ("Lib/site-packages/scripts/test.py", sha), ("Lib/site-packages/torch/demo.pth", sha),
                        ("Lib/site-packages/torch/extra.py", sha),
                        ("Lib/site-packages/torch-2.16.0+cu132.dist-info/user.txt", sha),
                        ("Lib/site-packages/torch-2.16.0+cu132.dist-info/LICENSE.py", sha),
                        ("Lib/site-packages/torch/TEST.py", 1), ("Lib/site-packages/torch/TEST.py", "bad"),
                        ("Lib/site-packages/torch/__INIT__.py", sha)):
        manifest.write_text(json.dumps({**valid, name: value}))
        with pytest.raises(ValueError):
            runtime_setup.cuda_inventory(manifest, index)
