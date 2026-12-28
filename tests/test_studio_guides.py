"""Offline release checks. Inspect only local links in the shipped documentation."""
from __future__ import annotations

import csv
import json
import re
from pathlib import Path
from urllib.parse import unquote, urlsplit

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"
SHOT = DOCS / "screenshots"
GUIDES = (
    "README PRIVACY SECURITY CHANGELOG docs/INSTALL docs/QUICKSTART docs/MIGRATION "
    "docs/LANGUAGE docs/VISION docs/IMAGING docs/ENCODERS docs/CAPTIONS docs/CHECKPOINTS "
    "docs/MODULES docs/FORMATS docs/HARDWARE docs/BUILD docs/TROUBLESHOOTING docs/LIMITS "
    "docs/TESTS docs/RELEASE docs/SECURITY-REVIEW docs/FAQ docs/GPU"
).split()
SHARED = [
    "GUIDE.md", "INSTALL.md", "README.en.md", "THIRD_PARTY_NOTICES.md",
    "docs/ARTWORK.md", "docs/GALLERY.md", "docs/INSTALLER-AUDIT.md",
    "docs/DATA.md", "docs/ENGINE.md", "docs/DATA_API.md", "docs/ML_API.md", "docs/STORAGE.md",
    "docs/INSTALLER.ru.md", "docs/INSTALLER.en.md", "examples/pets/LICENSE.md",
]
LINK = re.compile(r"!?\[[^\]\n]*]\(([^)\n]+)\)")
HTML = re.compile(r'<(?:img|a)\b[^>]*?\s(?:href|src)="([^"]+)"', re.I)
OFFICIAL = "https://github.com/Nexvorin/forge-ai-studio/"


def page(path):
    source = path.read_text("utf-8-sig")
    return re.sub(r"^```.*?^```\s*$", "", source, flags=re.MULTILINE | re.DOTALL)


def anchors(path):
    for line in page(path).splitlines():
        if line.startswith("#"):
            raw = line.lstrip("# ").strip().lower()
            yield re.sub(r"[^\w -]", "", raw).replace(" ", "-")


def test_paired_guides_and_local_links():
    pages = [ROOT / key for key in SHARED]
    for key in GUIDES:
        suffixes = (".ru", "") if key == "README" else ("", ".en")
        ru, en = (ROOT / (key + lang + ".md") for lang in suffixes)
        assert re.search(r"[а-яё]", page(ru), re.IGNORECASE), key
        assert re.search("[a-zA-Z]{3,}", page(en)), key
        assert en.name in page(ru) and ru.name in page(en), key
        pages.extend((ru, en))
    errors = []
    total = 0
    for doc in pages:
        source = page(doc)
        for link in LINK.findall(source) + HTML.findall(source):
            folder = doc.parent
            if link.startswith(OFFICIAL + "blob/v0.3.0/"):
                folder = ROOT
                link = link.removeprefix(OFFICIAL + "blob/v0.3.0/")
            url = urlsplit(link.strip())
            if url.scheme == "https":
                continue
            assert not (url.scheme or url.netloc or "\\" in link), doc.name
            rel = unquote(url.path)
            target = (folder / rel).resolve() if rel else doc
            assert target.is_relative_to(ROOT), doc.name
            total += 1
            if not target.exists():
                errors.append((doc.name, link, "missing"))
                continue
            if any(part.name not in {f.name for f in part.parent.iterdir()}
                   for part in (target, *target.parents) if part != ROOT and part.is_relative_to(ROOT)):
                errors.append((doc.name, link, "case"))
            for part in target.relative_to(ROOT).parts:
                assert part not in {"build", "release", ".git", "node_modules", "__pycache__"}
            if url.fragment and target.suffix == ".md" and unquote(url.fragment) not in set(anchors(target)):
                errors.append((doc.name, link, "anchor"))
    print(f"{len(GUIDES)} pairs, {len(pages)} documents, {total} local references")
    assert not errors, errors


def test_gallery_and_reports_decode():
    seen = set()
    for path in SHOT.rglob("*"):
        assert not path.is_symlink() and path.resolve().is_relative_to(SHOT)
        if path.is_dir():
            continue
        if path.suffix == ".json":
            assert isinstance(json.loads(path.read_text("utf8")), (list, dict)), path.name
            continue
        assert path.suffix in {".png", ".webp", ".gif"}
        with Image.open(path, formats=("PNG", "WEBP", "GIF")) as img:
            assert img.width * img.height <= 25_000_000
            if path.suffix == ".gif":
                assert 1 < img.n_frames <= 300 and "comment" not in img.info
            else:
                assert img.n_frames == 1
            assert not img.getexif()
            for frame in range(img.n_frames):
                img.seek(frame)
                img.load()
        seen.add(path.relative_to(DOCS).as_posix())
    gallery = page(DOCS / "GALLERY.md")
    listed = {link for link in LINK.findall(gallery) if link.endswith((".png", ".webp", ".gif"))}
    assert listed <= seen
    for kind in ("home", "splash", "light"):
        for lang in ("ru", "en"):
            assert f"screenshots/v030/{kind}-{lang}.png" in listed
    for name in ("training.gif", "startup.gif", "training.png", "hardware.png", "test-cat.png",
                 "test-dog.png", "metrics.png", "generator-expert.png", "generation.png"):
        assert "screenshots/v030/" + name in listed
    print(f"{len(seen)} decoded images, {len(listed)} linked from the gallery")


def test_component_and_change_lists():
    with (DOCS / "COMPONENTS-0.3.0.csv").open("r", encoding="utf-8-sig", newline="") as stream:
        components = list(csv.DictReader(stream))
    assert len(components) == 358
    assert all(row["component"] and row["declared_terms"] for row in components)
    with (DOCS / "CHANGES-0.3.0.csv").open("r", encoding="utf-8-sig", newline="") as stream:
        changed = list(csv.DictReader(stream))
    assert len({row["path"].casefold() for row in changed}) == len(changed)
    for row in changed:
        target = (ROOT / row["path"]).resolve()
        assert target.is_relative_to(ROOT)
        assert row["status"] in {"A", "M", "D"}
        assert target.is_file() == (row["status"] != "D")
    assert {"README.md", "docs/CHANGES-0.3.0.csv", "GUIDE.md", "tests/test_studio_guides.py"} <= {
        row["path"] for row in changed}
    assert all(row["path"].split("/")[0] not in {"build", "release", "marketing", "REFORGE_PROGRESS.md"}
               for row in changed)
    print(f"{len(components)} components, {len(changed)} changed files")
