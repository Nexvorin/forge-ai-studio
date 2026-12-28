"""Build the unsigned Windows x64 installer offline from verified release inputs.

Run with Python 3.12 after the UI build. The generated NSIS executable contains
Forge, the small CPython bootstrap and the offline subset of dependencies.
Neither the NVIDIA runtime nor Electron itself is redistributed in the EXE.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import py_compile
import re
import shutil
import stat
import subprocess
import sys
import tarfile
import tempfile
from urllib.parse import unquote
import zipfile

from runtime_setup import (CUDA_CONTENT, CUDA_PATHS, VERSION, children, configure_electron, dependencies, digest,
                           hashes, local, regular, safe_parts, unpack, verify_download_manifest)

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
BUILD = ROOT / "build/reforge/packaging"
RELEASE = ROOT / "release/reforge"
INSTALLER = f"Forge-AI-Studio-{VERSION}-windows-x64.exe"
PYTHON = "51ce1061f62891598a63d3adefd55d4e6381ac82f2d2dbc7fe352511789831da"
NSIS = "ba63dffc4410ee89193e1cb5a41989991bd77c61068da17e3156d136b7b0b3d8"
FFMPEG = "5db6922936f511c63f64b9a23f78b41f45ce6d85d4047bc6bb4bdf61a04030a0"
FFMPEG_REFORGE = "627a2f566286c9589a0fc9c643a603f39b4e6c6ff1b7f202a60bcc1ee5dc0571"
FFMPEG_DLL = "267cb4e0f138e1461555f44030ee9a175fde05638ed9e106ca912bc3e4de4ad1"
ARTWORK = {
    "alpine.webp": "efc5ae07806a979e10491fea45fd2ba505feb04a1ddd19b8200feb2326e20575",
    "fox.webp": "982b96830f1ba2c0b82e6d93c0a2471919582af972e7439854eddc3bb888748e",
    "parcel.jpg": "3db9cafd35fca67b535328ecb5963a7d8e62ea0e7d84ac173d3439c759b48037",
}
ALLOWED_DLLS = {"python312.dll", "python3.dll", "libcrypto-3-x64.dll", "libssl-3-x64.dll",
                "libffi-8.dll", "sqlite3.dll"}


def copy(source, dest):
    if not regular(source) or not source.is_file():
        raise ValueError(f"Missing build input: {source.name}")
    dest.parent.mkdir(parents=True, exist_ok=True)
    with source.open("rb") as src, dest.open("xb") as dst:
        shutil.copyfileobj(src, dst, 1 << 20)


def write_json(path, obj):
    path.write_text(json.dumps(obj, sort_keys=True, separators=(",", ":")), encoding="utf-8", newline="\n")


def compile_file(source, out):
    py_compile.compile(str(source), str(out), source.relative_to(ROOT).as_posix(), doraise=True,
                       invalidation_mode=py_compile.PycInvalidationMode.UNCHECKED_HASH)


def wizard_licenses(work):
    """Keep installed terms bilingual and show only the selected language in NSIS."""
    parts = (HERE / "public/LICENSE.txt").read_text("utf-8-sig").strip().split("\n\n")
    if (len(parts) != 15 or parts[1] != "Бесплатная лицензия на приложение"
            or parts[6] != "Free binary license" or parts[11].count(" / ") != 1
            or not parts[-1].startswith("https://")):
        raise ValueError("Check the two localized license pages after editing the terms")
    headings = parts[11].split(" / ")
    for language, header, terms, downloads in (
            ("ru", headings[0], parts[1:6], parts[12]),
            ("en", headings[1], parts[6:11], parts[13])):
        page = "\n\n".join([parts[0], *terms, header, downloads, parts[-1]])
        if language == "en" and re.search("[А-Яа-яЁё]", page):
            raise ValueError("Unexpected Russian text on the English terms page")
        (work / f"license-ui-{language}.txt").write_text(page, encoding="utf-16", newline="\r\n")


def zip_entry(archive, name, data):
    entry = zipfile.ZipInfo(name)
    entry.compress_type = zipfile.ZIP_DEFLATED
    entry.create_system = 0
    archive.writestr(entry, data)


def interpreter(cache, rt):
    archive = local(cache / "python.tar.gz")
    if digest(archive) != PYTHON:
        raise ValueError("Unverified Python archive")
    rt.mkdir()
    with tarfile.open(archive, "r:gz") as src, zipfile.ZipFile(rt / "python312.zip", "x") as stdlib:
        for entry in src:
            if not entry.isfile():
                continue
            path = Path(*safe_parts(entry.name)).relative_to("python")
            if entry.size > 64 << 20:
                raise ValueError("Unexpected Python member size")
            if path.parent in (Path("."), Path("DLLs")):
                if path.name.startswith(("_test", "_ctypes_test", "_tkinter", "tcl86", "tk86",
                                         "vcruntime", "pythonw.exe", "_msi.", "zlib1.dll")):
                    continue
                if path.suffix.casefold() == ".dll" and path.name not in ALLOWED_DLLS:
                    raise ValueError("Unexpected Python library")
                with (rt / path.name).open("xb") as out:
                    shutil.copyfileobj(src.extractfile(entry), out)
            elif (path.parts[0] == "Lib" and path.suffix == ".py" and
                  path.parts[1] not in ("site-packages", "ensurepip", "test", "idlelib", "tkinter", "turtledemo")):
                zip_entry(stdlib, path.relative_to("Lib").as_posix(), src.extractfile(entry).read())
    (rt / "python312._pth").write_text("python312.zip\n.\nLib\\site-packages\n..\\studio\n", encoding="ascii",
                                       newline="\n")


def nsis(archive, work):
    """Use only the official portable compiler with a known SHA-256, never PATH."""
    if digest(local(archive)) != NSIS:
        raise ValueError("Invalid NSIS archive")
    root = work / "compiler"
    root.mkdir()
    with zipfile.ZipFile(archive) as source:
        for member in source.infolist():
            if member.is_dir():
                continue
            folder, *parts = safe_parts(member.filename)
            if folder != "nsis-3.13" or stat.S_ISLNK(member.external_attr >> 16):
                raise ValueError("Invalid NSIS entry")
            if parts[0] not in ("Bin", "Include", "Plugins", "Contrib", "Stubs", "COPYING"):
                continue
            if parts[0] == "Bin" and parts[1] not in ("makensis.exe", "zlib1.dll"):
                continue
            if parts[0] == "Plugins" and (parts[1] != "x86-unicode" or parts[-1] not in (
                    "System.dll", "nsDialogs.dll", "nsExec.dll", "LangDLL.dll", "StartMenu.dll")):
                continue
            out = root.joinpath(*parts)
            out.parent.mkdir(parents=True, exist_ok=True)
            with source.open(member) as src, out.open("xb") as dst:
                shutil.copyfileobj(src, dst)
    return root / "Bin/makensis.exe"


def copy_tree_checked(source, dest, suffixes):
    for file in children(source):
        relative = file.relative_to(source)
        if (file.suffix.lower() not in suffixes or any(p.startswith(".") for p in relative.parts)
                or file.stat().st_size > 32 << 20):
            raise ValueError(f"Unexpected release resource: {relative}")
        copy(file, dest / relative)


def studio(work, app, *, smoke=False):
    resources = app / "resources"
    target = resources / "studio"
    target.mkdir(parents=True)
    (app / ".forge-build").write_text("forge-ai-studio/" + VERSION, encoding="utf8")
    for file in children(ROOT / "forge"):
        relative = file.relative_to(ROOT)
        if "__pycache__" in relative.parts:
            continue
        if not all(part.isidentifier() for part in relative.parts[:-1]):
            raise ValueError(f"Unexpected backend directory: {relative.parent}")
        if file.suffix == ".py":
            if not file.stem.isidentifier():
                raise ValueError(f"Unexpected Python module: {relative}")
            compile_file(file, target / relative.with_suffix(".pyc"))
        elif re.fullmatch(r"(?:[a-z][a-z0-9_]{0,62}\.)?messages\.json", file.name):
            if file.stat().st_size > 8 << 20:
                raise ValueError(f"Oversized translation catalog: {relative}")
            messages = json.loads(file.read_text("utf8"))
            if not isinstance(messages, dict) or not all(isinstance(value, str) for value in messages.values()):
                raise ValueError(f"Invalid translation catalog: {relative}")
            copy(file, target / relative)
        elif not smoke:
            raise ValueError(f"Unexpected backend file: {relative}")

    for lang in ("ru", "en"):
        name = f"routes-{lang}.jsonl"
        copy(ROOT / "examples" / name, target / "examples" / name)
    pets = ROOT / "examples/pets"
    rows = json.loads((pets / "sources.json").read_text("utf8"))
    expected = {"sources.json", "LICENSE.md"}
    for row in rows:
        path = row["file"]
        if (not re.fullmatch(r"(cats|dogs)/[0-9]+\.jpg", path) or path in expected
                or row["license"] != "CC0-1.0" or digest(local(pets / path)) != row["sha256"]):
            raise ValueError("Unverified tutorial image")
        expected.add(path)
    if {f.relative_to(pets).as_posix() for f in children(pets)} != expected:
        raise ValueError("Unexpected tutorial files")
    copy_tree_checked(pets, target / "examples/pets", {".md", ".json", ".jpg"})

    ui = ROOT / "frontend/dist"
    if not (ui / "index.html").is_file() or not (smoke or (ui / "en/index.html").is_file()):
        raise ValueError("Build both localized frontend entry points before packaging")
    for folder in (ui, ui / "en"):
        if not smoke and hashes(local(folder / "art")) != ARTWORK:
            raise ValueError("Review decorative UI artwork and rebuild both languages")
    copy_tree_checked(ui, target / "frontend/dist",
                      {".html", ".js", ".css", ".svg", ".woff2", ".woff", ".ttf", ".webp", ".png", ".jpg", ".md"})
    copy(HERE / "cpu.lock", target / "requirements.lock")
    for name in ("cpu.json", "upstream.json", "cuda.json"):
        copy(HERE / name, target / name)
    for name in ("upstream.json", "cuda.json"):
        verify_download_manifest(target / name)
    compile_file(HERE / "runtime_setup.py", work / "runtime_setup.pyc")
    copy(HERE / "forge.ico", app / "forge.ico")
    for name in ("LICENSE.txt", "THIRD-PARTY.txt", "GUIDE.md", "NOTICES.txt"):
        copy(HERE / "public" / name, app / ("FORGE-" + name))
    copy(work / "compiler/COPYING", app / "NSIS-COPYING.txt")
    copy(ROOT / "docs" / f"COMPONENTS-{VERSION}.csv", app / "FORGE-COMPONENTS.csv")
    write_json(target / "python.json", sorted(p.name for p in (work / "bootstrap").iterdir()))
    cuda_dirs = sorted("-".join(unquote(wheel).rsplit("/", 1)[-1].split("-", 2)[:2]) + ".dist-info"
                       for wheel, _, _ in verify_download_manifest(target / "cuda.json"))
    write_json(work / "runtime-pins.json", {
        "bootstrap": hashes(work / "bootstrap"), "backend": hashes(target / "forge"),
        "cuda": CUDA_CONTENT, "cudaMetadata": cuda_dirs,
        "cudaPaths": hashlib.sha256(CUDA_PATHS.encode("ascii")).hexdigest(),
    })


def build_core(cache, work, app, profile):
    from components import verify_notices
    pins = json.loads((HERE / "upstream.json").read_text("utf8"))
    packages = json.loads((HERE / "cpu.json").read_text("utf8"))
    external = {sha for _, sha, _ in pins[1:]}
    if len(external) != 5 or not external.issubset(packages.values()):
        raise ValueError("Mismatched online dependencies")
    runtime = app / "resources/runtime"
    for name, sha in packages.items():
        if len(safe_parts(name)) != 1 or not name.endswith(".whl"):
            raise ValueError("Invalid wheel pin")
        if sha not in external:
            unpack(cache / "wheels" / name, sha, runtime / "Lib/site-packages")
    with zipfile.ZipFile(work / "core.zip", "x") as archive:
        for f in sorted(children(app)):
            if f.suffix.lower() in {".dll", ".exe", ".lnk", ".sqlite", ".pt", ".gguf", ".safetensors",
                                    ".log", ".tmp", ".map", ".pdb", ".pth", ".key"}:
                raise ValueError(f"Unexpected file in core: {f.name}")
            zip_entry(archive, f.relative_to(app).as_posix(), f.read_bytes())
    for file in (work / "bootstrap").iterdir():
        copy(file, runtime / file.name)
    dependencies(app / "resources", cache / "Forge-Packages", offline=True, pinned=True)
    configure_electron(app, profile)
    if profile == "release":
        verify_notices(cache, app)
    files = hashes(app)
    if files.get("ffmpeg.dll") != FFMPEG_DLL:
        raise ValueError("Unexpected FFmpeg library. Review the matching source kit.")
    if any("imagingmath" in name.lower() or "/ImageMath.py" in name for name in files):
        raise ValueError("Unexpected ImageMath component")
    native_pillow = {name.split("/")[-1].split(".")[0] for name in files
                     if "/site-packages/PIL/" in name and name.endswith(".pyd")}
    if native_pillow != {"_imaging", "_webp"}:
        raise ValueError("Review native Pillow extensions")
    write_json(work / "release.json", {
        "version": VERSION, "profile": profile, "core": digest(work / "core.zip"),
        "python": sorted(f.name for f in (work / "bootstrap").iterdir()), "files": files, "upstream": pins,
        "cuda": verify_download_manifest(HERE / "cuda.json")})
    print("Release inventory:", len(files), "files, excluding the uninstaller and optional CUDA.")


def ffmpeg(cache, out):
    """Retain the exact source tree/patches for the pinned upstream FFmpeg DLL."""
    current = local(cache / f"Forge-{VERSION}-FFmpeg-source.zip")
    if current.is_file():
        if digest(current) != FFMPEG_REFORGE:
            raise ValueError("Invalid FFmpeg source kit")
        copy(current, out)
        return
    archive = local(cache / "Forge-0.2.0-FFmpeg-source.zip")
    if digest(archive) != FFMPEG:
        raise ValueError("Verify the FFmpeg source kit before distribution.")
    with zipfile.ZipFile(archive) as src, zipfile.ZipFile(out, "x") as target:
        for info in src.infolist():
            if info.is_dir():
                continue
            safe_parts(info.filename)
            if stat.S_ISLNK(info.external_attr >> 16) or info.file_size > 8 << 20:
                raise ValueError("Unexpected FFmpeg source entry")
            data = src.read(info)
            if info.filename == "README.txt":
                data = data.replace(b"0.2.0 Public Beta", b"0.3.0 Reforge", 1)
            zip_entry(target, info.filename, data)
    if digest(out) != FFMPEG_REFORGE:
        raise ValueError("Unexpected source kit hash. Use the original release archive.")


def copy_release_files(cache, work, inputs):
    """Copy only completed release deliverables to an empty local output folder."""
    from review_sources import build_inputs
    from verify_setup import inspect, verify_ffmpeg
    if json.loads((work / "release.json").read_text("utf8"))["profile"] != "release":
        raise ValueError("Private diagnostics builds cannot be released")
    local(RELEASE)
    if RELEASE.exists() and any(RELEASE.iterdir()):
        raise ValueError("Use a fresh release folder. Existing artifacts are protected.")
    source = work / f"Forge-{VERSION}-FFmpeg-source.zip"
    ffmpeg(cache, source)
    verify_ffmpeg(source)
    files = (source, work / INSTALLER, HERE / "upstream.json", HERE / "cuda.json")
    for item in files[2:]:
        verify_download_manifest(item)
        if inspect(item, item.name)[1]:
            raise ValueError("Review possible leaks in the download manifest")
    # Confirm the complete installer cycle before exposing a local release.
    before = {item.name: digest(item) for item in files}
    index = digest(work / "release.json")
    subprocess.run([sys.executable, "-B", "-u", HERE / "verify_setup.py", work, cache, "--cancel"],
                   cwd=ROOT, check=True)
    if (any(digest(item) != before[item.name] for item in files)
            or index != digest(work / "release.json") or inputs != build_inputs()):
        raise ValueError("Release inputs changed during validation")
    RELEASE.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=work, prefix="deliver-") as tmp:
        pending = Path(tmp)
        for item in files:
            target = pending / item.name
            copy(item, target)
            if digest(target) != before[item.name]:
                raise ValueError("Release copy failed verification")
        write_json(work / "delivery.json", {"inputs": inputs, "artifacts": before, "index": index})
        for item in files:
            (pending / item.name).rename(RELEASE / item.name)
            print(digest(RELEASE / item.name), item.name)


def build(cache, nsis_archive, *, smoke=False, release=False, qa=False, unpacked=False):
    if sys.version_info[:2] != (3, 12) or os.name != "nt":
        raise RuntimeError("Run the Windows x64 build with Python 3.12")
    if unpacked and (release or qa or smoke):
        raise ValueError("An unpacked verification copy uses the final runtime profile only")
    local(BUILD).mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix="build-", dir=BUILD))
    print("Building in", work.relative_to(ROOT), flush=True)
    if release:
        from review_sources import build_inputs
        if qa or smoke:
            raise ValueError("Only a production profile can be released")
        if local(RELEASE).exists() and any(RELEASE.iterdir()):
            raise ValueError("Use a fresh release folder. Existing artifacts are protected.")
        inputs = build_inputs()
    subprocess.run([sys.executable, "-B", HERE / "components.py", cache, "--check"], cwd=ROOT, check=True)
    if unpacked:
        # Preserve the same notice inventory, without staging any compiler binaries.
        if digest(local(nsis_archive)) != NSIS:
            raise ValueError("Invalid NSIS archive")
        (work / "compiler").mkdir()
        with zipfile.ZipFile(nsis_archive) as source:
            (work / "compiler/COPYING").write_bytes(source.read("nsis-3.13/COPYING"))
    else:
        compiler = nsis(nsis_archive, work)
        wizard_licenses(work)
    node = shutil.which("node.exe")
    if not node or not Path(node).is_absolute() or Path(node).resolve().is_relative_to(ROOT):
        raise FileNotFoundError("Install Node.js for the frontend and desktop builds")
    interpreter(cache, work / "bootstrap")
    app = work / "verified"
    studio(work, app, smoke=smoke)
    subprocess.run([node, HERE / "build.mjs", work], cwd=ROOT, check=True)
    copy(work / "app.asar", app / "resources/app.asar")
    profile = "qa" if qa or smoke else "release"
    print("Electron profile:", profile)
    build_core(cache, work, app, profile)
    if unpacked:
        print("Private verification copy:", (app / "Forge AI Studio.exe").relative_to(ROOT))
        return work
    subprocess.run([compiler, "/NOCONFIG", "/INPUTCHARSET", "UTF8", "/V2", "/WX", "/DFOLDER=" + work.name,
                    "/DINDEX=" + digest(work / "release.json"), HERE / "installer.nsi"], cwd=HERE, check=True)
    print("Unsigned installer:", (work / INSTALLER).relative_to(ROOT), digest(work / INSTALLER))
    if release:
        copy_release_files(cache, work, inputs)
    return work


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("cache", type=Path)
    cli.add_argument("--nsis", type=Path, default=BUILD / "nsis-3.13.zip")
    mode = cli.add_mutually_exclusive_group()
    mode.add_argument("--qa", action="store_true", help="Private Playwright build with Node inspector support")
    mode.add_argument("--unpacked", action="store_true", help="Private production-profile folder without NSIS setup")
    mode.add_argument("--smoke", action="store_true", help="Build a private packaging test before UI completion")
    mode.add_argument("--release", action="store_true", help="Run offline QA and copy final files to release/reforge")
    args = cli.parse_args()
    build(args.cache.absolute(), args.nsis.absolute(), smoke=args.smoke, release=args.release,
          qa=args.qa, unpacked=args.unpacked)
