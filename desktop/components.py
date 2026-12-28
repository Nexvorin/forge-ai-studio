"""Reproduce the component inventory from the pinned archives and npm locks."""
import argparse
import csv
from email.parser import BytesParser
import hashlib
from io import StringIO
import json
from pathlib import Path
import re
import tarfile
from urllib.parse import unquote
from zipfile import ZipFile

from runtime_setup import digest, local, package_name, safe_parts, verify_download_manifest
from stage import ARTWORK, HERE, ROOT, VERSION, FFMPEG_DLL, NSIS, PYTHON


# SHA-256 values of universal wheels, cross-checked against the PyPI release attestations.
TEST_WHEELS = {
    ("iniconfig", "2.3.1"): "9121e2c1fdb355232495be3194c8dfe87ccc2d5dee45947b78e68f499790d7a7",
    ("pluggy", "1.7.0"): "7dd7b0d8832ba3cb632c306926ded123429211b83641b35dc5c41ad2d34f9bec",
    ("pytest", "9.2.0"): "07acdcf88ec174f907dc01af70bf52d49b014bbab03faeeade31c96b18c2e588",
}


def native_libraries(cache):
    # Version data from Astral's 20261215 build manifest and the pinned
    # interpreter. For static dependencies the hash covers the containing file.
    inputs = {
        "python312.dll": ("zlib", "1.4", "Zlib"),
        "libcrypto-3-x64.dll": ("OpenSSL libcrypto", "3.5.10", "Apache-2.0"),
        "libssl-3-x64.dll": ("OpenSSL libssl", "3.5.10", "Apache-2.0"),
        "sqlite3.dll": ("SQLite", "3.55.0", "Public domain"),
        "libffi-8.dll": ("libffi", "3.8.3", "MIT"),
        "pyexpat.pyd": ("Expat", "2.9.0", "MIT"),
        "_decimal.pyd": ("libmpdec", "2.5.1", "BSD-2-Clause"),
        "_bz2.pyd": ("bzip2", "1.0.8", "bzip2-1.0.6"),
        "_lzma.pyd": ("liblzma", "5.8.5", "0BSD"),
    }
    source = cache / "python.tar.gz"
    if digest(source) != PYTHON:
        raise ValueError("Invalid CPython release archive")
    with tarfile.open(source, "r:gz") as archive:
        for item in archive:
            path = Path(item.name)
            if path.name in inputs and path.parent in (Path("python"), Path("python/DLLs")) and item.isfile():
                with archive.extractfile(item) as f:
                    checksum = hashlib.file_digest(f, "sha256").hexdigest()
                yield "native-python", *inputs.pop(path.name), path.name, checksum
    if inputs:
        raise ValueError("Missing native library or extension")


def license_text(info):
    text = info.get("License-Expression") or info.get("License")
    if not text:
        text = " OR ".join(c.split(" :: ")[-1] for c in info.get_all("Classifier", [])
                           if c.startswith("License :: "))
    if not text:
        raise ValueError(f"No license declaration for {info['Name']}")
    # These pinned releases have generic BSD metadata and a complete
    # three-clause text in their wheel licenses or in the pynvml.py header.
    if text in ("BSD", "BSD License") and info["Name"].lower() in {
            "colorama", "jinja2", "mpmath", "nvidia-ml-py", "sympy"}:
        return "BSD-3-Clause"
    return {"Apache": "Apache-2.0", "Apache Software License": "Apache-2.0",
            "Apache 2.0 License": "Apache-2.0", "MIT License": "MIT", "ISC License": "ISC",
            "PSFL": "PSF-2.0"}.get(text, text)


def pillow_libraries(wheel):
    # Version reports from PIL.features.version() in this exact wheel.
    # The first four share Pillow's extension. The import format allowlist
    # excludes TIFF and JPEG 2000 even though the extension contains their code.
    for extension, components in (
            ("_imaging", (("libjpeg-turbo", "3.2.0", "IJG AND BSD-3-Clause"),
                          ("OpenJPEG", "2.5.4", "BSD-2-Clause"),
                          ("zlib-ng", "2.3.3", "Zlib"),
                          ("libtiff", "4.7.2", "libtiff"))),
            ("_webp", (("libwebp", "1.6.0", "BSD-3-Clause"),))):
        member = f"PIL/{extension}.cp312-win_amd64.pyd"
        sha = hashlib.sha256(wheel.read(member)).hexdigest()
        for component in components:
            yield "native-pillow", *component, member, sha


def verify_ui_notices(frontend):
    lock = json.loads((ROOT / "frontend/package-lock.json").read_text("utf8"))["packages"]
    packages = {(entry.get("name", key.split("node_modules/")[-1]), entry["version"], entry["license"])
                for key, entry in lock.items() if key}
    required = set(lock[""]["dependencies"])
    counts = []
    for folder in (frontend, frontend / "en"):
        page = local(folder / "THIRD-PARTY.md").read_text("utf8")
        seen = set()
        for item in re.split("^## ", page, flags=re.M)[1:]:
            title, _, terms = item.partition("\n")
            entry = re.fullmatch(r"(.+) - (\S+) \((.*)\)", title.strip())
            if (not entry or entry.groups() not in packages or len(terms.strip()) < 150
                    or entry.groups() in seen):
                raise ValueError("Check frontend version, license and nonempty notices in both languages")
            seen.add(entry.groups())
        if not required.issubset({name for name, _, _ in seen}):
            raise ValueError("Incomplete notices for directly imported UI dependencies")
        counts.append(len(seen))
    print("Bundled UI license notices (RU, EN):", *counts)


def verify_notices(cache, app):
    """Keep every original license file from the wheels, including nested packages."""
    verify_ui_notices(app / "resources/studio/frontend/dist")
    site = app / "resources/runtime/Lib/site-packages"
    external = {sha for _, sha, _ in verify_download_manifest(HERE / "upstream.json")[1:]}
    without, count = set(), 0
    for name, sha in json.loads((HERE / "cpu.json").read_text("utf8")).items():
        file = local(cache / ("Forge-Packages" if sha in external else "wheels") / name)
        if digest(file) != sha:
            raise ValueError("Wheel changed during the notice check")
        with ZipFile(file) as wheel:
            entries = [item for item in wheel.infolist() if not item.is_dir() and re.search(
                r"(?:^|/)(?:licen[cs]e|copying|notice|copyright|authors|credits)(?:[-_./]|$)", item.filename, re.I)]
            if not entries:
                without.add(name.split("-")[0])
            for entry in entries:
                path = local(site.joinpath(*safe_parts(entry.filename)))
                if entry.file_size > 16 << 20 or digest(path) != hashlib.sha256(wheel.read(entry)).hexdigest():
                    raise ValueError("Missing or altered redistribution notice")
                count += 1
    if without != {"nvidia_ml_py", "kernels", "tokenizers", "sentencepiece"}:
        raise ValueError("Recheck upstream license exceptions")
    header = (site / "pynvml.py").read_text("utf8")[:1800]
    apache = (site / "accelerate-1.16.0.dist-info/licenses/LICENSE").read_text("utf8")
    chromium = (app / "LICENSES.chromium.html").read_text("utf8")
    if ("Neither the name of the NVIDIA" not in header or "Version 2.0, January 2004" not in apache
            or not all(item in chromium for item in ("Node.js contributors", "FFmpeg", "V8"))
            or not all((app / name).stat().st_size > 512 for name in (
                "LICENSE", "NSIS-COPYING.txt", "resources/runtime/LICENSE.txt",
                "FORGE-THIRD-PARTY.txt", "FORGE-NOTICES.txt", "FORGE-COMPONENTS.csv"))):
        raise ValueError("Missing component attribution")
    print("Verified original Python notices:", count, "plus 4 packages covered by header/shared terms.")


def inventory(cache):
    upstream = verify_download_manifest(HERE / "upstream.json")
    external = {sha for _, sha, _ in upstream[1:]}
    yield "core", "CPython (Astral build)", "3.12.16", "PSF-2.0 and third-party notices", "python.tar.gz", PYTHON
    yield from native_libraries(cache)
    yield "installer", "NSIS", "3.13", "Zlib and applicable plugin terms", "nsis-3.13.zip", NSIS
    yield "upstream", "Electron", "45.8.2", "MIT and Chromium third-party terms", package_name(*upstream[0]), upstream[0][1]
    yield "upstream", "Chromium", "156.0.8078.159", "BSD-3-Clause and multiple", "LICENSES.chromium.html", ""
    yield "upstream", "Node.js", "24.24.0", "MIT and multiple", "LICENSES.chromium.html", ""
    yield "upstream", "FFmpeg", "9db86ce5b5b454dfc96c435f9f0723012980c37f", "LGPL-2.1-or-later", \
          "ffmpeg.dll", FFMPEG_DLL
    yield "assets", "Wikimedia Commons pets", "48 thumbnails", "CC0-1.0", "examples/pets/sources.json", ""
    for name, sha in ARTWORK.items():
        file = f"frontend/public/art/{name}"
        if digest(local(ROOT / file)) != sha:
            raise ValueError("Unexpected decorative artwork")
        yield "artwork", "ImageGen interface illustration", VERSION, "Project artwork, see docs/ARTWORK.md", file, sha
    yield "asset-credits", "Helsinki-NLP opus-mt-ru-en", "0.2 translation drafts", "CC-BY-4.0", "FORGE-THIRD-PARTY.txt", ""
    yield ("optional-gguf", "llama.cpp CPU x64", "b13743", "MIT and LLVM OpenMP notices",
           "llama-b13743-bin-win-cpu-x64.zip", "d354478ffd7e390a97d56469e6d039cb6a3f83fee4152f612cd6c8afb0f153cb")
    yield ("optional-gguf", "llama.cpp HF converter", "4e7481175cbd4759df8bee2f1c1a0073effbebd7", "MIT",
           "forge/ml/install_gguf.py", "a169787c44a37a9e0a9c0739971ec9ebf83940bdc12589107162e072a9d02556")
    yield ("optional-wasi", "wasmtime", "51.0.0", "Apache-2.0 WITH LLVM-exception",
           "wasmtime-51.0.0-py3-none-win_amd64.whl", "ee0f1c5da515e1b8caaeb755102421a610704777830771d06290fb1e37a9cc49")
    yield ("optional-wasi", "CPython (Brett Cannon WASI build)", "3.15.3 SDK 33", "PSF-2.0 and third-party notices",
           "python-3.15.3-wasi_sdk-33.zip", "5c16423350e8ea3fc91d197ba17a3bff79e3ff17e4378c8e47f8f69be277ae09")
    torch = None
    for name, sha in json.loads((HERE / "cpu.json").read_text("utf8")).items():
        wheel = cache / ("Forge-Packages" if sha in external else "wheels") / name
        if digest(wheel) != sha:
            raise ValueError(f"Bad wheel hash: {name}")
        with ZipFile(wheel) as z:
            meta = next(n for n in z.namelist() if n.endswith(".dist-info/METADATA") and n.count("/") == 1)
            info = BytesParser().parsebytes(z.read(meta))
            if info["Name"].lower() == "pillow":
                yield from pillow_libraries(z)
            for entry in sorted(z.namelist()):
                if entry.endswith(".dist-info/METADATA") and entry != meta:
                    nested = BytesParser().parsebytes(z.read(entry))
                    yield ("vendored-python", nested["Name"], nested["Version"], license_text(nested),
                           name + "#" + entry, sha)
        license_id = license_text(info)
        if info["Name"] == "torch":
            torch = license_id
        yield "upstream" if sha in external else "core", info["Name"], info["Version"], license_id, name, sha
    for url, sha, _ in verify_download_manifest(HERE / "cuda.json"):
        wheel = unquote(url.rsplit("/", 1)[-1])
        name, version, *_ = wheel.split("-")
        terms = {"torch": torch, "cuda_pathfinder": "Apache-2.0", "cuda_toolkit": "NVIDIA CUDA metadata only",
                 "nvidia_cusparselt_cu13": "NVIDIA Proprietary Software"}
        yield "optional-cuda", name.replace("_", "-"), version, terms.get(name, "LicenseRef-NVIDIA-Proprietary"), wheel, sha
    for line in (ROOT / "requirements.lock").read_text("utf8").splitlines():
        name, version = line.split("==")
        if name in ("iniconfig", "pluggy", "pytest"):
            yield ("python-test", name, version, "MIT", f"{name}-{version}-py3-none-any.whl",
                   TEST_WHEELS[(name, version)])
    for group in ("frontend", "desktop"):
        entries = json.loads((ROOT / group / "package-lock.json").read_text("utf-8"))["packages"]
        for key, entry in sorted(entries.items()):
            if not key:
                continue
            name = entry.get("name", key.split("node_modules/")[-1])
            phase = f"{group}-build" if entry.get("dev") else f"{group}-dependency"
            yield phase, name, entry["version"], entry["license"], key, entry["integrity"]


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("cache", type=Path)
    cli.add_argument("--check", action="store_true", help="Reject outdated inventory and core download lock")
    args = cli.parse_args()
    rows = list(inventory(args.cache))
    file = StringIO()
    writer = csv.writer(file, lineterminator="\n")
    writer.writerow(["scope", "component", "version", "declared_terms", "evidence", "SHA-256_or_npm_integrity"])
    writer.writerows(rows)
    def pins(*groups):
        return sorted(f"{name}=={version} --hash=sha256:{sha}\n"
                      for group, name, version, _, item, sha in rows if group in groups and item.endswith(".whl"))

    core, cpu, tests = pins("core"), pins("core", "upstream"), pins("python-test")
    expected = {line.partition(" ")[0].casefold() for line in cpu}
    if (expected != set((HERE / "cpu.lock").read_text("utf8").casefold().splitlines())
            or len(tests) != len(TEST_WHEELS) or len(cpu) != len(core) + 5):
        raise ValueError("Check CPU and test pins against requirements.lock and cpu.lock")
    for path, content, encoding in (
            (ROOT / "docs" / f"COMPONENTS-{VERSION}.csv", file.getvalue(), "utf-8-sig"),
            (HERE / "core-requirements.lock", "".join(core), "utf-8"),
            (HERE / "cpu-requirements.lock", "".join(cpu), "utf-8"),
            (HERE / "test-requirements.lock", "".join(tests), "utf-8")):
        if args.check:
            if path.read_text(encoding) != content:
                raise ValueError(f"Refresh {path.name} with desktop/components.py")
        else:
            path.write_text(content, encoding=encoding, newline="\n")
    print(len(rows), "component entries,", len(core), "core wheels,", len(cpu), "CPU wheels,", len(tests), "test wheels")
