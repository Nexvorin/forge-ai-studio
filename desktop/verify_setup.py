"""Run a trusted local NSIS build offline in a private test folder.

The test covers a missing dependency, same-size data corruption, clean offline
installation, every installed file hash, occupied-folder refusal and safe removal.
Use --keep instead to create the ready-to-run copy under build/reforge/packaging.
"""
from __future__ import annotations

import argparse
import ast
import ctypes
import hashlib
import json
import os
from pathlib import Path
import re
import struct
import subprocess
import tempfile
import time
import uuid
import zipfile

from runtime_setup import (Cancelled, ELECTRON_PROFILES, Progress, children, digest, install, local,
                           package_name, regular, safe_parts)
from stage import BUILD, FFMPEG_REFORGE, INSTALLER, RELEASE, VERSION, copy

# Print category and release-relative location only. No matched bytes, no snippets.
PATTERNS = {
    "GitHub token": rb"\b(?:gh[pousr]_[A-Za-z0-9]{32,}|github_pat_[A-Za-z0-9_]{48,})",
    "service key": rb"\b(?:sk-(?:proj-)?[A-Za-z0-9_-]{32,}|hf_[A-Za-z0-9]{30,}|AIza[0-9A-Za-z_-]{35})",
    "private key": rb"-----BEGIN (?:OPENSSH |RSA |EC |DSA |ENCRYPTED )?PRIVATE KEY-----",
    "cloud access id": rb"\b(?:AKIA|ASIA)[A-Z0-9]{16}\b",
    "bearer token": rb"(?i:\bbearer [A-Za-z0-9_+./=-]{30,})",
    "JWT": rb"\beyJ[A-Za-z0-9_-]{10,}\.eyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{20,}",
    "embedded credential": rb"(?i:\b(?:api_key|password|access_token)\b[\"']?\s*[:=]\s*[\"'][A-Za-z0-9_-]{20,}[\"'])",
    "URL with credentials": rb"(?i)\b(?:https?|socks5|ftp)://[^:/@\s<>]+:[^/@\s<>]{1,256}@",
    "cookie": rb"(?i)\b(?:set-cookie|cookie)[\"']?\s*[:=]\s*[\"']?[a-z0-9_.-]+=[a-z0-9%_+/=-]{12,}",
    "other provider credential": (rb"\b(?:xox[baprs]-[A-Za-z0-9-]{20,}|npm_[a-zA-Z0-9]{32,}|"
                                  rb"glpat-[A-Za-z0-9_-]{20,}|(?:rk|sk)_(?:live|test)_[a-zA-Z0-9]{16,})"),
    "personal path": rb"(?i:[A-Z]:[\\/]{1,2}(?:Users[\\/]{1,2}[A-Za-z0-9_.-]+[\\/]|Development[\\/]{1,2}Projects[\\/]|AI[\\/]{1,2}(?:Cache|Runtimes|Models|Experiments)[\\/]))",
}
SCAN = {name: re.compile(value) for name, value in PATTERNS.items()}
MARKERS = {
    "GitHub token": (b"ghp_", b"gho_", b"ghu_", b"ghs_", b"ghr_", b"github_pat_"),
    "service key": (b"sk-", b"hf_", b"aiza"),
    "private key": (b"private key-----",),
    "cloud access id": (b"akia", b"asia"),
    "bearer token": (b"bearer ",),
    "JWT": (b".eyj",),
    "embedded credential": (b"api_key", b"password", b"access_token"),
    "URL with credentials": (b"://",),
    "cookie": (b"cookie",),
    "other provider credential": (b"xox", b"npm_", b"glpat-", b"rk_", b"sk_"),
    "personal path": (b":\\", b":/"),
}
PRIVATE_SUFFIXES = {".lnk", ".sqlite", ".sqlite3", ".db", ".pt", ".gguf", ".safetensors", ".log", ".tmp",
                    ".map", ".pdb", ".pth", ".key", ".pfx", ".docx", ".pdf", ".bak", ".partial",
                    ".p12", ".kdbx", ".jks", ".ppk", ".har", ".dmp", ".onnx", ".ckpt", ".rdp", ".dump",
                    ".xlsx", ".pptx", ".eml", ".msg", ".parquet", ".arrow"}
# The URL parsers include sample userinfo in documentation and negative tests.
# A changed file always requires review, even when its relative path is unchanged.
URL_DOCSTRINGS = {
    "httpx/_urls.py": "a9ef05964015f9499a66e55cd0c4e1e0ae7a51f93cd9a1fe9e007d793edb7981",
    "httpx2/_urls.py": "7ffaa9f3df526162d11e35f551358b32053e0de4df8080b95e7aba48eaa98540",
    "pydantic/networks.py": "6085ec09a594a84ec533000ee6e8d85c294c2f123728fe9ed8c755c273f95f8b",
}
FFMPEG_URL_EXAMPLES = {
    "ffmpeg/doc/protocols.texi": "13fd9f51693a271dc302090631723be5657b0b0e4932210c9ccfbfb2f8430acb",
    "ffmpeg/libavformat/tests/url.c": "9ef2d810636f3e8be4e4cf266c87136dd3851730e7a0e0d4f60d1f82f3638220",
    "ffmpeg/tests/ref/fate/url": "a5b2378a47e738a3513eedb60c2b49eeb9f8f483713a377f03615c8c0f80d1ed",
}


def scan(data):
    lower = data.lower()
    return {category for category, pattern in SCAN.items()
            if any(marker in lower for marker in MARKERS[category]) and pattern.search(data)}


def is_example_text(path, *, url=False):
    """Confirm a placeholder in a documented example without disclosing the text."""
    data = path.read_bytes()
    tree = ast.parse(data)
    docs = [ast.get_docstring(fn, clean=False) or "" for fn in ast.walk(tree)
            if isinstance(fn, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef))]
    if url:
        matches = SCAN["URL with credentials"].findall(data)
        return bool(matches) and all(any(m.decode("utf8") in doc for doc in docs) for m in matches)
    matches = SCAN["embedded credential"].findall(data)
    return bool(matches) and all(
        re.search(rb"(?i:x{4,}|dummy|placeholder|your[_-]|example|fake)", candidate)
        and any(candidate.decode("utf8") in doc for doc in docs) for candidate in matches
    )


def has_host_path(path):
    # This local comparison does not enumerate profiles or print the account name.
    host = Path.home().name.lower().encode("utf-8")
    previous = b""
    with path.open("rb") as file:
        while chunk := file.read(2 << 20):
            data = (previous + chunk).replace(b"\x00", b"").lower().replace(b"/", b"\\").replace(b"\\\\", b"\\")
            if (b"\\users\\" + host + b"\\" in data or b"\\development\\projects\\" in data
                    or re.search(rb":\\ai\\(?:cache|runtimes|models|experiments)\\", data)):
                return True
            previous = data[-512:]
    return False


def inspect(file, name):
    hits = set()
    if (file.suffix.lower() in PRIVATE_SUFFIXES or file.name.lower().startswith(".env") or "__pycache__" in file.parts
            or file.name.lower() in ("cookies", "cookies-journal", "id_rsa", "id_ed25519", ".netrc", ".npmrc",
                                     "credentials.json", "secrets.json", "cookies.txt", "cookies.json", ".pypirc")
            or file.suffix.lower() == ".pem" and not name.endswith("/certifi/cacert.pem")):
        return None, {"unexpected file"}
    h = hashlib.sha256()
    overlap = b""
    with file.open("rb") as f:
        while piece := f.read(2 << 20):
            h.update(piece)
            buffer = overlap + piece
            hits.update(scan(buffer))
            if b"\x00" in buffer:
                hits.update(scan(buffer.replace(b"\x00", b"")))
            overlap = buffer[-512:]
    if file.name == "python312.zip":
        with zipfile.ZipFile(file) as z:
            for entry in z.infolist():
                safe_parts(entry.filename)
                if entry.file_size > 16 << 20:
                    raise ValueError("Invalid standard-library entry")
                hits.update(scan(z.read(entry)))
    return h.hexdigest(), hits


def verify_files(root, index, *, installed=True):
    expected = index["files"]
    names = {path.relative_to(root).as_posix() for path in children(root)}
    required = set(expected)
    if installed:
        required.add("Uninstall.exe")
    if names != required:
        raise ValueError(f"Unexpected file inventory: {len(names-required)} extra, {len(required-names)} missing")
    issues = []
    upstream_paths = examples = url_examples = 0
    for name in sorted(names):
        path = root.joinpath(*safe_parts(name))
        checksum, alerts = inspect(path, name)
        if name in expected and checksum != expected[name]:
            alerts.add("hash mismatch")
        # Electron's own URL parser examples are in the pinned EXE itself.
        if ("URL with credentials" in alerts and name == "Forge AI Studio.exe"
                and checksum == ELECTRON_PROFILES[index["profile"]][1]):
            url_examples += 1
            alerts.remove("URL with credentials")
        # Native upstream wheels contain upstream build-system paths. Keep them
        # distinct from the workstation profile and Forge project locations.
        if checksum == expected.get(name) and name.startswith("resources/runtime/"):
            if "personal path" in alerts and not has_host_path(path):
                upstream_paths += 1
                alerts.remove("personal path")
            if ("embedded credential" in alerts and "/huggingface_hub/inference/" in name
                    and name.endswith(".py") and is_example_text(path)):
                examples += 1
                alerts.remove("embedded credential")
            if ("URL with credentials" in alerts
                    and checksum == URL_DOCSTRINGS.get(name.removeprefix("resources/runtime/Lib/site-packages/"))
                    and is_example_text(path, url=True)):
                url_examples += 1
                alerts.remove("URL with credentials")
        if alerts:
            issues.append((name, sorted(alerts)))
    print("Third-party build-path markers:", upstream_paths, "verified example placeholders:", examples,
          "pinned URL example locations:", url_examples)
    print("Files checked:", len(names), "alert locations:", len(issues), flush=True)
    for name, alerts in issues[:30]:
        print(name, ", ".join(alerts))
    if issues:
        raise ValueError("Review possible release leaks or differences in the local inventory.")


def verified_application(work, *, installed=False):
    """Recheck the private package contents before launching any developer probes."""
    from runtime_setup import verify_tree
    if os.name != "nt" or local(work).parent != BUILD or not re.fullmatch(r"build-[a-zA-Z0-9_-]+", work.name):
        raise ValueError("Expected a packaged Windows test build")
    app = local(BUILD / "local" if installed else work / "verified")
    index = json.loads(local(work / "release.json").read_text("utf8"))
    profile = index["profile"]
    if (index["version"] != VERSION or profile not in ELECTRON_PROFILES
            or index["files"].get("Forge AI Studio.exe") != ELECTRON_PROFILES[profile][1]
            or installed and profile != "release"):
        raise ValueError("Unexpected Electron profile")
    expected = index["files"].copy()
    if installed:
        expected["Uninstall.exe"] = digest(local(app / "Uninstall.exe"))
    verify_tree(app, expected)
    return app, profile


def unsigned_pe(file):
    with file.open("rb") as f:
        if f.read(2) != b"MZ":
            raise ValueError("Invalid installer executable")
        f.seek(60)
        f.seek(struct.unpack("<I", f.read(4))[0])
        if f.read(4) != b"PE\x00\x00":
            raise ValueError("Invalid PE header")
        f.seek(20, 1)
        magic = struct.unpack("<H", f.read(2))[0]
        if magic not in (0x10B, 0x20B):
            raise ValueError("Unsupported PE architecture")
        f.seek((96 if magic == 0x10B else 112) - 2 + 4 * 8, 1)
        return struct.unpack("<II", f.read(8)) == (0, 0)


def verify_ffmpeg(file):
    if digest(file) != FFMPEG_REFORGE:
        raise ValueError("Unexpected source kit digest")
    hits = url_examples = 0
    with zipfile.ZipFile(file) as z:
        if len(z.infolist()) > 20_000 or sum(e.file_size for e in z.infolist()) > 256 << 20:
            raise ValueError("Unexpected source kit size")
        for entry in z.infolist():
            safe_parts(entry.filename)
            if entry.file_size > 8 << 20:
                raise ValueError("Unexpected source file size")
            data = z.read(entry)
            issues = scan(data)
            if ("URL with credentials" in issues
                    and FFMPEG_URL_EXAMPLES.get(entry.filename) == hashlib.sha256(data).hexdigest()):
                issues.remove("URL with credentials")
                url_examples += 1
            # The pinned TLS parser compares a literal PEM opening delimiter.
            # It contains no matching encoded key body.
            if (entry.filename == "ffmpeg/libavformat/tls_openssl.c"
                    and hashlib.sha256(data).hexdigest() == "0567d5c8204c80a61074065a5044abea1f972694d41b60cbcd03dd89d05b677f"
                    and not re.search(rb"[A-Za-z0-9+/=]{60,}", data)):
                issues.discard("private key")
            if issues:
                hits += 1
                print(entry.filename, sorted(issues))
        print("Source kit files checked:", len(z.infolist()), "pinned URL example locations:", url_examples,
              "alerts:", hits)
        if hits:
            raise ValueError("Review FFmpeg source kit notices.")


def run_binary(path, folder, expected):
    system = os.environ.get("SystemRoot", r"C:\Windows")
    scratch = folder / "test-profile"
    scratch.mkdir(exist_ok=True)
    env = dict(SystemRoot=system, WINDIR=system, PATH=os.pathsep.join((system + r"\System32", system)),
               TEMP=str(scratch), TMP=str(scratch), USERPROFILE=str(scratch), LOCALAPPDATA=str(scratch),
               APPDATA=str(scratch), HOME=str(scratch))
    start = time.monotonic()
    proc = subprocess.run([path, "/S", "/OFFLINE"], cwd=folder, env=env, timeout=600)
    if path.name == "Uninstall.exe":
        # NSIS removes the original uninstaller from a temporary copy.
        while path.exists() and time.monotonic() - start < 300:
            time.sleep(.2)
        if path.exists():
            raise ValueError("Uninstall did not finish")
    print(path.name, "exit", proc.returncode, "in", round(time.monotonic() - start, 1), "s", flush=True)
    if proc.returncode != expected:
        raise ValueError(f"Expected exit code {expected}")


def verify_cancel(work, cache):
    """Cancel the actual extraction from this process's own IProgressDialog."""
    class TestProgress(Progress):
        triggered = False

        def cancel(self):
            v, ptr = ctypes.c_void_p, ctypes.POINTER

            def method(obj, index, *args):
                table = ctypes.cast(obj, ptr(ptr(v))).contents
                return ctypes.WINFUNCTYPE(ctypes.c_long, v, *args)(table[index])

            obj, hwnd = v(), v()
            iid = uuid.UUID("00000114-0000-0000-c000-000000000046").bytes_le  # IOleWindow
            if not self.obj or method(self.obj, 0, v, ptr(v))(self.obj, iid, ctypes.byref(obj)) < 0:
                raise RuntimeError("Could not query the test progress dialog")
            try:
                if method(obj, 3, ptr(v))(obj, ctypes.byref(hwnd)) < 0:
                    raise RuntimeError("No progress dialog")
            finally:
                method(obj, 2)(obj)
            pid = ctypes.c_uint32()
            if (not hwnd.value or not ctypes.windll.user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
                    or pid.value != os.getpid()):
                raise RuntimeError("Not the current process's progress dialog")
            ctypes.windll.user32.SendMessageW(hwnd, 0x0111, 2, 0)  # WM_COMMAND / IDCANCEL

        def check(self, done=None, total=None, **kwargs):
            if total and total > 1000 and done > 2 and not self.triggered:
                self.triggered = True
                self.cancel()
            super().check(done, total, **kwargs)

    if os.name != "nt" or local(work).parent != BUILD:
        raise ValueError("Use a local Windows build")
    index = json.loads(local(work / "release.json").read_text("utf8"))
    with tempfile.TemporaryDirectory(dir=BUILD, prefix="Отмена ") as folder:
        target = Path(folder) / "new"
        try:
            with TestProgress("ru") as progress:
                install(target, work, index, cache / "Forge-Packages", progress, offline=True)
        except Cancelled:
            if not progress.triggered or any(Path(folder).iterdir()):
                raise ValueError("Incomplete cancellation")
            print("Native cancellation verified, no partial files.")
        else:
            raise RuntimeError("Expected cancellation")


def verify_setup(work, cache, *, keep=False):
    if work.parent != BUILD or not re.fullmatch(r"build-[a-zA-Z0-9_-]+", work.name):
        raise ValueError("Use a freshly generated local build folder")
    local(work)
    setup = local(work / INSTALLER)
    if not unsigned_pe(setup):
        raise ValueError("Unexpected Authenticode certificate")
    index = json.loads(local(work / "release.json").read_text("utf8"))
    if (index["version"] != VERSION or index["profile"] not in ELECTRON_PROFILES
            or index["files"]["Forge AI Studio.exe"] != ELECTRON_PROFILES[index["profile"]][1]
            or keep and index["profile"] != "release"):
        raise ValueError("Unexpected release")
    if inspect(setup, INSTALLER)[1]:
        raise ValueError("Review possible leaks in the unsigned installer")
    if (RELEASE / INSTALLER).is_file() and digest(setup) == digest(RELEASE / INSTALLER):
        verify_ffmpeg(RELEASE / f"Forge-{VERSION}-FFmpeg-source.zip")
    folder = BUILD if keep else Path(tempfile.mkdtemp(prefix="Тест ", dir=BUILD))
    target, packages = folder / "local", folder / "Forge-Packages"
    if regular(target) or regular(packages):
        raise ValueError("Use a fresh destination")
    packages.mkdir()
    runner = folder / INSTALLER
    copy(setup, runner)
    if digest(setup) != digest(runner):
        raise ValueError("Installer copy changed")
    if not keep:
        run_binary(runner, folder, 14)
        if target.exists():
            raise ValueError("Missing component left a partial installation")
        url, sha, size = index["upstream"][0]
        original = cache / "Forge-Packages" / package_name(url, sha, size)
        bad = packages / original.name
        with bad.open("xb") as f:
            f.truncate(size)  # Deliberately wrong bytes with the correct length.
        run_binary(runner, folder, 13)
        if target.exists():
            raise ValueError("Corruption left a partial installation")
        bad.unlink()
    for entry in index["upstream"]:
        name = package_name(*entry)
        original = local(cache / "Forge-Packages" / name)
        if digest(original) != entry[1]:
            raise ValueError("Unverified archive")
        copy(original, packages / name)
    run_binary(runner, folder, 0)
    verify_files(target, index)
    if keep:
        print("Ready:", (target / "Forge AI Studio.exe").relative_to(BUILD.parent.parent.parent))
        return
    sentinels = [target / "user-file.txt", target / "FORGE-GUIDE.md", folder / "user-library" / "project.txt"]
    for file in sentinels:
        file.parent.mkdir(exist_ok=True)
        file.write_text("synthetic QA file", encoding="utf-8")
    run_binary(runner, folder, 10)
    run_binary(target / "Uninstall.exe", folder, 0)
    if set(children(target)) != set(sentinels[:2]) or any(f.read_text() != "synthetic QA file" for f in sentinels):
        raise ValueError("Uninstall ownership check failed")
    print("Unchanged external library, modified documentation and unmanaged file verified.")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("work", type=Path)
    cli.add_argument("cache", type=Path)
    cli.add_argument("--keep", action="store_true")
    cli.add_argument("--cancel", action="store_true", help="Also test the native progress dialog")
    args = cli.parse_args()
    if args.cancel:
        verify_cancel(args.work.absolute(), args.cache.absolute())
    verify_setup(args.work.absolute(), args.cache.absolute(), keep=args.keep)
