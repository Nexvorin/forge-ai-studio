"""Local release review. Reads only approved project paths, never prints matched data.

Run from the project root using Python 3.12. Git contributes only the names of
tracked files and non-ignored working files. The reviewed bytes come from the
working tree, never the history, the index, browser profiles or user libraries.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import stat
import struct
import subprocess
import tempfile
import zipfile
import zlib

from runtime_setup import children, digest, local, regular, safe_parts
from stage import ARTWORK, BUILD, INSTALLER, RELEASE, ROOT, VERSION
from verify_setup import SCAN, inspect, unsigned_pe, verified_application, verify_ffmpeg


PATTERNS = {
    **SCAN,
    "user path": re.compile(rb"(?i)(?:[a-z]:[\\/]+users[\\/]+[^\\/\s<>$%]{1,100}[\\/]|/(?:home|Users)/[A-Za-z0-9._-]+/)"),
    "assigned secret": re.compile(
        rb"(?i)\b(?:access[_-]?token|api[_-]?key|client[_-]?secret|auth[_-]?token|refresh[_-]?token|"
        rb"private[_-]?key|password|passwd|secret|cookie|session[_-]?id)[\"']?\s*[:=]\s*"
        rb"[\"'][^\"'\r\n]{5,256}[\"']"),
    "plain credential setting": re.compile(
        rb"(?m)^\s*(?:[A-Z0-9]+_)*(?:PASSWORD|CLIENT_SECRET|PRIVATE_KEY|AUTH_TOKEN|API_KEY)[ \t]*="
        rb"[ \t]*[^$'\"\s][^\s#]{7,256}[ \t]*$"),
}
ALLOWED = re.compile(
    r"(?:"
    r"\.git(?:attributes|ignore)|requirements\.lock|[A-Za-z0-9_.-]+\.md|LICENSE(?:\.txt)?"
    r"|desktop/(?:[A-Za-z0-9_.-]+\.(?:py|cjs|mjs|nsi|lock|json|ico)|boot/[A-Za-z0-9_.-]+\.(?:html|css|js|svg)"
    r"|public/[A-Za-z0-9_.-]+\.(?:txt|md))"
    r"|docs/(?:[A-Za-z0-9_.-]+\.(?:md|csv)|screenshots/(?:[A-Za-z0-9_.-]+/)*[A-Za-z0-9_.-]+\.(?:png|webp|json)"
    r"|screenshots/v030/(?:startup|training)\.gif)"
    r"|examples/(?:routes-(?:ru|en)\.jsonl|pets/(?:sources\.json|LICENSE\.md|(?:cats|dogs)/[0-9]+\.jpg))"
    r"|forge/(?:[a-zA-Z0-9_]+/)*(?:[a-zA-Z0-9_]+\.py|(?:[a-z][a-z0-9_]{0,62}\.)?messages\.json)"
    r"|frontend/(?:index\.html|public/art/parcel\.jpg|vite\.config\.ts|(?:package(?:-lock)?|en|tsconfig)\.json|licenses/[A-Za-z0-9_.-]+\.txt"
    r"|(?:scripts|src|public)/(?:[A-Za-z0-9_.-]+/)*[A-Za-z0-9_.-]+\.(?:ts|tsx|css|mjs|svg|webp|json))"
    r"|tests/(?:[A-Za-z0-9_-]+/)*[A-Za-z0-9_.-]+\.(?:py|mjs)"
    r")"
)
BLOCKED_PART = re.compile(r"(?i)(?:\.|(?:__pycache__|node_modules|venv|cache|dist|build|release|tmp|logs?)$|"
                          r"(?:private|credentials?|cookies?|secrets?|id_rsa|id_ed25519)(?:$|[.-]))")
BINARY = {".png", ".jpg", ".webp", ".ico", ".gif"}
MANDATORY = {".gitattributes", ".gitignore", "requirements.lock", "README.md", "examples/pets/sources.json",
             "forge/server.py", "frontend/package-lock.json", "desktop/package-lock.json", "desktop/installer.nsi",
             "desktop/stage.py", "desktop/runtime_setup.py", "desktop/verify_setup.py", "desktop/review_sources.py"}
IGNORE_PROBES = {
    ".env", ".env.local", ".venv/example", ".npmrc", ".netrc", ".pypirc", "build/mock.py", "release/mock.exe",
    "frontend/node_modules/test.js", "frontend/dist/test.js", "desktop/node_modules/test.js", "test.log",
    "test.key", "test.pem", "test.pfx", "test.p12", "test.pt", "test.pth", "test.gguf", "test.safetensors",
    "test.sqlite3", "test.partial", "test.bak", "test.dmp", "user-data-dir/test", "browser-profile/test",
    "test.har", "test.ppk", "id_ed25519", "id_rsa", ".ssh/config", "cookies.txt", "secrets.json",
    "credentials.json", "example.onnx", "example.ckpt", "marketing/reforge-0.3.0/clip.mp4",
}
SOURCE_ZIP = f"Forge-AI-Studio-{VERSION}-Reforge-Source.zip"
FFMPEG_ZIP = f"Forge-{VERSION}-FFmpeg-source.zip"
STAGED = {INSTALLER, FFMPEG_ZIP, "upstream.json", "cuda.json"}
GUIDE = "INSTALL.md"
SOURCE_PREFIX = f"Forge-AI-Studio-{VERSION}-Reforge/"


def approved(name):
    if not ALLOWED.fullmatch(name):
        return False
    if name not in {".gitattributes", ".gitignore"} and any(BLOCKED_PART.match(part) for part in name.split("/")):
        return False
    try:
        safe_parts(name)
    except ValueError:
        return False
    return True


def masked_location(name):
    if approved(name):
        return name
    top = name.partition("/")[0]
    folder = top if top in {"forge", "desktop", "frontend", "tests", "docs", "examples", ".github"} else "project"
    return folder + "/[unreviewed-" + hashlib.sha256(name.encode("utf8")).hexdigest()[:10] + "]"


def git(*args, stdin=b""):
    """Read names only, disable hooks, prompts, global configuration and optional index writes."""
    exe = shutil.which("git.exe" if os.name == "nt" else "git")
    if not exe or Path(exe).resolve().is_relative_to(ROOT):
        raise ValueError("A trusted Git executable outside the project is required")
    env = {k: os.environ[k] for k in ("SystemRoot", "SystemDrive", "WINDIR") if k in os.environ}
    env.update(GIT_CONFIG_NOSYSTEM="1", GIT_CONFIG_GLOBAL=os.devnull, GIT_TERMINAL_PROMPT="0", GIT_OPTIONAL_LOCKS="0")
    result = subprocess.run(
        [exe, "-c", f"safe.directory={ROOT.as_posix()}", "-c", "core.fsmonitor=false",
         "-c", f"core.hooksPath={os.devnull}", "-c", f"core.excludesFile={os.devnull}", *args],
        cwd=ROOT, input=stdin, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=60, check=False)
    if result.returncode:
        raise ValueError("Git inventory unavailable")
    return set(filter(None, result.stdout.decode("utf8").split("\0")))


def reviewed_example(category, name, data, match):
    """Recognize a translated UI label and a negative fixture for forbidden URL syntax."""
    if category == "assigned secret" and name == "frontend/src/documents.tsx":
        return bool(re.fullmatch(r"""secret["']?\s*:\s*["'][А-ЯЁа-яё .,!-]{5,90}["']""",
                                 match[0].decode("utf8", errors="replace")))
    if category == "URL with credentials" and name == "tests/test_data_web.py":
        return bool(re.fullmatch(rb"https?://[a-z]{1,6}:[a-z]{1,4}@", match[0])
                    and re.match(rb"""(?:example\.(?:org|com|net|invalid)|localhost|127\.0\.0\.1|0\.0\.0\.0)[/:"'\s]""",
                                 data[match.end():match.end() + 32]))
    return False


def content_alerts(name, data, account, reviewed=None):
    """Report only categories, the approved filename and first line number."""
    binary = Path(name).suffix in BINARY
    views = [data]
    if b"\0" in data:
        if not binary:
            yield "unexpected binary data", 0
        views.append(data.replace(b"\0", b""))
    patterns = PATTERNS.copy()
    if account and len(account) > 2 and not binary:
        # Comparison only. Neither the account name nor the home directory is logged.
        patterns["local account"] = re.compile(rb"(?i)(?<![a-z0-9_])" + re.escape(account) + rb"(?![a-z0-9_])")
    for category, pattern in patterns.items():
        for view in views:
            for match in pattern.finditer(view):
                if reviewed_example(category, name, view, match):
                    if reviewed is not None:
                        reviewed.add((category, name, match.start()))
                    continue
                yield category, 0 if binary else data.count(b"\n", 0, match.start()) + 1
                break
            else:
                continue
            break


def checked_demo(data):
    """Allow only bounded frames, palette data, GIF timing and the standard loop marker."""
    if data[:6] != b"GIF89a" or len(data) < 14:
        return False
    width, height, flags = struct.unpack_from("<HHB", data, 6)
    if not (0 < width <= 1920 and 0 < height <= 1080):
        return False
    pos = 13 + (6 << (flags & 7) if flags & 128 else 0)
    count, loop = 0, False
    while pos < len(data):
        if data[pos] == 0x3B:
            return 0 < count <= 300 and pos + 1 == len(data)
        if data[pos:pos + 3] == b"!\xf9\x04" and data[pos + 7:pos + 8] == b"\0":
            pos += 8
        elif not loop and data.startswith(b"!\xff\x0bNETSCAPE2.0\x03\x01\0\0\0", pos):
            loop = True
            pos += 19
        elif data[pos] == 0x2C and pos + 10 <= len(data):
            x, y, w, h, flags = struct.unpack_from("<4HB", data, pos + 1)
            if not w or not h or x + w > width or y + h > height:
                return False
            pos += 10 + (6 << (flags & 7) if flags & 128 else 0)
            if pos + 1 >= len(data) or not 2 <= data[pos] <= 8 or not data[pos + 1]:
                return False
            pos += 1
            while pos < len(data) and data[pos]:
                pos += 1 + data[pos]
            pos += 1
            count += 1
        else:
            return False
    return False


def checked_media(name, data):
    """Screenshots and UI assets must be simple images without embedded text or location metadata."""
    if name.startswith("frontend/public/art/"):
        if hashlib.sha256(data).hexdigest() != ARTWORK.get(name.removeprefix("frontend/public/art/")):
            return False
        if name == "frontend/public/art/parcel.jpg":
            return data.startswith(b"\xff\xd8") and data.endswith(b"\xff\xd9") and b"Exif\0\0" not in data
    if name.endswith(".webp"):
        if (len(data) < 21 or data[:4] != b"RIFF" or data[8:12] != b"WEBP"
                or data[12:16] not in {b"VP8 ", b"VP8L"}):
            return False
        size = int.from_bytes(data[16:20], "little")
        return (int.from_bytes(data[4:8], "little") == len(data) - 8
                and len(data) == 20 + size + (size % 2))
    if not name.startswith("docs/screenshots/"):
        return True
    if name.endswith(".gif"):
        return approved(name) and checked_demo(data)
    if name.endswith(".json"):
        return isinstance(json.loads(data), (dict, list))
    if not name.endswith(".png") or data[:8] != b"\x89PNG\r\n\x1a\n":
        return False
    pos, has_pixels = 8, False
    while pos + 12 <= len(data):
        size, kind = struct.unpack_from(">I4s", data, pos)
        end = pos + 8 + size
        if (end + 4 > len(data)
                or zlib.crc32(data[pos + 4:end]) != int.from_bytes(data[end:end + 4], "big")):
            return False
        if pos == 8:
            if kind != b"IHDR" or size != 13:
                return False
            width, height, depth, colour, compression, filtering, interlace = struct.unpack_from(">II5B", data, pos + 8)
            if (not 0 < width * height <= 40_000_000 or depth != 8 or colour not in (2, 6)
                    or compression or filtering or interlace):
                return False
        elif kind == b"pHYs" and pos == 33 and data[pos + 8:end] == struct.pack(">IIB", 0, 1, 0):
            pass  # FFmpeg's fixed unspecified pixel aspect ratio. No user-controlled metadata.
        elif kind == b"IDAT":
            has_pixels |= size > 0
        elif kind == b"IEND":
            return has_pixels and not size and end + 4 == len(data)
        else:
            return False
        pos = end + 4
    return False


def screenshot_inventory():
    """Include every screenshot and every JSON report, even if a future ignore rule changes."""
    folder = local(ROOT / "docs/screenshots")
    if not folder.is_dir():
        raise ValueError("Missing visual evidence")
    return {path.relative_to(ROOT).as_posix() for path in children(folder, max_files=4096)}


def build_inputs(files=None):
    """Keep immutable source inputs distinct from reports written after testing the EXE."""
    def included(name):
        return (name.startswith(("desktop/", "frontend/", "forge/", "examples/"))
                or name in {"requirements.lock", f"docs/COMPONENTS-{VERSION}.csv"})

    if files is not None:
        return {name: sha for name, sha in files.items() if included(name)}
    data = {}
    names = git("ls-files", "--cached", "--others", "--exclude-standard", "--full-name", "-z")
    for name in sorted(names):
        if not included(name):
            continue
        if not approved(name):
            raise ValueError("Unexpected build input")
        path = local(ROOT.joinpath(*safe_parts(name)))
        if not regular(path):
            continue
        if not path.is_file() or path.stat().st_size > 32 << 20:
            raise ValueError("Invalid build input")
        data[name] = digest(path)
    if {name for name in MANDATORY if included(name)} - set(data):
        raise ValueError("Missing build inputs")
    return data


def review_sources():
    names = git("ls-files", "--cached", "--others", "--exclude-standard", "--full-name", "-z")
    ignored = git("check-ignore", "--no-index", "--stdin", "-z",
                  stdin=("\0".join(sorted(IGNORE_PROBES)) + "\0").encode("ascii"))
    missing = IGNORE_PROBES - ignored
    print("Ignore probes:", len(ignored), "/", len(IGNORE_PROBES))
    for example in sorted(missing):
        print("Missing ignore coverage:", example)
    issues, deleted = len(missing), 0
    account = Path.home().name.encode("utf8")
    files, seen, reviewed = {}, set(), set()
    for name in sorted(names):
        if not approved(name) or name.casefold() in seen:
            issues += 1
            if name.startswith(".github/workflows/"):
                print("GitHub Actions workflow requires a separate permissions and secret review.")
            print("Outside release allowlist:", masked_location(name))
            continue
        seen.add(name.casefold())
        try:
            file = local(ROOT.joinpath(*safe_parts(name)))
            if not regular(file):
                deleted += 1
                continue
            if not file.is_file() or file.stat().st_size > 32 << 20:
                raise ValueError("Invalid source size")
            data = file.read_bytes()
        except (OSError, ValueError):
            print("Unsafe path or file type:", masked_location(name))
            issues += 1
            continue
        files[name] = hashlib.sha256(data).hexdigest()
        if not checked_media(name, data):
            issues += 1
            print("Unexpected image metadata or screenshot report:", masked_location(name))
        for category, line in content_alerts(name, data, account, reviewed):
            print(category, masked_location(name) + (f":{line}" if line else ""))
            issues += 1
    if MANDATORY - set(files):
        print("Missing mandatory source files:", len(MANDATORY - set(files)))
        issues += 1
    photos = json.loads(local(ROOT / "examples/pets/sources.json").read_text("utf8"))
    expected = {"examples/pets/" + row["file"]: row["sha256"] for row in photos if row["license"] == "CC0-1.0"}
    actual = {name: sha for name, sha in files.items() if name.startswith("examples/pets/") and name.endswith(".jpg")}
    if len(photos) != 48 or len(expected) != 48 or expected != actual:
        print("Unexpected tutorial photo inventory")
        issues += 1
    artwork = {name.removeprefix("frontend/public/art/"): sha for name, sha in files.items()
               if name.startswith("frontend/public/art/")}
    if artwork != ARTWORK:
        print("Unexpected UI artwork inventory")
        issues += 1
    media = screenshot_inventory()
    if not media or media != {name for name in files if name.startswith("docs/screenshots/")}:
        print("Incomplete review of the screenshot directory")
        issues += 1
    print("Approved visual evidence:", len(media), "including", sum(n.endswith(".json") for n in media), "reports")
    print("Sources checked:", len(files), "reviewed UI and test examples:", len(reviewed), "deleted paths skipped:", deleted,
          "GitHub Actions workflows:", sum(n.startswith(".github/workflows/") for n in names), "alerts:", issues)
    if issues:
        raise ValueError("Source review required")
    return files


def verify_source_archive(archive, files):
    seen, directories = set(), set()
    with zipfile.ZipFile(archive) as source:
        entries = source.infolist()
        if (source.comment or len(entries) > 8192 or sum(e.file_size for e in entries) > 512 << 20
                or any(e.file_size > 32 << 20 for e in entries)):
            raise ValueError("Unexpected source archive size")
        prefix = source_prefix(entries)
        if prefix and prefix != SOURCE_PREFIX:
            raise ValueError("Unexpected source directory name")
        folders = {prefix + str(parent).replace("\\", "/") for name in files
                   for parent in Path(name).parents if str(parent) != "."}
        if prefix:
            folders.add(prefix.removesuffix("/"))
        for item in entries:
            name = item.filename.removesuffix("/")
            safe_parts(name)
            if (item.flag_bits & 1 or item.orig_filename != item.filename or item.comment or item.extra
                    or item.compress_type not in (zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED)
                    or item.external_attr & 0x400
                    or stat.S_IFMT(item.external_attr >> 16) not in (0, stat.S_IFDIR, stat.S_IFREG)):
                raise ValueError("Invalid source archive member")
            if item.is_dir():
                if name in directories or name not in folders or item.file_size:
                    raise ValueError("Unexpected source archive directory")
                directories.add(name)
                continue
            name = name.removeprefix(prefix)
            if name in seen or name not in files or hashlib.sha256(source.read(item)).hexdigest() != files[name]:
                raise ValueError("Unexpected or changed source archive member")
            seen.add(name)
    if MANDATORY - seen or seen != set(files):
        raise ValueError("Source archive and reviewed inventory differ")
    print("Verified complete source archive:", len(seen), "files")


def source_prefix(entries):
    names = [entry.filename for entry in entries if not entry.is_dir()]
    if names and all(name.startswith(names[0].partition("/")[0] + "/") for name in names):
        return names[0].partition("/")[0] + "/"
    return ""


def checksum_list(text):
    result = {}
    for line in text.splitlines():
        match = re.fullmatch(r"([0-9a-fA-F]{64})[ \t]+\*?([A-Za-z0-9_.-]+)", line)
        if not match or match[2] in result:
            raise ValueError("Invalid SHA256SUMS entry")
        result[match[2]] = match[1].lower()
    return result


def write_source_archive(path, files):
    """Build from the reviewed bytes only, without local paths, timestamps or archiver metadata."""
    with zipfile.ZipFile(path, "x", allowZip64=False) as archive:
        for name, sha in sorted(files.items()):
            if not approved(name):
                raise ValueError("Unapproved source archive entry")
            source = local(ROOT.joinpath(*safe_parts(name)))
            if not source.is_file() or source.stat().st_size > 32 << 20:
                raise ValueError("Unexpected source file size")
            content = source.read_bytes()
            if hashlib.sha256(content).hexdigest() != sha:
                raise ValueError("Reviewed file changed during archiving")
            entry = zipfile.ZipInfo(SOURCE_PREFIX + name)
            entry.create_system = 3
            entry.external_attr = (stat.S_IFREG | 0o644) << 16
            entry.compress_type = zipfile.ZIP_STORED if source.suffix in BINARY else zipfile.ZIP_DEFLATED
            archive.writestr(entry, content)
    verify_source_archive(path, files)


def assemble(work, files):
    """Finish an already verified local release, without a network or publishing step."""
    folder = local(RELEASE)
    if {entry.name for entry in folder.iterdir()} != STAGED:
        raise ValueError("Expected the four staged release files and no existing source archive or checksum list")
    if os.name != "nt" or local(work).parent != BUILD or not re.fullmatch(r"build-[a-zA-Z0-9_-]+", work.name):
        raise ValueError("Expected a Windows release build")
    _, profile = verified_application(work)
    evidence = local(work / "delivery.json")
    if not evidence.is_file() or evidence.stat().st_size > 4 << 20:
        raise ValueError("Missing private delivery record")
    staged = {name: digest(local(folder / name)) for name in STAGED}
    if (profile != "release" or json.loads(evidence.read_text("utf8")) != {
            "inputs": build_inputs(files), "artifacts": staged, "index": digest(local(work / "release.json"))}
            or staged[INSTALLER] != digest(local(work / INSTALLER))):
        raise ValueError("Inputs or staged files differ from the tested build")
    with tempfile.TemporaryDirectory(dir=work, prefix="source-") as scratch:
        pending = Path(scratch)
        archive, sums = pending / SOURCE_ZIP, pending / "SHA256SUMS"
        write_source_archive(archive, files)
        guide = pending / GUIDE
        shutil.copyfile(local(ROOT / GUIDE), guide)
        if digest(guide) != files[GUIDE]:
            raise ValueError("Install guide changed during review")
        checksums = {**staged, SOURCE_ZIP: digest(archive), GUIDE: files[GUIDE]}
        with sums.open("x", encoding="ascii", newline="\n") as out:
            for name in sorted(checksums):
                out.write(f"{checksums[name]}  {name}\n")
        if checksum_list(sums.read_text("ascii")) != checksums:
            raise ValueError("Unexpected checksum list")
        if any(digest(local(folder / name)) != sha for name, sha in staged.items()):
            raise ValueError("A staged file changed during archiving")
        # Windows rename never replaces an existing destination. Publish the completion marker last.
        archive.rename(folder / SOURCE_ZIP)
        try:
            guide.rename(folder / GUIDE)
            sums.rename(folder / "SHA256SUMS")
        except OSError:
            if not guide.exists() and digest(local(folder / GUIDE)) == checksums[GUIDE]:
                local(folder / GUIDE).rename(guide)
            target = local(folder / SOURCE_ZIP)
            if digest(target) == checksums[SOURCE_ZIP]:
                target.rename(archive)
            raise
    print("Local source archive and SHA256SUMS created. Checking the complete release.")


def review_release(files):
    folder = local(RELEASE)
    names = STAGED | {SOURCE_ZIP, GUIDE}
    if {entry.name for entry in folder.iterdir()} != names | {"SHA256SUMS"}:
        raise ValueError("Unexpected release inventory")
    sums = local(folder / "SHA256SUMS")
    if sums.stat().st_size > 8192:
        raise ValueError("Unexpected checksum file size")
    expected = checksum_list(sums.read_text("utf-8-sig"))
    if set(expected) != names:
        raise ValueError("Missing release digests")
    for name in sorted(names):
        path = local(folder / name)
        sha = digest(path)
        if sha != expected[name]:
            raise ValueError("Release digest mismatch")
        if name == SOURCE_ZIP:
            verify_source_archive(path, files)
        elif name == FFMPEG_ZIP:
            verify_ffmpeg(path)
        elif name == INSTALLER:
            if not unsigned_pe(path) or inspect(path, name)[1]:
                raise ValueError("Installer requires review")
        elif sha != files[name if name == GUIDE else "desktop/" + name]:
            raise ValueError("Manifest differs from the reviewed source")
    print("Verified SHA256SUMS for all", len(names), "release files, including the unsigned EXE.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write-list", action="store_true", help="Save a private relative path to SHA-256 map")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--release", action="store_true", help="Also verify the completed release and SHA256SUMS")
    mode.add_argument("--assemble", type=Path, metavar="BUILD_FOLDER",
                      help="Create and verify the source ZIP and SHA256SUMS for a tested --release build")
    args = parser.parse_args()
    files = review_sources()
    if args.assemble:
        assemble(args.assemble.absolute(), files)
    if args.release or args.assemble:
        review_release(files)
    if args.write_list:
        local(BUILD).mkdir(exist_ok=True, parents=True)
        with tempfile.NamedTemporaryFile("w", dir=BUILD, prefix="review-", suffix=".json",
                                         encoding="utf-8", delete=False) as out:
            json.dump(files, out, sort_keys=True, indent=2)
        print("Private file inventory:", Path(out.name).relative_to(ROOT))


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, UnicodeError, KeyError, TypeError, subprocess.SubprocessError, zipfile.BadZipFile):
        # A local path or matched value must never reach shell logs through a traceback.
        raise SystemExit("Local release review incomplete. Resolve the reported categories and try again.") from None
