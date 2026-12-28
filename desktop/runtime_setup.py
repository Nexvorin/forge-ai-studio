"""Reforge's unprivileged, per-user installer helper. Standard library only.

The same code runs at build time to produce the trusted file inventory and on
the target machine from NSIS's private scratch directory. Uninstall never runs
Python code out of the installation being removed.
"""
from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import stat
import struct
import subprocess
import sys
import tempfile
import time
from urllib.parse import unquote, urlsplit
import urllib.request
import uuid
import zipfile


VERSION = "0.3.0"
GB = 1 << 30
MAX_PACKAGE = 850 << 20
MAX_UNPACKED = 4 * GB
MAX_FILES = 80_000
MAX_TARGET = 88
BLOCK = 1 << 20
HOSTS = {"github.com", "files.pythonhosted.org", "download-r2.pytorch.org"}
CUDA_PATHS = "python312.zip\n.\nLib\\site-packages\n..\\runtime\\Lib\\site-packages\n..\\studio\n"
# Canonical SHA-256 of the 3,066 non-metadata files from the pinned CUDA wheels.
# Independently computed from wheel RECORD entries and the corresponding file bytes.
CUDA_CONTENT = "c767a1526e48f1c364a55bde1ffbbabea813b9b705750a9ee2bf73cf79a2592b"

# Electron 45.8.2, Windows x64 only. These are the documented V1 options in
# https://github.com/electron/fuses/blob/main/src/config.ts. Refuse an updated
# binary, another fuse wire layout or an Authenticode certificate, even if a
# future release changes its download manifest without reviewing the profile.
ELECTRON_ORIGINAL = "6c5e608d5ad6aabc47d95d1ff1769187f511c8d25a3c825ea8c06f47a2063391"
ELECTRON_WIRE = b"dL7pKGdnNz796PbbjQWNKmHXBZaB9tsX\x01\x09"
ELECTRON_STATE_OFFSET = 203406778
ELECTRON_ORIGINAL_STATE = b"101100011"
ELECTRON_PROFILES = {
    # Disable RunAsNode, NodeOptions, Node inspector and extra file: privileges.
    # Enable OnlyLoadAppFromAsar. Cookie, integrity, snapshot and WASM defaults
    # remain unchanged. The private Playwright build keeps the Node inspector.
    "release": (b"000001001", "b682f2f9c6e9da9ec3f5df3f68f0aa9086850500d31ce9ac0242ac9ad72da126"),
    "qa": (b"000101001", "648b4d2b7b92ca558d2cba229933a00a93eb045cba66c55b902cfbdc96d9c6f7"),
}


class Cancelled(Exception):
    pass


class InstallFailure(Exception):
    def __init__(self, code):
        self.code = code


def digest(file):
    with file.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def configure_electron(stage, profile):
    """Apply a fixed build policy to the freshly extracted private copy only."""
    local(stage)
    if profile not in ELECTRON_PROFILES or regular(stage / "Uninstall.exe"):
        raise ValueError("Invalid Electron staging profile")
    exe = local(stage / "Forge AI Studio.exe")
    if not regular(stage / "resources/app.asar") or not regular(stage / ".forge-build"):
        raise ValueError("Missing staging resources")
    state, final_hash = ELECTRON_PROFILES[profile]
    with exe.open("r+b") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != ELECTRON_ORIGINAL:
            raise ValueError("Unexpected Electron revision")
        f.seek(60)
        pe = struct.unpack("<I", f.read(4))[0]
        f.seek(pe)
        if f.read(6) != b"PE\0\0\x64\x86":
            raise ValueError("Expected Windows x64 Electron")
        f.seek(pe + 24)
        if f.read(2) != b"\x0b\x02":
            raise ValueError("Expected PE32+")
        f.seek(pe + 24 + 112 + 8 * 4)
        if f.read(8) != bytes(8):
            raise ValueError("Never edit a signed Electron executable")
        f.seek(ELECTRON_STATE_OFFSET - len(ELECTRON_WIRE))
        wire = ELECTRON_WIRE + ELECTRON_ORIGINAL_STATE
        if f.read(len(wire)) != wire:
            raise ValueError("Unexpected Electron fuse layout")
        f.seek(ELECTRON_STATE_OFFSET)
        f.write(state)
        f.flush()
        f.seek(0)
        if hashlib.file_digest(f, "sha256").hexdigest() != final_hash:
            raise ValueError("Unexpected Electron profile checksum")


class Progress:
    """Shell's cancellable foreground progress dialog or bounded CLI output."""
    def __init__(self, lang="en", silent=False):
        self.lang = lang
        self.visible = os.name == "nt" and not silent
        self.obj = None
        self.last = 0.0
        self.title = ""

    def tr(self, ru, en):
        return ru if self.lang == "ru" else en

    def __enter__(self):
        if self.visible:
            # IProgressDialog, in-process Windows Shell COM object. No registry writes.
            v, w, n, u64 = ctypes.c_void_p, ctypes.c_wchar_p, ctypes.c_uint, ctypes.c_uint64
            self.ole = ctypes.OleDLL("ole32")
            self.ole.CoInitializeEx(None, 2)
            cls = uuid.UUID("f8383852-fcd3-11d1-a6b9-006097df5bd4").bytes_le
            iid = uuid.UUID("ebbc7c04-315e-11d2-b62f-006097df5bd4").bytes_le
            self.obj = v()
            try:
                self.ole.CoCreateInstance(cls, None, 1, iid, ctypes.byref(self.obj))
            except OSError:
                self.ole.CoUninitialize()
                raise
            table = ctypes.cast(self.obj, ctypes.POINTER(ctypes.POINTER(v))).contents

            def method(index, *args):
                return ctypes.WINFUNCTYPE(ctypes.c_long, v, *args)(table[index])

            self.release = method(2)
            self.stop = method(4)
            self.cancelled = method(7)
            self.position = method(9, u64, u64)
            self.line = method(10, n, w, n, v)
            method(5, w)(self.obj, "Forge AI Studio · Reforge")
            method(11, w, v)(self.obj, self.tr("Отменяем установку…", "Cancelling setup…"), None)
            # PROGDLG_NOTIME | PROGDLG_NOMINIMIZE. Percentages always refer to the current operation.
            if method(3, v, v, n, v)(self.obj, None, None, 0x0C, None) < 0:
                self.release(self.obj)
                self.ole.CoUninitialize()
                raise InstallFailure(18)
        return self

    def __exit__(self, *_):
        if self.obj:
            self.stop(self.obj)
            self.release(self.obj)
            self.ole.CoUninitialize()
            self.obj = None

    def phase(self, ru, en, label=""):
        self.title = self.tr(ru, en)
        if not self.visible:
            print(self.title, label, flush=True)
        if self.obj:
            self.line(self.obj, 1, self.title, 0, None)
            self.line(self.obj, 2, label, 0, None)
            self.line(self.obj, 3, "", 0, None)
            self.position(self.obj, 0, 1)
        self.check()

    def check(self, done=None, total=None, *, size=False):
        if not self.obj:
            return
        now = time.monotonic()
        if now - self.last < .075 and done != total:
            return
        self.last = now
        if self.cancelled(self.obj):
            raise Cancelled()
        if total:
            self.position(self.obj, done, total)
            text = f"{done} / {total}"
            if size:
                text = f"{done / BLOCK:.1f} / {total / BLOCK:.1f} {self.tr('МиБ', 'MiB')}"
                if self.lang == "ru":
                    text = text.replace(".", ",")
            self.line(self.obj, 3, text, 0, None)


def safe_parts(value):
    """Use Windows filename rules even when validating a ZIP on other platforms."""
    parts = value.split("/")
    if (len(parts) > 48 or len(value) > 420 or any(
            not part or len(part) > 200 or part.endswith((" ", "."))
            or re.search(r'[<>:"\\|?*\x00-\x1f]', part)
            or re.match(r"^(?:CON|PRN|AUX|NUL|CONIN\$|CONOUT\$|(?:COM|LPT)[0-9¹²³])(?:\s*\.|$)",
                        part, re.IGNORECASE)
            for part in parts)):
        raise ValueError("Invalid package path")
    return parts


def regular(path):
    """Reject symlinks, mount points, hard-linked files and reparse points."""
    try:
        info = path.lstat()
    except FileNotFoundError:
        return False
    if (stat.S_ISLNK(info.st_mode) or getattr(info, "st_file_attributes", 0) & 0x400
            or not (stat.S_ISDIR(info.st_mode) or stat.S_ISREG(info.st_mode) and info.st_nlink == 1)):
        raise ValueError("Unsafe installation path")
    return True


def local(path):
    if not path.is_absolute() or path == Path(path.anchor):
        raise ValueError("Expected an absolute local path")
    if os.name == "nt":
        if (not re.fullmatch(r"[a-zA-Z]:", path.drive)
                or ctypes.windll.kernel32.GetDriveTypeW(path.anchor) not in (2, 3)):
            raise ValueError("A local disk is required")
    safe_parts("/".join(path.parts[1:]))
    for parent in (*reversed(path.parents), path):
        regular(parent)
    return path


def ensure_disk(folder, needed):
    path = folder
    while not path.exists():
        path = path.parent
    if shutil.disk_usage(path).free < needed:
        raise InstallFailure(12)


def children(folder, *, max_files=MAX_FILES):
    count = 0
    stack = [local(folder)]
    while stack:
        for path in stack.pop().iterdir():
            if not regular(path):
                raise ValueError("Installation file disappeared")
            if path.is_dir():
                stack.append(path)
                continue
            count += 1
            if count > max_files:
                raise ValueError("Too many installed files")
            yield path


def checked_write(target, source, size, progress=None, *, report_bytes=True):
    target.parent.mkdir(exist_ok=True, parents=True)
    total = 0
    with target.open("xb") as dst:
        while chunk := source.read(BLOCK):
            total += len(chunk)
            if total > size:
                raise ValueError("Unexpected download size")
            dst.write(chunk)
            if progress:
                if report_bytes:
                    progress.check(total, size, size=True)
                elif size > BLOCK:
                    progress.check()
        if total != size:
            raise ValueError("Incomplete download")


def include_runtime_file(parts):
    name = parts[-1].lower()
    # Forge never evaluates image expressions. Keep the affected, unused native
    # ImageMath extension out of the runtime until an upstream fix is available.
    if parts[0] == "PIL":
        if name == "imagemath.py" or name.startswith("_imagingmath."):
            return False
        # All five Forge raster formats, EXIF orientation, masks, classification
        # and BLIP use just the core and WebP native extensions. Keep the original
        # Python modules and notices, omit unused native AVIF, font, Tk and CMS code.
        if name.endswith(".pyd") and not name.startswith(("_imaging.", "_webp.")):
            return False
    if parts == ["transformers", "testing_utils.py"]:
        return False
    if parts[0] == "pyarrow" and (name in {"arrow_azure.dll", "arrow_gcs.dll", "arrow_s3.dll",
                                            "arrow_flight.dll", "arrow_python_flight.dll"}
                                   or name.startswith(("_azurefs.", "_gcsfs.", "_s3fs.", "_hdfs.",
                                                       "_flight.", "_pyarrow_cpp_tests."))):
        return False
    if parts[0].endswith(".data") or name.endswith((".pth", ".pyc", ".pdb", ".lib", ".exp", ".exe")):
        return False
    if "tests" in parts[:-1] or "__pycache__" in parts[:-1]:
        return False
    if parts[:2] in (["torch", "include"], ["pyarrow", "include"], ["torch", "share"]):
        return False
    return True


def unpack(wheel, expected, target, *, kind="wheel", progress=None):
    """Preflight every member and extract with create-new semantics."""
    local(wheel)
    if wheel.stat().st_size > MAX_PACKAGE or digest(wheel) != expected:
        raise ValueError(f"Checksum mismatch: {wheel.name}")
    local(target)
    with zipfile.ZipFile(wheel) as archive:
        entries = archive.infolist()
        if len(entries) > MAX_FILES or sum(e.file_size for e in entries) > MAX_UNPACKED:
            raise ValueError("Oversized installation archive")
        allowed, seen = [], set()
        for entry in entries:
            name = entry.filename.removesuffix("/")
            parts = safe_parts(name)
            mode = stat.S_IFMT(entry.external_attr >> 16)
            if (entry.orig_filename != entry.filename or entry.flag_bits & 1
                    or mode not in (0, stat.S_IFDIR, stat.S_IFREG)
                    or entry.file_size > 2 * GB or entry.external_attr & 0x400
                    or name.casefold() in seen):
                raise ValueError("Invalid package path, type or duplicate")
            seen.add(name.casefold())
            if entry.is_dir():
                continue
            if kind == "wheel":
                if not include_runtime_file(parts):
                    continue
            elif kind == "electron":
                if name == "resources/default_app.asar":
                    continue
                if len(parts) != 1 and not (len(parts) == 2 and parts[0] == "locales"):
                    raise ValueError("Invalid Electron archive path")
                if name == "electron.exe":
                    parts = ["Forge AI Studio.exe"]
            elif kind != "core":
                raise ValueError("Unknown package type")
            allowed.append((entry, target.joinpath(*parts)))
        parents = set()
        for index, (entry, output) in enumerate(allowed, 1):
            if output.parent not in parents:
                local(output.parent)
                parents.add(output.parent)
            with archive.open(entry) as stream:
                checked_write(output, stream, entry.file_size, progress, report_bytes=False)
            if progress:
                progress.check(index, len(allowed))


class ReleaseRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        parsed = urlsplit(newurl)
        if (urlsplit(req.full_url).netloc != "github.com" or parsed.scheme != "https"
                or parsed.netloc != "release-assets.githubusercontent.com"):
            raise ValueError("Unexpected release host")
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def download(client, url, target, size, progress=None):
    with client.open(url, timeout=30) as src:
        checked_write(target, src, size, progress)


def package_name(url, sha, size):
    parsed = urlsplit(url)
    if (parsed.scheme != "https" or parsed.netloc not in HOSTS or parsed.query or parsed.fragment):
        raise ValueError("Unexpected package host")
    name = unquote(parsed.path.rsplit("/", 1)[-1])
    if (not re.fullmatch(r"[A-Za-z0-9_.+-]{1,190}\.(whl|zip)", name)
            or not re.fullmatch(r"[a-f0-9]{64}", sha)
            or type(size) is not int or not 1 <= size <= MAX_PACKAGE):
        raise ValueError("Invalid package metadata")
    return name


def install_packages(manifest, scratch, site, local_files=None, *, offline=False, progress=None, desktop=None,
                     pinned=False):
    packages = (verify_download_manifest(manifest) if pinned else
                json.loads(local(manifest).read_text(encoding="utf-8")))
    client = urllib.request.build_opener(urllib.request.ProxyHandler({}), ReleaseRedirect())
    if not isinstance(packages, list) or not 1 <= len(packages) <= 64:
        raise ValueError("Invalid package manifest")
    if local_files:
        local(local_files)
    for index, (url, sha, size) in enumerate(packages):
        name = package_name(url, sha, size)
        label = f"{index + 1}/{len(packages)}   {name}"
        file = scratch / name
        source = local_files / name if local_files else None
        if source and regular(source):
            if source.stat().st_size != size:
                raise ValueError("Invalid offline package length")
            if progress:
                progress.phase("Чтение локального архива", "Reading local archive", label)
            with source.open("rb") as f:
                checked_write(file, f, size, progress)
        elif offline:
            raise InstallFailure(14)
        else:
            if progress:
                progress.phase("Загрузка компонентов", "Downloading components", label)
            download(client, url, file, size, progress)
        if progress:
            progress.phase("Проверка SHA-256 и распаковка", "Verifying SHA-256 and extracting", label)
        if desktop and index == 0:
            try:
                unpack(file, sha, desktop, kind="electron", progress=progress)
            except ValueError as exc:
                if "Checksum mismatch" in str(exc):
                    raise ValueError("Invalid Electron checksum") from exc
                raise
        else:
            unpack(file, sha, site, progress=progress)
        file.unlink()


def dependencies(resources, local, *, offline=False, progress=None, pinned=False):
    with tempfile.TemporaryDirectory(dir=resources) as tmp:
        install_packages(resources / "studio/upstream.json", Path(tmp),
                         resources / "runtime/Lib/site-packages", local,
                         offline=offline, progress=progress, desktop=resources.parent, pinned=pinned)


def verify_download_manifest(path):
    expected = {"upstream.json": "6687e01bc588c4c971dfe359920217851e87f9f67cffd8fb41c52c104907bcfc",
                "cuda.json": "1b807ad64ce28e8f27fc1650fa01e9c6a3a11da648050dffc6844ec60b8da65b"}
    if local(path).stat().st_size > 64 * 1024:
        raise ValueError("Invalid manifest size")
    data = json.dumps(json.loads(path.read_text("utf8")), separators=(",", ":")).encode()
    if hashlib.sha256(data).hexdigest() != expected[path.name]:
        raise ValueError("Unexpected download manifest")
    return json.loads(data)


def preflight_packages(packages, local_files, progress, *, offline):
    """Fail before opening the core if an offline archive is missing or corrupted."""
    for i, (url, sha, size) in enumerate(packages, 1):
        source = local_files / package_name(url, sha, size)
        if not regular(source):
            if offline:
                raise InstallFailure(14)
        elif source.stat().st_size != size or digest(source) != sha:
            raise ValueError("Invalid offline archive")
        progress.check(i, len(packages))


def atomic_text(file, content):
    tmp = file.with_name(f".{uuid.uuid4().hex}.tmp")
    with tmp.open("x", encoding="utf-8", newline="\n") as f:
        f.write(content)
        f.flush()
        os.fsync(f.fileno())
    tmp.replace(file)


def record(root):
    """Retained for compatibility with the 0.2 runtime file-list format."""
    manifest = root / ".installed"
    names = [p.relative_to(root).as_posix() for p in children(root) if p != manifest]
    atomic_text(manifest, "\n".join(sorted(names)))


def clean(root):
    """Legacy housekeeping helper for dedicated scratch trees only."""
    manifest = local(root) / ".installed"
    if not regular(manifest):
        return
    if manifest.stat().st_size > 12 << 20:
        raise ValueError("Oversized legacy manifest")
    names = manifest.read_text(encoding="utf-8").splitlines()
    if len(names) > MAX_FILES or ".installed" in names:
        raise ValueError("Invalid legacy manifest")
    targets = [local(root.joinpath(*safe_parts(name))) for name in names]
    remove_validated(root, targets + [manifest])


def hashes(folder):
    return {f.relative_to(folder).as_posix(): digest(f) for f in children(folder)}


def verify_tree(root, expected, progress=None):
    if not expected or len(expected) > MAX_FILES:
        raise ValueError("Invalid release inventory")
    i = 0
    for i, file in enumerate(children(root), 1):
        key = file.relative_to(root).as_posix()
        if digest(file) != expected.get(key):
            raise ValueError("Release inventory mismatch")
        if progress:
            progress.check(i, len(expected))
    if i != len(expected):
        raise ValueError("Incomplete installation")


def import_test(rt, *, cuda=False, progress=None):
    """Test only the new runtime, with all caches confined to setup scratch space."""
    if progress:
        progress.phase("Проверка среды", "Testing the runtime", "CUDA" if cuda else "CPU")
    code = ("import torch; assert torch.version.cuda and torch.cuda.is_available();"
            "assert torch.ones(1, device='cuda').sum().item()==1" if cuda else
            "import importlib.util, torch, forge.server, sentencepiece, pyarrow.parquet, safetensors;"
            "from PIL import Image, ImageOps, ImageDraw, ImageStat, ImageEnhance, features;"
            "assert torch.__version__=='2.16.0+cpu' and torch.ones(1).sum().item()==1;"
            "assert Image.__version__=='13.0.0' and features.check('jpg') and features.check('webp');"
            "assert importlib.util.find_spec('PIL._imagingmath') is None")
    with tempfile.TemporaryDirectory(dir=rt.parent) as tmp:
        system = os.environ.get("SystemRoot", r"C:\Windows")
        env = dict(SystemRoot=system, WINDIR=system, PATH=os.pathsep.join((str(rt), system + r"\System32", system)),
                   TEMP=tmp, TMP=tmp, HOME=tmp, USERPROFILE=tmp, LOCALAPPDATA=tmp, APPDATA=tmp,
                   HF_HOME=tmp, HF_HUB_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1", TORCH_HOME=tmp,
                   OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", FORGE_AI_ROOT=tmp, FORGE_SESSION_DIR=tmp)
        try:
            with subprocess.Popen([rt / "python.exe", "-I", "-B", "-X", "utf8", "-c", code],
                                  env=env, cwd=rt, stdin=subprocess.DEVNULL,
                                  stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL) as probe:
                deadline = time.monotonic() + 120
                try:
                    while probe.poll() is None:
                        if progress:
                            progress.check()
                        if time.monotonic() > deadline:
                            raise InstallFailure(16)
                        time.sleep(.15)
                    if probe.returncode:
                        raise InstallFailure(16)
                finally:
                    # The only stoppable process is our own setup import test.
                    if probe.poll() is None:
                        probe.terminate()
        except (OSError, subprocess.SubprocessError) as exc:
            raise InstallFailure(16) from exc
    if progress:
        progress.check()


def cuda_available():
    """Only invoked after opt-in. Avoid a large download on a CPU-only machine."""
    if os.name != "nt":
        return False
    try:
        driver = ctypes.WinDLL("nvcuda.dll", winmode=0x800)  # LOAD_LIBRARY_SEARCH_SYSTEM32
        count = ctypes.c_int()
        return (driver.cuInit(0) == 0 and driver.cuDeviceGetCount(ctypes.byref(count)) == 0
                and count.value > 0)
    except (OSError, AttributeError):
        return False


def cuda_content(files):
    payload = {name: sha for name, sha in files.items() if name.startswith("Lib/site-packages/")
               and not name.split("/", 3)[2].endswith(".dist-info")}
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def cuda(resources, local_files=None, *, offline=False, progress=None):
    local(resources)
    dest = resources / "runtime-cuda"
    if regular(dest):
        raise ValueError("CUDA runtime already exists")
    ensure_disk(resources, 10 * GB)
    if progress:
        progress.phase("Проверка устройства NVIDIA", "Checking the NVIDIA device")
    if not cuda_available():
        raise InstallFailure(20)
    cpu = resources / "runtime"
    pins = resources / "studio/cuda.json"
    with tempfile.TemporaryDirectory(dir=resources) as scratch:
        work = Path(scratch)
        new = work / "runtime"
        new.mkdir()
        # Copy only CPython files explicitly shipped in the verified core.
        for name in json.loads(local(resources / "studio/python.json").read_text("utf-8")):
            if len(safe_parts(name)) != 1:
                raise ValueError("Invalid runtime entry")
            shutil.copyfile(local(cpu / name), new / name)
        install_packages(pins, work, new / "Lib/site-packages", local_files,
                         offline=offline, progress=progress, pinned=True)
        config = new / "python312._pth"
        atomic_text(config, CUDA_PATHS.replace("..\\", "..\\..\\"))
        import_test(new, cuda=True, progress=progress)
        atomic_text(config, CUDA_PATHS)
        files = hashes(new)
        if cuda_content(files) != CUDA_CONTENT:
            raise InstallFailure(13)
        atomic_text(new / ".installed", json.dumps(files, sort_keys=True))
        if progress:
            progress.check()
        new.rename(dest)


def attach_cuda(target, index, packages, progress, *, offline=False):
    """An existing installation is accepted only for an explicitly selected add-on."""
    local(target)
    local(packages)
    if (digest(local(target / ".forge-build")) != index["files"][".forge-build"]
            or regular(target / "resources/runtime-cuda")):
        raise InstallFailure(10)
    check_exclusive(local(target / "Forge AI Studio.exe"))
    check_exclusive(local(target / "resources/runtime/python.exe"))
    # Verify both the runtime and the desktop shell before offering a launch on
    # the final page. Reject extra DLLs and untracked code anywhere in the app.
    expected = index["files"].copy()
    uninstaller = local(target / "Uninstall.exe")
    if regular(uninstaller):
        # NSIS generates this file at install time. It is never executed here.
        expected["Uninstall.exe"] = digest(uninstaller)
    progress.phase("Проверка установленной версии", "Checking the installed version")
    verify_tree(target, expected, progress)
    cuda(target / "resources", packages, offline=offline, progress=progress)
    return 0


def load_index(bundle, expected):
    path = local(bundle / "release.json")
    if path.stat().st_size > 24 << 20 or digest(path) != expected:
        raise ValueError("Invalid release index")
    index = json.loads(path.read_text("utf8"))
    profile = index.get("profile")
    if (index.get("version") != VERSION or not index.get("files")
            or profile not in ELECTRON_PROFILES
            or index["files"].get("Forge AI Studio.exe") != ELECTRON_PROFILES[profile][1]):
        raise ValueError("Unexpected release")
    return index


def install(target, bundle, index, packages, progress, *, gpu=False, offline=False):
    """Stage on the target volume. Only a fully verified tree becomes visible."""
    local(target)
    if len(str(target)) > MAX_TARGET or target.exists():
        raise InstallFailure(10)
    local(packages)
    ensure_disk(target.parent, (13 if gpu else 3) * GB)
    progress.phase("Проверка локальных архивов", "Checking local archives")
    preflight_packages(index["upstream"], packages, progress, offline=offline)
    target.parent.mkdir(parents=True, exist_ok=True)
    status = 0
    with tempfile.TemporaryDirectory(dir=target.parent, prefix=".fg-") as scratch:
        pending = Path(scratch) / "app"
        pending.mkdir()
        progress.phase("Проверка ядра и распаковка", "Checking and extracting core")
        unpack(bundle / "core.zip", index["core"], pending, kind="core", progress=progress)
        resources = pending / "resources"
        rt = resources / "runtime"
        rt.mkdir(exist_ok=True)
        for name in index["python"]:
            if len(safe_parts(name)) != 1:
                raise ValueError("Invalid bootstrap path")
            shutil.copyfile(local(bundle / "bootstrap" / name), rt / name)
        dependencies(resources, packages, offline=offline, progress=progress, pinned=True)
        configure_electron(pending, index["profile"])
        progress.phase("Проверка файлов по SHA-256", "Verifying installed files against SHA-256")
        verify_tree(pending, index["files"], progress)
        import_test(rt, progress=progress)
        if gpu:
            try:
                cuda(resources, packages, offline=offline, progress=progress)
            except (InstallFailure, OSError, ValueError, zipfile.BadZipFile):
                status = 20  # The CPU runtime remains intact and usable.
        shutil.copyfile(local(bundle / "Uninstall.exe"), pending / "Uninstall.exe")
        progress.check()
        if regular(target):
            raise InstallFailure(10)
        pending.rename(target)
    return status


def check_exclusive(file):
    if os.name != "nt" or file.suffix.lower() not in (".exe", ".dll", ".pyd", ".asar"):
        return
    # Probe our binaries only, without enumerating other processes or killing jobs.
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    create = kernel.CreateFileW
    create.restype = ctypes.c_void_p
    create.argtypes = [ctypes.c_wchar_p, ctypes.c_uint, ctypes.c_uint, ctypes.c_void_p,
                       ctypes.c_uint, ctypes.c_uint, ctypes.c_void_p]
    handle = create(str(file), 0x40010000, 0, None, 3, 0x00200000, None)
    if handle in (None, ctypes.c_void_p(-1).value):
        raise InstallFailure(19)
    kernel.CloseHandle(ctypes.c_void_p(handle))


def remove_validated(root, paths):
    dirs = set()
    for path in paths:
        if path == root or not path.is_relative_to(root):
            raise ValueError("Unsafe removal path")
        local(path).unlink(missing_ok=True)
        parent = path.parent
        while parent != root:
            dirs.add(parent)
            parent = parent.parent
    for d in sorted(dirs, key=lambda p: len(p.parts), reverse=True):
        try:
            d.rmdir()
        except OSError:
            pass


def cuda_inventory(manifest, index):
    """Constrain the optional inventory to the known Python and CUDA package layout."""
    if manifest.stat().st_size > 12 << 20:
        raise ValueError("Invalid CUDA manifest")
    extra = json.loads(manifest.read_text("utf8"))
    if not isinstance(extra, dict) or not extra or len(extra) > MAX_FILES:
        raise ValueError("Invalid CUDA inventory")
    roots = {"cuda", "functorch", "nvidia", "torch", "torchgen"}
    for package in index.get("cuda", ()):
        wheel = package_name(*package)
        roots.add("-".join(wheel.split("-", 2)[:2]) + ".dist-info")
    seen = set()
    for key, sha in extra.items():
        parts = safe_parts(key)
        if (key.casefold() in seen or not isinstance(sha, str) or not re.fullmatch(r"[a-f0-9]{64}", sha)):
            raise ValueError("Invalid CUDA inventory entry")
        seen.add(key.casefold())
        if key in index["python"]:
            continue
        if (len(parts) < 4 or parts[:2] != ["Lib", "site-packages"] or parts[2] not in roots
                or not include_runtime_file(parts[2:]) or parts[-1].lower().endswith(
                    (".gguf", ".pt", ".safetensors", ".ckpt", ".onnx", ".sqlite", ".sqlite3", ".log", ".key"))):
            raise ValueError("Unexpected CUDA location")
        if parts[2].endswith(".dist-info") and (
                len(parts) != 4 and parts[3] != "licenses"
                or not re.fullmatch(r"LICENSE(?:[.-][a-z0-9.-]+)?|THIRDPARTYNOTICES\.txt|RECORD|METADATA|WHEEL|"
                                    r"top_level\.txt|entry_points\.txt", parts[-1], re.I)
                or parts[-1].lower().endswith((".py", ".pyd", ".dll", ".exe", ".pth", ".bat", ".cmd"))):
            raise ValueError("Unexpected CUDA metadata")
    if cuda_content(extra) != CUDA_CONTENT:
        raise ValueError("Unexpected CUDA inventory digest")
    return extra


def uninstall(target, index, progress):
    """Unlink only unmodified, known release files. Keep every other file in place."""
    local(target)
    marker = ".forge-build"
    files = index["files"].copy()
    if digest(local(target / marker)) != files.pop(marker):
        raise InstallFailure(11)
    optional = target / "resources/runtime-cuda"
    manifest = local(optional / ".installed")
    if regular(manifest):
        for key, sha in cuda_inventory(manifest, index).items():
            files["resources/runtime-cuda/" + key] = sha
        files["resources/runtime-cuda/.installed"] = digest(manifest)
    progress.phase("Проверка установленных файлов", "Checking installed files")
    remove = []
    directories = set()
    for i, (name, sha) in enumerate(files.items(), 1):
        path = target.joinpath(*safe_parts(name))
        if path.parent not in directories:
            local(path.parent)
            directories.add(path.parent)
        if regular(path) and path.is_file() and digest(path) == sha:
            check_exclusive(path)
            remove.append(path)
        progress.check(i, len(files))
    # Cancellation is honored through preflight. There is no interruption once
    # files are being removed to avoid leaving a half-removed installation.
    progress.check()
    remove_validated(target, [*remove, target / marker])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("install", "remove", "add-cuda"))
    parser.add_argument("--target", type=Path, required=True)
    parser.add_argument("--index", required=True)
    parser.add_argument("--packages", type=Path)
    parser.add_argument("--language", default="en", choices=("en", "ru"))
    parser.add_argument("--silent", action="store_true")
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--gpu", action="store_true")
    args = parser.parse_args()
    bundle = local(Path(__file__)).parent
    with Progress(args.language, args.silent) as progress:
        index = load_index(bundle, args.index)
        if args.action == "add-cuda":
            return attach_cuda(args.target, index, args.packages, progress, offline=args.offline)
        if args.action == "install":
            return install(args.target, bundle, index, args.packages, progress,
                           gpu=args.gpu, offline=args.offline)
        uninstall(args.target, index, progress)
        return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Cancelled:
        raise SystemExit(17)
    except InstallFailure as exc:
        raise SystemExit(exc.code)
    except (urllib.error.URLError, TimeoutError, ConnectionError):
        raise SystemExit(15)
    except (ValueError, KeyError, TypeError, zipfile.BadZipFile, OverflowError):
        raise SystemExit(13)
    except OSError:
        raise SystemExit(18)
