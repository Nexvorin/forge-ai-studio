"""Verify a packaged Forge window and restart without opening any inspector.

Windows-only developer check. Creates a fresh, empty project-owned profile.
No desktop capture, window search across processes, clipboard or simulated input.
"""
from __future__ import annotations

import argparse
import ctypes
from ctypes import wintypes as w
import os
from pathlib import Path
import subprocess
import tempfile
import time

from PIL import Image, ImageStat

from runtime_setup import InstallFailure, check_exclusive
from verify_setup import verified_application
from stage import BUILD


def api(dll, name, result, *args):
    func = getattr(dll, name)
    func.restype = result
    func.argtypes = args
    return func


class Bitmap(ctypes.Structure):
    _fields_ = [("size", w.DWORD), ("width", w.LONG), ("height", w.LONG), ("planes", w.WORD),
                ("bits", w.WORD), ("compression", w.DWORD), ("length", w.DWORD),
                ("xdpi", w.LONG), ("ydpi", w.LONG), ("used", w.DWORD), ("important", w.DWORD)]


class Window:
    def __init__(self, process, pid, tid):
        import _winapi
        self.alive = lambda: _winapi.WaitForSingleObject(process, 0) == _winapi.WAIT_TIMEOUT
        self.pid, self.tid = pid, tid
        self.user = ctypes.WinDLL("user32", use_last_error=True)
        self.gdi = ctypes.WinDLL("gdi32", use_last_error=True)
        self.callback = ctypes.WINFUNCTYPE(w.BOOL, w.HWND, w.LPARAM)
        self.windows = api(self.user, "EnumThreadWindows", w.BOOL, w.DWORD, self.callback, w.LPARAM)
        self.owner = api(self.user, "GetWindowThreadProcessId", w.DWORD, w.HWND, ctypes.POINTER(w.DWORD))
        self.visible = api(self.user, "IsWindowVisible", w.BOOL, w.HWND)
        self.name = api(self.user, "GetClassNameW", ctypes.c_int, w.HWND, w.LPWSTR, ctypes.c_int)
        self.area = api(self.user, "GetClientRect", w.BOOL, w.HWND, ctypes.POINTER(w.RECT))
        self.post = api(self.user, "PostMessageW", w.BOOL, w.HWND, w.UINT, w.WPARAM, w.LPARAM)

    def owned(self, hwnd):
        pid = w.DWORD()
        return (self.alive() and self.owner(hwnd, ctypes.byref(pid)) == self.tid
                and pid.value == self.pid)

    def dimensions(self, hwnd):
        region = w.RECT()
        if not self.owned(hwnd) or not self.area(hwnd, ctypes.byref(region)):
            raise RuntimeError("The test window is unavailable")
        return region.right, region.bottom

    def main(self):
        """Only enumerate windows belonging to our new process's initial thread."""
        found = []

        @self.callback
        def candidate(hwnd, _):
            if self.owned(hwnd) and self.visible(hwnd):
                name = ctypes.create_unicode_buffer(128)
                self.name(hwnd, name, len(name))
                if name.value == "Chrome_WidgetWin_1":
                    found.append(hwnd)
            return True

        if self.alive():
            self.windows(self.tid, candidate, 0)
        for hwnd in found:
            width, height = self.dimensions(hwnd)
            if width >= 600 and height >= 450:
                return hwnd
        return None

    def capture(self, hwnd):
        """Ask the owned window to draw its client area into a private bitmap."""
        width, height = self.dimensions(hwnd)
        if not (360 <= width <= 8192 and 240 <= height <= 4320):
            raise ValueError("Unexpected client dimensions")
        render = api(self.user, "PrintWindow", w.BOOL, w.HWND, w.HDC, w.UINT)
        create = api(self.gdi, "CreateCompatibleDC", w.HDC, w.HDC)
        allocate = api(self.gdi, "CreateDIBSection", w.HBITMAP, w.HDC, ctypes.POINTER(Bitmap),
                       w.UINT, ctypes.POINTER(ctypes.c_void_p), w.HANDLE, w.DWORD)
        select = api(self.gdi, "SelectObject", w.HANDLE, w.HDC, w.HANDLE)
        free = api(self.gdi, "DeleteObject", w.BOOL, w.HANDLE)
        destroy = api(self.gdi, "DeleteDC", w.BOOL, w.HDC)
        dc = create(None)
        ptr = ctypes.c_void_p()
        info = Bitmap(ctypes.sizeof(Bitmap), width, -height, 1, 32)
        bitmap = allocate(dc, ctypes.byref(info), 0, ctypes.byref(ptr), None, 0)
        old = select(dc, bitmap) if dc and bitmap else None
        try:
            if not old or not self.owned(hwnd) or not render(hwnd, dc, 3) or not self.owned(hwnd):
                raise RuntimeError("PrintWindow failed for the test window")
            return Image.frombytes("RGB", (width, height),
                                   ctypes.string_at(ptr, width * height * 4), "raw", "BGRX")
        finally:
            if old:
                select(dc, old)
            if bitmap:
                free(bitmap)
            if dc:
                destroy(dc)


def launch(exe, folder, attempt, *, software=False, language=None, early=False):
    import _winapi
    env = {key: os.environ[key] for key in ("SystemRoot", "SystemDrive", "WINDIR", "ProgramFiles",
           "ProgramFiles(x86)", "ProgramData", "NUMBER_OF_PROCESSORS", "PROCESSOR_ARCHITECTURE")
           if key in os.environ}
    system = Path(env["SystemRoot"])
    env["PATH"] = os.pathsep.join(map(str, (exe.parent, system / "System32", system)))
    for key in ("LOCALAPPDATA", "APPDATA", "USERPROFILE", "TEMP", "TMP", "HOME", "FORGE_HOME",
                "FORGE_CACHE", "FORGE_AI_ROOT", "HF_HOME"):
        (folder / key).mkdir(exist_ok=True)
        env[key] = str(folder / key)
    env.update(FORGE_SESSION_DIR=str(folder / "service"), HF_HUB_OFFLINE="1",
               HF_HUB_DISABLE_TELEMETRY="1", CUDA_VISIBLE_DEVICES="")
    if software:
        env["FORGE_SOFTWARE_UI"] = "1"
    args = [str(exe)]
    if language:
        if language not in {"ru", "en"}:
            raise ValueError("Invalid UI language")
        args.append("--forge-language=" + language)
    started = time.monotonic()
    process, thread, pid, tid = _winapi.CreateProcess(
        str(exe), subprocess.list2cmdline(args), None, None, False, 0, env,
        str(exe.parent), subprocess.STARTUPINFO())
    window = Window(process, pid, tid)
    hwnd = None
    try:
        while time.monotonic() - started < 45 and window.alive():
            hwnd = window.main()
            if hwnd:
                break
            time.sleep(.1)
        if not hwnd:
            raise RuntimeError("No visible Forge window found on the main thread")
        shown = time.monotonic()
        print("Launch", attempt, "visible at", round(shown - started, 2), "s", flush=True)
        samples = (("closing", .25),) if early else (
            ("network", .85), ("transition", 1.84), ("splash", 3.4), ("progress", 8), ("home", 22))
        for name, seconds in samples:
            time.sleep(max(0, shown + seconds - time.monotonic()))
            frame = window.capture(hwnd)
            frame.save(folder / f"{attempt}-{name}.png")
            spread = max(ImageStat.Stat(frame).stddev)
            print(name, frame.size, "maximum channel standard deviation", round(spread, 2), flush=True)
            if name == "home" and spread < 4:
                raise RuntimeError("Window image appears empty. Inspect the local screenshot.")
            if name == "home":
                # The default dark home screen has a sidebar icon and wordmark
                # in this area. A loading screen that never dismisses does not.
                corner = (0, 0, frame.width // 5, frame.height // 8)
                if max(ImageStat.Stat(frame.crop(corner)).stddev) < 8:
                    raise RuntimeError("Main navigation was not detected. Inspect the local screenshot.")
    finally:
        closing = time.monotonic()
        if hwnd and window.owned(hwnd):
            window.post(hwnd, 0x0010, 0, 0)  # Normal WM_CLOSE, solely for our empty private profile.
        status = _winapi.WaitForSingleObject(process, 15000)
        code = _winapi.GetExitCodeProcess(process)
        _winapi.CloseHandle(thread)
        _winapi.CloseHandle(process)
        if status != 0 or code:
            raise RuntimeError("The test application did not close normally")
        # Probe only files of the fresh package. No search of unrelated processes.
        for file in (exe, exe.parent / "resources/runtime/python.exe"):
            while True:
                try:
                    check_exclusive(file)
                    break
                except InstallFailure:
                    if time.monotonic() - closing > 15:
                        raise RuntimeError("The private application's runtime is still in use") from None
                    time.sleep(.1)
        print("Closed, shell and CPU runtime released in", round(time.monotonic() - closing, 2), "s", flush=True)


def probe(work, *, installed=False, software=False, languages=False, early=False):
    app, profile = verified_application(work, installed=installed)
    exe = app / "Forge AI Studio.exe"
    folder = Path(tempfile.mkdtemp(prefix="window-", dir=BUILD))
    print("Probe", profile, "in", folder.name, flush=True)
    for language in (("ru", "en") if languages else (None,)):
        profile_folder = folder
        if language:
            profile_folder = folder / language
            profile_folder.mkdir()
            print("Language", language, flush=True)
        if early:
            launch(exe, profile_folder, 0, software=software, language=language, early=True)
        for attempt in (1, 2):
            launch(exe, profile_folder, attempt, software=software, language=language)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("work", type=Path)
    cli.add_argument("--installed", action="store_true", help="Test the kept offline installation")
    cli.add_argument("--software", action="store_true", help="Use the software renderer")
    cli.add_argument("--languages", action="store_true", help="First launch and restart with RU and EN setup flags")
    cli.add_argument("--early", action="store_true", help="Close a fresh instance during splash before restarting")
    args = cli.parse_args()
    probe(args.work.absolute(), installed=args.installed, software=args.software, languages=args.languages,
          early=args.early)
