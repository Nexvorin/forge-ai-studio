"""Static defenses and real, isolated CPU-only WASI tests when the pinned archives are installed."""
import json
import subprocess

import pytest

from forge.data import _wasi, sandbox

_TESTS = [{"args":[2, 3], "expected":5}]


def test_per_example_confirmation(monkeypatch):
    monkeypatch.setattr(sandbox, "_run_worker", lambda *_: pytest.fail("Unconfirmed execution"))
    for confirmed in (False, None, "true", 1):
        result = sandbox.check_python("def add(x, y): return x+y", "add", _TESTS, confirmed=confirmed)
        assert result["status"] == "unconfirmed" and result["review_required"] and not result["executed"]


@pytest.mark.parametrize("body", [
    "return open('file').read()", "import socket", "import os", "return __import__('os')",
    "return x.__class__", "return vars()", "return globals()", "return eval('x')", "return exec('x')",
    "return input()", "print(x)", "return getattr(x,'a')", "return [0]*('a'*1000).__len__()",
    "return x\nprint('extra')", "return " + "0" * 4096,
])
def test_dangerous_or_unsupported_code_never_starts_worker(body, monkeypatch):
    monkeypatch.setattr(sandbox, "_run_worker", lambda *_: pytest.fail("Unsupported execution"))
    result = sandbox.check_python("def add(x,y): " + body, "add", _TESTS, confirmed=True)
    assert result["status"] == "unsupported" and result["review_required"] and not result["executed"]


@pytest.mark.parametrize("tests", [
    [], _TESTS * 9, [{"args":[1], "expected":2}], [{"args":[1, 2]}],
    [{"args":[1, 2], "expected":float("nan")}], [{"args":[["a"] * 200, 2], "expected":True}],
    [{"args":[1, 2], "expected":3, "code":"arbitrary"}],
])
def test_only_specified_bounded_test_values(tests):
    assert sandbox.check_python("def add(x,y): return x+y", "add", tests, confirmed=True)["status"] == "unsupported"


def test_unavailable_and_tampered_archives(tmp_path, monkeypatch):
    monkeypatch.setattr(_wasi, "_ROOT", tmp_path)
    monkeypatch.setattr(sandbox, "_run_worker", lambda *_: pytest.fail("Unavailable environment"))
    assert not sandbox.availability()["available"]
    (tmp_path / _wasi._WHEEL).write_bytes(b"invalid")
    monkeypatch.setattr(_wasi, "_DIGESTS", {_wasi._WHEEL:(7, "0" * 64)})
    result = sandbox.check_python("def add(x,y): return x+y", "add", _TESTS, confirmed=True)
    assert result["status"] == "unavailable" and not result["executed"]


def test_isolated_worker_command_and_deadline(monkeypatch):
    monkeypatch.setattr(sandbox, "availability", lambda: {"available":True})
    monkeypatch.setenv("FORGE_PRIVATE_TEST", "never inherited")

    def expire(args, **kw):
        assert args[1:4] == ["-I", "-S", "-B"] and args[-1] == "--worker"
        assert not kw.get("shell") and "return x+y" not in str(args)
        assert json.loads(kw["input"])["tests"] == _TESTS
        assert kw["timeout"] <= 25 and kw["close_fds"]
        assert "FORGE_PRIVATE_TEST" not in kw["env"] and kw["env"]["CUDA_VISIBLE_DEVICES"] == "-1"
        assert kw["env"]["FORGE_WASI_ROOT"] == str(_wasi._ROOT)
        raise subprocess.TimeoutExpired(args, kw["timeout"])

    monkeypatch.setattr(sandbox.subprocess, "run", expire)
    result = sandbox.check_python("def add(x,y): return x+y", "add", _TESTS, confirmed=True)
    assert result["status"] == "limit" and result["review_required"]


def test_configurable_wasi_root(tmp_path, monkeypatch):
    monkeypatch.setenv("FORGE_WASI_ROOT", str(tmp_path / "runtime"))
    assert _wasi._runtime_root() == tmp_path / "runtime"
    monkeypatch.setattr(_wasi, "_ROOT", tmp_path / ".." / "blocked")
    assert sandbox.availability()["available"] is False


@pytest.fixture
def installed():
    if not _wasi._ROOT.is_dir():
        pytest.skip("Опциональная среда WASI не установлена")
    assert sandbox.availability()["available"]


def test_real_wasi_no_files_network_input_or_environment(installed):
    assert sandbox._run_worker({}, probe=True) == {"status":"passed", "executed":True}


def test_real_wasi_success_failure_and_quoting(installed):
    code = "\x60\x60\x60python\ndef add(x, y):\n    return x + y\n\x60\x60\x60"
    quoted = "текст с '\\\n"
    cases = _TESTS + [{"args":[quoted,"на русском"], "expected":quoted + "на русском"},
                      {"args":[2, 2], "expected":3}]
    result = sandbox.check_python(code, "add", cases, confirmed=True)
    assert result["status"] == "failed" and result["passed"] == 2 and result["total"] == 3
    assert [c["passed"] for c in result["cases"]] == [True, True, False]
    assert quoted not in json.dumps(result, ensure_ascii=False)


@pytest.mark.parametrize("body", ["while True: pass", "return 'x' * 8192", "return [0] * (20 * 1024 * 1024)"])
def test_real_wasi_instruction_output_memory_limits(installed, body):
    code = "def lesson():\n    " + body
    result = sandbox.check_python(code, "lesson", [{"args":[], "expected":0}], confirmed=True)
    assert result["status"] == "limit" and result["executed"] and result["review_required"]
