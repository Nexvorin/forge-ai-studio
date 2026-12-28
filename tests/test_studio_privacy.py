"""Synthetic diagnostics only. Do not copy real credentials or paths into tests."""
from pathlib import Path
import json
import time

import pytest

from forge import queue, reports, service
from forge.progress import Progress
from forge.redaction import diagnostic_text
from forge.store import Store, log, new_id
from forge.worker import diagnostic, safe_error


@pytest.mark.parametrize("lead", [
    "token = ", "api_key: ", '"password": "', "Токен: ", "пароль=", "Bearer ", "cookie: a=",
    "Set-Cookie: id=", "authorization: Basic ", "PRIVATE_KEY=", "X-Forge-Token: ", "access-token=",
    "https://example.org/r?", "file:///", "Z:/scratch/", "Z:\\scratch\\", "\\\\example\\",
    "/home/" + "sample-profile/", "hf"+'_', "gh"+"p_", "github"+"_pat_", "sk"+'-', "xox"+"b-", "AK"+"IA",
    "-----BEGIN " + "PRIVATE KEY-----\n", "eyJ" + "0"*10 + ".abc.", "\n", "\u202e",
])
def test_redacted_errors_and_activity(lead):
    private = "TEST_ONLY" + " other words"
    message = "Ошибка проверки · " + lead + private
    for result in (diagnostic_text(message), safe_error(ValueError(message))):
        assert result == "Ошибка проверки · […]"
        assert diagnostic_text(result) == result
        assert private not in result


def test_retain_useful_errors_and_plain_names():
    for text in ["Шаг 1 · Точность 90%", "Недостаточно места на диске.", "Обучение · token count 3",
                 "Кошки и собаки (CPU)", "Неверный формат контрольной суммы SHA-256"]:
        assert diagnostic_text(text) == text
    assert safe_error(MemoryError()).startswith("Недостаточно оперативной памяти")
    assert safe_error(RuntimeError("CUDA out of memory")).startswith("Недостаточно памяти устройства")
    assert "example.org" not in diagnostic_text("Справка · fake@example.org")
    assert len(diagnostic_text("a" * 300_000)) == 900


def test_mask_activity_warning_and_failure_without_changing_user_data(tmp_path):
    store = Store(tmp_path / "library")
    store.initialize()
    key = new_id()
    label = "Проба · " + "pass" + "word=" + "TEST_ONLY"
    job = dict(id=key, kind="download", device="cpu", name=label, attempt=1, params={}, latest={})
    with store.connection(write=True) as db:
        # Simulate an existing 0.2 record and a fresh one.
        db.execute("INSERT INTO activity VALUES (?,?)", (time.time(), label))
        log(db, label)
        db.execute("""INSERT INTO jobs(id,kind,name,params,created,updated,status,device,after,attempt,priority)
                      VALUES(?,?,?,'{}',0,0,'running','cpu','[]',1,0)""", (key, job["kind"], label))
        db.execute("INSERT INTO events(job,kind,time,payload) VALUES(?,?,?,?)",
                   (key, "warning", 1, json.dumps({"message": label})))
    store.event(key, "warning", {"message": label})
    ctx = Progress(store, job)
    ctx.warn(label)
    ctx.emit(dict(type="warning", message=label))
    ctx.emit(dict(stage=label))
    assert "TEST_ONLY" not in store.job(key)["latest"]["stage"]
    queue.finish(store, job, "failed", error=label)
    view = service.library(store)
    assert view["jobs"][0]["name"] == label
    assert view["jobs"][0]["error"] == "Проба · […]"
    assert all("TEST_ONLY" not in event["text"] for event in view["activity"])
    assert reports.history(store, key)["warnings"] == ["Проба · […]"] * 4
    with store.connection() as db:
        assert all("TEST_ONLY" not in r[0] for r in db.execute("SELECT text FROM activity WHERE rowid>1"))
        assert all("TEST_ONLY" not in r[0] for r in db.execute("SELECT payload FROM events WHERE seq>1"))
        assert db.execute("SELECT error FROM jobs WHERE id=?", (key,)).fetchone()[0] == "Проба · […]"
    try:
        raise ValueError(label)
    except ValueError as exc:
        diagnostic(store, job, exc, safe_error(exc))
    files = list(store.directory("log", key).glob("*.json"))
    assert len(files) == 1
    trace = files[0].read_text("utf8")
    assert "TEST_ONLY" not in trace and str(tmp_path) not in trace
    frames = json.loads(trace)["trace"]
    assert frames and all(Path(f["file"]).name == f["file"] for f in frames)
