import hashlib
import json
import os
import sqlite3
import time

import pytest

from forge import storage
from forge.store import Store, dump, new_id


@pytest.fixture
def store(tmp_path):
    return Store(tmp_path / "library").initialize()


def _register(store, kind, meta=None, name=None):
    uid = new_id()
    directory = store.directory(kind, uid)
    directory.mkdir()
    (directory / "meta.json").write_text(dump(meta or {}), "utf-8")
    return store.register(kind, name or kind, directory, meta or {}, key=uid), directory


def _job(store, status, params, kind="prepare"):
    uid = new_id()
    with store.connection(write=True) as db:
        db.execute("""INSERT INTO jobs(id,name,kind,status,params,created,updated,device,priority,after)
                       VALUES(?,?,?,?,?,?,?,'cpu',0,'[]')""",
                   (uid, "Задание", kind, status, dump(params), time.time(), time.time()))
    return uid


def _rows(store):
    return {item["path"]: item for item in storage.inventory(store)["items"]}


def test_cleanup_confirmation_and_registration(store):
    uid, folder = _register(store, "dataset", name="Набор")
    (folder / "documents.sqlite3").write_bytes(b"data")
    protected_id, protected = _register(store, "recipe", {"sources": [{"id": uid}]})
    summary = storage.inventory(store)
    row = _rows(store)[str(folder)]
    assert row["bytes"] == 6 and row["files"] == 2 and row["kind"] == "dataset"
    assert row["category"] == "Датасеты" and 0 < row["created"] <= row["last_used"]
    assert row["dependencies"][0]["id"] == protected_id and not row["cleanable"]
    blocked = storage.preview_cleanup(store, [row["key"]])
    assert not blocked["possible"] and blocked["blocked"]
    with pytest.raises(ValueError):
        storage.cleanup(store, blocked["keys"], blocked["digest"], confirmed=True)
    recipe = _rows(store)[str(protected)]
    assert summary["reclaimable"] == recipe["bytes"]
    plan = storage.preview_cleanup(store, [recipe["key"]])
    assert plan["possible"] and plan["files"] == [{"path": str(protected / "meta.json"), "bytes": recipe["bytes"]}]
    assert plan["consequences"] and plan["count"] == 1
    for opts in ({}, {"confirmed": 1}):
        with pytest.raises(ValueError):
            storage.cleanup(store, plan["keys"], plan["digest"], **opts)
    assert protected.is_dir()
    with pytest.raises(ValueError):
        storage.cleanup(store, plan["keys"], "0" * 64, confirmed=True)
    result = storage.cleanup(store, plan["keys"], plan["digest"], confirmed=True)
    assert result == dict(removed=plan["keys"], bytes=plan["bytes"], count=1, warnings=[])
    assert not protected.exists() and folder.is_dir() and _rows(store)[str(folder)]["cleanable"]
    with pytest.raises(ValueError):
        store.item(protected_id)
    assert not list(store.root.glob(".forge-clean-*"))


@pytest.mark.parametrize("status,kind,blocked", [
    ("running", "prepare", True), ("queued", "prepare", True), ("paused", "prepare", True),
    ("interrupted", "prepare", True), ("failed", "prepare", True), ("stopped", "prepare", False),
    ("stopped", "train", True), ("stopped", "distill_compare", True), ("completed", "prepare", False),
])
def test_recovery_dependencies(store, status, kind, blocked):
    uid, path = _register(store, "dataset")
    job = _job(store, status, {"dataset": uid}, kind)
    logs = store.directory("log", job)
    logs.mkdir()
    (logs / (new_id() + ".json")).write_bytes(b"{}")
    rows = _rows(store)
    for folder in (path, logs):
        row = rows[str(folder)]
        assert bool(row["blocked"]) == blocked and row["cleanable"] != blocked
        if blocked:
            assert row["dependencies"][0]["id"] == job


def test_cleanup_rechecks_new_content_and_references(store):
    uid, folder = _register(store, "tokenizer")
    key = _rows(store)[str(folder)]["key"]
    plan = storage.preview_cleanup(store, [key])
    (folder / "tokenizer.json").write_bytes(b"new")
    with pytest.raises(ValueError):
        storage.cleanup(store, [key], plan["digest"], confirmed=True)
    plan = storage.preview_cleanup(store, [key])
    _job(store, "queued", {"tokenizer": uid})
    with pytest.raises(ValueError):
        storage.cleanup(store, [key], plan["digest"], confirmed=True)
    assert folder.is_dir()
    for selection in ([], None, ["../model"], [str(folder)], [key, "absent"]):
        with pytest.raises(ValueError):
            storage.cleanup(store, selection, plan["digest"], confirmed=True)
    assert store.item(uid)


def test_cleanup_rolls_back_db_failure(store):
    uid, folder = _register(store, "dataset")
    plan = storage.preview_cleanup(store, [_rows(store)[str(folder)]["key"]])
    with store.connection() as db:
        db.execute("""CREATE TRIGGER fail BEFORE DELETE ON items BEGIN SELECT RAISE(ABORT,'blocked'); END""")
    with pytest.raises(sqlite3.IntegrityError):
        storage.cleanup(store, plan["keys"], plan["digest"], confirmed=True)
    assert store.item(uid) and (folder / "meta.json").read_bytes() == b"{}"
    assert not list(store.root.glob(".forge-clean-*"))


def test_dependencies_from_internal_paths_chat_teacher_study_and_settings(store):
    uid, folder = _register(store, "download")
    model, model_path = _register(store, "model", {"source_path": str(folder / "a.gguf")})
    other, other_path = _register(store, "model")
    dataset, source = _register(store, "dataset")
    knowledge, index = _register(store, "knowledge", {"dataset_id": dataset})
    teacher_id, study_id = new_id(), new_id()
    with store.connection(write=True) as db:
        db.execute("INSERT INTO teachers VALUES(?,?,?,NULL,1,2)", (teacher_id, "Учитель", dump({"model": model})))
        db.execute("INSERT INTO chats VALUES(?,?,?,?,?,'{}',1,2)", (new_id(), "Чат", model, "last", knowledge))
        db.execute("INSERT INTO studies VALUES(?,?,1,NULL,1,?,'[]','[]',?,'created')",
                   (study_id, "Опыт", dump({"dataset": dataset}), other))
        db.execute("INSERT INTO settings VALUES('pipeline', ?)", (dump({"dataset": dataset}),))
    rows = _rows(store)

    def uses(path):
        return {d["kind"] for d in rows[str(path)]["dependencies"]}

    assert uses(folder) == {"model"} and uses(index) == {"chat"}
    assert uses(source) == {"knowledge", "study", "settings"}
    assert uses(model_path) == {"teacher", "chat"} and uses(other_path) == {"study"}


def test_cache_and_targets_are_protected_only_when_needed(store):
    data, _ = _register(store, "dataset", {"dataset_hash": "docs"})
    token, _ = _register(store, "tokenizer", {"fingerprint": "vocab"})
    folder = store.directory("pack", hashlib.sha256(b"3:docs:vocab").hexdigest()[:32])
    folder.mkdir()
    (folder / "train.bin").write_bytes(b"abc")
    study = new_id()
    job = _job(store, "completed", {"study": study}, "distill_cache")
    targets = store.directory("distill", study) / job / "targets"
    targets.mkdir(parents=True)
    (targets / "teacher.bin").write_bytes(b"123")
    assert storage.inventory(store)["reclaimable"] >= 6
    for path in (targets, folder):
        item = _rows(store)[str(path)]
        assert item["kind"] == "cache" and item["cleanable"]
    _job(store, "interrupted", {"sources": [{"id": data}], "tokenizer": token, "cache_job": job}, "train")
    for path in (targets, folder):
        assert not _rows(store)[str(path)]["cleanable"]


def test_outside_and_unrecognized_are_protected(store, tmp_path):
    external = tmp_path / "untouched.dat"
    external.write_bytes(b"external")
    linked, folder = _register(store, "model", {"source_path": str(external)})
    plan = storage.preview_cleanup(store, [_rows(store)[str(folder)]["key"]])
    assert all(f["path"] != str(external) for f in plan["files"])
    storage.cleanup(store, plan["keys"], plan["digest"], confirmed=True)
    assert external.read_bytes() == b"external"
    unsafe = store.directory("pack", new_id())
    unsafe.mkdir()
    (unsafe / "user_data.txt").write_text("test", "utf-8")
    _, dataset = _register(store, "dataset")
    os.link(external, dataset / "data")
    summary = storage.inventory(store)
    assert summary["warnings"]
    rows = _rows(store)
    for path in (unsafe, dataset):
        assert not rows[str(path)]["cleanable"]
    assert external.read_bytes() == b"external"


def test_checkpoint_lifecycle(store):
    job = _job(store, "completed", {}, "train")
    run = store.directory("run", job)
    run.mkdir()
    names = [f"step-{i:010d}-11223344" for i in range(6)]
    for i, name in enumerate(names):
        path = run / "checkpoints" / name
        path.mkdir(parents=True)
        m = dump({"manual": i == 1, "files": {"trainer.pt": {}}}).encode()
        (path / "manifest.json").write_bytes(m)
        (path / "manifest.sha256").write_text(json.dumps({"sha256": hashlib.sha256(m).hexdigest()}))
        (path / "trainer.pt").write_bytes(b"weights")
    for mark, name in (("last", names[-1]), ("best", names[3])):
        (run / (mark + ".json")).write_text(dump({"name": name}))
    model = store.register("model", "Ученик", run, {"job_id": job, "adapter": {"rank": 4}})
    summary = storage.inventory(store)
    rows = _rows(store)
    assert rows[str(run)]["kind"] == "adapter"
    assert summary["reclaimable"] == rows[str(run)]["bytes"]
    _job(store, "queued", {"model": model, "checkpoint": names[2]}, "generate")
    rows = _rows(store)
    assert not rows[str(run)]["cleanable"]
    for i, name in enumerate(names):
        assert rows[str(run / "checkpoints" / name)]["cleanable"] == (i == 0)



def test_reparse_points_are_never_walked(store, tmp_path, monkeypatch):
    import stat
    from types import SimpleNamespace

    _, folder = _register(store, "dataset")
    link = folder / "junction"
    link.mkdir()
    (link / "sentinel").write_bytes(b"private")
    real_lstat = type(link).lstat
    real_scan = os.scandir

    def lstat(path):
        if path == link:
            return SimpleNamespace(st_mode=stat.S_IFDIR, st_file_attributes=stat.FILE_ATTRIBUTE_REPARSE_POINT)
        return real_lstat(path)

    def scan(path):
        assert path != link
        return real_scan(path)

    with monkeypatch.context() as patches:
        patches.setattr(type(link), "lstat", lstat)
        patches.setattr(os, "scandir", scan)
        row = _rows(store)[str(folder)]
        assert not row["cleanable"] and row["files"] == 1
        assert not storage.preview_move(store, tmp_path / "copy")["possible"]
        plan = storage.preview_cleanup(store, [row["key"]])
        assert not plan["possible"] and all("sentinel" not in file["path"] for file in plan["files"])
    assert (link / "sentinel").read_bytes() == b"private"


def test_temporary_outputs_only_when_nonrecoverable(store):
    uid = new_id()
    downloads = store.directory("download", uid)
    downloads.mkdir()
    (downloads / "part").write_bytes(b"123")
    assert not _rows(store)[str(downloads)]["cleanable"]
    job = _job(store, "paused", {"output_id": uid}, "download")
    assert not _rows(store)[str(downloads)]["cleanable"]
    with store.connection() as db:
        db.execute("UPDATE jobs SET status='stopped' WHERE id=?", (job,))
    row = _rows(store)[str(downloads)]
    assert row["cleanable"] and row["kind"] == "temporary"


def test_wrong_catalog_never_treated_as_abandoned_output(store):
    uid = new_id()
    folder = store.directory("model", uid)
    folder.mkdir()
    (folder / "keep").write_bytes(b"unchanged")
    _job(store, "stopped", {"output_id": uid}, "download")
    row = _rows(store)[str(folder)]
    assert not row["cleanable"] and not storage.preview_cleanup(store, [row["key"]])["possible"]


def test_library_profile_rejects_unrelated_databases_and_links(store, tmp_path):
    from forge.library import current_home

    session = tmp_path / "session"
    session.mkdir()
    profile = session / "library.json"
    dest = tmp_path / "other"
    dest.mkdir()
    database = dest / "studio.sqlite3"
    with sqlite3.connect(database) as db:
        db.execute("CREATE TABLE unrelated(value)")
    db.close()
    original = database.read_bytes()
    profile.write_text(dump(dict(initial=str(store.root), root=str(dest))), "utf-8")
    with pytest.raises(ValueError):
        current_home(session, store.root)
    assert database.read_bytes() == original
    profile.write_text(dump(dict(initial=str(store.root), root=str(store.root))), "utf-8")
    assert current_home(session, store.root) == store.root
    os.link(profile, tmp_path / "alias")
    with pytest.raises(ValueError):
        current_home(session, store.root)
