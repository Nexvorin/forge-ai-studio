"""Migration never scans a user's normal home. Every root here is test-owned."""
import hashlib
import os
import sqlite3

import pytest

from forge import pipeline, queue, storage
from forge.library import current_home
from forge.migration import ArchivedStore
from forge.service import Studio
from forge.store import Store, dump, new_id
from test_library import wait_copy


def fingerprint(root):
    return {f.relative_to(root): (f.stat().st_mtime_ns, hashlib.sha256(f.read_bytes()).digest())
            for f in root.rglob("*") if f.is_file()}


@pytest.fixture
def migration(tmp_path):
    app = Studio(Store(tmp_path/"Current"), session=tmp_path/"Profile")
    old = Store(tmp_path/"Старая").initialize()
    pipeline.initialize(old)
    prompt = tmp_path / "synthetic.txt"
    prompt.write_text("Test dataset for a queue entry", "utf-8")
    queue.submit(old, {"kind": "prepare", "name": "Проверка", "params": {"paths": [str(prompt)]}}, {}, None)
    key = new_id()
    folder = old.directory("recipe", key)
    folder.mkdir()
    (folder/"recipe.json").write_text(dump({"name":"Проверка"}), "utf-8")
    old.register("recipe", "Проверка", folder, {"name":"Проверка"}, key=key)
    return app, old, {"source":str(old.root), "destination":str(tmp_path / "Новая")}


def test_read_only_import_switch_restart_and_return(migration):
    app, old, args = migration
    start = app.store.root
    before = fingerprint(old.root)
    plan = app.call("storage_preview_import", args)
    assert plan["possible"] and plan["objects"] == plan["queued"] == 1
    assert fingerprint(old.root) == before
    with pytest.raises(ValueError):
        app.call("storage_import", args | {"digest":plan["digest"], "activate":True})
    app.call("storage_import", args | {"digest":plan["digest"], "activate":True, "confirmed":True})
    result = wait_copy(app)
    assert result["status"] == "completed" and result["result"]["verified"]
    assert current_home(app.library.session, start) == app.store.root
    app.tick()
    assert app.call("state", {})["jobs"][0]["status"] == "paused"
    assert fingerprint(old.root) == before
    assert app.store.root != old.root
    previous = app.store.root
    for target in (start, previous):
        with pytest.raises(ValueError):
            app.call("storage_return", {"previous": str(old.root), "confirmed": True})
        with pytest.raises(ValueError):
            app.call("storage_return", {"previous": str(target)})
        app.call("storage_return", {"previous": str(target), "confirmed": True})
        assert app.store.root == target
    assert fingerprint(old.root) == before


def test_import_without_switch_and_no_implicit_source_access(migration):
    app, old, args = migration
    start = app.store.root
    before = fingerprint(old.root)
    plan = app.call("storage_preview_import", args)
    app.call("storage_import", args | {"digest":plan["digest"], "activate":False, "confirmed":True})
    result = wait_copy(app)
    assert result["status"] == "completed" and not result["activated"]
    assert app.store.root == start and current_home(app.library.session, start) == start
    assert fingerprint(old.root) == before
    assert not app.call("storage_preview_import", args)["possible"]
    with pytest.raises(ValueError):
        ArchivedStore(old.root).initialize()
    with pytest.raises(ValueError):
        with ArchivedStore(old.root).connection(write=True):
            pass


@pytest.mark.parametrize("change", ["version", "extra_schema", "journal", "live", "integrity", "path", "links", "config"])
def test_block_incompatible_or_live_source(migration, change):
    app, old, args = migration
    if change == "journal":
        (old.root/"studio.sqlite3-journal").write_bytes(b"unfinished")
    elif change == "integrity":
        old.path.write_bytes(b"wrong file format")
    elif change == "links":
        # Multiple names for the same catalog are not supported.
        try:
            os.link(old.path, old.root.parent/"duplicate.db")
        except OSError:
            pytest.skip("No hard link support in temporary directory")
    else:
        with old.connection(write=True) as db:
            if change == "extra_schema":
                db.execute("CREATE TABLE unrelated(n INTEGER)")
            if change == "version":
                db.execute("PRAGMA user_version=9")
            if change == "live":
                db.execute("UPDATE jobs SET status='running'")
            if change == "path":
                db.execute("UPDATE items SET path='../unmanaged'")
            if change == "config":
                db.execute("INSERT INTO settings VALUES('preferences', ?)", (dump({"disk_gb": -25}),))
    before = fingerprint(old.root)
    with pytest.raises(ValueError):
        app.call("storage_preview_import", args)
    assert fingerprint(old.root) == before


def test_source_changed_after_approval(migration):
    app, old, args = migration
    plan = app.call("storage_preview_import", args)
    with old.connection(write=True) as db:
        db.execute("UPDATE jobs SET name='Changed since preview'")
    with pytest.raises(ValueError):
        app.call("storage_import", args | {"digest":plan["digest"], "activate":True, "confirmed":True})
    assert not app.library.active
    assert app.call("storage_preview_import", args)["digest"] != plan["digest"]


def test_overlaps_and_interrupted_copy(migration, monkeypatch):
    app, old, args = migration
    before = fingerprint(old.root)
    with pytest.raises(ValueError):
        app.call("storage_preview_import", args | {"source": str(app.store.root)})
    with pytest.raises(ValueError):
        app.call("storage_preview_import", args | {"destination": str(app.library.session / "new")})
    with pytest.raises(ValueError):
        app.call("storage_preview_import", args | {"destination": str(app.store.root / "new")})
    assert not app.call("storage_preview_import", args | {"destination": str(old.root / "new")})["possible"]
    plan = app.call("storage_preview_import", args)
    def interrupted(*args, **kwargs):
        raise sqlite3.DatabaseError("Synthetic copy interruption")
    monkeypatch.setattr(storage, "_backup_catalog", interrupted)
    app.call("storage_import", args | {"digest": plan["digest"], "activate": True, "confirmed": True})
    assert wait_copy(app)["status"] == "failed"
    assert fingerprint(old.root) == before
    assert not list(old.root.parent.glob(".forge-copy-*"))
    assert app.store.root == app.library.initial
