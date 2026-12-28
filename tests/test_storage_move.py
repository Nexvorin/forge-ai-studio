import hashlib
import json
import os
import sqlite3

import pytest

from forge import data, storage
from forge.store import Store, dump, new_id


@pytest.fixture
def library(tmp_path):
    root = tmp_path / "Библиотека"
    store = Store(root).initialize()
    uid = new_id()
    folder = store.directory("download", uid)
    folder.mkdir()
    path = folder / "учебник.txt"
    path.write_text("Гора Эльбрус находится на Кавказе.\nВолга впадает в Каспийское море.", "utf-8")
    store.register("download", "Загрузка", folder, {"files": [{"path": path.name}]}, key=uid)
    return store, path, tmp_path / "Копия"


def _job(store, kind, status, params):
    uid = new_id()
    with store.connection() as db:
        db.execute("""INSERT INTO jobs(id,name,kind,status,params,created,updated,device,priority,after)
                       VALUES(?,?,?,?,?,1,2,'cpu',0,'[]')""", (uid, "Опыт", kind, status, dump(params)))
    return uid


def _copy(store, dest, **kw):
    preview = storage.preview_move(store, dest)
    assert preview["possible"], preview
    result = storage.move_library(store, dest, preview["digest"], confirmed=True, **kw)
    assert result["verified"] and result["count"] == preview["count"]
    assert len(result["manifest_sha256"]) == 64
    return result


def test_operational_paths_and_original_material(library, tmp_path):
    store, path, dest = library
    external = tmp_path / "Чужой исходник.txt"
    external.write_text(str(path), "utf-8")
    dataset_id = new_id()
    dataset = store.directory("dataset", dataset_id)
    meta = data.prepare([path, external], dataset, {"split": "line", "near_dedup": False})
    source_meta = (dataset / "meta.json").read_bytes()
    store.register("dataset", "Корпус", dataset, dict(meta, inputs=[str(path), str(external)]), key=dataset_id)
    index_id = new_id()
    index = store.directory("knowledge", index_id)
    index_meta = data.build_index(dataset, index, {"mode": "text", "chunk_size": 64})
    store.register("knowledge", "База", index, dict(index_meta, dataset_id=dataset_id), key=index_id)
    link_id = new_id()
    link = store.directory("model", link_id)
    link.mkdir()
    info = {"source_path": str(path), "mtime_ns": str(path.stat().st_mtime_ns)}
    (link / "link.json").write_text(dump(info), "utf-8")
    store.register("model", "Ссылка", link, info, key=link_id)
    job = _job(store, "prepare", "paused", {"paths": [str(path), str(external)], "output_id": new_id()})
    chat = new_id()
    with store.connection() as db:
        db.execute("INSERT INTO chats VALUES(?, ?, ?, 'last', ?, '{}',1,2)", (chat, "Чат", link_id, index_id))
        db.execute("INSERT INTO messages VALUES(?,?,'user',?,?,1)",
                   (new_id(), chat, str(path), dump({"source": str(path), "text": str(path)})))
        db.execute("INSERT INTO events(job,kind,time,payload) VALUES(?,'x',2,?)", (job, dump({"path": str(path)})))
        db.execute("INSERT INTO settings VALUES ('pipeline',?)", (dump({"path": str(path), "prompt": str(path)}),))
        db.execute("INSERT INTO sensors VALUES (2,'{}')")
    unchanged = {p: hashlib.sha256(p.read_bytes()).digest() for p in (
        dataset / "documents.sqlite3", index / "index.sqlite3", path, link / "link.json", external)}
    result = _copy(store, dest)
    assert result["source"] == str(store.root) and result["destination"] == str(dest)
    assert unchanged == {p: hashlib.sha256(p.read_bytes()).digest() for p in unchanged}
    assert (dataset / "meta.json").read_bytes() == source_meta
    copied = Store(dest)
    rebased = dest / path.relative_to(store.root)
    assert rebased.read_bytes() == path.read_bytes()
    assert path.stat().st_mtime_ns == rebased.stat().st_mtime_ns
    assert copied.item(dataset_id)["meta"]["inputs"] == [str(rebased), str(external)]
    assert copied.item(link_id)["meta"]["source_path"] == str(rebased)
    assert json.loads((copied.path_for(link_id, "model") / "link.json").read_text("utf-8"))["source_path"] == str(rebased)
    assert copied.job(job)["params"]["paths"] == [str(rebased), str(external)]
    assert store.job(job)["params"]["paths"] == [str(path), str(external)]
    docs = data.documents(copied.path_for(dataset_id, "dataset"), filters={"list_sources": True})
    assert set(docs["sources"]) == {str(rebased), str(external)}
    assert next(r for r in docs["items"] if r["source"] == str(external))["text"] == str(path)
    hits = data.retrieve(copied.path_for(index_id, "knowledge"), "Эльбрус", {"mode": "text"})
    assert hits["items"][0]["source"] == str(rebased)
    with copied.connection() as db:
        assert db.execute("PRAGMA integrity_check").fetchone()[0] == "ok"
        text, raw = db.execute("SELECT content,meta FROM messages").fetchone()
        assert text == str(path) and json.loads(raw) == {"source": str(rebased), "text": str(path)}
        settings = db.execute("SELECT value FROM settings WHERE key='pipeline'").fetchone()[0]
        assert json.loads(settings) == {"path": str(rebased), "prompt": str(path)}
        assert json.loads(db.execute("SELECT payload FROM events").fetchone()[0])["path"] == str(rebased)
        assert db.execute("SELECT count(*) FROM sensors").fetchone()[0] == 1
        assert not db.execute("PRAGMA foreign_key_check").fetchall()


def test_sensors_while_database_is_open(library):
    store, path, dest = library
    with store.connection() as monitor:
        before = storage.preview_move(store, dest)
        monitor.executemany("INSERT INTO sensors VALUES(?,'{}')", [(i,) for i in range(20)])
        now = storage.preview_move(store, dest)
        assert before["digest"] == now["digest"]
        events = []

        def emit(event):
            events.append(event)
            monitor.execute("INSERT INTO sensors VALUES(?,'{}')", (len(events) + 20,))

        result = storage.move_library(store, dest, before["digest"], confirmed=True, emit=emit)
        assert result["verified"] and len(events) >= 3
    with Store(dest).connection() as db:
        assert db.execute("SELECT count(*) FROM sensors").fetchone()[0] >= 20
        assert db.execute("PRAGMA integrity_check").fetchone()[0] == "ok"


def test_invalid_destinations_and_stale_plan(library):
    store, path, dest = library
    for value in (store.root, store.root / "nested", "..", "relative", store.root.parent,
                  dest.parent / "missing" / "new", path, str(dest.parent / ".." / "other")):
        assert not storage.preview_move(store, value)["possible"]
    plan = storage.preview_move(store, dest)
    with pytest.raises(ValueError):
        storage.move_library(store, dest, plan["digest"])
    with pytest.raises(ValueError):
        storage.move_library(store, dest.parent / "other", plan["digest"], confirmed=True)
    path.write_text("Новый текст", "utf-8")
    with pytest.raises(ValueError):
        storage.move_library(store, dest, plan["digest"], confirmed=True)
    assert not dest.exists() and path.is_file()
    _job(store, "train", "running", {})
    assert not storage.preview_move(store, dest)["possible"]


def test_corruption_or_cancellation_does_not_publish(library, monkeypatch):
    store, path, dest = library
    expected = path.read_bytes()
    signals = iter(["run"] * 3 + ["stop"])
    with pytest.raises(data.Interrupted):
        _copy(store, dest, control=lambda: next(signals, "stop"))
    assert not dest.exists() and not list(dest.parent.glob(".forge-copy-*"))
    monkeypatch.setattr(storage, "sha256", lambda *_: "0" * 64)
    with pytest.raises(ValueError, match="сумма"):
        _copy(store, dest)
    assert not dest.exists() and not list(dest.parent.glob(".forge-copy-*"))
    assert path.read_bytes() == expected


def test_new_destination_and_source_race(library):
    store, path, dest = library

    def emit(event):
        if event["stage"] == "Проверка новой библиотеки":
            (path.parent / "extra.md").write_text("позднее изменение", "utf-8")

    with pytest.raises(ValueError):
        _copy(store, dest, emit=emit)
    assert not dest.exists() and (path.parent / "extra.md").exists()

    def occupy(event):
        if event["stage"] == "Проверка новой библиотеки":
            dest.mkdir()
            (dest / "user.txt").write_text("защищено", "utf-8")

    with pytest.raises(ValueError):
        _copy(store, dest, emit=occupy)
    assert (dest / "user.txt").read_text("utf-8") == "защищено"
    assert not list(dest.parent.glob(".forge-copy-*"))



def test_copy_respects_configured_disk_reserve(library, monkeypatch):
    from types import SimpleNamespace

    store, path, dest = library
    with store.connection() as db:
        db.execute("INSERT INTO settings VALUES('preferences', ?)", (dump({"disk_gb": 7.5}),))
    monkeypatch.setattr(storage.shutil, "disk_usage", lambda _: SimpleNamespace(free=7 << 30))
    result = storage.preview_move(store, dest)
    assert not result["possible"] and result["reserve_bytes"] == 15 << 29
    assert result["required"] >= result["bytes"] + result["reserve_bytes"]



def test_verification_detects_same_size_and_mtime(library):
    store, path, dest = library
    previous = path.read_bytes()

    def corrupt(event):
        if event["stage"] == "Проверка новой библиотеки":
            staged = next(dest.parent.glob(".forge-copy-*")) / path.relative_to(store.root)
            modified = staged.stat().st_mtime_ns
            staged.write_bytes(b"X" + previous[1:])
            os.utime(staged, ns=(modified, modified))

    with pytest.raises(ValueError, match="сумма"):
        _copy(store, dest, emit=corrupt)
    assert not dest.exists() and path.read_bytes() == previous


def test_copy_skips_unmanaged_root_files(library):
    store, path, dest = library
    unmanaged = store.root / "user-data.txt"
    unmanaged.write_bytes(b"unchanged")
    assert storage.inventory(store)["warnings"]
    result = _copy(store, dest)
    assert result["warnings"] and unmanaged.read_bytes() == b"unchanged"
    assert not (dest / unmanaged.name).exists()



def test_paused_internal_import_survives_copy(library, monkeypatch):
    from forge.data import extract

    store, source, dest = library
    source.write_text("\n".join(f"Строка номер {i} книги Эльбрус." for i in range(400)), "utf-8")
    monkeypatch.setattr(extract, "BLOCK", 50)
    options = {"split": "document", "dedup": False, "near_dedup": False}
    uid = new_id()
    out = store.directory("dataset", uid)
    job = _job(store, "prepare", "paused", {"paths": [str(source)], "output_id": uid, "options": options})
    signals = iter(["run", "run", "run", "pause"])
    with pytest.raises(data.Interrupted):
        data.prepare([source], out, options, control=lambda: next(signals, "run"))
    _copy(store, dest)
    copied = Store(dest)
    p = copied.job(job)["params"]
    folder = copied.directory("dataset", uid)
    info = data.prepare(p["paths"], folder, p["options"])
    expected = data.prepare([source], out, options)
    assert info == expected and info["count"] > 128 and info["train"] == info["count"]
    assert data.documents(folder, filters={"list_sources": True})["sources"] == p["paths"]


def test_legacy_import_can_continue_at_original_location(library):
    from forge.data.clean import settings

    store, source, dest = library
    source.write_text("\n".join(f"Строка номер {i}" for i in range(200)), "utf-8")
    options = {"split": "line"}
    uid = new_id()
    out = store.directory("dataset", uid)
    _job(store, "prepare", "paused", {"paths": [str(source)], "output_id": uid})
    signals = iter(["run", "run", "run", "pause"])
    with pytest.raises(data.Interrupted):
        data.prepare([source], out, options, control=lambda: next(signals, "run"))
    stamp = source.stat()
    raw = json.dumps([[(str(source), (stamp.st_size, stamp.st_mtime_ns))], settings(options)], sort_keys=True)
    db = sqlite3.connect(out / "working.sqlite3")
    try:
        state = json.loads(db.execute("SELECT value FROM state").fetchone()[0])
        state.pop("portable")
        state["identity"] = hashlib.sha256(raw.encode()).hexdigest()
        db.execute("UPDATE state SET value=?", (json.dumps(state),))
        db.commit()
    finally:
        db.close()
    assert not storage.preview_move(store, dest)["possible"]
    assert data.prepare([source], out, options)["count"] == 200
    assert storage.preview_move(store, dest)["possible"]


def test_pipeline_protects_upstream_result_and_report(library):
    from forge import pipeline

    store, path, dest = library
    pipeline.initialize(store)
    uid = path.parent.name
    job = _job(store, "download", "completed", {"output_id": uid})
    report_dir = store.directory("report", new_id())
    report_dir.mkdir()
    report = report_dir / "pipeline.html"
    report.write_text("summary")
    with store.connection() as db:
        db.execute("INSERT INTO pipelines VALUES(?,?,'active',1,2,?,?,NULL,?)", (
            new_id(), "Цепочка", dump({"paths": [str(path)]}),
            dump({"download": job, "report": report_dir.name}), str(report.relative_to(store.root))))
    assert not storage.preview_move(store, dest)["possible"]
    with store.connection() as db:
        db.execute("UPDATE pipelines SET status='paused'")
    for row in storage.inventory(store)["items"]:
        if row["path"] in (str(report_dir), str(path.parent)):
            assert "pipeline" in [rel["kind"] for rel in row["dependencies"]]
    _copy(store, dest)
    with Store(dest).connection() as db:
        plan, relative = db.execute("SELECT plan,report FROM pipelines").fetchone()
        assert json.loads(plan)["paths"][0] == str(dest / path.relative_to(store.root))
        assert (dest / relative).read_text() == "summary"


def test_no_links_or_broken_managed_paths(library):
    store, path, dest = library
    os.link(path, path.parent / "alias")
    assert not storage.preview_move(store, dest)["possible"]
    (path.parent / "alias").unlink()
    uid = new_id()
    model = store.directory("model", uid)
    model.mkdir()
    store.register("model", "Ссылка", model, {"source_path": str(path.parent / "missing.gguf")}, key=uid)
    assert not storage.preview_move(store, dest)["possible"]


def test_broken_work_db_rejected(library):
    store, path, dest = library
    uid = new_id()
    dataset = store.directory("dataset", uid)
    dataset.mkdir()
    (dataset / "documents.sqlite3").write_bytes(b"bad database")
    store.register("dataset", "Набор", dataset, {}, key=uid)
    with pytest.raises((sqlite3.DatabaseError, ValueError)):
        _copy(store, dest)
    assert not dest.exists() and (dataset / "documents.sqlite3").read_bytes() == b"bad database"
    assert not list(dest.parent.glob(".forge-copy-*"))
