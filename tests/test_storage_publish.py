"""Use only synthetic library roots and sibling folders owned by each test."""
import os
from pathlib import Path
from types import SimpleNamespace

import pytest

from forge import library, storage
from forge.locale import english, localized
from forge.migration import ArchivedStore
from forge.paths import FOLDERS, managed
from forge.store import Store, dump, new_id


@pytest.mark.skipif(os.name != "nt", reason="Windows drive and root-relative syntax")
def test_managed_rejects_anchors_even_on_its_own_volume(tmp_path):
    for path in (tmp_path.drive + "datasets", str(tmp_path / "datasets")[2:]):
        with pytest.raises(ValueError) as error:
            managed(tmp_path, path)
        assert english(str(error.value)) == "The item is outside the library."
    assert managed(tmp_path, Path("datasets") / "new") == tmp_path / "datasets" / "new"


def test_all_registered_kinds_and_legacy_model_locations(tmp_path):
    store = Store(tmp_path / "library").initialize()
    # Older training runs use a job id for the folder and a different id for the item.
    cases = [(kind, kind) for kind in FOLDERS]
    cases += [(kind, "run") for kind in ("model", "vision_model", "imaging_model")]
    for kind, location in cases:
        folder = store.directory(location, new_id())
        folder.mkdir()
        key = store.register(kind, kind, folder, {})
        assert store.path_for(key, kind) == folder
        store.register(kind, kind, folder, {"revision": 2}, key=key, replace=True)
        assert store.item(key)["meta"] == {"revision": 2}
    _, counts, _ = ArchivedStore(store.root).snapshot()
    assert counts["objects"] == len(cases)


def test_disallowed_catalog_paths_fail_before_registration_and_on_read(tmp_path):
    store = Store(tmp_path / "library").initialize()
    valid = store.directory("dataset", new_id())
    valid.mkdir()
    key = store.register("dataset", "sample", valid, {})
    wrong = store.directory("run", new_id())
    for folder in (wrong, valid / new_id(), valid.parent / "notes", valid.parent,
                   store.root, tmp_path / "outside", store.root / "models" / new_id()):
        with pytest.raises(ValueError):
            store.register("dataset", "sample", folder, {})
    assert len(storage.inventory(store)["items"]) == 1
    with store.connection(write=True) as db:
        db.execute("UPDATE items SET path=? WHERE id=?", (str(wrong.relative_to(store.root)), key))
    for read in (lambda: store.item(key), lambda: storage.inventory(store),
                 lambda: ArchivedStore(store.root).snapshot()):
        with pytest.raises(ValueError) as error:
            read()
        assert english(str(error.value)) == "The library entry has an invalid path."


@pytest.mark.parametrize("existing", [False, True])
def test_profile_switch_failure_preserves_earlier_selection(tmp_path, monkeypatch, existing):
    before = Store(tmp_path / "current").initialize()
    after = Store(tmp_path / "copy").initialize()
    session = tmp_path / "session"
    session.mkdir()
    profile = session / "library.json"
    original = dump(dict(initial=str(before.root), root=str(before.root))).encode()
    if existing:
        profile.write_bytes(original)
    dispatcher = object()
    studio = SimpleNamespace(store=before, dispatcher=dispatcher, library=library.Library(before, session))
    replace = Path.replace

    def blocked(source, target):
        if target == profile:
            raise PermissionError("test lock")
        return replace(source, target)

    monkeypatch.setattr(Path, "replace", blocked)
    with pytest.raises(PermissionError):
        library.switch(studio, session, after.root)
    assert studio.store is before and studio.dispatcher is dispatcher
    assert list(session.iterdir()) == ([profile] if existing else [])
    if existing:
        assert profile.read_bytes() == original
    assert library.current_home(session, before.root) == before.root


@pytest.mark.parametrize("late", [False, True])
@pytest.mark.parametrize("kind", ["file", "empty", "nonempty"])
def test_temporary_export_never_takes_an_occupied_destination(tmp_path, kind, late):
    from forge.ml.storage import staged

    dest = tmp_path / "export"

    def occupy():
        if kind == "file":
            dest.write_bytes(b"keep")
        else:
            dest.mkdir()
            if kind == "nonempty":
                (dest / "keep").write_bytes(b"keep")
        return dest.stat().st_ino

    if not late:
        inode = occupy()
    with pytest.raises(ValueError) as error:
        with staged(dest, 1) as stage:
            assert late
            (stage / "result").write_bytes(b"result")
            inode = occupy()
    assert english(str(error.value)) == "The copy was not saved. Choose a new destination folder."
    assert dest.stat().st_ino == inode
    if kind == "empty":
        assert not list(dest.iterdir())
    else:
        assert (dest if kind == "file" else dest / "keep").read_bytes() == b"keep"
    assert list(tmp_path.iterdir()) == [dest]


def test_failed_export_never_publishes_partial_files(tmp_path):
    from forge.ml.storage import staged

    dest = tmp_path / "export"
    with pytest.raises(RuntimeError):
        with staged(dest, 1) as stage:
            (stage / "result").write_bytes(b"incomplete")
            raise RuntimeError("interrupted")
    assert not list(tmp_path.iterdir())
    with staged(dest, 1) as stage:
        assert not dest.exists()
        (stage / "result").write_bytes(b"complete")
    assert (dest / "result").read_bytes() == b"complete"
    assert list(tmp_path.iterdir()) == [dest]


def test_localized_cleanup_preserves_the_exact_display_name_and_consent_digest(tmp_path):
    store = Store(tmp_path / "library").initialize()
    folder = store.directory("run", new_id())
    folder.mkdir()
    name = "Мой пример · v3"
    key = store.register("model", name, folder, {})
    plan = storage.preview_cleanup(store, ["item:" + key])
    assert plan["possible"] and "ручные сохранения" in plan["consequences"][0]
    shown = localized(plan, "storage_preview")
    assert shown["digest"] == plan["digest"]
    assert shown["consequences"] == [
        "This will delete the model and all its checkpoints, including manual saves. · " + name
    ]
    assert folder.is_dir()


def test_localized_checkpoint_and_tensor_errors(tmp_path):
    import torch
    from forge.ml.checkpoints import read_json
    from forge.ml.storage import _require_finite

    with pytest.raises(ValueError) as error:
        read_json(tmp_path / "manifest.json")
    assert english(str(error.value)) == "The file is missing, empty or too large. · manifest.json"
    with pytest.raises(ValueError) as error:
        _require_finite({"embed.weight": torch.tensor([float("inf")])})
    assert english(str(error.value)) == "The weights contain NaN or Inf · embed.weight"
