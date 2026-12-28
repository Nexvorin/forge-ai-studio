import threading
import time

import pytest

from forge.library import current_home
from forge.service import Studio
from forge.store import Store
from test_cycle import await_end, dialogues


def wait_copy(studio):
    deadline = time.monotonic() + 20
    while time.monotonic() < deadline:
        if not studio.library.active:
            return studio.call("storage_status",{})
        studio.tick()
        time.sleep(.03)
    raise AssertionError("Долгая проверка копии")


def test_library_transfer_while_idle_restart_and_cleanup(tmp_path):
    root, session, dest = tmp_path/"lab", tmp_path/"control", tmp_path/"Перенос"
    lab = Studio(Store(root),session=session)
    lab.call("settings", {"tariff": 6.37})
    f = tmp_path/"учебник.jsonl"
    dialogues(f)
    task = lab.call("submit",dict(kind="prepare",name="Данные",params=dict(paths=[str(f)])))
    data = await_end(lab.store,task)["result"]
    limit = lab.call("storage_preview_move", {"destination":str(dest)})
    assert limit["possible"], limit["blocked"]
    args = dict(destination=str(dest), digest=limit["digest"], activate=True)
    with pytest.raises(ValueError):
        lab.call("storage_move",args)
    assert not dest.exists()
    lab.call("storage_move",args | dict(confirmed=True))
    result = wait_copy(lab)
    assert result["status"] == "completed" and result["activated"],result
    assert lab.store.root == dest and current_home(session,root)==dest
    assert lab.call("state",{})["root"] == str(dest)
    restarted = Studio(Store(current_home(session,root)),session=session,initial=root)
    assert restarted.store.settings()["tariff"]==6.37
    assert restarted.call("documents",dict(dataset=data["item_id"]))["total"]==data["count"]
    row = next(r for r in restarted.call("storage_inventory",{})["items"] if r["id"]==data["item_id"])
    plan = restarted.call("storage_preview", {"keys":[row["key"]]})
    assert plan["possible"] and plan["count"]>=2
    with pytest.raises(ValueError):
        restarted.call("storage_cleanup",dict(keys=plan["keys"],digest=plan["digest"]))
    restarted.call("storage_cleanup",dict(keys=plan["keys"],digest=plan["digest"],confirmed=True))
    assert not restarted.call("state",{})["items"]
    assert Studio(Store(root)).call("documents",dict(dataset=data["item_id"]))["total"]==data["count"]
    assert f.exists()


def test_exclusive_access_and_cancel(tmp_path,monkeypatch):
    from forge import storage
    from forge.data.common import checkpoint
    dest = tmp_path/"copy"
    lab = Studio(Store(tmp_path/"data"),session=tmp_path/"session")
    plan=lab.call("storage_preview_move",dict(destination=str(dest)))
    assert plan["possible"]
    ready = threading.Event()
    def block(*_, control, **kwargs):
        ready.set()
        assert lab.library.cancel.wait(10)
        checkpoint(control)
    monkeypatch.setattr(storage,"move_library",block)
    request=dict(destination=str(dest),digest=plan["digest"],confirmed=True,activate=False)
    lab.call("storage_move",request)
    assert ready.wait(10) and lab.busy()
    assert lab.call("state",{})["root"]==str(lab.store.root)
    for name,p in (("storage_move",request),("settings",dict(tariff=1)),("storage_cleanup",{})):
        with pytest.raises(ValueError):
            lab.call(name,p)
    lab.call("storage_cancel",{})
    assert wait_copy(lab)["status"] == "stopped"
    assert not dest.exists() and lab.call("settings",dict(tariff=2))["tariff"]==2
