"""Persistent defaults, read-only environment checks and measured device energy."""
import os
import platform
import sys
from datetime import date, timedelta
from importlib import metadata

from .local import local_url, model_name
from .ml.config import validate_device
from .paths import CACHE, PROJECT
from .planning import LIMITS, limits_for, number
from .store import DEFAULTS, log, set_setting, setting

UI_DEFAULTS = dict(theme="dark", splash=True, reduced=False, intro=True, compact=False, completed=[])


def interface(store, changes):
    """Keep window preferences separate from the training budget and running experiments."""
    if not isinstance(changes, dict) or changes.keys() - UI_DEFAULTS.keys():
        raise ValueError("Неизвестная настройка.")
    with store.connection(write=True) as db:
        values = UI_DEFAULTS | setting(db, "interface", {}) | changes
        values = validate_interface(values)
        set_setting(db, "interface", values)
        return values


def validate_interface(values):
    if not isinstance(values, dict) or values.keys() - UI_DEFAULTS.keys():
        raise ValueError("Неизвестная настройка.")
    values = UI_DEFAULTS | values
    if (values["theme"] not in ("light", "dark") or
            any(type(values[k]) is not bool for k in ("splash", "reduced", "intro", "compact"))):
        raise ValueError("Проверьте переключатели настроек.")
    completed = values["completed"]
    if not isinstance(completed, list) or len(completed) > 10 or any(
            type(item) is not int or not 1 <= item <= 10 for item in completed):
        raise ValueError("Неизвестный урок.")
    values["completed"] = sorted(set(completed))
    return values


def save(store, changes):
    if changes.keys() - DEFAULTS.keys():
        raise ValueError("Неизвестная настройка.")
    with store.connection(write=True) as db:
        pref = DEFAULTS | setting(db, "preferences", {}) | changes
        pref = validate_preferences(pref)
        set_setting(db, "preferences", pref)
        log(db, "Сохранены настройки лаборатории")
        return pref


def validate_preferences(pref):
    if not isinstance(pref, dict) or pref.keys() - DEFAULTS.keys():
        raise ValueError("Неизвестная настройка.")
    pref = DEFAULTS | pref
    pref.update(limits_for(DEFAULTS, {k: pref[k] for k in LIMITS}))
    for k in ("expert", "busy_guard"):
        if type(pref[k]) is not bool:
            raise ValueError("Проверьте переключатели настроек.")
    if pref["profile"] not in ("balanced", "max", "quiet", "eco", "custom"):
        raise ValueError("Выберите профиль ресурсов.")
    validate_device(pref["device"])
    if pref.get("tariff") is not None:
        number(pref["tariff"], 0, 100000, "Стоимость кВт·ч")
    number(pref["threads"], 1, min(128, os.cpu_count() or 1), "Число потоков", integer=True)
    number(pref["busy_threshold"], 1, 100, "Порог занятости GPU", integer=True)
    if pref["gpu_temp"] and pref["hysteresis"] >= pref["gpu_temp"]:
        raise ValueError("Гистерезис должен быть меньше температурного порога.")
    pref["endpoint"] = local_url(pref["endpoint"])
    if pref["local_model"] != "":
        pref["local_model"] = model_name(pref["local_model"])
    return pref


def diagnostic(store):
    versions = []
    for line in (PROJECT / "requirements.lock").read_text(encoding="utf-8-sig").splitlines():
        if "==" not in line:
            continue
        lib, target = line.split("==", 1)
        try:
            installed = metadata.version(lib)
        except metadata.PackageNotFoundError:
            installed = None
        if lib == "torch" and installed == target.replace("+cpu", "+cu132"):
            target = installed
        versions.append(dict(name=lib, installed=installed, required=target, ok=installed == target))
    with store.connection() as db:
        ok = db.execute("PRAGMA quick_check(1)").fetchone()[0] == "ok"
        schema = db.execute("PRAGMA user_version").fetchone()[0]
    return dict(python=sys.executable, version=platform.python_version(), cache=str(CACHE),
                system=platform.platform(), database=ok, schema=schema, versions=versions,
                isolated=bool(sys.flags.isolated) or sys.prefix != sys.base_prefix)


def energy(store, today=None):
    today = today or date.today()
    periods = []
    with store.connection() as db:
        for title, start in (("Сегодня", today), ("Эта неделя", today - timedelta(days=today.weekday())),
                             ("Этот месяц", today.replace(day=1))):
            total = db.execute("""SELECT count(DISTINCT job), sum(kwh), sum(seconds), max(incomplete),
                CASE WHEN count(cost)=count(*) THEN sum(cost) END
                FROM power_day WHERE day BETWEEN ? AND ?""", (start.isoformat(), today.isoformat())).fetchone()
            periods.append(dict(name=title, jobs=total[0], energy_kwh=total[1], seconds=total[2] or 0,
                                incomplete=bool(total[3]), cost=total[4]))
    return {"periods": periods}
