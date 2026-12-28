"""Cooperative worker signals, metric persistence and hardware limits."""
import os
import shutil
import time
from collections import deque
from pathlib import Path

import psutil

from . import ml
from .monitor import Monitor, Power, temperature_limit
from .modules import MODULE_TRAIN
from .redaction import diagnostic_text
from .planning import DISTILL, GB, TRAIN, card_for
from .store import dump, new_id


class Progress:
    def __init__(self, store, job):
        self.store, self.job = store, job
        self.key = job["id"]
        self.limits = job["params"].get("limits") or store.settings()
        self.tariff = job["params"].get("tariff")
        self.monitor = Monitor() if job["kind"] in TRAIN | DISTILL | MODULE_TRAIN or job["device"] != "cpu" else None
        self.last_update = self.last_poll = self.last_sensors = 0.0
        self.last_stage = None
        self.last_metric = {}
        self.sensors = {}
        self.power = Power(job["latest"].get("energy_kwh"))
        self.temperature_pause = False
        self.memory_history = deque(maxlen=31)
        if job["device"] != "cpu":
            with store.connection() as db:
                previous = db.execute("SELECT sum(kwh),max(incomplete) FROM power_day WHERE job=?", (self.key,)).fetchone()
            if previous[0] is not None:
                self.power.kwh = previous[0]
            self.power.incomplete = bool(previous[1])
        self.pause_reason = None
        self.over_since = {}
        self.run_dir = store.directory("run", job["id"])
        self.update_interval = 0.12
        self.pid = psutil.Process(os.getpid())

    def warn(self, message):
        self.store.event(self.key, "warning", {"message": message})

    def record_power(self, now, watts):
        before, last = self.power.kwh or 0, self.power.last
        self.power.sample(now, watts)
        dt = now - last[0] if last and self.power.last else 0
        measured = 0 < dt <= 10
        if not measured and not self.power.incomplete:
            return
        increment = self.power.kwh - before if measured else None
        stamp = time.time()
        # Split at local midnight so a week/month boundary never moves a whole run to the next period.
        local = time.localtime(stamp)
        midnight = time.mktime((*local[:3], 0, 0, 0, 0, 0, -1))
        parts = [(stamp, dt if measured else 0, increment)]
        if measured and stamp - dt < midnight:
            first = dt - (stamp - midnight)
            midpoint = last[1] + (watts - last[1]) * first / dt
            kwh = (last[1] + midpoint) * first / 7_200_000
            parts = [(stamp-dt, first, kwh), (stamp, dt-first, increment-kwh)]
        with self.store.connection(write=True) as db:
            for instant, duration, value in parts:
                price = None if value is None or self.tariff is None else self.tariff * value
                db.execute("""INSERT INTO power_day VALUES(?,?,?,?,?,?) ON CONFLICT(day,job) DO UPDATE SET
                    kwh=CASE WHEN excluded.kwh IS NULL THEN kwh ELSE COALESCE(kwh,0)+excluded.kwh END,
                    seconds=seconds+excluded.seconds,
                    cost=CASE WHEN excluded.cost IS NULL THEN cost ELSE COALESCE(cost,0)+excluded.cost END,
                    incomplete=max(incomplete,excluded.incomplete)""",
                    (time.strftime("%Y-%m-%d", time.localtime(instant)), self.key, value, duration, price,
                     int(self.power.incomplete)))

    def watch_memory(self, now, used):
        if self.memory_history and now - self.memory_history[-1][0] < 10:
            return
        self.memory_history.append((now, used))
        if len(self.memory_history) < self.memory_history.maxlen:
            return
        values = [v for _, v in self.memory_history]
        if values[-1] - values[0] >= 512 << 20 and sum(b > a for a, b in zip(values, values[1:])) >= 27:
            self.warn("Память процесса растёт не менее пяти минут. Проверьте кэш и возможную утечку.")
            self.memory_history.clear()

    def process_ram(self):
        memory = self.pid.memory_info().rss
        for child in self.pid.children(recursive=True):
            try:
                memory += child.memory_info().rss
            except psutil.Error:
                pass
        return memory

    def safety(self, now, *, final=False):
        if not self.monitor or (not final and now - self.last_sensors < 1):
            return
        self.last_sensors = now
        info = self.monitor.sample()
        gpu = card_for(self.job["device"], info)
        watts = gpu["power"] if gpu else None
        if self.job["device"] != "cpu":
            self.record_power(now, watts)
        energy = self.power.kwh
        memory = self.process_ram()
        self.sensors = {
            "ram_used": info["ram"]["used"], "process_ram": memory, "cpu_util": info["cpu"].get("util"),
            "temperature": gpu["temp"] if gpu else None, "gpu_util": gpu["util"] if gpu else None,
            "vram_used": gpu["used"] if gpu else None, "power": watts,
            "energy_kwh": energy, "energy_incomplete": self.power.incomplete,
            "cost": energy * self.tariff if energy is not None and self.tariff is not None else None,
        }
        if final or self.pause_reason:
            return
        self.watch_memory(now, memory)
        space = shutil.disk_usage(self.store.root).free
        limits = self.limits
        floor = limits["disk_gb"] * GB
        # Allow one more atomic save before the disk reaches the configured reserve.
        checkpoint = getattr(self, "checkpoint_size", 0)
        if space < floor + checkpoint:
            self.pause_reason = "Недостаточно места для продолжения с сохранением резерва на диске."
        elif limits["energy_kwh"] and energy is not None and energy >= limits["energy_kwh"]:
            self.pause_reason = "Достигнут предел расхода энергии видеокарты."
        elif info["ram"]["free"] < 256 << 20:
            self.pause_reason = "Критически мало свободной оперативной памяти."
        if self.job["device"] != "cpu":
            missing = not gpu or gpu["temp"] is None or gpu["used"] is None or (
                limits["energy_kwh"] and watts is None)
            self.threshold("sensor", missing, now, "Связь с датчиками видеокарты потеряна.")
            if gpu:
                bound = temperature_limit(gpu, limits)
                hot = gpu["temp"] is not None and bound and gpu["temp"] >= bound
                if hot and "heat" not in self.over_since:
                    self.warn("Температура видеокарты достигла порога. При перегреве в течение 5 с задача приостановится.")
                self.threshold("heat", hot, now, "Температура видеокарты удерживается выше порога.")
                if hot and self.pause_reason:
                    self.temperature_pause = True
                cap = limits["vram_gb"]
                if cap:
                    if self.job["kind"] in TRAIN | MODULE_TRAIN:
                        import torch
                        usage = torch.cuda.memory_allocated(self.job["device"])
                    else:
                        usage = gpu["used"] or 0
                    self.threshold("vram", usage > cap * GB, now, "Превышен предел видеопамяти.")
        self.threshold("ram", limits["ram_gb"] and memory > limits["ram_gb"] * GB, now,
                       "Превышен предел оперативной памяти процесса.")
        if self.pause_reason:
            self.warn(self.pause_reason)

    def threshold(self, key, signal, now, reason):
        if not signal:
            self.over_since.pop(key, None)
        elif not self.pause_reason and now - self.over_since.setdefault(key, now) >= 5:
            self.pause_reason = reason

    def control(self):
        now = time.monotonic()
        if now - self.last_poll < 0.08:
            return "pause" if self.pause_reason else "run"
        self.last_poll = now
        self.safety(now)
        with self.store.connection() as db:
            current = db.execute("SELECT status,command,attempt FROM jobs WHERE id=?", (self.key,)).fetchone()
            if not current or current["status"] != "running" or current["attempt"] != self.job["attempt"]:
                return "stop"
            action = current["command"]
            if action == "save":
                db.execute("UPDATE jobs SET command='run' WHERE id=? AND command='save'", (self.key,))
            if now - self.last_update > 5:
                db.execute("UPDATE jobs SET updated=? WHERE id=?", (time.time(), self.key))
                self.last_update = now
        if action == "stop":
            return "stop"
        return "pause" if self.pause_reason else action

    def register_model(self, checkpoint):
        meta = ml.describe(checkpoint)
        params = self.job["params"]
        meta.update(job_id=self.key, tokenizer_id=params["tokenizer"], sources=params["sources"],
                    draft=False, base=params.get("base"), distill_id=params.get("distill_id"))
        self.store.register("model", self.job["name"], self.run_dir, meta,
                            key=params["output_id"], replace=True)

    def emit(self, event):
        kind = event.get("type")
        now = time.monotonic()
        stage = diagnostic_text(event.get("stage", "Обработка"))
        progress = None
        payload = dict(event, time=time.time())
        if "stage" in payload:
            payload["stage"] = stage
        if kind == "warning" and "message" in payload:
            payload["message"] = diagnostic_text(payload["message"])
        persist = kind in ("metric", "sample", "checkpoint", "warning")
        if kind == "metric":
            stage = "Обучение"
            progress = event["step"] / max(1, event["steps"])
            payload.update(self.sensors)
            self.last_metric = payload
        elif kind == "checkpoint" and self.job["kind"] == "train":
            self.register_model(Path(event["path"]))
        elif kind == "sample":
            payload["id"] = new_id()
        elif kind == "token":
            stage = "Генерация"
            limit = self.job["params"].get("options", {}).get("max_tokens", 64)
            progress = min(1, event.get("output_tokens", 0) / max(1, limit))
        elif event.get("total"):
            progress = min(1, max(0, event["done"] / event["total"]))
        update = kind not in ("checkpoint", "sample", "warning") and (
            now - self.last_update >= self.update_interval or self.last_stage != stage
            or progress == 1
        )
        if not (persist or update):
            return
        with self.store.connection(write=True) as db:
            if persist:
                db.execute("INSERT INTO events(job,kind,time,payload) VALUES(?,?,?,?)",
                           (self.key, kind, payload["time"], dump(payload)))
            if update:
                db.execute("""UPDATE jobs SET stage=?, progress=?, latest=?, updated=?
                              WHERE id=? AND attempt=? AND status='running'""",
                           (stage, progress, dump(payload), payload["time"], self.key, self.job["attempt"]))
                self.last_update, self.last_stage = now, stage

    def stage(self, label):
        self.emit({"stage": label})
