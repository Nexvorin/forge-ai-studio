"""Read-only telemetry. No CUDA context, no settings writes, no sensor imputation."""
import json
import math
import os
import platform
import re
import shutil
import threading
import time
from functools import cache
from importlib import metadata

import psutil
import pynvml as nv

from .store import dump


def read(fn, *args):
    try:
        return fn(*args)
    except (psutil.Error, OSError, ValueError, AttributeError, nv.NVMLError, NotImplementedError):
        return None


@cache
def cpu_name():
    if os.name == "nt":
        import winreg
        try:
            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as key:
                return winreg.QueryValueEx(key, "ProcessorNameString")[0].strip()
        except OSError:
            pass
    return platform.processor() or platform.machine()


@cache
def initialize_nvml():
    nv.nvmlInit()
    return nv.nvmlSystemGetDriverVersion()


def watts(value):
    return value / 1000 if value is not None else None


def memory_temperature(handle):
    fields = read(nv.nvmlDeviceGetFieldValues, handle, [nv.NVML_FI_DEV_MEMORY_TEMP])
    if not fields or fields[0].nvmlReturn != nv.NVML_SUCCESS:
        return None
    field = fields[0]
    if field.valueType == nv.NVML_VALUE_TYPE_UNSIGNED_INT:
        return field.value.uiVal
    if field.valueType == nv.NVML_VALUE_TYPE_SIGNED_INT:
        return field.value.siVal
    return None


def gpu_info(index, driver):
    h = nv.nvmlDeviceGetHandleByIndex(index)
    memory = read(nv.nvmlDeviceGetMemoryInfo, h)
    utilization = read(nv.nvmlDeviceGetUtilizationRates, h)
    processes = []
    compute = read(nv.nvmlDeviceGetComputeRunningProcesses, h)
    graphics = {p.pid for p in (read(nv.nvmlDeviceGetGraphicsRunningProcesses, h) or [])}
    for proc in compute or ():
        # WDDM also lists desktop windows as compute clients. Keep dedicated compute
        # processes and known hybrid ML runtimes; don't attribute desktop VRAM to a run.
        name = read(lambda: psutil.Process(proc.pid).name())
        if proc.pid in graphics and name and not name.lower().startswith(("python", "llama", "ollama", "vllm")):
            continue
        used = proc.usedGpuMemory
        processes.append(dict(pid=proc.pid, name=name or "Нет данных",
                              used=used if memory and used is not None and 0 <= used <= memory.total else None))
    flags = read(nv.nvmlDeviceGetCurrentClocksEventReasons, h)
    thermal = nv.nvmlClocksThrottleReasonHwThermalSlowdown | nv.nvmlClocksThrottleReasonSwThermalSlowdown
    threshold = read(nv.nvmlDeviceGetTemperatureThreshold, h, nv.NVML_TEMPERATURE_THRESHOLD_SLOWDOWN)
    temp = None
    if hasattr(nv, "nvmlDeviceGetTemperatureV"):
        temp = read(nv.nvmlDeviceGetTemperatureV, h, nv.NVML_TEMPERATURE_GPU)
    if temp is None:
        temp = read(nv.nvmlDeviceGetTemperature, h, nv.NVML_TEMPERATURE_GPU)
    capability = read(nv.nvmlDeviceGetCudaComputeCapability, h)
    return dict(index=index, name=nv.nvmlDeviceGetName(h), driver=driver,
                compute_capability=".".join(map(str, capability)) if capability else None,
                util=utilization.gpu if utilization else None,
                total=memory.total if memory else None, free=memory.free if memory else None,
                used=memory.used if memory else None, temp=temp,
                slowdown_temp=threshold, memory_temp=memory_temperature(h), hotspot=None,
                power=watts(read(nv.nvmlDeviceGetPowerUsage, h)),
                limit=watts(read(nv.nvmlDeviceGetPowerManagementLimit, h)),
                fan=read(nv.nvmlDeviceGetFanSpeed, h),
                clock=read(nv.nvmlDeviceGetClockInfo, h, nv.NVML_CLOCK_GRAPHICS),
                mem_clock=read(nv.nvmlDeviceGetClockInfo, h, nv.NVML_CLOCK_MEM),
                throttle=bool(flags & thermal) if flags is not None else None,
                processes=processes, processes_known=compute is not None)


def gpus():
    try:
        driver = initialize_nvml()
        count = nv.nvmlDeviceGetCount()
        rows = [info for i in range(count) if (info := read(gpu_info, i, driver))]
        if len(rows) != count:
            for row in rows:
                row["inventory_incomplete"] = True
        return rows
    except (nv.NVMLError, OSError, AttributeError):
        return []


_HIDDEN = "Для этого запуска CUDA отключена. Доступно обучение на CPU."
_MASKED = "Видеокарта скрыта для этого запуска CUDA."
_UNKNOWN_ORDER = "Не удалось однозначно определить порядок устройств CUDA. Доступно обучение на CPU."
_MIG = "Разделы MIG не поддерживаются. Выберите целую видеокарту или CPU."
_UUID = re.compile(r"GPU-[0-9a-fA-F]{8}(?:-[0-9a-fA-F]{4}){3}-[0-9a-fA-F]{12}")


def gpu_identity(index):
    """Ephemeral NVML identity. UUIDs and PCI addresses never enter snapshots."""
    handle = read(nv.nvmlDeviceGetHandleByIndex, index)
    if handle is None:
        return None, None, False
    uuid = read(nv.nvmlDeviceGetUUID, handle)
    bus = read(nv.nvmlDeviceGetPciInfo, handle)
    mig = read(nv.nvmlDeviceGetMigMode, handle) if hasattr(nv, "nvmlDeviceGetMigMode") else None
    if not isinstance(uuid, str) or not _UUID.fullmatch(uuid):
        uuid = None
    pci = (bus.domain, bus.bus, bus.device) if bus is not None else None
    return uuid, pci, bool(mig and mig[0])


def _visible(cards, mask, identities):
    """Workers use PCI_BUS_ID. A CUDA mask also changes logical device IDs."""
    if mask in ("", "-1"):
        return [], _HIDDEN
    if any(card.get("inventory_incomplete") for card in cards):
        return [], _UNKNOWN_ORDER
    if any(mig for _, _, mig in identities.values()) or mask and mask.startswith("MIG-"):
        return [], _MIG
    pci = {index: details[1] for index, details in identities.items()}
    if len(cards) > 1 and (None in pci.values() or len(set(pci.values())) != len(cards)):
        return [], _UNKNOWN_ORDER
    ordered = sorted(pci, key=pci.get)
    if mask is None:
        return ordered, None
    if len(mask) > 4096:
        return [], _UNKNOWN_ORDER
    result = []
    tokens = mask.split(",")
    by_uuid = tokens[0].startswith("GPU-")
    for token in tokens:
        if token == "-1":
            break
        if not by_uuid and re.fullmatch(r"0|[1-9][0-9]{0,2}", token):
            number = int(token)
            if number >= len(ordered):
                break
            physical = ordered[number]
        elif by_uuid and re.fullmatch(r"GPU-[0-9a-fA-F-]{1,36}", token):
            matches = [i for i, (uuid, _, _) in identities.items() if uuid and uuid.startswith(token)]
            if len(matches) != 1:
                return [], _UNKNOWN_ORDER
            physical = matches[0]
        else:
            return [], _UNKNOWN_ORDER
        if physical in result:
            return [], _UNKNOWN_ORDER
        result.append(physical)
    return result, _MASKED


def logical_cards(cards, mask):
    """Keep disabled cards available for monitoring, outside selectable ordinals."""
    inventory = {row["index"]: row for row in cards}
    identities = {index: gpu_identity(index) for index in inventory}
    visible, reason = _visible(cards, mask, identities)
    order = visible + [index for index in inventory if index not in visible]
    return [dict(inventory[physical], physical_index=physical, index=index,
                 cuda_index=index if index < len(visible) else None,
                 visibility_blocked=None if index < len(visible) else reason)
            for index, physical in enumerate(order)]


@cache
def cpu_build():
    try:
        return metadata.version("torch").endswith("+cpu")
    except metadata.PackageNotFoundError:
        return True


def gpu_block(gpu, external, settings, own_pids=()):
    if gpu is None:
        return "Нет доступа к датчикам выбранной видеокарты NVIDIA."
    if external and external["status"] == "running":
        return "Идёт внешнее обучение MyAI. Выберите CPU или дождитесь завершения."
    if gpu.get("visibility_blocked"):
        return gpu["visibility_blocked"]
    if not gpu["processes_known"]:
        return "Невозможно проверить занятость видеокарты."
    if any(p["pid"] not in own_pids for p in gpu["processes"]):
        return "На видеокарте уже работает вычислительный процесс."
    if settings.get("busy_guard", True) and (gpu["util"] is None or gpu["util"] >= settings.get("busy_threshold", 65)):
        return "Видеокарта занята или её загрузка неизвестна."
    if gpu["free"] is None or gpu["temp"] is None:
        return "Нет данных о свободной видеопамяти или температуре."
    ceiling = temperature_limit(gpu, settings)
    if gpu.get("throttle") or ceiling and gpu["temp"] >= ceiling:
        return "Температура видеокарты достигла порога. Дождитесь охлаждения."
    return None


def temperature_limit(gpu, limits):
    values = [v for v in (limits.get("gpu_temp"), gpu.get("slowdown_temp")) if v]
    return min(values) if values else None


def disks():
    result = []
    for part in read(psutil.disk_partitions) or []:
        if any(flag in part.opts for flag in ("cdrom", "remote", "removable")):
            continue
        space = read(shutil.disk_usage, part.mountpoint)
        if space:
            result.append(dict(path=part.mountpoint, total=space.total, used=space.used, free=space.free))
    return result


class Monitor:
    def __init__(self):
        self.peak = 0
        self.last_io = None
        self.last_tick = None
        self.current = None
        self.cores = psutil.cpu_count(logical=False)
        self.threads = psutil.cpu_count()
        self.last_clean = 0
        self.workers = {}
        self._cpu = threading.local()

    def cpu_utilization(self, now):
        """psutil's non-blocking system counters need two samples on the same thread."""
        baseline = getattr(self._cpu, "time", None)
        if baseline is not None and 0 <= now - baseline < .1:
            return self._cpu.util
        value = read(psutil.cpu_percent)
        if not isinstance(value, (int, float)) or not 0 <= value <= 100:
            self._cpu.time = self._cpu.util = None
            return None
        self._cpu.time = now
        self._cpu.util = value if baseline is not None and now > baseline else None
        return self._cpu.util

    def processes(self, leases):
        live, result = {}, []
        for pid, birth in leases:
            try:
                parent = psutil.Process(pid)
                if abs(parent.create_time() - birth) > .01:
                    continue
                for proc in (parent, *parent.children(recursive=True)):
                    key = proc.pid, proc.create_time()
                    if key in live:
                        continue
                    current = self.workers.get(key, proc)
                    live[key] = current
                    util = read(current.cpu_percent)
                    memory = read(current.memory_info)
                    result.append(dict(pid=proc.pid, name=read(current.name) or "Нет данных",
                        util=round(util / (self.threads or 1), 2) if key in self.workers and util is not None else None,
                        ram=memory.rss if memory else None))
            except psutil.Error:
                continue
        self.workers = live
        return result

    def sample(self, external=None, settings=None, own_pids=(), leases=()):
        now = time.monotonic()
        io = read(psutil.disk_io_counters)
        read_speed = write_speed = None
        if io and self.last_io and now > self.last_tick:
            interval = now - self.last_tick
            read_speed = max(0, io.read_bytes - self.last_io.read_bytes) / interval
            write_speed = max(0, io.write_bytes - self.last_io.write_bytes) / interval
        self.last_io, self.last_tick = io, now
        ram = psutil.virtual_memory()
        self.peak = max(self.peak, ram.total - ram.available)
        freq = read(psutil.cpu_freq)
        cards = logical_cards(gpus(), os.environ.get("CUDA_VISIBLE_DEVICES"))
        cpu_only = cpu_build()
        for card in cards:
            card["training_blocked"] = ("Встроенный PyTorch поддерживает только CPU. Для обучения на GPU подключите среду CUDA."
                                        if cpu_only else card["visibility_blocked"])
            card["blocked"] = gpu_block(card, external, settings or {}, own_pids)
        snapshot = dict(
            time=time.time(), gpus=cards, cpu_only=cpu_only,
            cpu=dict(name=cpu_name(), util=self.cpu_utilization(now), threads=self.threads, cores=self.cores,
                     mhz=freq.current if freq else None, temp=None, processes=self.processes(leases)),
            ram=dict(total=ram.total, used=ram.total - ram.available, free=ram.available, peak=self.peak),
            disks=disks(), read_bps=read_speed, write_bps=write_speed, written=io.write_bytes if io else None,
            gpu_blocked=cards[0]["blocked"] if cards else gpu_block(None, external, {}),
        )
        self.current = snapshot
        return snapshot

    def persist(self, store):
        sample = self.current
        with store.connection() as db:
            db.execute("INSERT OR REPLACE INTO sensors VALUES(?,?)", (sample["time"], dump(sample)))
            if sample["time"] - self.last_clean > 600:
                db.execute("DELETE FROM sensors WHERE time < ?", (sample["time"] - 86400,))
                self.last_clean = sample["time"]


def sensor_history(db, start, end=None, limit=600):
    end = time.time() if end is None else end
    limit = max(1, int(limit))
    width = max(1, math.ceil((end - start) / limit))
    # BETWEEN includes the right endpoint. Fold an exact last boundary into
    # the final bucket so that a full range still honors the caller's limit.
    rows = db.execute("""SELECT data FROM sensors WHERE time IN (
        SELECT max(time) FROM sensors WHERE time BETWEEN ? AND ?
        GROUP BY min(CAST((time - ?) / ? AS INTEGER),?)) ORDER BY time""", (start, end, start, width, limit-1))
    return [json.loads(r[0]) for r in rows]


class Power:
    """Trapezoid integral for one GPU. Never extrapolate across a pause or a sensor gap."""
    def __init__(self, kwh=None):
        self.kwh = kwh
        self.last = None
        self.incomplete = False

    def sample(self, seconds, power):
        if power is None or not math.isfinite(power) or power < 0:
            self.last = None
            self.incomplete = True
        else:
            if self.last:
                delta = seconds - self.last[0]
                if 0 < delta <= 10:
                    self.kwh = (self.kwh or 0) + delta * (power + self.last[1]) / 7_200_000
                elif delta > 10:
                    self.incomplete = True
            self.last = (seconds, power)
        return self.kwh
