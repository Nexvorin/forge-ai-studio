"""Worker entry point. Imports torch only for jobs that actually use a model."""
import hashlib
import os
import re
import shutil
import sys
import tempfile
import time
import traceback
from pathlib import Path

import psutil

from . import data, ml
from .data.common import Interrupted, checkpoint, metadata
from .monitor import Monitor
from .modules import BY_JOB, MODULE_JOBS
from .myai import read_external
from .paths import CACHE, PROJECT, identifier, local_path
from .planning import DATA, DISTILL, INFERENCE, TRAIN, card_for, check_resources, checkpoint_for, device_guard
from .progress import Progress
from .queue import finish
from .redaction import diagnostic_text
from .store import Store, dump, get, new_id

DATA_RESULTS = {
    "prepare": "dataset", "revise": "dataset", "train_tokenizer": "tokenizer",
    "import_tokenizer": "tokenizer", "export_tokenizer": "export", "export_dataset": "export",
    "build_index": "knowledge", "download": "download", "synthesize": "dataset",
}


def data_task(ctx):
    store, job = ctx.store, ctx.job
    kind, p = job["kind"], job["params"]
    key, options = p["output_id"], p.get("options", {})
    result_kind = DATA_RESULTS[kind]
    out = store.directory(result_kind, key)
    fn = getattr(data, "import_tokenizer" if kind == "export_tokenizer" else kind)
    if kind == "prepare":
        source = [local_path(path) for path in p["paths"]]
    elif kind == "import_tokenizer":
        source = local_path(p["path"])
    elif kind == "export_tokenizer":
        source = store.path_for(p["tokenizer"], "tokenizer")
    elif kind == "download":
        source = p["source"]
    else:
        source = store.path_for(p["dataset"], "dataset")
    if (out / "meta.json").is_file() and kind not in ("download", "export_dataset"):
        result = metadata(out)
    elif kind == "synthesize":
        from .local import configured_endpoint
        client = configured_endpoint(store, ctx.control)
        result = fn(source, out, options, client.complete, ctx.emit, ctx.control)
    elif kind in ("import_tokenizer", "export_tokenizer"):
        result = fn(source, out)
    else:
        result = fn(source, out, options, ctx.emit, ctx.control)
    meta = dict(result)
    if p.get("dataset"):
        meta["dataset_id"] = p["dataset"]
    if kind == "download":
        meta["source"] = {k: source.get(k) for k in ("name", "url", "license", "id", "provider")}
    if kind == "prepare":
        meta["inputs"] = p["paths"]
        if len(source) == 1 and source[0] in {PROJECT / "examples" / f"routes-{lang}.jsonl" for lang in ("ru", "en")}:
            meta["example"] = "parcels"
    store.register(result_kind, job["name"], out, meta, key=key, replace=True)
    return {**meta, "item_id": key, "path": str(out)}


def copy_snapshot(source, output):
    # MyAI replaces its published weights atomically. Let the publisher rename
    # its file even while this handle is copying the previous complete version.
    if os.name != "nt":
        shutil.copyfile(source, output)
        return
    import ctypes
    import msvcrt
    from ctypes import wintypes

    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    create = kernel.CreateFileW
    create.argtypes = (wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD, ctypes.c_void_p,
                       wintypes.DWORD, wintypes.DWORD, wintypes.HANDLE)
    create.restype = wintypes.HANDLE
    handle = create(str(source), 0x80000000, 7, None, 3, 0x08000000, None)
    if handle in (None, ctypes.c_void_p(-1).value):
        raise ctypes.WinError(ctypes.get_last_error())
    try:
        fd = msvcrt.open_osfhandle(handle, os.O_RDONLY | os.O_BINARY)
    except BaseException:
        kernel.CloseHandle(wintypes.HANDLE(handle))
        raise
    with os.fdopen(fd, "rb") as src, output.open("xb") as dst:
        shutil.copyfileobj(src, dst, 1 << 20)


def model_task(ctx):
    store, job = ctx.store, ctx.job
    p, kind = job["params"], job["kind"]
    key = p["output_id"]
    catalog = "export" if kind == "export_model" else "model"
    dest = store.directory(catalog, key)
    ctx.stage("Проверка модели")
    if dest.exists() and (dest / "manifest.json").exists():
        from .ml.checkpoints import verify_files
        verify_files(dest)
        result = ml.describe(dest) | {"verified": True}
    elif kind == "import_myai":
        source = local_path(p["path"])
        weights = local_path(source / "best.pt") if source.is_dir() else source
        encoder = local_path(weights.parent / "ru.model")
        if not weights.is_file() or weights.suffix.lower() != ".pt" or weights.stat().st_size > 300_000_000:
            raise ValueError("Для MyAI укажите best.pt или last.pt и соседний ru.model.")
        if not encoder.is_file() or encoder.stat().st_size > 64 << 20:
            raise ValueError("Не найден совместимый токенизатор MyAI.")
        with tempfile.TemporaryDirectory(dir=CACHE / "Temp") as folder:
            snap = Path(folder)
            copy_snapshot(weights, snap / "best.pt")
            copy_snapshot(encoder, snap / "ru.model")
            checkpoint(ctx.control)
            ctx.stage("Преобразование MyAI в Safetensors")
            result = ml.import_myai(snap, dest)
    elif kind == "import_adapter":
        cp = checkpoint_for(store, p["model"], p.get("checkpoint"))
        result = ml.attach_adapter(cp, local_path(p["path"]), dest, merge=p.get("merge", False))
    elif kind == "import_model":
        result = ml.import_model(local_path(p["path"]), dest)
    else:
        cp = checkpoint_for(store, p["model"], p.get("checkpoint"))
        result = ml.export_model(cp, dest, p.get("format", "forge"), p.get("precision", "fp32"),
                                 p.get("merge", False), emit=ctx.emit, control=ctx.control)
    if catalog == "model":
        tok_key = hashlib.sha256(("tokenizer:" + key).encode()).hexdigest()[:32]
        tok_dir = store.directory("tokenizer", tok_key)
        tok = metadata(tok_dir) if (tok_dir / "meta.json").is_file() else data.import_tokenizer(dest / "tokenizer", tok_dir)
        if tok["fingerprint"] != result["tokenizer_hash"]:
            raise ValueError("Контрольная сумма словаря не соответствует модели.")
        store.register("tokenizer", job["name"][:160] + " · словарь", tok_dir, tok, key=tok_key, replace=True)
        result = dict(result, tokenizer_id=tok_key, draft=False, sources=[])
    meta = {k: v for k, v in result.items() if k != "path"}
    store.register(catalog, job["name"], dest, meta, key=key, replace=True)
    return {**meta, "item_id": key, "path": str(dest)}


def packs(ctx):
    store, p = ctx.store, ctx.job["params"]
    tok = store.item(p["tokenizer"], "tokenizer")
    sources, stats = [], []
    combined = sum(s["weight"] for s in p["sources"])
    for source in p["sources"]:
        item = store.item(source["id"], "dataset")
        token_hash = tok["meta"]["fingerprint"]
        dataset_hash = item["meta"]["dataset_hash"]
        cache_key = hashlib.sha256(f"3:{dataset_hash}:{token_hash}".encode()).hexdigest()[:32]
        out = store.directory("pack", cache_key)
        checkpoint(ctx.control)
        if (out / "meta.json").is_file():
            info = metadata(out)
        else:
            info = data.tokenize(Path(item["path"]), Path(tok["path"]), out, {}, ctx.emit, ctx.control)
        if info["tokenizer_hash"] != token_hash or info["dataset_hash"] != dataset_hash:
            raise ValueError("Версия набора или словаря не совпадает с сохранёнными токенами.")
        sources.append({**source, "path": out})
        stats.append({**info, "id": source["id"], "probability": source["weight"] / combined})
    ctx.store.event(ctx.key, "packs", {"items": stats})
    return Path(tok["path"]), sources, stats


def training_task(ctx):
    p, store, job = ctx.job["params"], ctx.store, ctx.job
    training = job["kind"] == "train"
    ctx.run_dir.mkdir(exist_ok=True)
    ctx.stage("Подготовка данных")
    preparing = time.monotonic()
    tokenizer, sources, stats = packs(ctx)
    preparation_seconds = time.monotonic() - preparing
    config, train = p["config"], p["train"]
    ctx.stage("Проверка ресурсов")
    auto_batch = not training and train.get("auto_batch")
    plan = ml.estimate(config, {**train, "batch_size": 1} if auto_batch else train)
    ctx.checkpoint_size = plan["checkpoint_bytes"]
    hw = ctx.monitor.sample()
    device_guard(job["device"], hw, read_external(), store.settings(), pytorch=True)
    check_resources(store, plan, p["limits"], card_for(job["device"], hw), benchmark=not training)
    resume = base = None
    if training and job["attempt"] > 1 and ((ctx.run_dir / "last.json").exists()
            or (ctx.run_dir / "checkpoints").is_dir() and any((ctx.run_dir / "checkpoints").glob("step-*"))):
        resume = ml.resolve_checkpoint(ctx.run_dir)
        state = ml.describe(resume)
        ctx.warn(f"Возобновление с проверенной точки, шаг {state['step']}.")
        trim_uncommitted(ctx, state["step"])
    elif p.get("base"):
        base = checkpoint_for(store, p["base"], p.get("checkpoint"))
    ctx.stage("Загрузка движка")
    run = ml.train if training else ml.benchmark
    from .ml.storage import versions
    ctx.store.event(ctx.key, "environment", {"hardware": hw, "estimate": plan, "versions": versions(),
                                             "attempt": job["attempt"]})
    ctx.safety(time.monotonic(), final=True)
    args = [ctx.run_dir, config, train, sources, tokenizer, ctx.emit, ctx.control]
    options = {"base": base}
    if p.get("distill_id") and p.get("cache_job"):
        from .distill.targets import training_cache
        options["distillation"] = training_cache(store, p)
    result = run(*args, resume=resume, **options) if training else run(*args, limits=p["limits"], **options)
    ctx.safety(time.monotonic(), final=True)
    result.update(ctx.sensors, packs=stats, preparation_seconds=preparation_seconds)
    if training and result.get("checkpoint"):
        ctx.register_model(result["checkpoint"])
        result["item_id"] = p["output_id"]
    if ctx.last_metric:
        with store.connection() as db:
            db.execute("UPDATE jobs SET latest=? WHERE id=?",
                       (dump({**ctx.last_metric, **ctx.sensors}), ctx.key))
    return result


def trim_uncommitted(ctx, step):
    # Preserve crash diagnostics while keeping the resumed curves single-valued.
    with ctx.store.connection(write=True) as db:
        db.execute("""UPDATE events SET kind='discarded_'||kind
                      WHERE job=? AND kind IN ('metric','sample','checkpoint')
                      AND json_extract(payload,'$.step')>?""", (ctx.key, step))


def run_job(store, key, attempt):
    process = psutil.Process()
    with store.connection(write=True) as db:
        job = get(db, "jobs", key)
        if job["attempt"] != attempt or job["status"] != "running" or job["pid"] is not None:
            return
        db.execute("UPDATE jobs SET pid=?,birth=?,updated=? WHERE id=?",
                   (process.pid, process.create_time(), time.time(), key))
    try:
        ctx = Progress(store, job)
        if job["device"] != "cpu":
            device_guard(job["device"], Monitor().sample(), read_external(), store.settings())
        checkpoint(ctx.control)
        if job["kind"] in MODULE_JOBS:
            result = BY_JOB[job["kind"]].backend.run(ctx)
            result.update(ctx.sensors)
        elif job["kind"] in DATA:
            result = data_task(ctx)
        elif job["kind"] in TRAIN:
            if job["params"].get("distill_id"):
                from .distill.transfer import training_with_budget
                result = training_with_budget(ctx, training_task)
            else:
                result = training_task(ctx)
        elif job["kind"] in DISTILL:
            from .distill import run as distill_task
            result = distill_task(ctx)
        elif job["kind"] in INFERENCE:
            from .conversation import inference_task
            result = inference_task(ctx)
            if job["device"] != "cpu":
                ctx.safety(time.monotonic(), final=True)
                result.update(ctx.sensors)
        else:
            result = model_task(ctx)
        status = result.get("status", "completed") if job["kind"] in TRAIN | INFERENCE | DISTILL | MODULE_JOBS else "completed"
        if status not in ("paused", "stopped", "completed"):
            status = "completed"
        if ctx.pause_reason:
            result.update(reason=ctx.pause_reason, temperature_pause=ctx.temperature_pause)
        finish(store, job, status, result)
    except Interrupted as exc:
        reason = dict(reason=ctx.pause_reason, temperature_pause=ctx.temperature_pause) if ctx.pause_reason else {}
        finish(store, job, "paused" if exc.action == "pause" else "stopped", reason)
    except Exception as exc:
        error = safe_error(exc)
        try:
            diagnostic(store, job, exc, error)
        finally:
            finish(store, job, "failed", error=error)


def safe_error(exc):
    if isinstance(exc, MemoryError):
        return "Недостаточно оперативной памяти. Сократите размер задачи."
    if isinstance(exc, OSError):
        if exc.errno == 28 or getattr(exc, "winerror", None) == 112:
            return "Недостаточно места на диске. Освободите место и повторите."
        if isinstance(exc, PermissionError):
            return "Доступ к файлу запрещён. Проверьте разрешения и блокировки."
        if isinstance(exc, FileNotFoundError):
            return "Файл не найден. Проверьте путь и целостность хранилища."
    raw = str(exc)[:2048]
    if "out of memory" in raw.lower() or "OutOfMemory" in type(exc).__name__:
        return "Недостаточно памяти устройства. Уменьшите батч или длину контекста."
    if "CUDA error" in raw:
        return "Сбой CUDA. Проверьте занятость устройства и возобновите с исправной точки."
    if isinstance(exc, (ValueError, RuntimeError, OSError)) and re.search("[а-яА-ЯёЁ]", raw):
        return diagnostic_text(raw)
    return f"Операция не выполнена ({type(exc).__name__}). Проверьте данные и журнал диагностики."


def diagnostic(store, job, exc, error):
    path = store.directory("log", job["id"])
    path.mkdir(exist_ok=True)
    trace = [{"file": Path(frame.filename).name, "line": frame.lineno, "function": frame.name}
             for frame in traceback.extract_tb(exc.__traceback__)]
    record = {"time": time.time(), "kind": job["kind"], "error": type(exc).__name__, "trace": trace}
    with (path / (new_id() + ".json")).open("x", encoding="utf-8") as stream:
        stream.write(dump(record))


if __name__ == "__main__":
    run_job(Store(), identifier(sys.argv[1]), int(sys.argv[2]))
