"""Bounded chart queries and full, local experiment exports."""
import csv
import html
import json
import time
from pathlib import Path

from . import ml
from .locale import english
from .monitor import sensor_history
from .modules import MODULE_TRAIN
from .redaction import diagnostic_text
from .myai import read_external
from .planning import number
from .store import get, new_id


def event_rows(db, key, kind):
    return (json.loads(r[0]) for r in db.execute(
        "SELECT payload FROM events WHERE job=? AND kind=? ORDER BY seq", (key, kind)))


def reduced(series, limit):
    if len(series) <= limit:
        return series
    def spread(positions, n):
        if n < 1:
            return []
        if n == 1:
            return [positions[-1]]
        return [positions[round(i * (len(positions)-1)/(n-1))] for i in range(n)]

    selected = {0, len(series)-1}
    validation = [i for i, item in enumerate(series) if i not in selected and item.get("val_loss") is not None]
    selected.update(spread(validation, min(len(validation), limit - 2)))
    selected.update(spread([i for i in range(len(series)) if i not in selected], limit - len(selected)))
    return [series[i] for i in sorted(selected)]


def history(store, key, limit=1200):
    limit = number(limit, 2, 10000, "Число точек", integer=True)
    result = {"metrics": [], "samples": [], "checkpoints": [], "warnings": [], "hardware": []}
    if key == "myai":
        ext = read_external(limit=100_000)
        if ext:
            result["metrics"] = reduced(ext["history"], limit)
            if ext["history"] and ext["history"][0].get("time"):
                with store.connection() as db:
                    result["hardware"] = sensor_history(db, ext["history"][0]["time"], ext["updated"])
        return result
    with store.connection() as db:
        job = get(db, "jobs", key)
        count = db.execute("SELECT count(*) FROM events WHERE job=? AND kind='metric'", (key,)).fetchone()[0]
        if count <= limit:
            result["metrics"] = list(event_rows(db, key, "metric"))
        else:
            # Sample validation separately. A fixed stride can miss every periodic measurement.
            rows = db.execute("""WITH ordered AS (
              SELECT seq,row_number() OVER (ORDER BY seq) AS n FROM events WHERE job=? AND kind='metric'
            ), checked AS (
              SELECT seq,row_number() OVER (ORDER BY seq) AS n, count(*) OVER () AS total
              FROM events WHERE job=? AND kind='metric' AND json_extract(payload,'$.val_loss') IS NOT NULL
            ) SELECT payload FROM events WHERE seq IN (
              SELECT seq FROM ordered WHERE (n-1)*?/? != n*?/? OR n=1 OR n=?
              UNION SELECT seq FROM checked WHERE (n-1)*?/total != n*?/total OR n=1 OR n=total
            ) ORDER BY seq""", (key, key, limit, count, limit, count, count, limit, limit))
            result["metrics"] = reduced([json.loads(r[0]) for r in rows], limit)
        result["metric_count"] = count
        if job["kind"] in MODULE_TRAIN:
            result["checkpoints"] = list(event_rows(db, key, "checkpoint"))[-500:]
        samples = db.execute("""SELECT e.payload,r.score FROM events e LEFT JOIN ratings r
                                ON r.id=json_extract(e.payload,'$.id') WHERE job=? AND kind='sample'
                                ORDER BY e.seq DESC LIMIT ?""", (key, 8 if job["kind"] in MODULE_TRAIN else 3000))
        result["samples"] = list(reversed([{**json.loads(r[0]), "score": r[1]} for r in samples]))
        result["warnings"] = [diagnostic_text(x["message"]) for x in event_rows(db, key, "warning")]
        if job["started"]:
            result["hardware"] = sensor_history(db, job["started"], job["ended"], limit=min(limit, 400))
        for event in ("packs", "environment"):
            last = db.execute("SELECT payload FROM events WHERE job=? AND kind=? ORDER BY seq DESC LIMIT 1",
                              (key, event)).fetchone()
            if last:
                result[event] = json.loads(last[0])
    if job["kind"] == "train":
        result["checkpoints"] = ml.list_checkpoints(store.directory("run", key))
    return result


def html_summary(job, series, lang=None):
    en = lang == "en"
    esc = lambda s: html.escape(str(s), quote=True)
    metrics = series["metrics"]
    latest = metrics[-1] if metrics else job.get("result", {})
    result = job.get("result", {})
    cells = [
        ("Состояние", job["stage"]), ("Устройство", job["device"]), ("Число измерений", series.get("metric_count", len(metrics))),
        ("Шаг", latest.get("step")), ("Позиций", latest.get("tokens")), ("Обучение · loss", latest.get("loss")),
        ("Проверка · loss", next((x["val_loss"] for x in reversed(metrics) if x.get("val_loss") is not None), None)),
        ("Токенов в секунду", latest.get("tps")), ("Пройдено секунд", result.get("elapsed", latest.get("elapsed"))),
        ("Пиковая VRAM, байт", result.get("peak_vram_bytes", latest.get("peak_vram_bytes"))),
        ("Энергия GPU, кВт·ч", result.get("energy_kwh", latest.get("energy_kwh"))),
        ("Стоимость, ₽", result.get("cost", latest.get("cost"))),
    ]
    if en:
        labels = ["Status", "Device", "Measurements", "Step", "Positions", "Training loss", "Validation loss",
                  "Tokens per second", "Elapsed seconds", "Peak VRAM, bytes", "GPU energy, kWh", "Cost, RUB"]
        cells = [(label, english(value)) for label, (_, value) in zip(labels, cells, strict=True)]
    missing = "No data" if en else "Нет данных"
    rows = "".join(f"<tr><th>{esc(k)}</th><td>{esc(v) if v is not None else missing}</td></tr>" for k,v in cells)
    samples = "".join(f"<p><b>{'Step' if en else 'Шаг'} {esc(s.get('step'))} · {esc(s.get('prompt'))}</b></p>"
                      f"<pre>{esc(s.get('text'))}</pre>" for s in series["samples"])
    settings = esc(json.dumps(job["params"], ensure_ascii=False, indent=2))
    return f"""<!doctype html><html lang="{'en' if en else 'ru'}"><meta charset="utf-8">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'">
<title>Forge AI Studio · {esc(job['name'])}</title><style>
body{{font:16px/1.5 'Segoe UI',sans-serif;max-width:900px;margin:40px auto;padding:0 24px;color:#182334}}
th,td{{text-align:left;padding:6px 12px;border-bottom:1px solid #ccd6e0}}table{{width:100%;border-collapse:collapse}}
pre{{white-space:pre-wrap;overflow-wrap:anywhere;background:#f0f4f8;padding:16px}}h1{{overflow-wrap:anywhere}}
</style><body><strong>Forge AI Studio · {'Experiment report' if en else 'Отчёт об эксперименте'}</strong><h1>{esc(job['name'])}</h1>
<table>{rows}</table><p>{'Next-token loss does not measure factual accuracy. Energy covers GPU readings only, excluding gaps.' if en else 'Ошибка предсказания следующего токена не измеряет фактическую точность ответов. Энергия относится только к видеокарте. Данные датчика за паузы не экстраполируются.'}</p>
{(('<h2>Sample responses</h2>' if en else '<h2>Контрольные ответы</h2>') + samples) if samples else ''}
<h2>{'Settings' if en else 'Параметры'}</h2><pre>{settings}</pre></body></html>"""


def report(store, key, fmt, lang=None):
    if fmt not in ("json", "csv", "html"):
        raise ValueError("Выберите формат JSON, CSV или HTML.")
    job = store.job(key) if key != "myai" else dict(name="MyAI", stage="Внешний запуск", device="CUDA", params={})
    out = store.directory("report", new_id())
    out.mkdir()
    path = out / ("report." + fmt)
    series = history(store, key, 10000)
    if fmt == "html":
        path.write_text(html_summary(job, series, lang), encoding="utf-8")
    elif fmt == "csv":
        columns = ("time", "step", "steps", "tokens", "epoch", "loss", "val_loss", "perplexity", "val_perplexity",
                   "lr", "grad_norm", "tps", "step_ms", "elapsed", "eta", "peak_vram_bytes", "vram_used",
                   "temperature", "power", "gpu_util", "ram_used", "process_ram", "energy_kwh", "cost", "wiki", "chat",
                   "cpu_util", "images_per_second", "accuracy", "precision", "recall", "f1", "map50", "iou")
        with path.open("x", encoding="utf-8-sig", newline="") as file, store.connection() as db:
            writer = csv.DictWriter(file, columns, extrasaction="ignore")
            writer.writeheader()
            rows = series["metrics"] if key == "myai" else event_rows(db, key, "metric")
            writer.writerows(rows)
    else:
        with path.open("x", encoding="utf-8") as file:
            json.dump({"job": job, **series}, file, ensure_ascii=False, indent=2, allow_nan=False)
    return {"path": str(path)}
