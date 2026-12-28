"""Read the original MyAI log without importing, controlling or executing its project."""
import datetime as dt
import math
import re
import time
from pathlib import Path

from .paths import MYAI, MYAI_LOG

START = re.compile(r"start (\d{4}-\d{2}-\d{2}) (\d{2}:\d{2}:\d{2}) step (\d+) batch (\d+) budget_s (\d+)")
METRIC = re.compile(
    r"(\d\d:\d\d:\d\d) step=(\d+) tokens=(\d+) loss=([\d.eE+-]+) grad=([\d.eE+-]+) "
    r"lr=([\d.eE+-]+) tps=([\d.]+) stage=(base|chat) left=(\d+)s"
)
CHECK = re.compile(r"validation step=(\d+) wiki=([\d.]+) chat=([\d.]+)")


def parse_log(lines):
    history = []
    date = previous = budget = batch = None
    status = "unknown"
    for line in lines:
        if match := START.match(line):
            date = dt.date.fromisoformat(match[1])
            batch, budget = int(match[4]), int(match[5])
            previous = None
            status = "unknown"
        elif match := METRIC.match(line):
            at, step, tokens, loss, grad, lr, tps, stage, left = match.groups()
            timestamp = None
            if date:
                if previous and at < previous:
                    date += dt.timedelta(days=1)
                previous = at
                timestamp = dt.datetime.combine(date, dt.time.fromisoformat(at)).timestamp()
            speed = float(tps)
            eta = int(left)
            elapsed = max(0, budget - eta) if budget else None
            value = float(loss)
            entry = dict(type="metric", time=timestamp, step=int(step), tokens=int(tokens),
                         loss=value, grad_norm=float(grad), lr=float(lr), tps=speed,
                         stage=stage, eta=eta, elapsed=elapsed, batch_size=batch,
                         step_ms=1000 * int(tokens) / int(step) / speed if speed and int(step) else None,
                         progress=elapsed / budget if budget else None, val_loss=None,
                         perplexity=math.exp(value) if value < 700 else None)
            if all(math.isfinite(x) for x in entry.values() if isinstance(x, float)):
                history.append(entry)
        elif match := CHECK.match(line):
            if history and history[-1]["step"] == int(match[1]):
                wiki, chat = float(match[2]), float(match[3])
                if math.isfinite(wiki) and math.isfinite(chat):
                    history[-1].update(wiki=wiki, chat=chat, val_loss=chat)
        elif line.startswith("Finished ") or line.startswith("Training already complete"):
            status = "completed"
        elif line.startswith("Paused "):
            status = "paused"
    return history, status


def read_external(log_path=MYAI_LOG, model_path=MYAI, *, limit=300):
    log_path, model_path = Path(log_path), Path(model_path)
    available = (model_path / "best.pt").is_file() and (model_path / "ru.model").is_file()
    history, status = [], "unknown"
    if not log_path.is_file() and not available:
        return None
    try:
        with log_path.open("rb") as stream:
            # Bound the read even if an unrelated file replaces the known log.
            data = stream.read(4 * 1024 * 1024)
        if data.startswith((b"\xff\xfe", b"\xfe\xff")):
            data = data.decode("utf-16", "replace")
        else:
            data = data.decode("utf-8-sig", "replace")
        history, status = parse_log(data.splitlines())
    except (OSError, ValueError, OverflowError):
        pass
    latest = history[-1] if history else {}
    updated = latest.get("time")
    if status == "unknown" and updated and -30 < time.time() - updated < 120:
        status = "running"
    return dict(name="MyAI", available=available, path=str(model_path), log_path=str(log_path),
                status=status, updated=updated, history=history[-limit:], latest=latest,
                progress=latest.get("progress"), parameters=69827840, vocab_size=16384, context=512)
