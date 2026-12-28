"""Persist request reservations before starting a model. A crash cannot reset the allowance."""
import shutil
import time

from ..data.common import Interrupted, checkpoint
from ..planning import GB
from .teachers import ask


def totals(store, key):
    with store.connection() as db:
        raw = db.execute("""SELECT COALESCE(sum(seconds),0) seconds, COALESCE(sum(tokens),0) tokens,
                 COALESCE(sum(reserved),0) reserved, sum(energy) energy_kwh, COALESCE(sum(bytes),0) bytes,
                 COALESCE(sum(requests),0) requests FROM usage WHERE study=?""", (key,)).fetchone()
    return dict(raw)


class BudgetReached(ValueError):
    pass


class Meter:
    def __init__(self, ctx, study):
        self.ctx = ctx
        self.study = study["id"]
        self.limit = study["params"]["budget"]
        self.past = totals(ctx.store, self.study)
        self.start = time.monotonic()
        self.tokens = self.reserved = self.bytes = self.requests = 0
        self.start_energy = ctx.power.kwh or 0
        self.last_sync = 0
        self.save()

    def elapsed(self):
        return time.monotonic() - self.start

    def remaining(self, key):
        if key == "tokens":
            return self.limit[key] - self.past[key] - self.past["reserved"] - self.tokens - self.reserved
        if key == "seconds":
            return self.limit[key] - self.past[key] - self.elapsed()
        if key == "disk_gb":
            return self.limit[key] * GB - self.past["bytes"] - self.bytes
        if key == "energy_kwh" and self.limit[key]:
            return self.limit[key] - (self.past[key] or 0) - ((self.ctx.power.kwh or 0) - self.start_energy)
        return float("inf")

    def save(self):
        energy = self.ctx.power.kwh
        with self.ctx.store.connection() as db:
            db.execute("INSERT OR REPLACE INTO usage VALUES(?,?,?,?,?,?,?,?,?)",
                       (self.ctx.key, self.study, self.ctx.job["attempt"], self.elapsed(), self.tokens,
                        None if energy is None else max(0, energy - self.start_energy),
                        self.bytes, self.requests, self.reserved))
        self.last_sync = time.monotonic()

    def check(self, required=0):
        if self.remaining("seconds") <= 0:
            raise BudgetReached("Время эксперимента исчерпано.")
        if self.remaining("energy_kwh") <= 0:
            raise BudgetReached("Достигнут лимит энергии GPU.")
        if self.remaining("disk_gb") < required:
            raise BudgetReached("Не хватает бюджета дискового пространства.")
        if required and shutil.disk_usage(self.ctx.store.root).free < required + self.ctx.limits["disk_gb"] * GB:
            raise BudgetReached("Свободного места на диске недостаточно для сохранения и резерва.")
        if time.monotonic() - self.last_sync > 2:
            self.save()

    def control(self):
        self.check()
        return self.ctx.control()

    def request(self, session, prompt, **options):
        checkpoint(self.control)
        maximum = min(options.get("max_tokens") or session.options["max_tokens"], self.remaining("tokens"))
        if maximum < 1:
            raise BudgetReached("Бюджет токенов генерации исчерпан.")
        self.check(16384 + 128 * maximum)
        self.reserved = maximum
        self.requests += 1
        self.save()
        options["max_tokens"] = maximum
        if hasattr(session, "url"):
            options["timeout"] = max(1, min(self.remaining("seconds"), 180))
        try:
            answer = ask(session, prompt, self.control, **options)
        except Interrupted:
            # An interrupted response may already have consumed the full request.
            self.save()
            raise
        except ValueError:
            self.save()
            raise
        n = answer.get("output_tokens")
        if n is None:
            answer["tokens_reserved"] = maximum
        self.tokens += maximum if n is None else n
        self.reserved = 0
        self.save()
        if answer["finish_reason"] == "stopped":
            raise Interrupted("stop")
        if n is not None and n > maximum:
            raise BudgetReached("Сервер превысил заявленный лимит токенов.")
        self.check()
        return answer
