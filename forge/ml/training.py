"""One isolated training run with resumable sampling and checkpoints."""
import gc
import math
import tempfile
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from copy import copy, deepcopy
from pathlib import Path

import numpy as np
import torch

from forge.data import load_tokenizer
from forge.data.common import available, local

from .checkpoints import describe, publish, resolve_checkpoint
from .config import estimate
from .corpus import Corpus
from .distillation import model_id
from .inference import sample
from .model import Decoder
from .runtime import CapacityError, DTYPES, check_vram, device_for, memory_budget, peak_vram, require_ram
from .storage import _require_finite, load_bundle, read_trainer, write_bundle
from .targets import bind, configure


def learning_rate(settings, step, steps):
    """One-based step, with the terminal zero rate just after the last update."""
    warmup = settings["warmup_steps"]
    scale = 1.0
    if step <= warmup:
        scale = step / warmup
    elif settings["schedule"] != "constant":
        progress = (step - warmup - 1) / max(1, steps - warmup)
        scale = 1 - progress if settings["schedule"] == "linear" else (1 + math.cos(math.pi * progress)) / 2
    return settings["lr"] * scale


def _due(step, interval):
    return bool(interval and step % interval == 0)


def _exp(loss):
    return math.exp(loss) if loss is not None and loss < 709 else None


class Trainer:
    def __init__(self, run_dir, config, settings, sources, tokenizer_dir, emit, control, *, resume, base,
                 distillation=None):
        if resume and base:
            raise ValueError("Выберите базовые веса либо возобновление, не оба варианта сразу.")
        self.run = local(run_dir)
        self.run.mkdir(parents=True, exist_ok=True)
        self.emit = emit or (lambda event: None)
        self.control = control or (lambda: "run")
        plan = estimate(config, configure(settings, distillation))
        self.t = t = plan["train"]
        c = plan["config"]
        self.device = device = device_for(t)
        self.dtype = DTYPES[t["precision"]]
        self.measure = False
        self.batch = plan["tokens_per_step"]
        self.to_save = plan["checkpoint_bytes"]
        available(self.run, self.to_save)
        require_ram(plan["ram_bytes"])
        check_vram(device, plan["vram_bytes"])
        self.tok_dir = local(tokenizer_dir)
        self.codec = load_tokenizer(self.tok_dir)
        self.data = Corpus(sources, self.codec, c, t)
        self.transfer = None
        if distillation is not None:
            if not base and not resume:
                raise ValueError("Для дистилляции укажите исходного ученика или полную точку продолжения.")
            self.transfer = bind(distillation, self.data, c, self.codec, base, self.control, t["objective"])
            self.data = self.transfer.data
        self.epoch_size = self.data.documents if self.data.whole else self.data.tokens
        self.epoch_batch = t["batch_size"] * t["accumulation"] if self.data.whole else self.batch
        self.steps = plan["total_tokens"] // self.batch
        self.criterion = "tokens" if self.steps < t["steps"] else "steps"
        if t["max_epochs"]:
            by_epoch = math.floor(t["max_epochs"] * self.epoch_size / self.epoch_batch)
            if by_epoch < 1:
                raise ValueError("Лимит эпох меньше одного шага. Уменьшите батч или контекст.")
            if by_epoch < self.steps:
                self.steps, self.criterion = by_epoch, "epochs"
        if t["eval_interval"] and not self.data.splits["val"]:
            self.warn("Нет отдельной проверочной выборки. Validation Loss и лучшая версия недоступны.")
        if self.data.whole and any(self.data.excluded.values()):
            self.warn(f"Исключены диалоги без полного ответа или длиннее {self.data.context} токенов. "
                      f"Обучение — {self.data.excluded['train']}, проверка — {self.data.excluded['val']}.")
        if not self.data.whole and any(src["train"] <= self.data.context for src in self.data.sources):
            self.warn("Один из наборов короче контекста. Его токены повторяются внутри окна.")
        if (t["patience"] or t["target_loss"]) and (not self.data.splits["val"] or not t["eval_interval"]):
            raise ValueError("Для остановки по качеству включите оценку на проверочной выборке.")
        torch.random.default_generator.manual_seed(t["seed"])
        if device.type == "cuda":
            torch.cuda.manual_seed(t["seed"])
        if resume or base:
            self.net, _, m = load_bundle(resume or base, resume=bool(resume))
            if c != self.net.config or self.codec.fingerprint != m["tokenizer_hash"]:
                raise ValueError("Архитектура или токенизатор отличаются от базовой модели.")
            if base and self.transfer and model_id(m) != self.transfer.meta["student_hash"]:
                raise ValueError("Исходная модель ученика изменилась при загрузке.")
            if resume and (m["train"] != t or m["sources"] != self.data.sources):
                raise ValueError("Для продолжения нужны те же параметры и версии данных. Создайте ветку.")
            if base and self.net.adapter:
                self.net.merge_adapter()
        else:
            self.net = Decoder(c)
        if t["mode"].startswith("lora") and not resume:
            if not base:
                raise ValueError("Для LoRA выберите обученную базовую модель.")
            self.net.add_adapter(t)
        elif t["train_layers"] and not self.net.adapter:
            self.net.requires_grad_(False)
            for index in t["train_layers"]:
                self.net.layers[index - 1].requires_grad_(True)
        if t["qlora"]:
            from .nf4 import convert
            convert(self.net, packed=True, progress=self.emit)
        self.net.gradient_checkpointing = t["gradient_checkpointing"]
        self.net.train().to(device)
        packed_bytes = sum(b.nbytes for name, b in self.net.named_buffers()
                           if name.endswith((".codes", ".scales", ".book")))
        self.residency = dict(resident_weights_bytes=packed_bytes + sum(p.nbytes for p in self.net.parameters()),
                              nf4_weights_bytes=packed_bytes)
        self.params = [p for p in self.net.parameters() if p.requires_grad]
        groups = [{"params": [p for p in self.params if (p.ndim >= 2) == decay],
                   "weight_decay": t["weight_decay"] if decay else 0.0} for decay in (True, False)]
        if t["optimizer"] == "sgd":
            self.optimizer = torch.optim.SGD(groups, lr=t["lr"], momentum=0.9)
        else:
            self.optimizer = torch.optim.AdamW(groups, lr=t["lr"], betas=(0.9, 0.95))
        self.scaler = torch.amp.GradScaler("cuda", enabled=t["precision"] == "fp16")
        self.overflows = 0
        self.retry_seconds = self.retry_reads = 0.0
        self.step = self.supervised = self.bad = 0
        self.best_loss = math.inf
        self.elapsed = self.save_seconds = 0.0
        self.metrics = {}
        self.last = self.best = None
        self.saved_step = None
        if resume:
            self._restore(local(resume), m)
        self.start = time.perf_counter() - self.elapsed
        self.last_save = self.elapsed
        self.last_poll = time.perf_counter()
        self.deferred = None

    def warn(self, message):
        self.emit({"type": "warning", "message": message})

    def _interrupt(self):
        """A long accumulation, evaluation or evolution sample must remain interruptible."""
        if self._timeout():
            return "stop"
        now = time.perf_counter()
        if now - self.last_poll >= 0.25 and self.deferred not in ("pause", "stop"):
            self.last_poll = now
            signal = self.control()
            if signal in ("save", "pause", "stop"):
                self.deferred = signal
        return "run" if self.deferred in (None, "save") else self.deferred

    def _rng_state(self):
        return {
            "sampler": self.data.rng.bit_generator.state, "positions": self.data.positions.copy(),
            "draws": self.data.draws.copy(), "cpu_rng": torch.get_rng_state(),
            "cuda_rng": torch.cuda.get_rng_state(self.device) if self.device.type == "cuda" else None,
        }

    def _restore_rng(self, state):
        positions = state["positions"]
        draws = state.get("draws", [n // self.data.context for n in positions])
        for values in (positions, draws):
            if (not isinstance(values, list) or len(values) != len(self.data.sources)
                    or any(type(n) is not int or n < 0 for n in values)):
                raise ValueError("Повреждены счётчики выборки.")
        width = self.data.context * (2 if self.t["objective"] == "dpo" else 1)
        if (sum(draws) != self.step * self.t["batch_size"] * self.t["accumulation"]
                or any(not d <= p <= d * width for p, d in zip(positions, draws))):
            raise ValueError("Положение в данных не согласуется с номером шага.")
        self.data.rng.bit_generator.state = state["sampler"]
        self.data.positions = positions
        self.data.draws = draws
        torch.set_rng_state(state["cpu_rng"])
        if self.device.type == "cuda":
            torch.cuda.set_rng_state(state["cuda_rng"], self.device)

    def _restore_optimizer(self, saved):
        expected = self.optimizer.state_dict()["param_groups"]
        for group in expected:
            if self.step:
                group["lr"] = learning_rate(self.t, self.step, self.steps)
        if saved["param_groups"] != expected:
            raise ValueError("Настройки оптимизатора не совпадают с параметрами запуска.")
        params = [p for group in self.optimizer.param_groups for p in group["params"]]
        states = saved["state"]
        if set(states) != (set(range(len(params))) if self.step else set()):
            raise ValueError("Неверное число состояний оптимизатора.")
        for idx, item in states.items():
            if self.t["optimizer"] == "adamw" and item["step"].item() != self.step:
                raise ValueError("Шаг AdamW отличается от номера контрольной точки.")
            keys = ("exp_avg", "exp_avg_sq") if self.t["optimizer"] == "adamw" else ("momentum_buffer",)
            moments = {key: item[key] for key in keys}
            if any(t.shape != params[idx].shape or t.dtype != params[idx].dtype for t in moments.values()):
                raise ValueError("Размеры состояний оптимизатора не совпадают с моделью.")
            _require_finite(moments)
        self.optimizer.load_state_dict(saved)

    def _restore(self, folder, manifest):
        try:
            state = read_trainer(folder, manifest)
            self.step = manifest["step"]
            if (self.step > self.steps or state["scheduler"] != {"step": self.step, "steps": self.steps}
                    or manifest["tokens"] > self.step * self.batch
                    or not self.data.whole and manifest["tokens"] != self.step * self.batch
                    or sum(state["positions"]) != manifest["tokens"]):
                raise ValueError("Счётчик шагов не совпадает с состоянием планировщика.")
            self.supervised = state["supervised"]
            self.best_loss = state["best_loss"]
            self.bad, self.elapsed = state["bad"], state["elapsed"]
            self.metrics = manifest["metrics"]
            if (type(self.supervised) is not int or not 0 <= self.supervised <= manifest["tokens"]
                    or type(self.bad) is not int or not 0 <= self.bad <= self.step
                    or not math.isfinite(self.elapsed) or self.elapsed < 0 or not self.best_loss >= 0):
                raise ValueError("Повреждены счётчики обучения.")
            self._restore_optimizer(state["optimizer"])
            self.scaler.load_state_dict(state["scaler"])
            self._restore_rng(state)
        except Exception as exc:
            raise ValueError("Невозможно восстановить оптимизатор и выборку. Откройте предыдущую точку.") from exc
        self.last = str(folder)
        self.saved_step = self.step
        if math.isfinite(self.best_loss):
            try:
                self.best = str(resolve_checkpoint(self.run, "best"))
                if describe(self.best)["metrics"]["val_loss"] != self.best_loss:
                    self.warn("Выбрана лучшая из доступных исправных версий. Историческая оценка сохранена.")
            except (ValueError, OSError):
                self.warn("Лучшая версия недоступна. Сохранена история её оценки.")

    def _save(self, best=False, manual=False):
        start = time.perf_counter()
        path = self.run / "checkpoints" / f"step-{self.step:010d}-{uuid.uuid4().hex[:8]}"
        trainer = {
            "optimizer": self.optimizer.state_dict(), "scaler": self.scaler.state_dict(),
            "scheduler": {"step": self.step, "steps": self.steps},
            **self._rng_state(),
            "elapsed": time.perf_counter() - self.start, "best_loss": self.best_loss,
            "supervised": self.supervised, "bad": self.bad,
        }
        write_bundle(path, self.net, self.tok_dir, self.t, step=self.step, tokens=sum(self.data.positions),
                     metrics=self.metrics, trainer=trainer, sources=self.data.sources, manual=manual,
                     tokenizer_hash=self.codec.fingerprint)
        removed = publish(self.run, path, best, self.t["keep"])
        self.last = str(path)
        self.saved_step = self.step
        if best:
            self.best = self.last
        self.save_seconds = time.perf_counter() - start
        self.last_save = time.perf_counter() - self.start
        self.emit(dict(type="checkpoint", path=self.last, name=path.name, step=self.step,
                       tokens=sum(self.data.positions), best=best, save_seconds=self.save_seconds,
                       removed=removed))

    def _autocast(self):
        return torch.autocast(self.device.type, dtype=self.dtype, enabled=self.dtype != torch.float32)

    @torch.no_grad()
    def _validate(self):
        self.net.eval()
        rng = np.random.default_rng(self.t["seed"] + 1)
        total, count = torch.zeros((), device=self.device), 0
        for _ in range(self.t["eval_batches"]):
            if self._interrupt() != "run":
                self.net.train()
                self.warn("Проверка прервана. Неполная оценка не влияет на выбор лучшей версии.")
                return None
            x, y, valid = self.data.batch(self.t["batch_size"], self.device, rng)
            with self._autocast():
                total += self.net(x, y) * valid
            count += valid
        self.net.train()
        val = total.item() / count
        if not math.isfinite(val):
            raise ValueError("NaN или Inf в проверочной ошибке. Предыдущая точка сохранена.")
        return val

    def _batch(self):
        if not self.t["prefetch"]:
            return self.data.batch(self.t["batch_size"], self.device)
        x, y, valid = self.pending.result()
        # Only the consumed batch advances checkpoint state. Discard speculative reads on pause.
        self.data.rng.bit_generator.state = self.reader.rng.bit_generator.state
        self.data.positions = self.reader.positions.copy()
        self.data.draws = self.reader.draws.copy()
        self.data.selection = self.reader.selection
        self.pending = self.pool.submit(self.reader.batch, self.t["batch_size"], "cpu")
        return x.to(self.device), y.to(self.device), valid

    def _rollback(self, before_step):
        self.optimizer.zero_grad(set_to_none=True)
        for group in self.optimizer.param_groups:
            group["lr"] = learning_rate(self.t, self.step, self.steps) if self.step else self.t["lr"]
        self._restore_rng(before_step)

    def _retry_overflow(self, before_step):
        # A fresh public scaler clears its unscale_ bookkeeping without ever
        # calling optimizer.step() on invalid gradients, even for a finite loss.
        self._rollback(before_step)
        old = self.scaler
        scale = old.get_scale() * old.get_backoff_factor()
        self.overflows += 1
        if self.overflows > 8 or scale < 2**-24:
            raise ValueError("Градиенты FP16 остаются некорректными после снижения масштаба. Выберите BF16 или FP32.")
        self.scaler = torch.amp.GradScaler(self.device.type, init_scale=scale,
                                           growth_factor=old.get_growth_factor(),
                                           backoff_factor=old.get_backoff_factor(),
                                           growth_interval=old.get_growth_interval())
        self.saved_step = None
        self.warn(f"Переполнение градиентов. Масштаб снижен до {scale:g}. Повторяется тот же шаг.")
        if self.t["prefetch"]:
            self.pending.cancel()
            self._start_reader()

    def _step(self):
        t = self.t
        before_tokens = sum(self.data.positions)
        started = time.perf_counter()
        self.optimizer.zero_grad(set_to_none=True)
        lr = learning_rate(t, self.step + 1, self.steps)
        for group in self.optimizer.param_groups:
            group["lr"] = lr
        total, count, data_seconds = torch.zeros((), device=self.device), 0, 0.0
        components, supervised = {}, 0
        pairs = t["objective"] == "dpo"
        scale = t["batch_size"] * t["accumulation"] if pairs else self.batch
        if t["accumulation"] > 1 or self.scaler.is_enabled():
            before_step = self._rng_state()
        for micro in range(t["accumulation"]):
            if micro and self._interrupt() != "run":
                self._rollback(before_step)
                return None
            before = time.perf_counter()
            x, y, valid = self._batch()
            data_seconds += time.perf_counter() - before
            weight = t["batch_size"] if pairs else valid
            with self._autocast():
                if self.transfer:
                    loss, parts = self.transfer.loss(self.net, x, y, t)
                    for key, value in parts.items():
                        components[key] = components.get(key, 0) + value.detach() * weight
                else:
                    loss = self.net(x, y)
            total += loss.detach() * weight
            count += weight
            supervised += valid
            self.scaler.scale(loss * (weight / scale)).backward()
        self.scaler.unscale_(self.optimizer)
        if count != scale:
            # SFT batches have different answer lengths. Weight by targets, not by microbatches.
            for p in self.params:
                if p.grad is not None:
                    p.grad.mul_(scale / count)
        grad_norm = torch.nn.utils.clip_grad_norm_(self.params, t["clip"])
        avg = total.item() / count
        norm = grad_norm.item()
        if self.scaler.is_enabled() and math.isfinite(avg) and not math.isfinite(norm):
            self._retry_overflow(before_step)
            self.retry_seconds += time.perf_counter() - started
            self.retry_reads += data_seconds
            return None
        if not math.isfinite(avg) or not math.isfinite(norm):
            raise ValueError("NaN или Inf в ошибке или градиентах. Шаг не применён. Снизьте LR или смените точность.")
        self.scaler.step(self.optimizer)
        self.scaler.update()
        if self.measure and self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        self.step += 1
        self.supervised += supervised
        seconds = time.perf_counter() - started + self.retry_seconds
        data_seconds += self.retry_reads
        retries, self.overflows = self.overflows, 0
        self.retry_seconds = self.retry_reads = 0.0
        step_tokens = sum(self.data.positions) - before_tokens
        metrics = {k: v.item() / count for k, v in components.items()}
        if pairs:
            metrics.update(dpo_beta=t["dpo_beta"], pairs=self.step * scale)
        elif self.transfer:
            metrics.update(distill_temperature=self.transfer.meta["temperature"], k=self.transfer.meta["k"],
                           ce_weight=t["ce_weight"])
        return dict(loss=avg, grad_norm=norm, lr=lr, tps=step_tokens / seconds, step_tokens=step_tokens,
                    step_ms=seconds * 1000, data_ms=data_seconds * 1000, retries=retries, **metrics)

    def _samples(self):
        options = dict(max_tokens=self.t["sample_tokens"], seed=self.t["seed"], temperature=0.7,
                       top_p=0.95, top_k=40, device=str(self.device))
        self.net.eval()
        try:
            for prompt in self.t["prompts"]:
                result = sample(self.net, self.codec, prompt, options, control=self._interrupt)
                if result["finish_reason"] == "stopped":
                    break
                self.emit(dict(type="sample", step=self.step, tokens=sum(self.data.positions),
                               elapsed=time.perf_counter() - self.start, prompt=prompt, text=result["text"],
                               loss=self.metrics.get("loss"), options=options, checkpoint=self.last))
        finally:
            self.net.train()

    def _start_reader(self):
        self.reader = copy(self.data)
        self.reader.rng = deepcopy(self.data.rng)
        self.reader.positions = self.data.positions.copy()
        self.reader.draws = self.data.draws.copy()
        self.pending = self.pool.submit(self.reader.batch, self.t["batch_size"], "cpu")

    def loop(self):
        if not self.t["prefetch"]:
            return self._loop()
        with ThreadPoolExecutor(max_workers=1) as pool:
            self.pool = pool
            self._start_reader()
            return self._loop()

    def _loop(self):
        t = self.t
        reason, status = self.criterion, "completed"
        while self.step < self.steps:
            command = self.deferred or self.control()
            self.deferred = None
            self.last_poll = time.perf_counter()
            if command in ("pause", "stop"):
                if self.step != self.saved_step:
                    self._save()
                status = "paused" if command == "pause" else "stopped"
                reason = command
                break
            if self._timeout():
                if self.step != self.saved_step:
                    self._save()
                reason = "time"
                break
            if self.last is None and t["prompts"] and t["sample_interval"]:
                self._save(manual=command == "save")
                self._samples()
                if self.deferred or self._timeout():
                    continue
            elif command == "save":
                self._save(manual=True)
            if self.step % 50 == 0:
                available(self.run, self.to_save)
            stats = self._step()
            if stats is None:
                continue
            done = self.step >= self.steps
            best, val = False, None
            if t["eval_interval"] and self.data.splits["val"] and (done or _due(self.step, t["eval_interval"])):
                val = self._validate()
            if val is not None:
                if val < self.best_loss:
                    best, self.best_loss, self.bad = True, val, 0
                else:
                    self.bad += 1
                if t["target_loss"] and val <= t["target_loss"]:
                    reason, done = "target_loss", True
                if t["patience"] and self.bad >= t["patience"]:
                    reason, done = "early_stopping", True
            elapsed = time.perf_counter() - self.start
            tokens = sum(self.data.positions)
            eta = (self.steps - self.step) * elapsed / self.step
            if t["max_seconds"]:
                eta = min(eta, max(0, t["max_seconds"] - elapsed))
            ce = stats["loss"] if self.transfer is None else stats.get("ce_loss")
            self.metrics = dict(type="metric", objective=t["objective"], step=self.step, steps=self.steps, tokens=tokens,
                                supervised_tokens=self.supervised, epoch=self.step * self.epoch_batch / self.epoch_size,
                                padded_tokens=self.step * self.batch - tokens,
                                val_loss=val, perplexity=_exp(ce), val_perplexity=_exp(val),
                                elapsed=elapsed, eta=0 if done else eta, peak_vram_bytes=peak_vram(self.device),
                                **stats)
            if self.step == 1 or val is not None or done or _due(self.step, t["log_interval"]):
                self.emit(self.metrics.copy())
            sample_now = t["prompts"] and t["sample_interval"] and (done or _due(self.step, t["sample_interval"]))
            if (done or best or sample_now or _due(self.step, t["save_interval"])
                    or t["save_seconds"] and elapsed - self.last_save >= t["save_seconds"]):
                self._save(best)
            if sample_now and not self._timeout() and self.deferred not in ("pause", "stop"):
                self._samples()
            if done:
                break
        return dict(status=status, reason=reason, step=self.step, tokens=sum(self.data.positions),
                    metrics=self.metrics, checkpoint=self.last, best=self.best,
                    elapsed=time.perf_counter() - self.start, save_seconds=self.save_seconds,
                    supervised_tokens=self.supervised, positions=self.data.positions, draws=self.data.draws,
                    excluded=self.data.excluded, eligible_documents=self.data.documents or None,
                    peak_vram_bytes=peak_vram(self.device), **self.residency)

    def _timeout(self):
        budget = self.t["max_seconds"]
        reserve = max(self.save_seconds * 1.2, min(5.0, budget * 0.1))
        return budget > 0 and time.perf_counter() - self.start + reserve >= budget


def train(run_dir, config, train, sources, tokenizer_dir, emit=None, control=None, *,
          resume=None, base=None, distillation=None):
    try:
        trainer = Trainer(run_dir, config, train, sources, tokenizer_dir, emit, control,
                          resume=resume, base=base, distillation=distillation)
        return trainer.loop()
    except torch.cuda.OutOfMemoryError as exc:
        raise ValueError("Недостаточно видеопамяти CUDA. Уменьшите батч, контекст или размер модели.") from exc
    except MemoryError as exc:
        raise ValueError("Недостаточно оперативной памяти. Уменьшите батч или размер модели.") from exc


def _measure(root, config, settings, sources, tokenizer_dir, emit, control, base, distillation):
    rows = []

    def capture(event):
        if event["type"] == "metric":
            if event["step"] > 2:
                rows.append(event)
            if emit:
                emit(event)
        elif emit and event["type"] == "warning":
            emit(event)

    with tempfile.TemporaryDirectory(dir=root, prefix=".bench-") as scratch:
        runner = Trainer(Path(scratch), config, settings, sources, tokenizer_dir, capture, control,
                         resume=None, base=base, distillation=distillation)
        runner.measure = True
        result = runner.loop()
        if result["status"] != "completed":
            return {"status": result["status"], "steps": len(rows)}
        ms = sum(r["step_ms"] for r in rows) / len(rows)
        tokens = sum(r["step_tokens"] for r in rows)
        return dict(status="completed", tps=1000 * tokens / (ms * len(rows)), steps_per_second=1000 / ms,
                    step_ms=ms, data_ms=sum(r["data_ms"] for r in rows) / len(rows),
                    save_seconds=result["save_seconds"], batch_size=runner.t["batch_size"], steps=len(rows),
                    warmup_steps=2, device=str(runner.device), precision=runner.t["precision"],
                    peak_vram_bytes=result["peak_vram_bytes"], **runner.residency)


def benchmark(run_dir, config, train, sources, tokenizer_dir, emit=None, control=None, *,
              base=None, limits=None, distillation=None):
    """Two warm-up steps and six measured updates, with a real checkpoint in a private directory."""
    root = local(run_dir)
    root.mkdir(parents=True, exist_ok=True)
    train = configure(train, distillation)
    settings = estimate(config, {**train, "steps": 8, "warmup_steps": 2, "log_interval": 1,
                                 "save_interval": 0, "save_seconds": 0, "eval_interval": 0,
                                 "prompts": [], "max_seconds": 0, "target_loss": 0, "patience": 0,
                                 "max_epochs": 0, "max_tokens": 0})["train"]
    requested = settings["batch_size"]
    automatic = settings["auto_batch"]
    if limits is not None and not isinstance(limits, dict):
        raise ValueError("Передайте ограничения памяти словарём.")
    if automatic or limits and (limits.get("ram_gb") or limits.get("vram_gb")):
        device = device_for(settings)
        ram, vram = memory_budget(device, limits or {})
        if not automatic:
            plan = estimate(config, settings)
            if plan["ram_bytes"] > ram or plan["vram_bytes"] > vram:
                raise CapacityError("Размер батча для теста превышает лимит памяти с резервом 15%.")
    if automatic:
        low, high = 0, requested
        while low < high:
            probe = (low + high + 1) // 2
            plan = estimate(config, {**settings, "batch_size": probe})
            if plan["ram_bytes"] <= ram and plan["vram_bytes"] <= vram:
                low = probe
            else:
                high = probe - 1
        if not low:
            raise CapacityError("Даже батч из одной последовательности не помещается с резервом 15%.")
        settings["batch_size"] = low
        if emit and low != requested:
            emit(dict(type="warning", message=f"С учётом запаса памяти 15% выбран микробатч {low}."))
    attempts = []
    while True:
        attempts.append(settings["batch_size"])
        try:
            result = _measure(root, config, settings, sources, tokenizer_dir, emit, control, base, distillation)
            return {**result, "auto_batch": automatic, "requested_batch_size": requested, "attempts": attempts}
        except (torch.cuda.OutOfMemoryError, MemoryError, CapacityError) as exc:
            if not automatic or len(attempts) >= 4 or settings["batch_size"] == 1:
                raise ValueError("Недостаточно памяти для теста. Уменьшите батч, контекст или модель.") from exc
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
        settings["batch_size"] //= 2
        if emit:
            emit(dict(type="warning", message=f"Недостаточно памяти. Новый микробатч — {settings['batch_size']}."))
