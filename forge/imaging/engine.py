"""Training, sampling and replay. No network access or executable model formats."""
import json
import math
import random
import time
import hashlib
from array import array
from collections import defaultdict
from itertools import islice

import torch
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint as recompute

from forge.data.common import checkpoint, progress
from forge.images import atomic_bytes, atomic_json, image_digest
from forge.paths import managed
from forge.planning import card_for, check_resources
from forge.store import dump

from . import bundle, designer, dynamics
from .dataset import input_image, output_directory, paint_mask, png_bytes, publish
from .network import features, sample, schedule, tensor_image
from .settings import DDPM, FORGE, RESULT, SAMPLE_DEFAULTS, config_for, estimate, require, validate_config
from .stream import build_stream


def _check(ctx, p, generating=False):
    ctx.stage("Проверка ресурсов")
    device = p["device"]
    gpu = device != "cpu"
    card = card_for(device, ctx.monitor.sample()) if gpu else None
    plan = estimate(ctx.store, p, generate=generating)
    check_resources(ctx.store, plan, ctx.limits, card)
    if gpu:
        require(torch.cuda.is_available(), "CUDA недоступна. Выберите CPU или проверьте модуль NVIDIA.")
        torch.cuda.set_device(device if device != "cuda" else "cuda:0")
        if p.get("precision") == "bf16":
            require(torch.cuda.is_bf16_supported(), "Устройство не поддерживает BF16. Выберите FP32.")
        torch.cuda.reset_peak_memory_stats(device)
    torch.set_num_threads(p.get("threads", 2))
    ctx.checkpoint_size = plan["checkpoint_bytes"] if not generating else 0
    return plan


def _component(name):
    prefix = name.partition(".")[0]
    return prefix if prefix in ("text", "bridge", "vae") else "backbone"


def _groups(model, p, plan):
    groups = defaultdict(list)
    if p["architecture"] in designer.CUSTOM:
        model.set_checkpointing(p["checkpointing"])
    for name, value in model.named_parameters():
        key = _component(name)
        if p["mode"] == "lora":
            key = "adapter"
        elif p["architecture"] in designer.CUSTOM:
            if key == "backbone":
                value.requires_grad_(p["backbone_mode"] == "all" or
                                     p["backbone_mode"] == "head" and name.startswith("body.head."))
            else:
                value.requires_grad_(not p["freeze_" + key])
        if value.requires_grad:
            groups[key].append(value)
    actual = sum(t.numel() for t in model.parameters())
    learned = sum(t.numel() for tensors in groups.values() for t in tensors)
    require(actual == plan["parameters"] and learned == plan["trainable"] and learned,
            "Состав модели изменился после расчёта. Проверьте конфигурацию компонентов.")
    return [dict(params=values, lr=p.get("lr_"+name) or p["lr"], name=name) for name, values in groups.items()]


def frozen_digest(model):
    """Hash the actual frozen tensor bytes, with stable names and bounded device transfers."""
    digest = hashlib.sha256()
    seen = False
    for name, value in sorted(model.named_parameters()):
        if value.requires_grad:
            continue
        seen = True
        digest.update((name + "\0" + str(tuple(value.shape)) + "\0").encode())
        for piece in value.detach().reshape(-1).split(1 << 20):
            digest.update(memoryview(piece.contiguous().cpu().numpy()).cast("B"))
    return digest.hexdigest() if seen else None


def _batch_order(train, seed, monitor=None):
    """Keep one compact permutation. Poll even before the first large batch is ready."""
    order = array("I")
    previous = -1
    chunk = 65536

    def shuffle(epoch):
        rng = random.Random(seed + epoch)
        # Refill the same buffer in bounded chunks. A direct reassignment would
        # keep two full permutations live while allocating the new one.
        for first in range(0, len(train), chunk):
            if monitor and first:
                monitor()
            stop = min(first + chunk, len(train))
            piece = train[first:stop]
            order[first:stop] = piece if isinstance(piece, array) else array("I", piece)
        if len(order) <= chunk:
            rng.shuffle(order)
            return
        # Same descending Fisher-Yates draws as Random.shuffle, with pause points.
        for i in range(len(order)-1, 0, -1):
            if monitor and i % chunk == 0:
                monitor()
            j = rng.randrange(i+1)
            order[i], order[j] = order[j], order[i]

    def choose(pos, size):
        nonlocal previous
        batch = array("I")
        for j in range(pos, pos+size):
            if monitor and j > pos and (j-pos) % chunk == 0:
                monitor()
            epoch, index = divmod(j, len(train))
            if previous != epoch:
                previous = -1
                shuffle(epoch)
                previous = epoch
            batch.append(order[index])
        return batch
    return choose


def _loss(net, cfg, alpha, stream, indices, p, step, generator, *, training=True):
    device = p["device"]
    pictures, captions = stream.batch(indices)
    clean = pictures.to(device)
    if cfg["architecture"] in designer.CUSTOM:
        return dynamics.objective(net, p, step, clean, captions, generator, alpha, training=training)
    conditions = torch.stack([features(caption) for caption in captions]).to(device)
    if training and cfg["architecture"] != DDPM:
        # Classifier-free guidance needs examples without a caption.
        keep = torch.rand(len(indices), 1, device=device, generator=generator) >= p["caption_dropout"]
        conditions = conditions * keep
    eps = torch.randn(clean.shape, device=device, generator=generator)
    times = torch.randint(0, 1000, (len(indices),), device=device, generator=generator)
    a = alpha[times].view(-1, 1, 1, 1)
    noisy = a.sqrt() * clean + (1 - a).sqrt() * eps
    prediction = recompute(net, noisy, times, conditions, use_reentrant=False) if training and p["checkpointing"] else net(
        noisy, times, conditions)
    target = eps if cfg["architecture"] == DDPM else clean
    return F.mse_loss(prediction.float(), target), {}


def _rate(p, step):
    initial = p["vae_steps"] if step > p["vae_steps"] else 0
    final = p["steps"] if step > p["vae_steps"] else p["vae_steps"]
    ratio = (step - initial - 1) / max(1, final - initial - 1)
    if p["schedule"] == "constant":
        return p["lr"]
    factor = 1 - ratio if p["schedule"] == "linear" else (1 + math.cos(math.pi * ratio)) * 0.5
    return p["lr"] * (0.08 + 0.92 * factor)


class _StepCancelled(Exception):
    """Interrupt indexing, batch decoding or sampling at a recoverable boundary."""


@torch.inference_mode()
def _preview(ctx, model, config, p, step, prompt, stream, *, log=True, on_step=None):
    ddpm = config["architecture"] == DDPM
    ratio = min(8, 512/max(config["width"], config["height"]))
    width, height = (max(1, round(config[k]*ratio)) for k in ("width", "height"))
    stage = dynamics.phase(p, step)
    if stage == "vae":
        image = stream.batch([stream.train_indices[0]])[0].to(p["device"])
        image = tensor_image(model.vae.decode(model.vae.encode(image)[0]), width, height)
    else:
        opts = SAMPLE_DEFAULTS | dict(seed=p["seed"], steps=24 if ddpm else p["sample_steps"], prompt=prompt,
                                     width=width, height=height,
                                     algorithm="euler" if config.get("objective") == "flow" else "ddim")
        image = sample(model, config, opts, on_step=on_step)
    raw = png_bytes(image)
    atomic_bytes(managed(ctx.run_dir, f"sample-{step:06d}.png"), raw)
    if log:
        ctx.emit(dict(type="sample", step=step, prompt=prompt, seed=p["seed"], phase=stage))
    return raw


def train(ctx, p):
    plan = _check(ctx, p)
    device, seed = p["device"], p["seed"]
    torch.manual_seed(seed)
    ctx.run_dir.mkdir(exist_ok=True)
    rank = p["rank"] if p["mode"] == "lora" else 0
    base_hash = None
    if p["architecture"] in designer.CUSTOM:
        config = validate_config(designer.design(p))
    elif p.get("base"):
        config = config_for(ctx.store, p["base"])
    else:
        config = validate_config(dict(architecture=FORGE,
                                      width=p["width"], height=p["height"], hidden=p["hidden"]))
    if p["mode"] in ("finetune", "lora"):
        model, base = bundle.from_library(ctx.store, p["base"], rank=rank)
        base_hash = base["sha256"]
        require(config == base["config"])
    else:
        model, base_hash = bundle.new_model(ctx.store, p, config)
    with build_stream(ctx, p, config) as stream:
        if len(stream) <= stream.capacity:
            for i in range(len(stream)):
                checkpoint(ctx.control)
                stream.batch([i])
                progress(ctx.emit, "Проверка изображений", i+1, len(stream))
        return _train_stream(ctx, p, config, model, plan, base_hash, rank, stream)


def _train_stream(ctx, p, config, model, plan, base_hash, rank, stream):
    device, seed = p["device"], p["seed"]
    train_ids = stream.train_indices
    val_count = min(len(stream.validation_indices), p["validation_examples"])
    prompt = "" if config.get("text_encoder") == "none" else stream.prompt
    identity = bundle.fingerprint(p, ctx.store.item(p["dataset"])["meta"]["dataset_hash"], base_hash)
    model = model.to(device)
    groups = _groups(model, p, plan)
    frozen = frozen_digest(model)
    params = [param for group in groups for param in group["params"]]
    optimizer = torch.optim.AdamW(groups, lr=p["lr"]) if p["optimizer"] == "adamw" else torch.optim.SGD(
        groups, lr=p["lr"], momentum=0.9)
    scaler = torch.amp.GradScaler("cuda", enabled=p["precision"] == "fp16")
    dtype = torch.bfloat16 if p["precision"] == "bf16" else torch.float16
    alpha = schedule(config, device)
    step, elapsed, slot = bundle.restore(ctx, model, optimizer, scaler, identity)
    started, previous = time.perf_counter(), elapsed
    cover = None
    last_metric = ctx.job.get("latest") or {}
    status = "completed"
    effective = p["accumulation"] * p["batch_size"]
    steps = p["steps"]
    ctx.store.event(ctx.key, "environment", dict(estimate=plan, train=len(train_ids), validation=val_count,
                    held_out=len(stream.validation_indices), frozen_digest=frozen,
                    config=config, torch=torch.__version__, attempt=ctx.job["attempt"]))
    training = dict(components=plan.get("components"), frozen_before=frozen, parent_hash=base_hash,
                    conditioning=p["mode"] == "condition", objective=config.get("objective", "diffusion"))
    action = "run"

    def cancelled():
        nonlocal action
        if action not in ("stop", "pause"):
            signal = ctx.control()
            if signal != "run":
                action = signal
        return action in ("stop", "pause")

    def monitor(*_):
        if cancelled():
            raise _StepCancelled

    choose = _batch_order(train_ids, seed, monitor)
    stream.monitor_batch = monitor

    def publish_model(at, cover, snapshot):
        digest = frozen_digest(model)
        require(digest == frozen, "Замороженные веса изменились. Новая версия не сохранена.")
        return bundle.register_model(ctx, model, config, at, rank=rank,
                                     base_hash=base_hash if rank else None, cover=cover, dataset=p["dataset"],
                                     snapshot=snapshot, training=training | {"frozen_after": digest})

    def evaluation_step():
        return step in (steps, p["snapshot_step"], p["vae_steps"]) or step % p["preview_every"] == 0

    @torch.inference_mode()
    def evaluate():
        # Traverse a fixed prefix lazily. Neither a copy of the held-out
        # index nor a single tensor for the whole split is needed.
        if not val_count:
            return None, 0
        rng = torch.Generator(device=device).manual_seed(seed + 65536)
        total, seen = 0.0, 0
        for i in islice(stream.validation_indices, val_count):
            if cancelled():
                return None, seen
            value, _ = _loss(model, config, alpha, stream, [i], p, step, rng, training=False)
            total += float(value) / val_count
            seen += 1
        require(seen == val_count)
        require(math.isfinite(total), "Ошибка проверки нечисловая. Выберите FP32.")
        return total, seen

    if step and evaluation_step():
        # A pause can happen after the optimizer update, during validation.
        # Replay that measurement at the saved weights, including on the last
        # step. Keep one point per step and never publish a partial mean.
        with ctx.store.connection() as db:
            prior = db.execute("""SELECT seq,payload FROM events WHERE job=? AND kind='metric'
                                  ORDER BY seq DESC LIMIT 1""", (ctx.key,)).fetchone()
        if prior:
            last_metric = json.loads(prior[1])
        if prior and last_metric.get("step") == step and val_count and last_metric.get("val_loss") is None:
            model.eval()
            measured, seen = evaluate()
            if measured is None:
                return dict(status="stopped" if action=="stop" else "paused", step=step,
                            elapsed=previous + time.perf_counter() - started, train=len(train_ids),
                            validation=val_count, validation_seen=seen, held_out=len(stream.validation_indices),
                            final_loss=last_metric.get("loss"))
            last_metric.update(val_loss=measured, validation_seen=seen)
            with ctx.store.connection(write=True) as db:
                db.execute("UPDATE events SET payload=? WHERE job=? AND seq=? AND kind='metric'",
                           (dump(last_metric), ctx.key, prior[0]))
                db.execute("UPDATE jobs SET latest=? WHERE id=? AND attempt=? AND status='running'",
                           (dump(last_metric), ctx.key, ctx.job["attempt"]))
            elapsed = previous + time.perf_counter() - started

    while step < steps:
        action = ctx.control()
        if action in ("stop", "pause"):
            status = "stopped" if action == "stop" else "paused"
            if step:
                slot = bundle.save_state(ctx, slot, model, optimizer, scaler, step, elapsed, identity)
            break
        step_start = time.perf_counter()
        generator = torch.Generator(device=device).manual_seed(seed + step + 1)
        if config.get("text_encoder") == "external" and not p["freeze_text"] and not rank:
            # Imported encoders can contain dropout, which consumes the default generator.
            torch.manual_seed(seed + step + 1)
        lr = _rate(p, step + 1)
        for group in optimizer.param_groups:
            group["lr"] = lr * (p.get("lr_" + group["name"]) or p["lr"]) / p["lr"]
        model.train()
        if config["architecture"] in designer.CUSTOM and model.text and (p["freeze_text"] or rank):
            model.text.eval()
        optimizer.zero_grad(set_to_none=True)
        loss_sum = 0.0
        parts = defaultdict(float)
        partial = False
        for micro in range(p["accumulation"]):
            try:
                batch = choose(step * effective + micro * p["batch_size"], p["batch_size"])
                with torch.autocast(device_type="cuda", dtype=dtype, enabled=p["precision"] != "fp32"):
                    loss, details = _loss(model, config, alpha, stream, batch, p, step+1, generator)
                    loss = loss / p["accumulation"]
            except _StepCancelled:
                partial = True
                break
            for name, item in details.items():
                parts[name] += float(item) / p["accumulation"]
            loss_sum += float(loss.detach())
            require(math.isfinite(loss_sum), "Ошибка обучения нечисловая. Уменьшите скорость или выберите FP32.")
            scaler.scale(loss).backward()
            if cancelled() and micro + 1 < p["accumulation"]:
                partial = True
                break
        if partial:
            # The partially accumulated gradients never enter the recovery journal.
            # Replaying this step uses the same sample order and random seed.
            optimizer.zero_grad(set_to_none=True)
            elapsed = previous + time.perf_counter() - started
            if step:
                slot = bundle.save_state(ctx, slot, model, optimizer, scaler, step, elapsed, identity)
            status = "stopped" if action == "stop" else "paused"
            break
        scaler.unscale_(optimizer)
        norm = torch.nn.utils.clip_grad_norm_(params, 1.0)
        if not math.isfinite(float(norm)):
            require(scaler.is_enabled() and scaler.get_scale() > 0.01,
                    "Градиенты нечисловые. Снизьте скорость обучения или выберите FP32.")
            scaler.step(optimizer)
            scaler.update()
            continue
        scaler.step(optimizer)
        scaler.update()
        step += 1
        val_loss = None
        val_seen = 0
        if evaluation_step():
            model.eval()
            val_loss, val_seen = evaluate()
            try:
                monitor()
                cover = _preview(ctx, model, config, p, step, prompt, stream, on_step=monitor)
            except _StepCancelled:
                cover = None
            if step == p["snapshot_step"]:
                publish_model(step, cover, snapshot=True)
        now = time.perf_counter()
        elapsed = previous + now - started
        last_metric = dict(type="metric", step=step, steps=steps,
                           epoch=math.ceil(step * effective / len(train_ids)),
                           epochs=math.ceil(steps * effective / len(train_ids)),
                           loss=loss_sum, val_loss=val_loss, validation_seen=val_seen,
                           grad_norm=float(norm), lr=lr, **parts,
                           phase=dynamics.phase(p, step),
                           rates={g["name"]:g["lr"] for g in optimizer.param_groups},
                           samples_per_sec=effective * step / elapsed, steps_per_second=step / elapsed,
                           step_ms=(now - step_start) * 1000,
                           elapsed=elapsed, eta=(steps - step) * elapsed / step,
                           peak_vram_bytes=torch.cuda.max_memory_allocated(device) if device != "cpu" else None)
        ctx.emit(last_metric)
        if step in (steps, p["snapshot_step"], p["vae_steps"]) or step % p["save_every"] == 0 or action in ("save", "pause", "stop"):
            slot = bundle.save_state(ctx, slot, model, optimizer, scaler, step, elapsed, identity)
        if action in ("pause", "stop"):
            status = "stopped" if action == "stop" else "paused"
            break
    result = dict(status=status, step=step, elapsed=elapsed, train=len(train_ids), validation=val_count,
                  validation_seen=last_metric.get("validation_seen", 0), held_out=len(stream.validation_indices),
                  final_loss=last_metric.get("loss"))
    if status == "completed":
        if cover is None:
            # A final checkpoint can outlive a worker stopped while publishing.
            try:
                monitor()
                cover = _preview(ctx, model.eval(), config, p, steps, prompt, stream, log=False,
                                 on_step=monitor)
            except _StepCancelled:
                return result | {"status":"stopped" if action == "stop" else "paused"}
        result.update(publish_model(steps, cover, snapshot=False))
    return result


def generate(ctx, p):
    _check(ctx, p, generating=True)
    model, base = bundle.from_library(ctx.store, p["model"], adapter=p["adapter"], strength=p["adapter_scale"])
    model = model.to(p["device"]).eval()
    source = mask = None
    if p["source"] is not None:
        source = input_image(ctx.store, p["source"], p["width"], p["height"])
        if p["mode"] == "inpaint":
            mask = paint_mask(p["mask"], p["width"], p["height"])

    def update(done, total):
        checkpoint(ctx.control)
        progress(ctx.emit, "Генерация изображения", done, total)

    image = sample(model, base["config"], p, source=source, mask=mask, on_step=update)
    options = {k: p[k] for k in SAMPLE_DEFAULTS}
    options["source"] = {"item": p["output_id"], "input": True} if source is not None else None
    out = output_directory(ctx, RESULT, p["output_id"])
    with publish(out) as stage:
        for name, picture in (("result", image), ("input", source), ("mask", mask)):
            if picture is not None:
                data = png_bytes(picture)
                require(len(data) <= (32 << 20), "После преобразования PNG больше 32 МиБ. Сначала уменьшите изображение.")
                atomic_bytes(stage / (name + ".png"), data)
        atomic_json(stage / "settings.json", options)
    meta = dict(job_id=ctx.key, model=p["model"], adapter=p["adapter"], seed=p["seed"], mode=p["mode"],
                width=p["width"], height=p["height"], digest=image_digest(image),
                input_digest=image_digest(source) if source is not None else None,
                model_hash=base["sha256"], adapter_hash=ctx.store.item(p["adapter"])["meta"]["sha256"]
                if p["adapter"] else None)
    ctx.store.register(RESULT, ctx.job["name"], out, meta, key=p["output_id"])
    return dict(item_id=p["output_id"], **meta)
