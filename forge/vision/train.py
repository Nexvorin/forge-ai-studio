"""Training loop. All user controls take effect at a completed optimizer step or validation batch."""
import math
import random
import time

import torch

from ..worker import trim_uncommitted
from .config import estimate
from .net import VisionNet, loss
from .runtime import Samples, evaluate
from .schema import check, integer, scalar
from .weights import ORIGIN, initialize, read_model, restore, save_checkpoint, write_model


def precision_for(device, precision):
    if device == "cpu":
        return "fp32"
    check(torch.cuda.is_available(), "CUDA недоступна. Выберите CPU.")
    torch.cuda.set_device(device)
    if precision == "auto":
        return "bf16" if torch.cuda.is_bf16_supported() else "fp32"
    if precision == "bf16":
        check(torch.cuda.is_bf16_supported(), "Видеокарта не поддерживает BF16. Выберите FP32.")
    return precision


def _check_data(stream, train_rows, val_rows):
    check(train_rows and val_rows, "Для обучения нужны проверенные изображения в двух выборках.")
    if stream.config["task"] == "classification":
        actual = {stream.rows[i]["label"] for i in train_rows}
        check(len(actual) == len(stream.data["classes"]),
              "Каждому классу нужен хотя бы один обучающий кадр. Проверьте разметку и дубликаты.")
    else:
        check(any(stream.rows[i]["annotations"] for i in train_rows),
              "Добавьте хотя бы один объект в тренировочную выборку.")
        check(any(stream.rows[i]["annotations"] for i in val_rows),
              "Добавьте хотя бы один объект для валидации. Проверьте выборку в редакторе.")


def _trim(ctx, step):
    trim_uncommitted(ctx, step)
    with ctx.store.connection(write=True) as db:
        db.execute("""UPDATE events SET kind='discarded_vision_scores'
                      WHERE job=? AND kind='vision_scores' AND json_extract(payload,'$.step')>?""", (ctx.key, step))


def train(ctx):
    p, job, store = ctx.job["params"], ctx.job, ctx.store
    cfg, device = p["train"], job["device"]
    precision = precision_for(device, cfg["precision"])
    torch.set_num_threads(cfg["threads"])
    torch.manual_seed(cfg["seed"])
    plan = estimate(p)
    ctx.checkpoint_size = plan["checkpoint_bytes"]
    ctx.run_dir.mkdir(exist_ok=True)
    ctx.stage("Подготовка изображений")
    data = Samples(store.path_for(p["dataset"], "vision_dataset"), p["revision"], cfg)
    training, validation = data.indices("train"), data.indices("validation")
    _check_data(data, training, validation)
    check(len(training) == p["train_count"] and len(validation) == p["val_count"])
    model = VisionNet(cfg)
    model.use_checkpoint = cfg["checkpointing"]
    if cfg["freeze"]:
        model.encoder.requires_grad_(False)
    model.to(device)
    optimized = [param for param in model.parameters() if param.requires_grad]
    options = dict(lr=cfg["learning_rate"], weight_decay=cfg["weight_decay"])
    optimizer = (torch.optim.AdamW(optimized, **options) if cfg["optimizer"] == "adamw"
                 else torch.optim.SGD(optimized, momentum=.9, **options))
    scaler = torch.amp.GradScaler("cuda", enabled=precision == "fp16")
    steps = plan["steps"]
    state = restore(ctx, model, optimizer, steps) if job["attempt"] > 1 else None
    if state is None:
        initialize(store, model, p)
        state = dict(step=0, epoch=0, seen=0, elapsed=0., loss_sum=0., best_loss=1e20,
                     best_score=-1., best_step=0, best_slot=1, last={})
    else:
        if scaler.is_enabled():
            amp = state["scaler"]
            scaler.load_state_dict(dict(scale=scalar(amp["scale"], 1e-20, 1e30), growth_factor=2.,
                                        backoff_factor=.5, growth_interval=2000,
                                        _growth_tracker=integer(amp["_growth_tracker"], 0, 1999)))
        _trim(ctx, state["step"])
        ctx.warn("Продолжаем с проверенной точки восстановления.")
    count = sum(param.numel() for param in model.parameters())
    ctx.store.event(ctx.key, "environment", dict(estimate=plan, precision=precision,
                    parameters=count, trainable=sum(param.numel() for param in optimized),
                    revision=p["revision"], torch=str(torch.__version__), attempt=job["attempt"]))
    started, elapsed = time.monotonic(), state["elapsed"]
    effective = cfg["batch_size"] * cfg["accumulation"]
    per_epoch = math.ceil(len(training)/effective)
    check(state["step"] == state["epoch"] * per_epoch + math.ceil(state["seen"]/effective),
          "Положение в точке не совпадает с выборкой.")
    status = "run"
    save_requested = False

    def poll(*_):
        nonlocal status, save_requested
        action = ctx.control()
        if action in ("pause", "stop"):
            status = action
        elif action == "save":
            save_requested = True
        return status != "run"

    def snapshot():
        nonlocal save_requested
        state["elapsed"] = elapsed + time.monotonic() - started
        state["scaler"] = scaler.state_dict()
        save_checkpoint(ctx, model, optimizer, state)
        save_requested = False

    def metric(lr, epoch, value, scores=None):
        duration = elapsed + time.monotonic() - started
        processed = state["epoch"] * len(training) + state["seen"]
        step = state["step"]
        log = dict(type="metric", step=step, steps=steps, epoch=epoch, epochs=cfg["epochs"], lr=lr,
                   loss=value, elapsed=duration, eta=duration * (steps-step) / max(1, step),
                   images_per_second=processed / max(duration, .000001), precision_mode=precision)
        if scores:
            log.update({k: v for k, v in scores.items() if isinstance(v, (int, float))})
        return log

    def learning_rate(step):
        if cfg["scheduler"] == "constant":
            return cfg["learning_rate"]
        factor = .55 + .45 * math.cos(math.pi * step / max(1, steps-1))
        return cfg["learning_rate"] * factor

    primary = {"classification": "accuracy", "detection": "map50", "segmentation": "iou"}[cfg["task"]]
    while state["epoch"] < cfg["epochs"] and not poll():
        epoch = state["epoch"] + 1
        order = training.copy()
        random.Random(cfg["seed"] + epoch).shuffle(order)
        model.train()
        if cfg["freeze"]:
            model.encoder.eval()
        while state["seen"] < len(order) and not poll():
            chunk = order[state["seen"]:state["seen"] + effective]
            lr = learning_rate(state["step"])
            optimizer.param_groups[0]["lr"] = lr
            optimizer.zero_grad(set_to_none=True)
            batch_loss = 0.
            for off in range(0, len(chunk), cfg["batch_size"]):
                micro = chunk[off:off+cfg["batch_size"]]
                images, targets = data.batch(micro, device, epoch)
                with torch.autocast(device_type="cpu" if device == "cpu" else "cuda",
                                    dtype=torch.bfloat16 if precision == "bf16" else torch.float16,
                                    enabled=precision != "fp32"):
                    output = model(images)
                    objective = loss(cfg["task"], output, targets) * (len(micro)/len(chunk))
                batch_loss += objective.detach().item()
                check(math.isfinite(batch_loss), "Ошибка обучения стала неконечной. Снизьте темп или выберите FP32.")
                scaler.scale(objective).backward()
            scaler.unscale_(optimizer)
            norm = torch.nn.utils.clip_grad_norm_(optimized, 5.)
            check(bool(torch.isfinite(norm)), "Градиенты переполнены. Уменьшите скорость обучения или выберите FP32.")
            scaler.step(optimizer)
            scaler.update()
            state["step"] += 1
            state["seen"] += len(chunk)
            state["loss_sum"] += batch_loss * len(chunk)
            if state["seen"] < len(order):
                ctx.emit(metric(lr, epoch, batch_loss))
                if save_requested or state["step"] % cfg["save_every"] == 0:
                    snapshot()
        if status != "run":
            break
        scores, sample = evaluate(model, data, validation, device, cfg["batch_size"], cfg["threshold"], poll)
        if status != "run":
            break
        avg = state["loss_sum"] / len(order)
        state.update(epoch=epoch, loss_sum=0., seen=0)
        log = metric(learning_rate(state["step"]-1), epoch, avg, scores)
        state["last"] = log
        ctx.emit(log)
        ctx.store.event(ctx.key, "vision_scores", dict(step=state["step"], metrics=scores))
        ctx.emit(dict(type="sample", step=state["step"], **sample))
        if (scores[primary], -scores["val_loss"]) > (state["best_score"], -state["best_loss"]):
            slot = (state["best_slot"]+1) % 2
            best_info = write_model(ctx.run_dir, model, cfg, f"best-{slot}")
            state.update(best_loss=scores["val_loss"], best_score=scores[primary],
                         best_slot=slot, best_step=state["step"], best_sha256=best_info["sha256"])
        snapshot()
    if status != "run":
        snapshot()
        return dict(status="paused" if status == "pause" else "stopped", step=state["step"],
                    epoch=state["epoch"], elapsed=state["elapsed"])
    best, exported_config = read_model(ctx.run_dir, f"best-{state['best_slot']}")
    if p.get("weights") or p.get("download") or (p.get("base") and
            store.item(p["base"], "vision_model")["meta"].get("backbone_origin") == ORIGIN):
        exported_config["backbone_origin"] = ORIGIN
    out = store.directory("vision_model", p["output_id"])
    out.mkdir(exist_ok=True)
    meta = write_model(out, best, exported_config)
    meta.update(parameters=count, dataset=p["dataset"], revision=p["revision"], job_id=ctx.key,
                step=state["best_step"], score=state["best_score"], metric=primary,
                precision=precision, weights="best", base=p.get("base"), pets=p.get("pets"),
                tests=len(data.indices("test")))
    key = store.register("vision_model", job["name"], out, meta, key=p["output_id"], replace=True)
    return dict(item_id=key, best_step=state["best_step"], best_score=state["best_score"],
                metric=primary, step=state["step"], elapsed=state["elapsed"], precision=precision)
