"""Image generation module. Only the worker loads the numeric engine."""
from pathlib import Path

from forge.images import atomic_bytes, atomic_json, image_digest, load_image, preview
from forge.ml.checkpoints import read_json
from forge.paths import identifier, managed

from . import dataset
from .settings import (BAD_DATA, DATA, MODEL, RESULT, bounded, edit_record, estimate,
                       prepare, require, validate_sample, validate_train)

__all__ = ["action", "prepare", "run"]


def _recipe(store, item):
    folder = Path(item["path"])
    params = read_json(managed(folder, "settings.json"), 2 << 20)
    meta = item["meta"]
    require(params.get("model") == meta["model"] and params.get("adapter") == meta["adapter"] and
            params.get("source") == (None if meta["mode"] == "text" else {"item": item["id"], "input": True}),
            BAD_DATA)
    return validate_sample(store, params)


def action(studio, action, p):
    store = studio.store
    if action == "imaging_encoder_info":
        from .encoders import describe_encoder
        return describe_encoder(store, identifier(p["id"]))
    if action == "imaging_encoder_preview":
        from .encoders import inspect_source
        return inspect_source(p.get("path"), store=store)
    if action == "imaging_demo":
        return {"images": [preview(dataset.demo_picture(i, True)[0], 192) for i in (0, 4, 8)]}
    if action == "imaging_model_preview":
        from .settings import preview_model
        return preview_model(store, p)
    if action == "imaging_dataset":
        return dataset.page(store, p)
    if action == "imaging_thumbnail":
        return dataset.thumbnail(store, p)
    if action == "imaging_recipe":
        return _recipe(store, store.item(p["id"], RESULT))
    if action == "imaging_sample":
        job = store.job(p["id"])
        require(job["kind"] == "imaging_train")
        step = bounded(p["step"], 1, job["params"]["steps"])
        path = managed(store.directory("run", job["id"]), f"sample-{step:06d}.png")
        return {"image": preview(load_image(path), 512)}
    if action == "imaging_source":
        w, h = bounded(p["width"], 8, 16384), bounded(p["height"], 8, 16384)
        require(w*h <= 24_000_000, "Размер превышает 24 мегапикселя. Уменьшите одну из сторон.")
        return {"image": preview(dataset.input_image(store, p["source"], w, h), 1024)}
    if action == "imaging_edit_preview":
        picture = dataset.original(store, p["id"], p["change"])
        return dict(image=preview(picture, 512), width=picture.width, height=picture.height)
    if action == "imaging_estimate":
        params = dict(p)
        automatic = params.pop("automatic", False)
        require(type(automatic) is bool)
        values = validate_train(store, params)
        if automatic:
            hw = studio.monitor.current
            limits = store.settings()
            gpu = next((g for g in hw.get("gpus", []) if f'cuda:{g["index"]}' == values["device"]), None)
            budget = min(hw["ram"]["free"]*.88, (limits.get("ram_gb") or float("inf")) * 2**30)
            vram = min((gpu or {}).get("free", 0) or 0, (limits.get("vram_gb") or float("inf")) * 2**30)
            low, high = 1, min(values["batch_size"], store.item(values["dataset"], DATA)["meta"]["count"])
            while low < high:
                n = (low + high + 1) // 2
                plan = estimate(store, values | {"batch_size": n})
                if plan["ram_bytes"] <= budget and plan["vram_bytes"] <= vram:
                    low = n
                else:
                    high = n - 1
            values["batch_size"] = low
        return estimate(store, values) | {"batch_size": values["batch_size"]}
    raise ValueError("Неизвестная операция с изображениями.")


def _export(ctx, p):
    item = ctx.store.item(p["item"])
    dest = dataset.output_directory(ctx, "export", p["output_id"])
    with dataset.publish(dest) as stage:
        if item["kind"] == MODEL:
            from .bundle import export_model
            export_model(ctx, p, item, stage)
        elif item["kind"] == DATA:
            dataset.export_data(ctx, item, stage)
        else:
            image = load_image(managed(Path(item["path"]), "result.png"))
            require(image_digest(image) == item["meta"]["digest"], BAD_DATA)
            atomic_bytes(stage / "result.png", dataset.png_bytes(image))
            settings = _recipe(ctx.store, item)
            # Do not silently include the input picture or its original path in an export.
            for field in ("model", "adapter"):
                settings[field] = item["meta"][field + "_hash"]
            settings["source"] = item["meta"]["input_digest"]
            atomic_json(stage / "settings.json", settings)
    meta = {"source_id": p["item"], "format": item["kind"], "job_id": ctx.key, "merged": p["merge"]}
    ctx.store.register("export", ctx.job["name"], dest, meta, key=p["output_id"])
    return dict(item_id=p["output_id"], path=str(dest), **meta)


def run(ctx):
    """Repeat validation at the worker boundary. The DB may have changed since submission."""
    job = ctx.job
    p = dict(job["params"])
    output_id = identifier(p.pop("output_id"))
    p.pop("tariff", None)
    p.pop("limits", None)
    if job["attempt"] > 1:
        try:
            existing = ctx.store.item(output_id)
        except ValueError:
            existing = None
        if existing and existing["meta"].get("job_id") == ctx.key:
            return dict(item_id=output_id, path=existing["path"], **existing["meta"])
    validated, device = prepare(ctx.store, job["kind"], p)
    require(device == job["device"])
    validated["output_id"] = output_id
    if job["kind"] == "imaging_encoder_import":
        from .encoders import import_encoder
        return import_encoder(ctx, validated)
    if job["kind"] == "imaging_import":
        if validated["source"] == "model":
            from .bundle import import_model
            return import_model(ctx, validated)
        return dataset.import_data(ctx, validated)
    if job["kind"] == "imaging_export":
        return _export(ctx, validated)
    from .engine import generate, train
    return (train if job["kind"] == "imaging_train" else generate)(ctx, validated)
