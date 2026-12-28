"""Forge Vision registry entry. All neural network imports are confined to workers."""
import json

from ..images import image_digest, load_image, preview
from ..paths import PROJECT, identifier, local_path, managed
from ..planning import card_for, check_resources
from . import dataset
from .config import estimate, predict_params, source_card, training_params
from .schema import check, choice, code, integer


def prepare(store, kind, params):
    if kind == "vision_import":
        if "model_path" in params:
            path = local_path(params["model_path"])
            check(path.is_dir(), "Выберите папку экспорта модели Forge Vision.")
            return dict(model_path=str(path)), "cpu"
        return dataset.options(params), "cpu"
    if kind == "vision_train":
        p = training_params(store, params)
        return p, p["train"]["device"]
    if kind == "vision_predict":
        return predict_params(store, params)
    if kind == "vision_export":
        if params.get("model"):
            item = store.item(params["model"], "vision_model")
            return dict(model=item["id"], format="safetensors"), "cpu"
        item = store.item(params["dataset"], "vision_dataset")
        fmt = choice(params.get("format", "forge"), ("forge", "coco", "yolo", "masks"))
        return dict(dataset=item["id"], revision=item["meta"]["revision"], format=fmt), "cpu"
    raise ValueError("Неизвестная задача распознавания.")


def export(ctx):
    p, store, job = ctx.job["params"], ctx.store, ctx.job
    root = store.directory("export", p["output_id"])
    root.mkdir(exist_ok=True)
    if "model" in p:
        from .weights import read_model, write_model

        model, config = read_model(store.path_for(p["model"], "vision_model"))
        meta = write_model(root, model, config)
        meta.update(model=p["model"])
    else:
        from .exchange import export_labels

        source = store.path_for(p["dataset"], "vision_dataset")
        data = dataset.read_index(source, p["revision"])
        export_labels(ctx, source, data, root, p["format"])
        meta = dict(dataset=p["dataset"], format=p["format"], revision=p["revision"], count=len(data["rows"]))
    store.register("export", job["name"], root, meta, key=p["output_id"], replace=True)
    return dict(item_id=p["output_id"], path=str(root), format=p["format"])


def run(ctx):
    job = ctx.job
    kind, raw = job["kind"], job["params"]
    if kind == "vision_train":
        p = training_params(ctx.store, raw, pinned=True, resume=job["attempt"] > 1)
        device = p["train"]["device"]
    elif kind == "vision_predict":
        p, device = predict_params(ctx.store, {**raw, "device": job["device"]})
    else:
        p, device = prepare(ctx.store, kind, raw)
        if kind == "vision_export" and "dataset" in p:
            p["revision"] = code(raw["revision"])
    check(device == job["device"])
    p["output_id"] = identifier(raw["output_id"])
    job["params"] = {**p, **{key: raw[key] for key in ("limits", "tariff") if key in raw}}
    if kind == "vision_import":
        if "model_path" in p:
            from .weights import import_model
            return import_model(ctx)
        return dataset.import_dataset(ctx)
    if kind == "vision_train":
        plan = estimate(p)
        hardware = ctx.monitor.sample()
        check_resources(ctx.store, plan, ctx.limits, card_for(job["device"], hardware))
        ctx.stage("Загрузка движка")
        from .train import train
        return train(ctx)
    if kind == "vision_predict":
        from .runtime import predict
        return predict(ctx)
    if kind == "vision_export":
        return export(ctx)
    raise ValueError("Неизвестная задача распознавания.")


def latest(store, key):
    with store.connection() as db:
        def entry(kind):
            raw = db.execute("SELECT payload FROM events WHERE job=? AND kind=? ORDER BY seq DESC LIMIT 1",
                             (key, kind)).fetchone()
            return json.loads(raw[0]) if raw else {}
        return {"sample": entry("sample"), **entry("vision_scores")}


def picture(store, params):
    job = store.job(params["id"])
    check(job["kind"] == "vision_predict" and job["status"] == "completed")
    predictions = job["result"]["predictions"]
    index = integer(params.get("index", 0), 0, len(predictions)-1)
    if "paths" in job["params"]:
        image = load_image(job["params"]["paths"][index])
        check(image_digest(image) == predictions[index]["hash"], "Изображение изменилось. Повторите проверку.")
    else:
        model = store.item(job["params"]["model"], "vision_model")["meta"]
        root = store.path_for(model["dataset"], "vision_dataset")
        rows = dataset.read_index(root, model["revision"])["rows"]
        image = dataset.verify_row(root, rows[integer(predictions[index]["index"], 0, len(rows)-1)])
    return dict(image=preview(image, 1280))


def action(studio, action, p):
    store = studio.store
    if action == "vision_source":
        return source_card(store)
    if action == "vision_example":
        pets = p.get("task") == "classification"
        photos = ([load_image(managed(PROJECT, "examples/pets/" + path)) for path in ("cats/01.jpg", "dogs/15.jpg")]
                  if pets else [dataset.shapes_demo(42, idx)[0] for idx in (2, 5)])
        return {"images": [preview(pic, 380) for pic in photos]}
    if action in ("vision_thumbnail", "vision_page", "vision_row", "vision_augment"):
        return dataset.show(store, action, p)
    if action == "vision_save":
        return dataset.edit(store, p)
    if action == "vision_estimate":
        return estimate(training_params(store, p, estimate_only=True), studio.monitor.current)
    if action == "vision_sample":
        key = identifier(p["id"])
        check(store.job(key)["kind"] == "vision_train")
        return latest(store, key)
    if action == "vision_picture":
        return picture(store, p)
    if action in ("vision_session", "vision_frame", "vision_end"):
        from .live import command
        return command(studio, action, p)
    raise ValueError("Неизвестная команда распознавания.")
