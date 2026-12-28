"""Image decoding, bounded preprocessed cache, metrics and prediction shared by offline and live evaluation."""
import base64
from collections import OrderedDict
import io
import math
from pathlib import Path
import random

import numpy as np
from PIL import Image, ImageOps
import torch

from ..data.common import checkpoint
from ..images import image_digest, load_image, preview
from .dataset import augment, read_index, verify_row
from .metrics import DetectionScores, summary
from .net import decode_detections, loss, pixel_tensor
from .schema import bounds, check, integer, raster
from .weights import read_model

COLORS = ((160, 88, 247), (25, 199, 144), (237, 154, 52), (66, 162, 255),
          (249, 86, 145), (7, 186, 207), (202, 198, 77), (202, 127, 84))


class Samples:
    def __init__(self, root, revision, config):
        self.data = read_index(root, revision)
        self.root, self.config = root, config
        check(config["classes"] == self.data["classes"] and config["task"] == self.data["task"],
              "Классы модели и версии датасета не совпадают.")
        self.rows = self.data["rows"]
        self.side = config["size"]
        self.cache = OrderedDict()
        self.capacity = min(4096, (64 << 20) // (3 * self.side**2))

    def indices(self, split):
        return [i for i, row in enumerate(self.rows) if row["split"] == split and row["reviewed"]]

    def original(self, index):
        return verify_row(self.root, self.rows[index])

    def image(self, index):
        if index not in self.cache:
            self.cache[index] = self.original(index).resize((self.side, self.side), Image.Resampling.BILINEAR)
            if len(self.cache) > self.capacity:
                self.cache.popitem(last=False)
        self.cache.move_to_end(index)
        return self.cache[index]

    def sample(self, index, epoch=None):
        image, row, flip = self.image(index), self.rows[index], False
        if epoch is not None:
            rng = random.Random((self.config["seed"] * 1001 + epoch) * 50001 + index)
            image, flip = augment(image, self.config, rng)
        task = self.config["task"]
        if task == "classification":
            target = row["label"]
        elif task == "segmentation":
            mask = raster(row["annotations"], image.size)
            target = np.array(ImageOps.mirror(mask) if flip else mask, dtype=np.int64)
        else:
            target = []
            for annotation in row["annotations"]:
                x1, y1, x2, y2 = bounds(annotation)
                box = [1-x2, y1, 1-x1, y2] if flip else [x1, y1, x2, y2]
                target.append(dict(label=annotation["label"], box=box))
        return pixel_tensor(image), target

    def batch(self, indices, device, epoch=None):
        images, labels = zip(*(self.sample(i, epoch) for i in indices))
        if self.config["task"] != "detection":
            labels = torch.from_numpy(np.array(labels, dtype=np.int64)).to(device)
        return torch.stack(images).to(device), labels


def output_summary(task, labels, output, threshold):
    check(bool(torch.isfinite(output).all()), "Предсказание не является конечным числом. Проверьте веса.")
    result = dict(task=task, classes=labels)
    if task == "classification":
        result["probabilities"] = output[0].float().softmax(-1).cpu().tolist()
    elif task == "detection":
        result["detections"] = decode_detections(output[:1], threshold)[0]
    else:
        mask = output[0].float().argmax(0).cpu().numpy()
        palette = [(0, 0, 0, 0)] + [(*COLORS[i % len(COLORS)], 146) for i in range(len(labels))]
        rgba = np.asarray(palette, dtype=np.uint8)[mask]
        buffer = io.BytesIO()
        Image.fromarray(rgba).save(buffer, format="PNG")
        result["overlay"] = "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")
        result["areas"] = (np.bincount(mask.ravel(), minlength=len(labels)+1)[1:] / mask.size).tolist()
    return result


@torch.inference_mode()
def single(model, cfg, image, threshold=.25, device="cpu"):
    size = cfg["size"]
    image = image.resize((size, size), Image.Resampling.BILINEAR)
    output = model(pixel_tensor(image)[None].to(device))
    return output_summary(cfg["task"], cfg["classes"], output, threshold)


@torch.inference_mode()
def evaluate(model, stream, indices, device, batch_size, threshold, control):
    check(indices, "В этой выборке нет проверенных изображений.")
    model.eval()
    cfg, count = stream.config, len(stream.config["classes"])
    task = cfg["task"]
    classes = count + int(task == "segmentation")
    matrix = np.zeros((classes, classes), dtype=np.int64)
    detector = DetectionScores(count, threshold) if task == "detection" else None
    # Keep one stable example across epochs and prefer a frame close to the
    # monitor's aspect ratio. The preview choice never depends on predictions.
    example = min(indices, key=lambda i: abs(stream.rows[i]["width"] / stream.rows[i]["height"] - 1.45))
    loss_sum, sample = 0., None
    for at in range(0, len(indices), batch_size):
        if control(at, len(indices)):
            return None, None
        chunk = indices[at:at+batch_size]
        images, targets = stream.batch(chunk, device)
        output = model(images)
        value = float(loss(task, output, targets))
        check(math.isfinite(value), "Ошибка проверки стала неконечной. Уменьшите скорость обучения.")
        loss_sum += len(chunk) * value
        if detector:
            for found, expected in zip(decode_detections(output), targets):
                detector.add(found, expected)
        else:
            pairs = (targets * classes + output.argmax(1)).reshape(-1).cpu().numpy()
            matrix += np.bincount(pairs, minlength=classes**2).reshape(classes, classes)
        if example in chunk:
            row = stream.rows[example]
            where = chunk.index(example)
            prediction = output_summary(task, cfg["classes"], output[where:where+1], threshold)
            sample = dict(name=row["name"], image=preview(stream.original(example), 768),
                          prediction=prediction, expected=row["label"], index=example)
    scores = detector.finish() if detector else summary(matrix, task)
    scores["val_loss"] = loss_sum / len(indices)
    scores["evaluated"] = len(indices)
    return scores, sample


def predict(ctx):
    p, device, store = ctx.job["params"], ctx.job["device"], ctx.store
    ctx.stage("Загрузка модели распознавания")
    item = store.item(p["model"], "vision_model")
    model, cfg = read_model(Path(item["path"]))
    check(device == "cpu" or torch.cuda.is_available(), "CUDA недоступна. Выберите CPU.")
    model.to(device)

    def report(at, n):
        checkpoint(ctx.control)
        ctx.emit(dict(stage="Проверка модели", done=at, total=n))

    if "paths" in p:
        predictions = []
        for i, path in enumerate(p["paths"]):
            report(i, len(p["paths"]))
            image = load_image(path)
            result = single(model, cfg, image, p["threshold"], device)
            predictions.append(dict(name=Path(path).name, prediction=result, hash=image_digest(image)))
        return dict(predictions=predictions, count=len(predictions), model=item["id"])
    meta = item["meta"]
    stream = Samples(store.path_for(meta["dataset"], "vision_dataset"), meta["revision"], cfg)
    if "index" in p:
        index = integer(p["index"], 0, len(stream.rows)-1)
        result = single(model, cfg, stream.original(index), p["threshold"], device)
        return dict(predictions=[dict(index=index, name=stream.rows[index]["name"], prediction=result,
                                      expected=stream.rows[index]["label"])], model=item["id"])
    scores, sample = evaluate(model, stream, stream.indices(p["split"]), device, 1, p["threshold"], report)
    sample.pop("image")
    return dict(predictions=[sample], metrics=scores, count=scores["evaluated"], model=item["id"])
