"""Validation without a GPU extension. Rows are ground truth and columns predictions."""
import numpy as np


def overlap(a, b):
    a, b = np.asarray(a).reshape(-1, 4), np.asarray(b).reshape(-1, 4)
    left = np.maximum(a[:, None, :2], b[None, :, :2])
    right = np.minimum(a[:, None, 2:], b[None, :, 2:])
    intersection = np.prod(np.maximum(right - left, 0), axis=-1)
    first, second = np.prod(a[:, 2:] - a[:, :2], axis=-1), np.prod(b[:, 2:] - b[:, :2], axis=-1)
    return intersection / np.maximum(first[:, None] + second[None, :] - intersection, 1e-12)


def suppression(boxes, scores, labels, threshold=.45, max_count=100):
    """Class-aware NMS with a bounded number of returned boxes per image."""
    order = np.argsort(-scores, kind="stable")[:1000]
    accepted = []
    while len(order) and len(accepted) < max_count:
        top = order[0]
        accepted.append(int(top))
        rest = order[1:]
        if not len(rest):
            break
        ious = overlap(boxes[top], boxes[rest])[0]
        order = rest[(labels[rest] != labels[top]) | (ious <= threshold)]
    return accepted


def summary(matrix, task):
    seg, det = task == "segmentation", task == "detection"
    pick = slice(1, None) if seg else slice(None, -1) if det else slice(None)
    tp = np.diag(matrix)[pick]
    actual, predicted = matrix.sum(1)[pick], matrix.sum(0)[pick]
    precision = tp / np.maximum(1, predicted)
    recall = tp / np.maximum(1, actual)
    f1 = 2 * tp / np.maximum(1, predicted + actual)
    iou = tp / np.maximum(1, actual + predicted - tp)
    active = (predicted + actual) > 0

    def mean(values):
        return float(values[active].mean()) if active.any() else 0.

    scores = dict(precision=mean(precision), recall=mean(recall), f1=mean(f1),
                  confusion=matrix.tolist(), support=actual.tolist())
    if not det:
        scores["accuracy"] = float(np.trace(matrix) / max(1, matrix.sum()))
    if seg:
        scores["iou"] = mean(iou)
    return scores


def interpolated_ap(matches, total):
    """101-point interpolated precision over a descending score sweep."""
    if not len(matches):
        return 0.
    true = np.cumsum(matches)
    precision = true / np.arange(1, len(true) + 1)
    envelope = np.maximum.accumulate(precision[::-1])[::-1]
    indices = np.searchsorted(true / total, np.arange(101) / 100, side="left")
    return float(np.append(envelope, 0.)[indices].mean())


class DetectionScores:
    """AP on 0.50:0.05:0.95 IoUs, plus thresholded counts including wrong labels and missed objects."""
    thresholds = np.arange(50, 96, 5) / 100

    def __init__(self, count, threshold=.25):
        self.count, self.threshold = count, threshold
        self.matrix = np.zeros((count+1, count+1), dtype=np.int64)
        self.support = np.zeros(count, dtype=np.int64)
        self.entries = [[] for _ in range(count)]
        self.ious = []

    def add(self, detections, objects):
        actual = np.asarray([obj["label"] for obj in objects], dtype=int)
        self.support += np.bincount(actual, minlength=self.count)
        detections = sorted(detections, key=lambda row: -row["score"])
        ious = overlap([d["box"] for d in detections], [obj["box"] for obj in objects])
        used = np.zeros((len(self.thresholds), len(objects)), dtype=bool)
        claimed = np.zeros(len(objects), dtype=bool)
        for detection, iou in zip(detections, ious):
            label, score = detection["label"], detection["score"]
            matches = np.zeros(len(self.thresholds), dtype=bool)
            if len(actual):
                eligible = np.where((actual == label)[None, :] & ~used, iou[None, :], -1.)
                targets = eligible.argmax(1)
                matches = eligible.max(1) >= self.thresholds
                used[matches, targets[matches]] = True
            self.entries[label].append((score, matches))
            if score >= self.threshold:
                valid = ~claimed & (iou >= .5)
                if valid.any():
                    target = int(np.argmax(iou * valid))
                    claimed[target] = True
                    self.matrix[actual[target], label] += 1
                    if label == actual[target]:
                        self.ious.append(float(iou[target]))
                else:
                    self.matrix[-1, label] += 1
        self.matrix[:-1, -1] += np.bincount(actual[~claimed], minlength=self.count)

    def finish(self):
        maps = []
        for support, entries in zip(self.support, self.entries):
            if support:
                matches = [m for _, m in sorted(entries, key=lambda e: -e[0])]
                maps.append([interpolated_ap([m[i] for m in matches], int(support))
                             for i in range(len(self.thresholds))])
        scores = summary(self.matrix, "detection")
        scores.update(map50=float(np.mean(maps, axis=0)[0]) if maps else 0.,
                      map=float(np.mean(maps)) if maps else 0.,
                      iou=float(np.mean(self.ious)) if self.ious else 0.)
        return scores
