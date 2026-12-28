"""Two local encoders and task heads. This module is imported only by compute workers."""
from contextlib import contextmanager, nullcontext
import math

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from .metrics import suppression
from .schema import check

ANCHORS = (.10, .28, .58)


def pixel_tensor(image):
    a = np.array(image, dtype=np.float32) / 255.
    a -= np.array((.485, .456, .406), dtype=np.float32)
    a /= np.array((.229, .224, .225), dtype=np.float32)
    return torch.from_numpy(a.transpose(2, 0, 1)).contiguous()


class Conv(nn.Sequential):
    def __init__(self, source, target, stride=1):
        super().__init__(nn.Conv2d(source, target, 3, stride, 1, bias=False),
                         nn.GroupNorm(4, target), nn.SiLU())


class Small(nn.Module):
    channels = (16, 24, 48)
    last = 48

    def __init__(self):
        super().__init__()
        self.stem = nn.Sequential(Conv(3, 16, 2), Conv(16, 16))
        self.second = nn.Sequential(Conv(16, 24, 2), Conv(24, 24))
        self.last_block = nn.Sequential(Conv(24, 48, 2), Conv(48, 48))

    def forward(self, image):
        fine = self.stem(image)
        middle = self.second(fine)
        coarse = self.last_block(middle)
        return fine, middle, coarse, coarse


class Residual(nn.Module):
    def __init__(self, source, target, stride=1):
        super().__init__()
        self.conv1 = nn.Conv2d(source, target, 3, stride, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(target)
        self.conv2 = nn.Conv2d(target, target, 3, 1, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(target)
        self.downsample = nn.Identity() if source == target else nn.Sequential(
            nn.Conv2d(source, target, 1, stride, bias=False), nn.BatchNorm2d(target))

    def forward(self, x):
        y = F.relu(self.bn1(self.conv1(x)))
        return F.relu(self.downsample(x) + self.bn2(self.conv2(y)))


class ResNet18(nn.Module):
    """ResNet v1, four stages of two residual blocks. Exposes skip maps for dense prediction."""
    channels = (64, 64, 896)
    last = 512

    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 64, 7, 2, 3, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        self.layer1 = nn.Sequential(Residual(64, 64), Residual(64, 64))
        self.layer2 = nn.Sequential(Residual(64, 128, 2), Residual(128, 128))
        self.layer3 = nn.Sequential(Residual(128, 256, 2), Residual(256, 256))
        self.layer4 = nn.Sequential(Residual(256, 512, 2), Residual(512, 512))
        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.kaiming_normal_(module.weight, mode="fan_out")

    def forward(self, image):
        fine = F.relu(self.bn1(self.conv1(image)))
        middle = self.layer1(F.max_pool2d(fine, 3, 2, 1))
        coarse = self.layer2(middle)
        stage = self.layer3(coarse)
        context = self.layer4(stage)
        dense = torch.cat((coarse, F.interpolate(stage, scale_factor=2), F.interpolate(context, scale_factor=4)), 1)
        return fine, middle, dense, context


@contextmanager
def _restore_batch_stats(encoder):
    # Recomputed activations must not update BatchNorm twice.
    values = [(t, t.clone()) for t in encoder.buffers()]
    try:
        yield
    finally:
        with torch.no_grad():
            for value, snapshot in values:
                value.copy_(snapshot)


class VisionNet(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.task = config["task"]
        self.classes = len(config["classes"])
        self.encoder = ResNet18() if config["architecture"] == "resnet18" else Small()
        self.use_checkpoint = False
        fine, middle, coarse = self.encoder.channels
        if self.task == "classification":
            self.head = nn.Linear(self.encoder.last, self.classes)
        elif self.task == "detection":
            self.head = nn.Sequential(Conv(coarse, 48), Conv(48, 48),
                                      nn.Conv2d(48, len(ANCHORS) * (self.classes + 5), 1))
            with torch.no_grad():
                self.head[-1].bias.view(len(ANCHORS), -1)[:, 0] = -2.5
        else:
            self.up1 = Conv(coarse, 32)
            self.up2 = Conv(32 + middle, 24)
            self.head = nn.Sequential(Conv(24 + fine, 16), nn.Conv2d(16, self.classes + 1, 1))

    def forward(self, image):
        if self.use_checkpoint and self.training and self.encoder.training:
            features = checkpoint(self.encoder, image, use_reentrant=False,
                                  context_fn=lambda: (nullcontext(), _restore_batch_stats(self.encoder)))
        else:
            features = self.encoder(image)
        fine, middle, coarse, final = features
        if self.task == "classification":
            return self.head(final.mean((2, 3)))
        if self.task == "detection":
            logits = self.head(coarse).permute(0, 2, 3, 1)
            return logits.reshape(*logits.shape[:3], len(ANCHORS), 5 + self.classes)
        decoded = F.interpolate(self.up1(coarse), scale_factor=2, mode="bilinear", align_corners=False)
        decoded = F.interpolate(self.up2(torch.cat((decoded, middle), 1)), scale_factor=2,
                                mode="bilinear", align_corners=False)
        return F.interpolate(self.head(torch.cat((decoded, fine), 1)), scale_factor=2,
                             mode="bilinear", align_corners=False)


def _decode(raw):
    """Normalized xyxy. The sigmoid offset extends half a cell in either direction."""
    side = raw.shape[1]
    y, x = torch.meshgrid(torch.arange(side, device=raw.device), torch.arange(side, device=raw.device),
                          indexing="ij")
    grid = torch.stack((x, y), -1)[None, :, :, None, :]
    centers = (grid + raw[..., 1:3].sigmoid() * 2 - .5) / side
    anchors = raw.new_tensor(ANCHORS).view(1, 1, 1, -1, 1)
    sizes = 4 * raw[..., 3:5].sigmoid().square() * anchors
    return torch.cat((centers - sizes/2, centers + sizes/2), -1)


def _match(objects, side):
    # Allocate one of three scales, allowing adjacent cells to represent overlapping centers.
    used = set()
    for obj in objects:
        x, y, x2, y2 = obj["box"]
        gx, gy = side * (x+x2)/2, side * (y+y2)/2
        scale = max(.0001, math.sqrt((x2-x) * (y2-y)))
        candidates = []
        for v in range(max(0, int(gy)-1), min(side, int(gy)+2)):
            for u in range(max(0, int(gx)-1), min(side, int(gx)+2)):
                if abs(u+.5-gx) >= 1 or abs(v+.5-gy) >= 1:
                    continue
                for index, anchor in enumerate(ANCHORS):
                    if (v, u, index) not in used and max(x2-x, y2-y) < 4*anchor:
                        cost = abs(math.log(anchor/scale)) + 2 * math.hypot(u+.5-gx, v+.5-gy)
                        candidates.append((cost, v, u, index))
        check(bool(candidates), "Слишком много объектов с общим центром. Увеличьте разрешение или разделите кадр.")
        _, v, u, index = min(candidates)
        used.add((v, u, index))
        yield v, u, index, obj


def _giou(predicted, boxes):
    def area(rect):
        return (rect[:, 2:] - rect[:, :2]).clamp(min=0).prod(1)

    lower = torch.maximum(predicted[:, :2], boxes[:, :2])
    upper = torch.minimum(predicted[:, 2:], boxes[:, 2:])
    intersection = (upper - lower).clamp(min=0).prod(1)
    union = area(predicted) + area(boxes) - intersection
    envelope = (torch.maximum(predicted[:, 2:], boxes[:, 2:]) -
                torch.minimum(predicted[:, :2], boxes[:, :2])).prod(1)
    return intersection / union.clamp(min=1e-8) - (envelope-union) / envelope.clamp(min=1e-8)


def detection_loss(raw, targets):
    raw = raw.float()
    positions, boxes, labels = [], [], []
    for batch, objects in enumerate(targets):
        for v, u, anchor, obj in _match(objects, raw.shape[1]):
            positions.append([batch, v, u, anchor])
            boxes.append(obj["box"])
            labels.append(obj["label"])
    logits = raw[..., 0]
    known = torch.zeros_like(logits)
    box_loss = logits.new_zeros(())
    category_loss = logits.new_zeros(())
    if positions:
        index = tuple(torch.tensor(positions, device=raw.device).T)
        known[index] = 1
        predicted, truth = _decode(raw)[index], raw.new_tensor(boxes)
        box_loss = 1 - _giou(predicted, truth).mean() + 2 * F.l1_loss(predicted, truth)
        category_loss = F.cross_entropy(raw[index][..., 5:], torch.tensor(labels, device=raw.device))
    # Focal weighting prevents nearly empty grid cells from dominating the objectness objective.
    bce = F.binary_cross_entropy_with_logits(logits, known, reduction="none")
    weights = (logits.sigmoid()-known).square()
    confidence = (bce * weights).sum() / max(len(positions), len(targets))
    return confidence + category_loss + 3 * box_loss


def loss(task, output, targets):
    if task == "detection":
        return detection_loss(output, targets)
    if task == "classification":
        return F.cross_entropy(output.float(), targets)
    weights = output.new_ones(output.shape[1], dtype=torch.float32)
    weights[0] = .25
    return F.cross_entropy(output.float(), targets, weight=weights)


def decode_detections(output, threshold=.001):
    raw = output.float()
    boxes = _decode(raw).clamp(0, 1)
    classes, labels = raw[..., 5:].softmax(-1).max(-1)
    scores = raw[..., 0].sigmoid() * classes
    results = []
    for b, s, c in zip(boxes.cpu().numpy(), scores.cpu().numpy(), labels.cpu().numpy()):
        valid = (s >= threshold) & (b[..., 2] > b[..., 0]) & (b[..., 3] > b[..., 1])
        b, s, c = b[valid], s[valid], c[valid]
        accepted = suppression(b, s, c)
        results.append([dict(label=int(c[i]), box=b[i].tolist(), score=float(s[i])) for i in accepted])
    return results
