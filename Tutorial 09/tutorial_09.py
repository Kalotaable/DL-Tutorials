# %% [markdown]
# # Tutorial 9 — Object Detection using SSD & YOLO (Custom Models, PyTorch)
#
# **Objectives:** understand the backbones of SSD and YOLO, their detection heads and prediction layers,
# and implement both from scratch.
#
# The tutorial code is Keras; it is ported to PyTorch (as asked for since Tutorial 6), which also lets
# the training in Parts C and D run on the GPU.
#
# | Part | Content |
# |---|---|
# | A | SSD from scratch — tutorial steps 1–4 |
# | B | YOLO from scratch — tutorial steps 1–4 |
# | C | Task 1: test the models on the data from Tutorial 8, and improve them by adding layers |
# | D | Task 2: one pretrained SSD and one pretrained YOLO, trained and tested on the same data |
# | E | Summary |

# %% [markdown]
# ## Import libraries

# %%
import json
import logging
import math
import os
import random
import shutil
import time
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
from PIL import Image
from torchvision.ops import box_iou, masks_to_boxes, nms

QUICK = os.environ.get("QUICK") == "1"          # smoke-test switch: a couple of epochs only
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("torch", torch.__version__, "| torchvision", torchvision.__version__, "| device:", device)


def seed_everything(seed=0):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def find_up(name: str) -> Path:
    for d in [Path.cwd(), *Path.cwd().parents]:
        if (d / name).exists():
            return d / name
    raise FileNotFoundError(f"'{name}' not found - run tools/prepare_data.py first")


DATA = find_up("data")
os.environ.setdefault("TORCH_HOME", str(DATA / "torch_cache"))   # pretrained weights are cached here
OUT = Path("outputs")
OUT.mkdir(exist_ok=True)

PALETTE = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
plt.rcParams.update({
    "axes.prop_cycle": plt.cycler(color=PALETTE), "lines.linewidth": 2,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "axes.axisbelow": True,
    "grid.color": "#e6e6e6", "grid.linewidth": 0.8, "axes.edgecolor": "#b0b0b0",
    "axes.labelcolor": "#444444", "xtick.color": "#666666", "ytick.color": "#666666",
    "figure.dpi": 110, "savefig.dpi": 150, "savefig.bbox": "tight", "font.size": 10,
})


def count_params(model):
    return sum(p.numel() for p in model.parameters())

# %% [markdown]
# ## Part A — SSD
# ### Step 1 — Define the backbone network
# The backbone is the feature extractor. As in the tutorial a small one is used: three 3×3 convolutions
# (32, 64, 128 channels) with two max-pools, which turns a 300×300 image into a 75×75 feature map.

# %%
def build_backbone():
    """Simple SSD backbone: 300x300x3 -> 75x75x128."""
    return nn.Sequential(
        nn.Conv2d(3, 32, 3, padding=1), nn.ReLU(inplace=True),
        nn.MaxPool2d(2),
        nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(inplace=True),
        nn.MaxPool2d(2),
        nn.Conv2d(64, 128, 3, padding=1), nn.ReLU(inplace=True),
    )

# %% [markdown]
# ### Step 2 — Define the SSD prediction head
# Every feature map gets two heads:
#
# * **classification head** — class scores for each default (anchor) box;
# * **bounding-box head** — 4 coordinates for each default box.
#
# Each feature-map cell predicts `num_boxes` boxes with different aspect ratios. The outputs are
# reshaped to `(batch, cells × num_boxes, num_classes)` and `(batch, cells × num_boxes, 4)`.

# %%
class SSDHead(nn.Module):
    def __init__(self, in_channels, num_classes, num_boxes):
        super().__init__()
        self.num_classes = num_classes
        self.class_head = nn.Conv2d(in_channels, num_boxes * num_classes, 3, padding=1)
        self.box_head = nn.Conv2d(in_channels, num_boxes * 4, 3, padding=1)        # 4 values for (x, y, w, h)

    def forward(self, x):
        b = x.shape[0]
        # NCHW -> NHWC so that the reshape groups the values of one box together (Keras is NHWC already)
        class_out = self.class_head(x).permute(0, 2, 3, 1).reshape(b, -1, self.num_classes)
        box_out = self.box_head(x).permute(0, 2, 3, 1).reshape(b, -1, 4)
        return class_out, box_out

# %% [markdown]
# ### Step 3 — Multi-scale feature maps
# SSD detects objects of different sizes by attaching heads to feature maps of several resolutions.
# After each head the feature map is down-sampled with a stride-2 convolution: 75×75 → 38×38 → 19×19.

# %%
class SSDModel(nn.Module):
    """backbone -> [head, downsample] x scales -> concatenated class and box predictions."""

    def __init__(self, backbone, downsamplers, channels, num_classes=21, num_boxes=6):
        super().__init__()
        self.backbone = backbone
        self.downsamplers = nn.ModuleList(downsamplers)              # one between consecutive scales
        self.heads = nn.ModuleList([SSDHead(c, num_classes, num_boxes) for c in channels])
        self.num_classes, self.num_boxes = num_classes, num_boxes
        self.feature_sizes = []

    def forward(self, x):
        x = self.backbone(x)
        class_outputs, box_outputs, self.feature_sizes = [], [], []
        for i, head in enumerate(self.heads):
            class_head, box_head = head(x)
            class_outputs.append(class_head)
            box_outputs.append(box_head)
            self.feature_sizes.append(x.shape[-1])
            if i < len(self.downsamplers):
                x = self.downsamplers[i](x)                          # downsample for the next scale
        return torch.cat(class_outputs, dim=1), torch.cat(box_outputs, dim=1)


def build_ssd_model(num_classes=21, num_boxes=6):
    """The tutorial SSD: 3 scales, 128 channels each."""
    downsamplers = [nn.Conv2d(128, 128, 3, stride=2, padding=1) for _ in range(2)]
    return SSDModel(build_backbone(), downsamplers, channels=[128, 128, 128],
                    num_classes=num_classes, num_boxes=num_boxes)


ssd_model = build_ssd_model()
print(ssd_model)
print(f"\nTotal parameters: {count_params(ssd_model):,}")

# %% [markdown]
# ### Step 4 — Generate dummy data for testing

# %%
ssd_input = torch.rand(1, 3, 300, 300)                   # PyTorch is channels-first: (1, 3, 300, 300)
with torch.no_grad():
    ssd_class_pred, ssd_box_pred = ssd_model(ssd_input)

print("SSD Class Prediction Shape:", tuple(ssd_class_pred.shape))
print("SSD Box Prediction Shape:", tuple(ssd_box_pred.shape))
print("feature maps:", ssd_model.feature_sizes,
      "->", " + ".join(f"{s}x{s}x6" for s in ssd_model.feature_sizes),
      "=", sum(s * s * 6 for s in ssd_model.feature_sizes), "boxes")

# %% [markdown]
# The model predicts 21 class scores and 4 coordinates for each of the 44 580 default boxes
# (75² + 38² + 19² cells × 6 boxes).
#
# ## Part B — YOLO
# ### Step 1 — Define the backbone (feature extractor)
# YOLO normally uses Darknet. The tutorial's light version has five `conv → max-pool` stages
# (32 → 64 → 128 → 256 → 512 channels); a 416×416 image becomes a 13×13 grid.

# %%
def build_yolo_backbone():
    """Simple YOLO backbone: 416x416x3 -> 13x13x512."""
    layers, cin = [], 3
    for cout in (32, 64, 128, 256, 512):
        layers += [nn.Conv2d(cin, cout, 3, stride=1, padding=1), nn.ReLU(inplace=True), nn.MaxPool2d(2)]
        cin = cout
    return nn.Sequential(*layers)

# %% [markdown]
# ### Step 2 — Define the YOLO head (detection layer)
# YOLO divides the image into an S×S grid (13×13 here). Each cell predicts `num_boxes` boxes (3), and
# each box has 4 coordinates (x, y, w, h), 1 confidence score and C class probabilities (20 for Pascal VOC),
# so the head is a 1×1 convolution with `num_boxes × (5 + num_classes)` output channels.

# %%
class YOLOHead(nn.Module):
    def __init__(self, in_channels, num_classes, num_boxes):
        super().__init__()
        self.num_classes, self.num_boxes = num_classes, num_boxes
        num_outputs = num_boxes * (num_classes + 5)       # 5 = 4 box coordinates + 1 confidence score
        self.conv = nn.Conv2d(in_channels, num_outputs, 1)

    def forward(self, x):
        b, _, s, _ = x.shape
        yolo_output = self.conv(x).permute(0, 2, 3, 1)                    # (batch, S, S, outputs)
        return yolo_output.reshape(b, s, s, self.num_boxes, self.num_classes + 5)

# %% [markdown]
# ### Step 3 — Combine backbone and YOLO head to build the YOLO model

# %%
class YOLOModel(nn.Module):
    def __init__(self, backbone, in_channels=512, num_classes=20, num_boxes=3):
        super().__init__()
        self.backbone = backbone
        self.head = YOLOHead(in_channels, num_classes, num_boxes)

    def forward(self, x):
        return self.head(self.backbone(x))


def build_yolo_model(num_classes=20, num_boxes=3):
    return YOLOModel(build_yolo_backbone(), 512, num_classes, num_boxes)


yolo_model = build_yolo_model()
print(yolo_model)
print(f"\nTotal parameters: {count_params(yolo_model):,}")

# %% [markdown]
# ### Step 4 — Generate dummy data for testing

# %%
dummy_input = torch.rand(1, 3, 416, 416)
with torch.no_grad():
    yolo_pred = yolo_model(dummy_input)
print("YOLO Prediction Shape:", tuple(yolo_pred.shape))

# %% [markdown]
# `(1, 13, 13, 3, 25)`: a 13×13 grid, 3 boxes per cell, 4 + 1 + 20 values per box — the same shape the
# Keras model produces.
#
# ## Part C — Task 1: test the models on the data from the previous tutorial, and improve them
#
# ### The data
# The same data as in Tutorial 8: the Penn-Fudan pedestrian images with one class ("person"), the same
# split (136 training / 34 test images, same random seed) and the same evaluation (ranked
# precision–recall curve → AP50, AP75, mAP@[.5:.95]), so the numbers can be compared directly with the
# Faster R-CNN results. Images are resized to the fixed input size of each network (300×300 for SSD,
# 416×416 for YOLO) and boxes are stored normalised to [0, 1]; IoU is not affected by this rescaling.

# %%
PF_ROOT = DATA / "PennFudan" / "PennFudanPed"
image_files = sorted((PF_ROOT / "PNGImages").glob("*.png"))
mask_files = sorted((PF_ROOT / "PedMasks").glob("*.png"))


def load_sample(i):
    """Image tensor (3, H, W) in [0, 1] and boxes (N, 4) as x1, y1, x2, y2 in pixels."""
    img = torch.from_numpy(np.array(Image.open(image_files[i]).convert("RGB"))).permute(2, 0, 1).float() / 255
    mask = torch.from_numpy(np.array(Image.open(mask_files[i])))
    ids = mask.unique()[1:]
    return img, masks_to_boxes(mask[None] == ids[:, None, None])


order = torch.randperm(len(image_files), generator=torch.Generator().manual_seed(0)).tolist()
test_ids, train_ids = sorted(order[:34]), sorted(order[34:])            # identical to Tutorial 8
if QUICK:
    train_ids, test_ids = train_ids[:16], test_ids[:8]
SAMPLES = {i: load_sample(i) for i in train_ids + test_ids}
print(f"train: {len(train_ids)} images | test: {len(test_ids)} images, "
      f"{sum(len(SAMPLES[i][1]) for i in test_ids)} pedestrians")


def make_split(ids, size):
    """Images resized to size x size on the GPU, boxes normalised to [0, 1] (x1, y1, x2, y2)."""
    imgs, boxes = [], []
    for i in ids:
        img, bx = SAMPLES[i]
        h, w = img.shape[1:]
        imgs.append(F.interpolate(img[None], size=(size, size), mode="bilinear", antialias=True)[0])
        boxes.append((bx / torch.tensor([w, h, w, h])).to(device))
    return torch.stack(imgs).clamp(0, 1).to(device), boxes


MEAN = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)
normalize = lambda x: (x - MEAN) / STD
GT_TEST = [(SAMPLES[i][1] / torch.tensor([SAMPLES[i][0].shape[2], SAMPLES[i][0].shape[1]] * 2)) for i in test_ids]


def augment(imgs, boxes):
    """Random horizontal flip, zoom-out (image shrunk onto a grey canvas) and brightness change."""
    imgs, out = imgs.clone(), []
    size = imgs.shape[-1]
    for b in range(len(imgs)):
        bx = boxes[b].clone()
        if random.random() < 0.5:
            imgs[b] = imgs[b].flip(-1)
            bx[:, [0, 2]] = 1 - bx[:, [2, 0]]
        if random.random() < 0.5:
            s = random.uniform(0.6, 1.0)
            n = int(size * s)
            ox, oy = random.randint(0, size - n), random.randint(0, size - n)
            small = F.interpolate(imgs[b][None], size=(n, n), mode="bilinear", antialias=True)[0]
            imgs[b] = 0.45
            imgs[b, :, oy:oy + n, ox:ox + n] = small
            bx = bx * (n / size) + torch.tensor([ox, oy, ox, oy], device=bx.device) / size
        imgs[b] = (imgs[b] * random.uniform(0.75, 1.25)).clamp(0, 1)
        out.append(bx)
    return imgs, out

# %% [markdown]
# #### Evaluation (same functions as Tutorial 8, Part D)

# %%
def precision_recall_curve(detections, ground_truths, iou_threshold=0.5):
    """detections: list of (boxes[N,4], scores[N]) per image; ground_truths: list of boxes[M,4]."""
    scores, is_tp = [], []
    n_gt = sum(len(g) for g in ground_truths)
    for (boxes, sc), gt in zip(detections, ground_truths):
        matched = torch.zeros(len(gt), dtype=torch.bool)
        ious = box_iou(boxes, gt) if len(boxes) and len(gt) else torch.zeros(len(boxes), len(gt))
        for i in sc.argsort(descending=True).tolist():
            hit = False
            if len(gt):
                iou = ious[i].masked_fill(matched, -1.0)
                j = int(iou.argmax())
                if iou[j] >= iou_threshold:
                    matched[j], hit = True, True
            scores.append(float(sc[i]))
            is_tp.append(hit)
    rank = np.argsort(-np.array(scores), kind="stable")
    tp = np.cumsum(np.array(is_tp, dtype=float)[rank]) if len(rank) else np.zeros(0)
    return tp / np.arange(1, len(tp) + 1), tp / max(n_gt, 1)


def average_precision(precision, recall):
    if len(precision) == 0:
        return 0.0
    envelope = np.maximum.accumulate(precision[::-1])[::-1]
    idx = np.searchsorted(recall, np.linspace(0, 1, 101), side="left")
    return float(np.mean([envelope[i] if i < len(envelope) else 0.0 for i in idx]))


def score_detections(dets):
    """dets: list of (normalised boxes, scores) for the test images, in order."""
    dets = [(b.detach().float().cpu(), s.detach().float().cpu()) for b, s in dets]
    aps = {round(t, 2): average_precision(*precision_recall_curve(dets, GT_TEST, t)) for t in np.arange(0.5, 0.96, 0.05)}
    return {"AP50": aps[0.5], "AP75": aps[0.75], "mAP": float(np.mean(list(aps.values()))),
            "pr50": precision_recall_curve(dets, GT_TEST, 0.5), "dets": dets}


def select_boxes(boxes, scores, score_thr=0.05, nms_thr=0.5, max_det=100):
    """Shared post-processing: score threshold -> non-maximum suppression -> top detections."""
    keep = scores > score_thr
    boxes, scores = boxes[keep], scores[keep]
    top = scores.argsort(descending=True)[:400]
    boxes, scores = boxes[top], scores[top]
    keep = nms(boxes, scores, nms_thr)[:max_det]
    return boxes[keep], scores[keep]

# %% [markdown]
# ### What the tutorial models are missing to be trainable
# The tutorial builds the two architectures and checks the output shapes. Three pieces are needed before
# they can detect anything, and they are added below without changing the networks themselves:
#
# 1. **anchors / box encoding** — what the 4 box numbers mean;
# 2. **a loss function** — which outputs are responsible for which ground-truth box, and the penalty;
# 3. **decoding + non-maximum suppression** — turning raw outputs back into a few boxes.
#
# #### SSD: default boxes, MultiBox loss, decoding
# * **Default boxes.** Each cell of each feature map has 6 default boxes: one scale per feature map
#   (0.2 → 0.9 of the image side) with width/height ratios 1, 2, ½, 3, ⅓, plus one larger square.
# * **Matching.** A default box is *positive* if its IoU with a ground-truth box is ≥ 0.5 (and the best
#   box for every object is always positive); all others are background.
# * **Loss.** Smooth-L1 on the encoded box offsets of the positives + cross-entropy on the class scores,
#   using only the 3 hardest negatives per positive ("hard negative mining") — otherwise the tens of
#   thousands of background boxes would swamp the few positives.

# %%
def make_default_boxes(feature_sizes, s_min=0.2, s_max=0.9):
    """Default boxes (cx, cy, w, h), normalised, in the same order as the SSD head outputs."""
    scales = np.linspace(s_min, s_max, len(feature_sizes) + 1)
    all_boxes = []
    for k, f in enumerate(feature_sizes):
        s, s_next = scales[k], scales[k + 1]
        shapes = [(s, s), (math.sqrt(s * s_next), math.sqrt(s * s_next))]
        shapes += [(s * math.sqrt(r), s / math.sqrt(r)) for r in (2.0, 0.5, 3.0, 1 / 3)]      # (w, h)
        centers = (torch.arange(f) + 0.5) / f
        cy, cx = torch.meshgrid(centers, centers, indexing="ij")
        grid = torch.stack([cx, cy], dim=-1)[:, :, None, :].expand(f, f, len(shapes), 2)
        wh = torch.tensor(shapes, dtype=torch.float32)[None, None].expand(f, f, len(shapes), 2)
        all_boxes.append(torch.cat([grid, wh], dim=-1).reshape(-1, 4))
    return torch.cat(all_boxes).to(device)


def cxcywh_to_xyxy(b):
    return torch.cat([b[..., :2] - b[..., 2:] / 2, b[..., :2] + b[..., 2:] / 2], dim=-1)


def xyxy_to_cxcywh(b):
    return torch.cat([(b[..., :2] + b[..., 2:]) / 2, b[..., 2:] - b[..., :2]], dim=-1)


def ssd_loss(outputs, gt_boxes, defaults):
    class_out, box_out = outputs
    labels, offsets = [], []
    for gt in gt_boxes:                                           # match default boxes to objects, per image
        iou = box_iou(cxcywh_to_xyxy(defaults), gt)               # (num_defaults, num_objects)
        best_iou, best_gt = iou.max(dim=1)
        best_default = iou.argmax(dim=0)                          # best default box for every object ...
        best_gt[best_default] = torch.arange(len(gt), device=gt.device)
        best_iou[best_default] = 1.0                              # ... is always a positive
        g = xyxy_to_cxcywh(gt[best_gt])
        offsets.append(torch.cat([(g[:, :2] - defaults[:, :2]) / (0.1 * defaults[:, 2:]),
                                  torch.log(g[:, 2:] / defaults[:, 2:]) / 0.2], dim=1))
        labels.append((best_iou >= 0.5).long())                   # 1 = person, 0 = background
    labels, offsets = torch.stack(labels), torch.stack(offsets)
    pos = labels > 0
    n_pos = pos.sum().clamp(min=1)

    box_loss = F.smooth_l1_loss(box_out[pos], offsets[pos], reduction="sum")
    ce = F.cross_entropy(class_out.reshape(-1, class_out.shape[-1]), labels.reshape(-1), reduction="none").view_as(labels)
    neg_ce = ce.masked_fill(pos, 0.0)
    rank = neg_ce.argsort(dim=1, descending=True).argsort(dim=1)
    hard_neg = rank < 3 * pos.sum(dim=1, keepdim=True)            # hard negative mining, 3 : 1
    class_loss = ce[pos].sum() + ce[hard_neg].sum()
    return (box_loss + class_loss) / n_pos


@torch.no_grad()
def ssd_detect(model, imgs, defaults):
    class_out, box_out = model(normalize(imgs))
    scores = torch.softmax(class_out, dim=-1)[..., 1]             # P(person)
    cxcy = box_out[..., :2] * 0.1 * defaults[:, 2:] + defaults[:, :2]
    wh = torch.exp((box_out[..., 2:] * 0.2).clamp(max=4)) * defaults[:, 2:]
    boxes = cxcywh_to_xyxy(torch.cat([cxcy, wh], dim=-1)).clamp(0, 1)
    return [select_boxes(boxes[b], scores[b]) for b in range(len(imgs))]

# %% [markdown]
# #### YOLO: anchors, loss, decoding
# * Each of the 3 boxes of a cell gets an **anchor** (a prior width and height); the anchors are the
#   median box shapes of the small / medium / large thirds of the training boxes.
# * The cell that contains the **centre** of an object is responsible for it, using the anchor whose
#   shape fits best. For that box the network predicts the centre offset inside the cell (sigmoid) and
#   the log-scale factor of the anchor's width and height.
# * **Loss** (YOLOv2 style): squared error on the coordinates of responsible boxes (weight 5),
#   binary cross-entropy on the confidence of all boxes (boxes without an object weighted 0.5) and
#   on the class probability.

# %%
def compute_anchors(gt_boxes, k=3):
    wh = torch.cat([b[:, 2:] - b[:, :2] for b in gt_boxes]).cpu()
    wh = wh[(wh[:, 0] * wh[:, 1]).argsort()]
    return torch.stack([chunk.median(dim=0).values for chunk in wh.chunk(k)]).to(device)


def yolo_loss(pred, gt_boxes, anchors):
    b, s, _, a, _ = pred.shape
    obj = torch.zeros(b, s, s, a, device=pred.device)
    txy = torch.zeros(b, s, s, a, 2, device=pred.device)
    twh = torch.zeros(b, s, s, a, 2, device=pred.device)
    for n, gt in enumerate(gt_boxes):
        g = xyxy_to_cxcywh(gt)
        for cx, cy, w, h in g.tolist():
            gi, gj = min(int(cx * s), s - 1), min(int(cy * s), s - 1)          # responsible cell
            inter = torch.minimum(anchors[:, 0], torch.tensor(w, device=anchors.device)) * \
                torch.minimum(anchors[:, 1], torch.tensor(h, device=anchors.device))
            k = int((inter / (anchors[:, 0] * anchors[:, 1] + w * h - inter)).argmax())   # best-fitting anchor
            obj[n, gj, gi, k] = 1.0
            txy[n, gj, gi, k] = torch.tensor([cx * s - gi, cy * s - gj], device=pred.device)
            twh[n, gj, gi, k] = torch.log(torch.tensor([w, h], device=pred.device) / anchors[k])
    m = obj > 0
    xy_loss = F.mse_loss(torch.sigmoid(pred[..., 0:2][m]), txy[m], reduction="sum")
    wh_loss = F.mse_loss(pred[..., 2:4][m], twh[m], reduction="sum")
    obj_bce = F.binary_cross_entropy_with_logits(pred[..., 4], obj, reduction="none")
    obj_loss = obj_bce[m].sum() + 0.5 * obj_bce[~m].sum()
    cls_loss = F.binary_cross_entropy_with_logits(pred[..., 5:][m], torch.ones_like(pred[..., 5:][m]), reduction="sum")
    return (5.0 * (xy_loss + wh_loss) + obj_loss + cls_loss) / b


@torch.no_grad()
def yolo_detect(model, imgs, anchors):
    pred = model(normalize(imgs))
    b, s, _, a, _ = pred.shape
    gy, gx = torch.meshgrid(torch.arange(s, device=pred.device), torch.arange(s, device=pred.device), indexing="ij")
    cx = (torch.sigmoid(pred[..., 0]) + gx[None, :, :, None]) / s
    cy = (torch.sigmoid(pred[..., 1]) + gy[None, :, :, None]) / s
    w = anchors[:, 0] * torch.exp(pred[..., 2].clamp(max=4))
    h = anchors[:, 1] * torch.exp(pred[..., 3].clamp(max=4))
    scores = (torch.sigmoid(pred[..., 4]) * torch.sigmoid(pred[..., 5:]).max(dim=-1).values).reshape(b, -1)
    boxes = torch.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], dim=-1).reshape(b, -1, 4).clamp(0, 1)
    return [select_boxes(boxes[n], scores[n]) for n in range(b)]

# %% [markdown]
# ### Testing the untrained tutorial models on the real data
# First the plain test the task asks for: push the 34 test images through the two tutorial networks as
# they are (random weights; 2 classes for SSD = background + person, 1 class for YOLO).

# %%
SPLITS = {size: {"train": make_split(train_ids, size), "test": make_split(test_ids, size)} for size in (300, 416)}
yolo_anchors = compute_anchors(SPLITS[416]["train"][1])
print("YOLO anchors (w, h as fraction of the image):", [[round(v, 2) for v in a] for a in yolo_anchors.tolist()])


def run_detector(model, detect_fn, size, extra, batch_size=17):
    model.eval()
    imgs = SPLITS[size]["test"][0]
    dets = []
    for s in range(0, len(imgs), batch_size):
        dets += detect_fn(model, imgs[s:s + batch_size], extra)
    return dets


seed_everything(0)
ssd_untrained = build_ssd_model(num_classes=2).to(device)
with torch.no_grad():
    cls_out, box_out = ssd_untrained(normalize(SPLITS[300]["test"][0][:4]))
ssd_defaults_tutorial = make_default_boxes(ssd_untrained.feature_sizes)
print("SSD  outputs for 4 real images:", tuple(cls_out.shape), tuple(box_out.shape),
      "| default boxes:", tuple(ssd_defaults_tutorial.shape))

yolo_untrained = build_yolo_model(num_classes=1).to(device)
with torch.no_grad():
    print("YOLO output  for 4 real images:", tuple(yolo_untrained(normalize(SPLITS[416]["test"][0][:4])).shape))

untrained_scores = {
    "SSD (tutorial), untrained": score_detections(run_detector(ssd_untrained, ssd_detect, 300, ssd_defaults_tutorial)),
    "YOLO (tutorial), untrained": score_detections(run_detector(yolo_untrained, yolo_detect, 416, yolo_anchors)),
}
for n, r in untrained_scores.items():
    n_det = sum(len(s) for _, s in r["dets"])
    print(f"{n:28s} {n_det:5d} boxes on {len(test_ids)} images | AP50 {r['AP50']:.3f} | mAP {r['mAP']:.3f}")


def draw_boxes(ax, boxes, size_wh, color, labels=None, lw=2):
    w, h = size_wh
    for k, bx in enumerate(boxes):
        x1, y1, x2, y2 = [float(v) for v in bx]
        ax.add_patch(patches.Rectangle((x1 * w, y1 * h), (x2 - x1) * w, (y2 - y1) * h, fill=False, edgecolor=color, linewidth=lw))
        if labels is not None:
            ax.text(x1 * w, y1 * h - 3, labels[k], color="white", fontsize=7, va="bottom",
                    bbox=dict(facecolor=color, edgecolor="none", pad=1))


def show_detections(det_sets, fname, picks=(0, 1, 2, 3, 4), score_thr=0.5, top_k=None):
    """det_sets: {row title: list of (boxes, scores) for the test images}. Blue = ground truth, orange = predicted."""
    picks = [p for p in picks if p < len(test_ids)]
    fig, axes = plt.subplots(len(det_sets), len(picks), figsize=(3.5 * len(picks), 2.9 * len(det_sets)), squeeze=False)
    for r, (title, dets) in enumerate(det_sets.items()):
        for c, k in enumerate(picks):
            img = SAMPLES[test_ids[k]][0]
            wh = (img.shape[2], img.shape[1])
            boxes, scores = dets[k]
            keep = scores.argsort(descending=True)[:top_k] if top_k else scores >= score_thr
            ax = axes[r, c]
            ax.imshow(img.permute(1, 2, 0))
            draw_boxes(ax, GT_TEST[k], wh, PALETTE[0], lw=2.5)
            draw_boxes(ax, boxes[keep], wh, PALETTE[1], [f"{s:.2f}" for s in scores[keep].tolist()], lw=1.5)
            ax.axis("off")
            if c == 0:
                ax.set_title(title, fontsize=9, loc="left")
    fig.tight_layout()
    fig.savefig(OUT / fname)
    plt.show()


show_detections({n: r["dets"] for n, r in untrained_scores.items()}, "untrained_models.png", picks=(0, 1, 2), top_k=5)

# %% [markdown]
# The outputs have the right shapes, but with random weights the boxes are noise (the figure shows the 5
# highest-scoring boxes of each untrained model) and AP50 is 0.00 for SSD and 0.04 for YOLO (YOLO's
# anchors are already person-shaped, so a few random boxes probably overlap a pedestrian by chance). The models
# have to be trained before the test means anything.
#
# ### Training the tutorial models on the data
# Both networks are trained from scratch on the 136 training images: Adam, one-cycle learning-rate
# schedule, batch of 8, with flip / zoom-out / brightness augmentation. AP50 on the held-out images is
# logged during training to show the learning curve (it is not used to pick a checkpoint).

# %%
RESULTS = {}
MODELS = {}


def train_custom(name, model, loss_fn, detect_fn, size, extra, epochs, lr=1e-3, batch_size=8, eval_every=20):
    """extra = default boxes (SSD) or anchors (YOLO)."""
    seed_everything(0)
    model.to(device)
    imgs, boxes = SPLITS[size]["train"]
    steps = math.ceil(len(imgs) / batch_size)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=lr, total_steps=epochs * steps, pct_start=0.1)
    print(f"=== {name}: {count_params(model):,} parameters, {epochs} epochs ===")
    history = {"loss": [], "ap50_epochs": [], "ap50": []}
    t0 = time.time()
    for epoch in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(len(imgs)).tolist()
        total = 0.0
        for s in range(0, len(perm), batch_size):
            idx = perm[s:s + batch_size]
            x, y = augment(imgs[idx], [boxes[i] for i in idx])
            loss = loss_fn(model(normalize(x)), y, extra)
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
            optimizer.step()
            scheduler.step()
            total += loss.item()
        history["loss"].append(total / steps)
        if epoch % eval_every == 0 or epoch == epochs:
            ap50 = score_detections(run_detector(model, detect_fn, size, extra))["AP50"]
            history["ap50_epochs"].append(epoch)
            history["ap50"].append(ap50)
            print(f"  epoch {epoch:3d}/{epochs}  loss {history['loss'][-1]:8.3f}  held-out AP50 {ap50:.3f}  [{time.time() - t0:4.0f}s]")
    result = score_detections(run_detector(model, detect_fn, size, extra))
    result.update(history=history, seconds=time.time() - t0, params=count_params(model))
    print(f"  TEST: AP50 {result['AP50']:.3f} | AP75 {result['AP75']:.3f} | mAP@[.5:.95] {result['mAP']:.3f}"
          f"   ({result['seconds']:.0f}s)\n")
    RESULTS[name] = result
    MODELS[name] = model
    return model


EPOCHS = 2 if QUICK else 100
seed_everything(0)
train_custom("SSD custom (tutorial)", build_ssd_model(num_classes=2), ssd_loss, ssd_detect, 300,
             ssd_defaults_tutorial, EPOCHS)
seed_everything(0)
train_custom("YOLO custom (tutorial)", build_yolo_model(num_classes=1), yolo_loss, yolo_detect, 416,
             yolo_anchors, EPOCHS)

# %% [markdown]
# ### Improving the models by adding layers
#
# **Diagnosis: the receptive field.** A unit in a feature map only "sees" a limited patch of the input.
# Working it out layer by layer (each 3×3 convolution adds 2 × the current stride, each pooling doubles
# the stride):
#
# | Model | Feature map | Receptive field of a head output |
# |---|---|---|
# | SSD (tutorial), 300 px input | 75×75 / 38×38 / 19×19 | 26 / 42 / 74 px |
# | YOLO (tutorial), 416 px input | 13×13 | 94 px |
#
# The pedestrians in these images are typically 45–85 % of the image height — about 130–250 px in the
# 300 px SSD input and 180–350 px in the 416 px YOLO input — so no output of the tutorial networks can
# see a whole person; the heads have to guess the box from a patch of torso.
#
# **Changes**
#
# * **SSD (improved):** two convolutions per stage instead of one, batch normalisation, two more
#   down-sampling stages in the backbone and four prediction scales (18×18, 9×9, 5×5, 3×3) whose cells
#   see far more of the image.
# * **YOLO (improved):** batch normalisation and LeakyReLU as in Darknet, a second convolution in the
#   three deepest stages, and two extra 3×3 convolutions on the 13×13 grid before the head (each one
#   widens the receptive field by 64 px).
#
# The loss, the anchors' construction, the data and the training recipe are unchanged.

# %%
def conv_bn(cin, cout, stride=1, leaky=False):
    return nn.Sequential(nn.Conv2d(cin, cout, 3, stride, 1, bias=False), nn.BatchNorm2d(cout),
                         nn.LeakyReLU(0.1, inplace=True) if leaky else nn.ReLU(inplace=True))


def build_ssd_improved(num_classes=2, num_boxes=6):
    backbone = nn.Sequential(
        conv_bn(3, 32), conv_bn(32, 32), nn.MaxPool2d(2),            # 150
        conv_bn(32, 64), conv_bn(64, 64), nn.MaxPool2d(2),           # 75
        conv_bn(64, 128), conv_bn(128, 128), nn.MaxPool2d(2),        # 37
        conv_bn(128, 256), conv_bn(256, 256), nn.MaxPool2d(2),       # 18
        conv_bn(256, 256), conv_bn(256, 256))                        # 18x18 - first prediction scale
    downsamplers = [nn.Sequential(conv_bn(256, 256, stride=2), conv_bn(256, 256)) for _ in range(3)]   # 9, 5, 3
    return SSDModel(backbone, downsamplers, channels=[256] * 4, num_classes=num_classes, num_boxes=num_boxes)


def build_yolo_improved(num_classes=1, num_boxes=3):
    backbone = nn.Sequential(
        conv_bn(3, 32, leaky=True), nn.MaxPool2d(2),                                               # 208
        conv_bn(32, 64, leaky=True), nn.MaxPool2d(2),                                              # 104
        conv_bn(64, 128, leaky=True), conv_bn(128, 128, leaky=True), nn.MaxPool2d(2),              # 52
        conv_bn(128, 256, leaky=True), conv_bn(256, 256, leaky=True), nn.MaxPool2d(2),             # 26
        conv_bn(256, 512, leaky=True), conv_bn(512, 512, leaky=True), nn.MaxPool2d(2),             # 13
        conv_bn(512, 512, leaky=True), conv_bn(512, 512, leaky=True))                              # 13x13, wider view
    return YOLOModel(backbone, 512, num_classes, num_boxes)


seed_everything(0)
ssd_improved = build_ssd_improved().to(device)
with torch.no_grad():
    ssd_improved(torch.zeros(1, 3, 300, 300, device=device))
ssd_defaults_improved = make_default_boxes(ssd_improved.feature_sizes, s_min=0.15)
print("improved SSD feature maps:", ssd_improved.feature_sizes, "| default boxes:", len(ssd_defaults_improved))
train_custom("SSD custom (improved)", ssd_improved, ssd_loss, ssd_detect, 300, ssd_defaults_improved, EPOCHS)

seed_everything(0)
train_custom("YOLO custom (improved)", build_yolo_improved(), yolo_loss, yolo_detect, 416, yolo_anchors, EPOCHS)

# %%
custom_names = ["SSD custom (tutorial)", "SSD custom (improved)", "YOLO custom (tutorial)", "YOLO custom (improved)"]
fig, axes = plt.subplots(1, 2, figsize=(11, 3.7))
for k, n in enumerate(custom_names):
    h = RESULTS[n]["history"]
    axes[0].plot(range(1, len(h["loss"]) + 1), h["loss"], color=PALETTE[k], label=n)
    axes[1].plot(h["ap50_epochs"], h["ap50"], marker="o", ms=4, color=PALETTE[k], label=n)
axes[0].set(title="Training loss (log scale; SSD and YOLO losses are different quantities)", xlabel="epoch", ylabel="loss", yscale="log")
axes[0].title.set_fontsize(9)
axes[1].set(title="AP50 on the held-out images", xlabel="epoch", ylabel="AP50", ylim=(0, 1.02))
axes[1].legend(frameon=False, fontsize=8)
fig.tight_layout()
fig.savefig(OUT / "custom_training_curves.png")
plt.show()

show_detections({n: RESULTS[n]["dets"] for n in custom_names}, "custom_detections.png")

# %% [markdown]
# ## Part D — Task 2: one pretrained SSD and one pretrained YOLO, trained and tested on the data
#
# ### Pretrained SSD: SSD300 with a VGG16 backbone (torchvision, COCO weights)
# The classification head is replaced by a new 2-class head (background, person); everything else starts
# from the COCO weights. Fine-tuned for 40 epochs with SGD.

# %%
from torchvision.models.detection import SSD300_VGG16_Weights, ssd300_vgg16
from torchvision.models.detection import _utils as det_utils
from torchvision.models.detection.ssd import SSDClassificationHead

seed_everything(0)
ssd_pre = ssd300_vgg16(weights=SSD300_VGG16_Weights.COCO_V1)
in_channels = det_utils.retrieve_out_channels(ssd_pre.backbone, (300, 300))
ssd_pre.head.classification_head = SSDClassificationHead(in_channels, ssd_pre.anchor_generator.num_anchors_per_location(), 2)
ssd_pre.to(device)


def original_batch(ids, train):
    """Original-size images and pixel boxes, as torchvision detection models expect them."""
    images, targets = [], []
    for i in ids:
        img, bx = SAMPLES[i]
        if train:
            if random.random() < 0.5:
                img, bx = img.flip(-1), bx.clone()
                bx[:, [0, 2]] = img.shape[-1] - bx[:, [2, 0]]
            img = (img * random.uniform(0.75, 1.25)).clamp(0, 1)
        images.append(img.to(device))
        targets.append({"boxes": bx.to(device), "labels": torch.ones(len(bx), dtype=torch.int64, device=device)})
    return images, targets


@torch.no_grad()
def torchvision_detect(model, batch_size=8):
    model.eval()
    dets = []
    for s in range(0, len(test_ids), batch_size):
        ids = test_ids[s:s + batch_size]
        images, _ = original_batch(ids, train=False)
        for i, out in zip(ids, model(images)):
            h, w = SAMPLES[i][0].shape[1:]
            keep = out["scores"] > 0.05
            dets.append((out["boxes"][keep][:100] / torch.tensor([w, h, w, h], device=device), out["scores"][keep][:100]))
    return dets


def finetune_torchvision(name, model, epochs, lr, batch_size=8, eval_every=10):
    seed_everything(0)
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.SGD(params, lr=lr, momentum=0.9, weight_decay=5e-4)
    steps = math.ceil(len(train_ids) / batch_size)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=lr, total_steps=epochs * steps, pct_start=0.1)
    print(f"=== {name}: {count_params(model):,} parameters, {epochs} epochs ===")
    history = {"loss": [], "ap50_epochs": [], "ap50": []}
    t0 = time.time()
    for epoch in range(1, epochs + 1):
        model.train()
        perm = random.sample(train_ids, len(train_ids))
        total = 0.0
        for s in range(0, len(perm), batch_size):
            images, targets = original_batch(perm[s:s + batch_size], train=True)
            loss = sum(model(images, targets).values())
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 10.0)
            optimizer.step()
            scheduler.step()
            total += loss.item()
        history["loss"].append(total / steps)
        if epoch % eval_every == 0 or epoch == epochs:
            ap50 = score_detections(torchvision_detect(model))["AP50"]
            history["ap50_epochs"].append(epoch)
            history["ap50"].append(ap50)
            print(f"  epoch {epoch:3d}/{epochs}  loss {history['loss'][-1]:7.3f}  held-out AP50 {ap50:.3f}  [{time.time() - t0:4.0f}s]")
    result = score_detections(torchvision_detect(model))
    result.update(history=history, seconds=time.time() - t0, params=count_params(model))
    print(f"  TEST: AP50 {result['AP50']:.3f} | AP75 {result['AP75']:.3f} | mAP@[.5:.95] {result['mAP']:.3f}"
          f"   ({result['seconds']:.0f}s)\n")
    RESULTS[name] = result
    return model


ssd_pre = finetune_torchvision("SSD300-VGG16 pretrained, fine-tuned", ssd_pre, epochs=2 if QUICK else 40, lr=2e-3)

# %% [markdown]
# ### Pretrained YOLO: YOLOv8n (Ultralytics, COCO weights)
# Ultralytics expects the data on disk in YOLO format: one `.txt` file per image with one line per
# object, `class cx cy w h`, normalised to [0, 1]. The split is the same as everywhere else.
# Validation during training is switched off (`val=False`) so that the test images play no part in
# choosing the weights; the final weights are evaluated afterwards.

# %%
from ultralytics import YOLO as UltralyticsYOLO
from ultralytics.utils import LOGGER

yolo_dir = (OUT / "pennfudan_yolo").resolve()
for split, ids in (("train", train_ids), ("test", test_ids)):
    (yolo_dir / "images" / split).mkdir(parents=True, exist_ok=True)
    (yolo_dir / "labels" / split).mkdir(parents=True, exist_ok=True)
    for i in ids:
        dst = yolo_dir / "images" / split / image_files[i].name
        if not dst.exists():
            shutil.copy(image_files[i], dst)
        img, bx = SAMPLES[i]
        h, w = img.shape[1:]
        b = xyxy_to_cxcywh(bx / torch.tensor([w, h, w, h]))
        (yolo_dir / "labels" / split / f"{image_files[i].stem}.txt").write_text(
            "\n".join("0 " + " ".join(f"{v:.6f}" for v in row) for row in b.tolist()))
data_yaml = yolo_dir / "data.yaml"
data_yaml.write_text(f"path: {yolo_dir.as_posix()}\ntrain: images/train\nval: images/test\nnames:\n  0: person\n")
print((yolo_dir / "labels" / "train" / f"{image_files[train_ids[0]].stem}.txt").read_text())

# %%
LOGGER.setLevel(logging.ERROR)                       # keep the notebook output short
weights_dir = DATA / "weights"
weights_dir.mkdir(exist_ok=True)
seed_everything(0)
yolo_pre = UltralyticsYOLO(str(weights_dir / "yolov8n.pt"))
t0 = time.time()
yolo_pre.train(data=str(data_yaml), epochs=2 if QUICK else 40, imgsz=416, batch=8, workers=0, seed=0, val=False,
               amp=False, plots=False, verbose=False, project=str((OUT / "yolo_runs").resolve()), name="pennfudan",
               exist_ok=True, device=0 if device.type == "cuda" else "cpu")
yolo_seconds = time.time() - t0

# Detections of the fine-tuned model on the test images, scored with the same functions as every other model
preds = yolo_pre.predict([str(image_files[i]) for i in test_ids], imgsz=416, conf=0.05, max_det=100, verbose=False)
yolo_dets = [(p.boxes.xyxyn.cpu(), p.boxes.conf.cpu()) for p in preds]
result = score_detections(yolo_dets)

# Training-loss history written by Ultralytics
import csv
with open(Path(yolo_pre.trainer.save_dir) / "results.csv") as f:
    rows = [{k.strip(): v for k, v in r.items()} for r in csv.DictReader(f)]
yolo_loss_hist = [float(r["train/box_loss"]) + float(r["train/cls_loss"]) + float(r["train/dfl_loss"]) for r in rows]
result.update(history={"loss": yolo_loss_hist, "ap50_epochs": [], "ap50": []}, seconds=yolo_seconds,
              params=sum(p.numel() for p in yolo_pre.model.parameters()))
RESULTS["YOLOv8n pretrained, fine-tuned"] = result
print(f"YOLOv8n fine-tuned in {yolo_seconds:.0f}s")
print(f"  TEST (our evaluation): AP50 {result['AP50']:.3f} | AP75 {result['AP75']:.3f} | mAP@[.5:.95] {result['mAP']:.3f}")

# Cross-check with Ultralytics' own validation routine on the same test images
val = yolo_pre.val(data=str(data_yaml), split="val", imgsz=416, batch=8, workers=0, plots=False, verbose=False)
print(f"  TEST (Ultralytics val): AP50 {val.box.map50:.3f} | AP75 {val.box.map75:.3f} | mAP@[.5:.95] {val.box.map:.3f}")

# %%
show_detections({"SSD300-VGG16 pretrained, fine-tuned": RESULTS["SSD300-VGG16 pretrained, fine-tuned"]["dets"],
                 "YOLOv8n pretrained, fine-tuned": RESULTS["YOLOv8n pretrained, fine-tuned"]["dets"]},
                "pretrained_detections.png")

# %% [markdown]
# ## Part E — Summary

# %%
names = list(RESULTS)
print(f"{'model':38s} {'params':>12s} {'AP50':>6s} {'AP75':>6s} {'mAP@[.5:.95]':>13s} {'train time':>10s}")
for n in names:
    r = RESULTS[n]
    print(f"{n:38s} {r['params']:12,d} {r['AP50']:6.3f} {r['AP75']:6.3f} {r['mAP']:13.3f} {r['seconds']:9.0f}s")

fig, axes = plt.subplots(1, 2, figsize=(13, 4))
ypos = np.arange(len(names))[::-1]
for k, (key, lab) in enumerate([("AP50", "AP50"), ("mAP", "mAP@[.5:.95]")]):
    axes[0].barh(ypos + (0.5 - k) * 0.36, [RESULTS[n][key] for n in names], height=0.32, color=PALETTE[k], label=lab)
axes[0].set_yticks(ypos)
axes[0].set_yticklabels(names, fontsize=8)
axes[0].set_xlim(0, 1.0)
axes[0].set_xlabel(f"average precision on the {len(test_ids)} test images")
axes[0].grid(axis="y", visible=False)
axes[0].legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=2)
for y, n in zip(ypos, names):
    axes[0].text(RESULTS[n]["AP50"] + 0.01, y + 0.18, f"{RESULTS[n]['AP50']:.2f}", va="center", fontsize=8, color="#191919")
for k, n in enumerate(names):
    p, r = RESULTS[n]["pr50"]
    axes[1].plot(r, p, color=PALETTE[k], label=n)
axes[1].set(title="Precision–recall curves on the test set (IoU 0.5)", xlabel="recall", ylabel="precision",
            xlim=(0, 1.02), ylim=(0, 1.02))
axes[1].title.set_fontsize(10)
axes[1].legend(frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=2)
fig.tight_layout()
fig.savefig(OUT / "summary.png")
plt.show()

if not QUICK:
    (OUT / "results.json").write_text(json.dumps(
        {n: {"AP50": r["AP50"], "AP75": r["AP75"], "mAP": r["mAP"], "params": r["params"], "seconds": r["seconds"],
             "history": r["history"]} for n, r in RESULTS.items()}, indent=1))

# %% [markdown]
# ## Conclusions
#
# Test set: the same 34 Penn-Fudan images (82 pedestrians) as in Tutorial 8, never used for training.
#
# | Model | Parameters | AP50 | AP75 | mAP@[.5:.95] | Training |
# |---|---|---|---|---|---|
# | SSD custom (tutorial layers), from scratch | 0.5 M | 0.442 | 0.014 | 0.142 | 100 epochs, 57 s |
# | YOLO custom (tutorial layers), from scratch | 1.6 M | 0.444 | 0.010 | 0.131 | 100 epochs, 89 s |
# | SSD custom (improved), from scratch | 6.2 M | 0.857 | 0.485 | 0.469 | 100 epochs, 110 s |
# | YOLO custom (improved), from scratch | 9.4 M | 0.802 | 0.350 | 0.391 | 100 epochs, 139 s |
# | SSD300-VGG16, COCO-pretrained, fine-tuned | 23.7 M | 0.944 | 0.840 | 0.697 | 40 epochs, 104 s |
# | YOLOv8n, COCO-pretrained, fine-tuned | 3.1 M | **0.965** | **0.891** | **0.791** | 40 epochs, 76 s |
#
# **Task 1 — the tutorial models on the data from the previous tutorial.**
#
# * Untrained, both networks produce noise (AP50 0.00 for SSD, 0.04 for YOLO).
# * Trained as they are, both tutorial networks stop at AP50 ≈ 0.44 and AP75 ≈ 0.01: they find roughly
#   where a person is, but almost never draw a box that fits. Their AP50 stopped improving between
#   epochs 40 and 60, so more epochs would not fix this.
# * **Adding layers** roughly doubled AP50 (SSD 0.44 → 0.86, YOLO 0.44 → 0.80) and took AP75 from 0.01
#   to 0.49 and 0.35. The improved networks differ from the tutorial ones in several ways at once
#   (more convolutions, batch normalisation, coarser prediction grids with a larger receptive field),
#   so the experiment shows that the set of changes works, not which single change matters most.
# * Improved SSD vs improved YOLO (0.86 vs 0.80) should not be read as "SSD is better": AP50 moved by
#   up to 0.05 between consecutive checkpoints of the same run, each model was trained once, and the test
#   set has only 34 images.
#
# **Task 2 — pretrained SSD and YOLO.** Both pretrained detectors beat every from-scratch model after 40
# epochs of fine-tuning, and above all their boxes are much tighter (AP75 0.84 and 0.89 against 0.49 for
# the best custom model). YOLOv8n gives the best result of this notebook with fewer parameters (3.1 M)
# than either improved custom model. Its numbers were cross-checked with Ultralytics' own validation
# (AP50 0.968, mAP 0.805 against 0.965 and 0.791 from the evaluation code used here).
#
# **Compared with Faster R-CNN (Tutorial 8, same data and metric).** From scratch, the custom two-stage
# Faster R-CNN with the deeper backbone reached AP50 0.957 / mAP 0.585, ahead of both improved
# one-stage models here; among pretrained models Faster R-CNN ResNet50-FPN (0.989 / 0.807) and YOLOv8n
# (0.965 / 0.791) are close, with YOLOv8n being 13 times smaller.
#
# **Limits of these numbers.** One run per model, 34 test images, one object class. The boxes come from
# the annotations distributed with the dataset, not from hand-labelling (see Tutorial 8). The loss,
# anchor matching and decoding added around the tutorial networks follow the SSD and YOLOv2 papers in
# simplified form; they are not the tutorial's code, which stops at the output shapes.
