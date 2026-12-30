# %% [markdown]
# # Tutorial 8 — Object Detection using Faster R-CNN (Custom Model, PyTorch)
#
# **Objectives:** understand Faster R-CNN, ROI pooling, Intersection over Union (IoU) and mean Average
# Precision (mAP).
#
# The tutorial code is Keras; it is ported to PyTorch here (the course asks for PyTorch from Tutorial 6
# onwards, and it lets the training in Part D run on the GPU).
#
# | Part | Content |
# |---|---|
# | A | Tutorial steps 1–11: backbone, RPN, ROI pooling, heads, complete model, IoU, precision/recall, AP, mAP |
# | B | Task 1: change the number of layers |
# | C | Task 2: run the (untrained) model on real data and see what it shows |
# | D | Task 3: train and test a custom Faster R-CNN on ~150 labelled images |

# %% [markdown]
# ## Part A — the tutorial in PyTorch
# ### Step 1 — Import libraries

# %%
import json
import math
import os
import random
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
from torchvision.models.detection import FasterRCNN, fasterrcnn_resnet50_fpn, FasterRCNN_ResNet50_FPN_Weights
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchvision.models.detection.rpn import AnchorGenerator
from torchvision.ops import MultiScaleRoIAlign, box_iou, masks_to_boxes, roi_align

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

# %% [markdown]
# ### Step 2 — Construct the backbone
# A simple CNN is used as feature extractor: four 3×3 convolutions (64 → 128 → 256 → 512 channels) with
# three 2×2 max-pools in between. A 224×224 image becomes a 28×28 feature map with 512 channels
# (total stride 8).
#
# The number of layers is a parameter (`channels`, `convs_per_stage`, `norm`) so that Task 1 can change it;
# the defaults reproduce the tutorial network exactly.

# %%
def build_backbone(channels=(64, 128, 256, 512), convs_per_stage=1, norm=False):
    """Simple CNN backbone. A 2x2 max-pool sits between consecutive stages.

    channels        : output channels of each stage (tutorial: 64, 128, 256, 512)
    convs_per_stage : number of 3x3 conv + ReLU layers in every stage (tutorial: 1)
    norm            : add GroupNorm after each convolution (helps when training from scratch)
    """
    layers, cin = [], 3
    for s, cout in enumerate(channels):
        if s > 0:
            layers.append(nn.MaxPool2d(2))
        for _ in range(convs_per_stage):
            layers.append(nn.Conv2d(cin, cout, 3, padding=1))
            if norm:
                layers.append(nn.GroupNorm(8, cout))
            layers.append(nn.ReLU(inplace=True))
            cin = cout
    backbone = nn.Sequential(*layers)
    backbone.out_channels = cin                    # read by torchvision's FasterRCNN in Part D
    backbone.stride = 2 ** (len(channels) - 1)
    return backbone


backbone = build_backbone()
print(backbone)
print("feature map for a 224x224 image:", tuple(backbone(torch.zeros(1, 3, 224, 224)).shape))

# %% [markdown]
# ### Step 3 — Construct the Region Proposal Network (RPN)
# The RPN slides a 3×3 convolution over the feature map and predicts, for each of the 9 anchors at every
# position:
#
# * **objectness score** — does the anchor contain an object or not (9 × 2 sigmoid outputs, as in the tutorial);
# * **bounding-box regression** — 4 values that adjust the anchor to fit the object (9 × 4 outputs).

# %%
class RPN(nn.Module):
    def __init__(self, in_channels=512, num_anchors=9):
        super().__init__()
        self.rpn_conv = nn.Conv2d(in_channels, 512, 3, padding=1)
        self.rpn_class = nn.Conv2d(512, num_anchors * 2, 1)    # 9 anchors, 2 classes (object / non-object)
        self.rpn_bbox = nn.Conv2d(512, num_anchors * 4, 1)     # 9 anchors, 4 bounding-box values

    def forward(self, feature_map):
        x = F.relu(self.rpn_conv(feature_map))
        return torch.sigmoid(self.rpn_class(x)), self.rpn_bbox(x)

# %% [markdown]
# ### Step 4 — Implement the ROI pooling layer
# ROI pooling cuts each region of interest out of the feature map and resamples it to a fixed 7×7 grid,
# so regions of any size can be fed to the same fully connected layers.
#
# The tutorial uses `tf.image.crop_and_resize` (bilinear crop). The PyTorch equivalent is
# `torchvision.ops.roi_align`. As in the tutorial, ROIs are given as normalised
# `[ymin, xmin, ymax, xmax]` and all belong to the first image of the batch.

# %%
class ROIPoolingLayer(nn.Module):
    def __init__(self, pool_size=(7, 7)):
        super().__init__()
        self.pool_size = pool_size

    def forward(self, feature_map, rois):
        rois = rois.reshape(-1, 4)                                   # (num_rois, 4) normalised y1, x1, y2, x2
        h, w = feature_map.shape[-2:]
        scale = torch.tensor([w, h, w, h], dtype=rois.dtype, device=rois.device)
        boxes = rois[:, [1, 0, 3, 2]] * scale                         # -> x1, y1, x2, y2 in feature-map cells
        batch_indices = torch.zeros(len(boxes), 1, dtype=rois.dtype, device=rois.device)
        pooled_rois = roi_align(feature_map, torch.cat([batch_indices, boxes], dim=1), self.pool_size)
        return pooled_rois                                            # (num_rois, C, 7, 7)


roi_pooling_layer = ROIPoolingLayer((7, 7))

# %% [markdown]
# ### Step 5 — Create classification and regression heads
# The pooled features are flattened and passed through a dense layer; two outputs follow: class
# probabilities and 4 box adjustments per class.

# %%
class DetectionHeads(nn.Module):
    def __init__(self, in_features, num_classes):
        super().__init__()
        self.dense = nn.Linear(in_features, 1024)
        self.classifier = nn.Linear(1024, num_classes)
        self.bbox_regressor = nn.Linear(1024, num_classes * 4)       # 4 values per bounding box

    def forward(self, pooled_rois):
        x = F.relu(self.dense(torch.flatten(pooled_rois, 1)))
        return torch.softmax(self.classifier(x), dim=1), self.bbox_regressor(x)

# %% [markdown]
# ### Step 6 — Assemble the complete Faster R-CNN model

# %%
class TutorialFasterRCNN(nn.Module):
    """Inputs: image batch and ROIs. Outputs: rpn_class, rpn_bbox, classifier, bbox_regressor."""

    def __init__(self, num_classes, backbone=None):
        super().__init__()
        self.backbone = backbone if backbone is not None else build_backbone()      # feature extraction
        self.rpn = RPN(self.backbone.out_channels)                                  # RPN
        self.roi_pooling = ROIPoolingLayer((7, 7))                                  # ROI pooling
        self.heads = DetectionHeads(self.backbone.out_channels * 7 * 7, num_classes)  # classification & regression

    def forward(self, input_image, rois):
        feature_map = self.backbone(input_image)
        rpn_class, rpn_bbox = self.rpn(feature_map)
        pooled_rois = self.roi_pooling(feature_map, rois)
        classifier, bbox_regressor = self.heads(pooled_rois)
        return rpn_class, rpn_bbox, classifier, bbox_regressor


def build_faster_rcnn(num_classes, **backbone_kwargs):
    return TutorialFasterRCNN(num_classes, build_backbone(**backbone_kwargs))

# %% [markdown]
# ### Step 7 — Print the summary of the model
# PyTorch has no `model.summary()`, so a small helper prints the same table (layer, output shape,
# parameters) using forward hooks.

# %%
def model_summary(model, *inputs):
    rows, hooks = [], []
    for name, module in model.named_modules():
        if not list(module.children()):
            hooks.append(module.register_forward_hook(
                lambda m, i, o, name=name: rows.append(
                    (name, type(m).__name__, tuple(o.shape), sum(p.numel() for p in m.parameters())))))
    with torch.no_grad():
        model(*inputs)
    for h in hooks:
        h.remove()
    print(f"{'Layer':30s} {'Type':16s} {'Output shape':22s} {'Param #':>12s}")
    print("-" * 83)
    for name, kind, shape, n in rows:
        print(f"{name:30s} {kind:16s} {str(shape):22s} {n:12,d}")
    print("-" * 83)
    total = sum(p.numel() for p in model.parameters())
    print(f"Total params: {total:,} ({total * 4 / 2**20:.1f} MB)")
    return total


num_classes = 80                                   # example number of classes for the COCO dataset
faster_rcnn = build_faster_rcnn(num_classes)
dummy_image = torch.rand(1, 3, 224, 224)
dummy_rois = torch.tensor([[0.1, 0.1, 0.5, 0.5], [0.3, 0.2, 0.9, 0.8], [0.0, 0.0, 1.0, 1.0]])
_ = model_summary(faster_rcnn, dummy_image, dummy_rois)

rpn_class, rpn_bbox, classifier, bbox_regressor = faster_rcnn(dummy_image, dummy_rois)
print("\nrpn_class     ", tuple(rpn_class.shape), " = (batch, 9 anchors x 2, 28, 28)")
print("rpn_bbox      ", tuple(rpn_bbox.shape), " = (batch, 9 anchors x 4, 28, 28)")
print("classifier    ", tuple(classifier.shape), "       = (num_rois, num_classes)")
print("bbox_regressor", tuple(bbox_regressor.shape), "      = (num_rois, num_classes x 4)")

# %% [markdown]
# ### Step 8 — Calculating IoU
# IoU = area of overlap / area of union. Boxes are `[ymin, xmin, ymax, xmax]`.

# %%
def calculate_iou(box1, box2):
    ymin1, xmin1, ymax1, xmax1 = box1
    ymin2, xmin2, ymax2, xmax2 = box2
    inter_xmin = max(xmin1, xmin2)
    inter_ymin = max(ymin1, ymin2)
    inter_xmax = min(xmax1, xmax2)
    inter_ymax = min(ymax1, ymax2)
    inter_area = max(0, inter_xmax - inter_xmin) * max(0, inter_ymax - inter_ymin)
    area1 = (xmax1 - xmin1) * (ymax1 - ymin1)
    area2 = (xmax2 - xmin2) * (ymax2 - ymin2)
    union_area = area1 + area2 - inter_area
    iou = inter_area / union_area if union_area != 0 else 0
    return iou


print("IoU of the two sample boxes used in Step 11:",
      round(calculate_iou([0.1, 0.1, 0.4, 0.4], [0.12, 0.12, 0.42, 0.42]), 3))

# %% [markdown]
# ### Step 9 — Calculating precision & recall
# A prediction is a **true positive** if it overlaps a not-yet-matched ground-truth box of the same class
# with IoU ≥ 0.5, otherwise a **false positive**; unmatched ground-truth boxes are **false negatives**.
# Precision = TP / (TP + FP), recall = TP / (TP + FN).

# %%
def calculate_precision_recall(pred_boxes, pred_scores, pred_labels, gt_boxes, gt_labels, iou_threshold=0.5):
    tp, fp = 0, 0
    matched_gt = set()
    for i, pred_box in enumerate(pred_boxes):
        if pred_scores[i] < iou_threshold:       # (tutorial code: low-confidence predictions are skipped)
            continue
        best_iou = 0
        best_gt_index = -1
        for j, gt_box in enumerate(gt_boxes):
            if pred_labels[i] == gt_labels[j] and j not in matched_gt:
                iou = calculate_iou(pred_box, gt_box)
                if iou > best_iou:
                    best_iou = iou
                    best_gt_index = j
        if best_iou >= iou_threshold:
            tp += 1
            matched_gt.add(best_gt_index)
        else:
            fp += 1
    fn = len(gt_boxes) - len(matched_gt)
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0
    return precision, recall

# %% [markdown]
# ### Step 10 — Calculating Average Precision & mAP
# AP is the area under the precision–recall curve of one class; mAP is the mean of the APs of all classes.

# %%
def calculate_ap(precisions, recalls):
    precisions = [0.0] + precisions + [0.0]
    recalls = [0.0] + recalls + [1.0]
    for i in range(len(precisions) - 1, 0, -1):
        precisions[i - 1] = max(precisions[i - 1], precisions[i])
    indices = [i for i in range(1, len(recalls)) if recalls[i] != recalls[i - 1]]
    ap = sum((recalls[i] - recalls[i - 1]) * precisions[i] for i in indices)
    return ap


def calculate_map(predictions, ground_truths, num_classes, iou_threshold=0.5):
    average_precisions = []
    for class_id in range(1, num_classes):          # assuming class_id 0 is background
        all_precisions = []
        all_recalls = []
        for pred, gt in zip(predictions, ground_truths):
            pred_boxes = [box for i, box in enumerate(pred["boxes"]) if pred["labels"][i] == class_id]
            pred_scores = [score for i, score in enumerate(pred["scores"]) if pred["labels"][i] == class_id]
            gt_boxes = [box for i, box in enumerate(gt["boxes"]) if gt["labels"][i] == class_id]
            precision, recall = calculate_precision_recall(
                pred_boxes, pred_scores, [class_id] * len(pred_boxes), gt_boxes, [class_id] * len(gt_boxes),
                iou_threshold)
            all_precisions.append(precision)
            all_recalls.append(recall)
        ap = calculate_ap(all_precisions, all_recalls)
        average_precisions.append(ap)
    mAP = np.mean(average_precisions)
    return mAP

# %% [markdown]
# ### Step 11 — Sample values for obtaining mAP

# %%
predictions = [
    {"boxes": [[0.1, 0.1, 0.4, 0.4], [0.5, 0.5, 0.8, 0.8]], "scores": [0.9, 0.7], "labels": [1, 2]}
]
ground_truths = [
    {"boxes": [[0.12, 0.12, 0.42, 0.42], [0.5, 0.5, 0.8, 0.8]], "labels": [1, 2]}
]

num_classes = 80                       # number of classes in the dataset (e.g. 80 for COCO)
mean_ap = calculate_map(predictions, ground_truths, num_classes)
print(f"Mean Average Precision (mAP): {mean_ap:.2f}")

# %% [markdown]
# **Why is the mAP only 0.03 when both sample predictions are correct?** The loop averages over all 79
# foreground classes, and the 77 classes that do not occur in the sample each contribute an AP of 0:
# (1 + 1 + 77 × 0) / 79 = 0.025. Standard practice (Pascal VOC, COCO) is to average only over the classes
# that actually have ground-truth objects, which gives the expected value of 1.0:

# %%
present = sorted({l for gt in ground_truths for l in gt["labels"]})
print("classes present in the ground truth:", present)
print(f"mAP with num_classes = 3 (background + the 2 classes present): "
      f"{calculate_map(predictions, ground_truths, num_classes=3):.2f}")

# %% [markdown]
# ## Part B — Task 1: change the number of layers
#
# Four backbones are built with the same function and compared: a shallower one, the tutorial one, and
# two deeper ones. More stages mean more down-sampling (a coarser feature map with a larger receptive
# field); more convolutions per stage mean more capacity at the same resolution.

# %%
BACKBONES = {
    "shallow: 3 conv layers": dict(channels=(64, 128, 256)),
    "tutorial: 4 conv layers": dict(channels=(64, 128, 256, 512)),
    "deeper: 8 conv layers": dict(channels=(64, 128, 256, 512), convs_per_stage=2),
    "deepest: 10 conv layers, 5 stages": dict(channels=(32, 64, 128, 256, 512), convs_per_stage=2),
}


@torch.no_grad()
def forward_ms(model, *inputs, reps=10):
    model(*inputs)
    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(reps):
        model(*inputs)
    if device.type == "cuda":
        torch.cuda.synchronize()
    return (time.perf_counter() - t0) / reps * 1000


print(f"{'backbone':36s} {'conv layers':>11s} {'stride':>6s} {'feature map':>16s} "
      f"{'backbone params':>15s} {'model params':>13s} {'ms / image':>10s}")
for name, kw in BACKBONES.items():
    m = build_faster_rcnn(num_classes=80, **kw).to(device).eval()
    fmap = m.backbone(dummy_image.to(device))
    n_conv = sum(isinstance(l, nn.Conv2d) for l in m.backbone)
    print(f"{name:36s} {n_conv:11d} {m.backbone.stride:6d} {str(tuple(fmap.shape[1:])):>16s} "
          f"{sum(p.numel() for p in m.backbone.parameters()):15,d} {sum(p.numel() for p in m.parameters()):13,d} "
          f"{forward_ms(m, dummy_image.to(device), dummy_rois.to(device)):10.2f}")
    del m

# %% [markdown]
# Most of the parameters are not in the backbone at all but in the first dense layer of the detection
# head (512 × 7 × 7 inputs × 1024 units ≈ 25.7 M). With only three stages the backbone ends at 256
# channels, which halves that dense layer — this is why the "shallow" model is so much smaller.
# Whether the extra layers actually help detection is tested by training in Part D.

# %% [markdown]
# ## Part C — Task 2: take some data and just test it — what does it show?
#
# **Data.** The Penn-Fudan pedestrian dataset: 170 street photos containing 423 pedestrians, each with
# a hand-drawn instance mask from which the bounding box is derived. The same images are used for
# training in Part D.
#
# Here one image is pushed through the **untrained** tutorial model. The ground-truth boxes plus a few
# random boxes are used as ROIs (the tutorial model takes ROIs as an input).

# %%
PF_ROOT = DATA / "PennFudan" / "PennFudanPed"
image_files = sorted((PF_ROOT / "PNGImages").glob("*.png"))
mask_files = sorted((PF_ROOT / "PedMasks").glob("*.png"))
print(len(image_files), "images")


def load_sample(i):
    """Returns image tensor (3, H, W) in [0, 1] and boxes (N, 4) as x1, y1, x2, y2 in pixels."""
    img = torch.from_numpy(np.array(Image.open(image_files[i]).convert("RGB"))).permute(2, 0, 1).float() / 255
    mask = torch.from_numpy(np.array(Image.open(mask_files[i])))
    ids = mask.unique()[1:]                                    # 0 is background
    boxes = masks_to_boxes(mask[None] == ids[:, None, None])
    return img, boxes


def draw_boxes(ax, boxes, color, labels=None, lw=2):
    for k, b in enumerate(boxes):
        x1, y1, x2, y2 = [float(v) for v in b]
        ax.add_patch(patches.Rectangle((x1, y1), x2 - x1, y2 - y1, fill=False, edgecolor=color, linewidth=lw))
        if labels is not None:
            ax.text(x1, y1 - 3, labels[k], color="white", fontsize=7, va="bottom",
                    bbox=dict(facecolor=color, edgecolor="none", pad=1))


seed_everything(0)
img, gt_boxes = load_sample(0)
H, W = img.shape[1:]
img224 = F.interpolate(img[None], size=(224, 224), mode="bilinear", align_corners=False)

# ROIs: ground-truth boxes + 4 random boxes, normalised [ymin, xmin, ymax, xmax]
gt_norm = gt_boxes[:, [1, 0, 3, 2]] / torch.tensor([H, W, H, W])
p1 = torch.rand(4, 2) * 0.5
rand_norm = torch.cat([p1, p1 + 0.2 + torch.rand(4, 2) * 0.3], dim=1).clamp(max=1.0)
rois = torch.cat([gt_norm, rand_norm])

untrained = build_faster_rcnn(num_classes=2)        # class 0 = background, class 1 = person
untrained.eval()
with torch.no_grad():
    rpn_class, rpn_bbox, cls_prob, bbox_reg = untrained(img224, rois)

print("class probabilities per ROI  [background, person]:")
for k, p in enumerate(cls_prob.tolist()):
    kind = "ground-truth box" if k < len(gt_boxes) else "random box"
    print(f"  ROI {k} ({kind:16s})  {p[0]:.3f}  {p[1]:.3f}")
print(f"RPN objectness: mean {rpn_class.mean():.3f}, min {rpn_class.min():.3f}, max {rpn_class.max():.3f}")

fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
axes[0].imshow(img.permute(1, 2, 0))
roi_px = rois[:, [1, 0, 3, 2]] * torch.tensor([W, H, W, H])
draw_boxes(axes[0], roi_px[len(gt_boxes):], PALETTE[1], [f"person {p[1]:.2f}" for p in cls_prob[len(gt_boxes):].tolist()])
draw_boxes(axes[0], roi_px[:len(gt_boxes)], PALETTE[0], [f"person {p[1]:.2f}" for p in cls_prob[:len(gt_boxes)].tolist()])
axes[0].set_title("Untrained model: P(person) for ground-truth ROIs (blue) and random ROIs (orange)", fontsize=9)
axes[0].axis("off")
im = axes[1].imshow(rpn_class[0].mean(0), cmap="Blues", vmin=0, vmax=1)
axes[1].set_title("RPN objectness, mean over anchors (28×28)", fontsize=9)
axes[1].grid(False)
fig.colorbar(im, fraction=0.046)
fig.tight_layout()
fig.savefig(OUT / "untrained_model_on_real_image.png")
plt.show()

# mAP of the untrained model with the tutorial functions (each ROI labelled with its most likely class)
pred = {"boxes": rois.tolist(), "scores": cls_prob.max(1).values.tolist(), "labels": cls_prob.argmax(1).tolist()}
gt = {"boxes": gt_norm.tolist(), "labels": [1] * len(gt_norm)}
print(f"\nTutorial mAP of the untrained model on this image: {calculate_map([pred], [gt], num_classes=2):.2f}")

# %% [markdown]
# **What it shows.** With random weights every ROI — whether it is a real pedestrian or a random patch of
# street — gets roughly the same class probabilities (close to 0.5 / 0.5), and the RPN objectness map is
# flat, with no relation to where the people are. The architecture produces outputs of the right
# *shape*, but the outputs carry no information until the network is trained. The tutorial model also has
# no loss function, no anchors and no proposal step (ROIs are an input), so it cannot be trained as it
# stands; Part D adds those pieces.

# %% [markdown]
# ## Part D — Task 3: train and test a custom Faster R-CNN on ~150 labelled images
#
# ### Data
# The 170 Penn-Fudan images are split into **136 for training and 34 for testing** (fixed random seed).
# The model only ever sees the 136 training images; the 34 test images are used for the reported numbers.
#
# > **Note on the labels.** The task sheet asks for ~150 images labelled by hand with a labelling tool.
# > The boxes used here are the annotations distributed with the Penn-Fudan dataset. To use your own
# > labelled images instead, make `load_sample` return your image and its boxes
# > (`x1, y1, x2, y2` in pixels) — nothing else in this notebook depends on the dataset.

# %%
seed_everything(0)
order = torch.randperm(len(image_files), generator=torch.Generator().manual_seed(0)).tolist()
test_ids, train_ids = sorted(order[:34]), sorted(order[34:])
if QUICK:
    train_ids, test_ids = train_ids[:16], test_ids[:8]
SAMPLES = {i: load_sample(i) for i in train_ids + test_ids}          # everything fits in memory
n_boxes = lambda ids: sum(len(SAMPLES[i][1]) for i in ids)
print(f"train: {len(train_ids)} images, {n_boxes(train_ids)} pedestrians | "
      f"test: {len(test_ids)} images, {n_boxes(test_ids)} pedestrians")


class PedestrianDataset(torch.utils.data.Dataset):
    """Returns (image, target) in the format torchvision detection models expect."""

    def __init__(self, ids, train):
        self.ids, self.train = ids, train

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, k):
        img, boxes = SAMPLES[self.ids[k]]
        if self.train:                                   # light augmentation
            if random.random() < 0.5:                    # horizontal flip
                img = img.flip(-1)
                boxes = boxes.clone()
                boxes[:, [0, 2]] = img.shape[-1] - boxes[:, [2, 0]]
            img = (img * random.uniform(0.75, 1.25)).clamp(0, 1)      # brightness
        return img, {"boxes": boxes, "labels": torch.ones(len(boxes), dtype=torch.int64)}


collate = lambda batch: tuple(zip(*batch))
train_loader = torch.utils.data.DataLoader(PedestrianDataset(train_ids, True), batch_size=4, shuffle=True,
                                           collate_fn=collate, drop_last=True)
test_ds = PedestrianDataset(test_ids, False)

fig, axes = plt.subplots(1, 4, figsize=(13, 3.6))
for ax, i in zip(axes, train_ids[:4]):
    im, bx = SAMPLES[i]
    ax.imshow(im.permute(1, 2, 0))
    draw_boxes(ax, bx, PALETTE[0])
    ax.set_title(f"{image_files[i].name}  ({len(bx)} boxes)", fontsize=8)
    ax.axis("off")
fig.suptitle("Training images with their ground-truth boxes", fontsize=10)
fig.tight_layout()
plt.show()

# %% [markdown]
# ### A trainable custom Faster R-CNN
#
# The tutorial model defines the *layers*. To train it, three more things are required, all described in
# the "Maths for Faster R-CNN" notes: anchor boxes with ground-truth assignment, turning RPN outputs
# into proposals (decode + non-maximum suppression) and the four losses (RPN objectness, RPN box,
# detection class, detection box). `torchvision.models.detection.FasterRCNN` supplies exactly this
# machinery around **our own** modules:
#
# | Tutorial step | Module used here |
# |---|---|
# | 2 backbone | `build_backbone(...)` from Part A |
# | 3 RPN | `CustomRPNHead`: 3×3 conv → objectness and box-delta 1×1 convs, 9 anchors per position |
# | 4 ROI pooling | 7×7 ROI Align |
# | 5 heads | `CustomBoxHead` (Flatten → Dense 1024) + class and box outputs |
#
# The 9 anchors are 3 sizes (64, 128, 256 px) × 3 height/width ratios (1, 2, 3) — pedestrians are tall
# and narrow. One objectness output per anchor is used (sigmoid + binary cross-entropy) instead of two.

# %%
class CustomRPNHead(nn.Module):
    def __init__(self, in_channels, num_anchors):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, 512, 3, padding=1)
        self.cls_logits = nn.Conv2d(512, num_anchors, 1)
        self.bbox_pred = nn.Conv2d(512, num_anchors * 4, 1)
        for layer in (self.conv, self.cls_logits, self.bbox_pred):
            nn.init.normal_(layer.weight, std=0.01)
            nn.init.zeros_(layer.bias)

    def forward(self, features):                       # list with one feature map per pyramid level
        logits, bbox_reg = [], []
        for f in features:
            t = F.relu(self.conv(f))
            logits.append(self.cls_logits(t))
            bbox_reg.append(self.bbox_pred(t))
        return logits, bbox_reg


class CustomBoxHead(nn.Module):
    def __init__(self, in_channels, pool=7, hidden=1024):
        super().__init__()
        self.dense = nn.Linear(in_channels * pool * pool, hidden)

    def forward(self, x):
        return F.relu(self.dense(torch.flatten(x, 1)))


# Images are rescaled so the shorter side is one of TRAIN_SIZES (random, multi-scale training);
# at test time the last entry is used.
TRAIN_SIZES = (320, 352, 416, 448, 384)


def build_custom_detector(num_classes=2, **backbone_kwargs):
    backbone = build_backbone(**backbone_kwargs)
    anchor_generator = AnchorGenerator(sizes=((64, 128, 256),), aspect_ratios=((1.0, 2.0, 3.0),))
    return FasterRCNN(
        backbone,
        rpn_anchor_generator=anchor_generator,
        rpn_head=CustomRPNHead(backbone.out_channels, anchor_generator.num_anchors_per_location()[0]),
        box_roi_pool=MultiScaleRoIAlign(featmap_names=["0"], output_size=7, sampling_ratio=2),
        box_head=CustomBoxHead(backbone.out_channels),
        box_predictor=FastRCNNPredictor(1024, num_classes),          # class scores + 4 box deltas per class
        min_size=TRAIN_SIZES, max_size=640,
    )

# %% [markdown]
# ### Evaluation: precision–recall curve, AP and mAP on a whole test set
#
# The tutorial's `calculate_map` computes one precision/recall pair per image. The standard definition
# ranks **all detections of the test set by confidence**, marks each as TP or FP (using the same IoU
# matching as Step 9) and integrates the resulting precision–recall curve. That is implemented below.
# With a single class ("person"), mAP equals the AP of that class. Reported numbers:
#
# * **AP50** — AP at IoU 0.5 (the Pascal-VOC metric, the threshold the tutorial uses);
# * **AP75** — AP at IoU 0.75 (boxes must be tight);
# * **mAP@[.5:.95]** — mean AP over IoU thresholds 0.50, 0.55, …, 0.95 (the COCO metric).

# %%
def precision_recall_curve(detections, ground_truths, iou_threshold=0.5):
    """detections: list of (boxes[N,4], scores[N]) per image; ground_truths: list of boxes[M,4]."""
    scores, is_tp = [], []
    n_gt = sum(len(g) for g in ground_truths)
    for (boxes, sc), gt in zip(detections, ground_truths):
        matched = torch.zeros(len(gt), dtype=torch.bool)
        ious = box_iou(boxes, gt) if len(boxes) and len(gt) else torch.zeros(len(boxes), len(gt))
        for i in sc.argsort(descending=True).tolist():       # most confident detection first
            hit = False
            if len(gt):
                iou = ious[i].masked_fill(matched, -1.0)     # each ground-truth box can be matched once
                j = int(iou.argmax())
                if iou[j] >= iou_threshold:
                    matched[j], hit = True, True
            scores.append(float(sc[i]))
            is_tp.append(hit)
    rank = np.argsort(-np.array(scores), kind="stable")
    tp = np.cumsum(np.array(is_tp, dtype=float)[rank]) if len(rank) else np.zeros(0)
    precision = tp / np.arange(1, len(tp) + 1)
    recall = tp / max(n_gt, 1)
    return precision, recall


def average_precision(precision, recall):
    """Area under the precision envelope, sampled at 101 recall points (COCO convention)."""
    if len(precision) == 0:
        return 0.0
    envelope = np.maximum.accumulate(precision[::-1])[::-1]
    idx = np.searchsorted(recall, np.linspace(0, 1, 101), side="left")
    return float(np.mean([envelope[i] if i < len(envelope) else 0.0 for i in idx]))


@torch.no_grad()
def detect(model, dataset, batch_size=4):
    model.eval()
    dets, gts = [], []
    for s in range(0, len(dataset), batch_size):
        items = [dataset[k] for k in range(s, min(s + batch_size, len(dataset)))]
        outputs = model([im.to(device) for im, _ in items])
        dets += [(o["boxes"].cpu(), o["scores"].cpu()) for o in outputs]
        gts += [t["boxes"] for _, t in items]
    return dets, gts


def evaluate_detector(model, dataset):
    dets, gts = detect(model, dataset)
    aps = {round(t, 2): average_precision(*precision_recall_curve(dets, gts, t)) for t in np.arange(0.5, 0.96, 0.05)}
    return {"AP50": aps[0.5], "AP75": aps[0.75], "mAP": float(np.mean(list(aps.values()))),
            "pr50": precision_recall_curve(dets, gts, 0.5), "dets": dets, "gts": gts}

# %% [markdown]
# ### Training loop
# SGD with momentum, a one-cycle learning-rate schedule (short warm-up, then cosine decay), gradient
# clipping and mixed precision. The loss is the sum of the four Faster R-CNN losses. AP50 on the held-out images is logged
# every few epochs to show the learning curve; it is not used to select a checkpoint (the number of
# epochs is fixed in advance).

# %%
TRAINED = {}


def train_detector(name, model, epochs, lr, eval_every=10):
    seed_everything(0)
    model.to(device)
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.SGD(params, lr=lr, momentum=0.9, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=lr, total_steps=epochs * len(train_loader),
                                                    pct_start=0.1)
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler(enabled=use_amp)
    print(f"=== {name}: {sum(p.numel() for p in params):,} trainable parameters, {epochs} epochs ===")
    history = {"loss": [], "parts": [], "ap50_epochs": [], "ap50": []}
    t0 = time.time()
    for epoch in range(1, epochs + 1):
        model.train()
        sums, n = {}, 0
        for images, targets in train_loader:
            images = [im.to(device) for im in images]
            targets = [{k: v.to(device) for k, v in t.items()} for t in targets]
            with torch.autocast(device.type, enabled=use_amp):          # mixed precision: ~2x faster on the GPU
                loss_dict = model(images, targets)
                loss = sum(loss_dict.values())
            if not torch.isfinite(loss):
                raise RuntimeError(f"loss became {loss.item()} at epoch {epoch}")
            optimizer.zero_grad()
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(params, 10.0)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            for k, v in loss_dict.items():
                sums[k] = sums.get(k, 0.0) + v.item()
            n += 1
        parts = {k: v / n for k, v in sums.items()}
        history["loss"].append(sum(parts.values()))
        history["parts"].append(parts)
        if epoch % eval_every == 0 or epoch == epochs:
            ap50 = evaluate_detector(model, test_ds)["AP50"]
            history["ap50_epochs"].append(epoch)
            history["ap50"].append(ap50)
            print(f"  epoch {epoch:3d}/{epochs}  loss {history['loss'][-1]:.3f}  "
                  f"(rpn_cls {parts['loss_objectness']:.3f}, rpn_box {parts['loss_rpn_box_reg']:.3f}, "
                  f"det_cls {parts['loss_classifier']:.3f}, det_box {parts['loss_box_reg']:.3f})  "
                  f"held-out AP50 {ap50:.3f}  [{time.time() - t0:4.0f}s]")
    result = evaluate_detector(model, test_ds)
    result.update(history=history, seconds=time.time() - t0, params=sum(p.numel() for p in model.parameters()))
    print(f"  TEST: AP50 {result['AP50']:.3f} | AP75 {result['AP75']:.3f} | mAP@[.5:.95] {result['mAP']:.3f}"
          f"   ({result['seconds']:.0f}s)\n")
    TRAINED[name] = result
    return model

# %% [markdown]
# ### Model 1 — custom Faster R-CNN with the tutorial backbone (4 conv layers), trained from scratch

# %%
EPOCHS_SCRATCH = 2 if QUICK else 60
seed_everything(0)
model_tutorial = train_detector("Custom, tutorial backbone (4 conv)", build_custom_detector(),
                                epochs=EPOCHS_SCRATCH, lr=0.01)

# %% [markdown]
# ### Model 2 — more layers (Task 1 applied to the trained model)
# The deepest backbone from Part B: five stages with two convolutions each (10 conv layers, stride 16)
# and GroupNorm after every convolution, which makes a deeper network trainable from scratch with a
# batch of 4 images.

# %%
seed_everything(0)
model_deep = train_detector(
    "Custom, deeper backbone (10 conv + GroupNorm)",
    build_custom_detector(channels=(32, 64, 128, 256, 512), convs_per_stage=2, norm=True),
    epochs=EPOCHS_SCRATCH, lr=0.01)

# %% [markdown]
# ### Reference — a COCO-pretrained Faster R-CNN fine-tuned on the same 136 images
# Not a custom model: torchvision's Faster R-CNN with a ResNet50-FPN backbone pretrained on COCO, with
# its output layer replaced by a 2-class one. It shows what transfer learning (Tutorials 6–7) buys
# on a dataset this small, and is the yardstick for the from-scratch models.

# %%
seed_everything(0)
ref = fasterrcnn_resnet50_fpn(weights=FasterRCNN_ResNet50_FPN_Weights.COCO_V1, min_size=TRAIN_SIZES, max_size=640)
ref.roi_heads.box_predictor = FastRCNNPredictor(ref.roi_heads.box_predictor.cls_score.in_features, 2)
model_ref = train_detector("Reference: pretrained ResNet50-FPN, fine-tuned", ref,
                           epochs=2 if QUICK else 10, lr=0.01, eval_every=2)

# %% [markdown]
# ### Results

# %%
names = list(TRAINED)
print(f"{'model':48s} {'params':>12s} {'AP50':>6s} {'AP75':>6s} {'mAP@[.5:.95]':>13s} {'train time':>10s}")
for n in names:
    r = TRAINED[n]
    print(f"{n:48s} {r['params']:12,d} {r['AP50']:6.3f} {r['AP75']:6.3f} {r['mAP']:13.3f} {r['seconds']:9.0f}s")

fig, axes = plt.subplots(1, 3, figsize=(15, 3.9))
for k, n in enumerate(names):
    h = TRAINED[n]["history"]
    axes[0].plot(range(1, len(h["loss"]) + 1), h["loss"], color=PALETTE[k], label=n)
    axes[1].plot(h["ap50_epochs"], h["ap50"], marker="o", ms=4, color=PALETTE[k], label=n)
    p, r = TRAINED[n]["pr50"]
    axes[2].plot(r, p, color=PALETTE[k], label=f"{n}  (AP50 {TRAINED[n]['AP50']:.2f})")
axes[0].set(title="Training loss (sum of the 4 losses)", xlabel="epoch", ylabel="loss")
axes[1].set(title="AP50 on the held-out images during training", xlabel="epoch", ylabel="AP50", ylim=(0, 1.02))
axes[2].set(title="Precision–recall curve on the test set (IoU 0.5)", xlabel="recall", ylabel="precision",
            xlim=(0, 1.02), ylim=(0, 1.02))
axes[2].legend(frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.18))
fig.tight_layout()
fig.savefig(OUT / "training_curves_and_pr.png")
plt.show()

# %% [markdown]
# #### The four loss terms of the custom model
# RPN classification (objectness), RPN box regression, detection classification and detection box
# regression — the terms of $\mathcal{L}_{total} = \mathcal{L}_{RPN} + \mathcal{L}_{det}$.

# %%
fig, axes = plt.subplots(1, 2, figsize=(11, 3.6), sharey=True)
LOSS_NAMES = {"loss_objectness": "RPN objectness", "loss_rpn_box_reg": "RPN box",
              "loss_classifier": "detection class", "loss_box_reg": "detection box"}
for ax, n in zip(axes, names[:2]):
    parts = TRAINED[n]["history"]["parts"]
    for k, (key, lab) in enumerate(LOSS_NAMES.items()):
        ax.plot(range(1, len(parts) + 1), [p[key] for p in parts], color=PALETTE[k], label=lab)
    ax.set(title=n, xlabel="epoch")
axes[0].set_ylabel("loss")
axes[0].legend(frameon=False, fontsize=8)
fig.tight_layout()
fig.savefig(OUT / "loss_components.png")
plt.show()

# %% [markdown]
# #### Detections on test images
# Blue = ground truth, orange = predictions with confidence ≥ 0.5.

# %%
def show_detections(models_dict, ids, fname, score_thr=0.5):
    fig, axes = plt.subplots(len(models_dict), len(ids), figsize=(3.6 * len(ids), 3.0 * len(models_dict)), squeeze=False)
    for r, (title, model) in enumerate(models_dict.items()):
        model.eval()
        for c, k in enumerate(ids):
            im, target = test_ds[k]
            with torch.no_grad():
                out = model([im.to(device)])[0]
            keep = out["scores"] >= score_thr
            ax = axes[r, c]
            ax.imshow(im.permute(1, 2, 0))
            draw_boxes(ax, target["boxes"], PALETTE[0], lw=2.5)
            draw_boxes(ax, out["boxes"][keep].cpu(), PALETTE[1], [f"{s:.2f}" for s in out["scores"][keep].tolist()], lw=1.5)
            ax.axis("off")
            if c == 0:
                ax.set_title(title, fontsize=9, loc="left")
    fig.tight_layout()
    fig.savefig(OUT / fname)
    plt.show()


show_ids = list(range(min(5, len(test_ds))))
show_detections({"Custom, tutorial backbone": model_tutorial, "Custom, deeper backbone": model_deep,
                 "Reference: pretrained, fine-tuned": model_ref}, show_ids, "test_detections.png")

# %% [markdown]
# #### The tutorial's mAP function on the trained models
# The tutorial functions from Steps 8–10 applied to the real test set (boxes converted to normalised
# `[ymin, xmin, ymax, xmax]`). Note that this function computes one precision/recall pair per image and
# ignores predictions with a score below 0.5, so its value is not the same quantity as the AP50 above.

# %%
def to_tutorial_format(dets, gts):
    preds, truths = [], []
    for (boxes, scores), gt in zip(dets, gts):
        preds.append({"boxes": boxes[:, [1, 0, 3, 2]].tolist(), "scores": scores.tolist(), "labels": [1] * len(boxes)})
        truths.append({"boxes": gt[:, [1, 0, 3, 2]].tolist(), "labels": [1] * len(gt)})
    return preds, truths


for n in names:
    preds, truths = to_tutorial_format(TRAINED[n]["dets"], TRAINED[n]["gts"])
    print(f"{n:48s} tutorial calculate_map: {calculate_map(preds, truths, num_classes=2):.3f}   "
          f"ranked AP50: {TRAINED[n]['AP50']:.3f}")

if not QUICK:
    summary = {n: {k: TRAINED[n][k] for k in ("AP50", "AP75", "mAP", "params", "seconds")} for n in names}
    for n in names:
        summary[n]["history"] = {k: TRAINED[n]["history"][k] for k in ("loss", "ap50_epochs", "ap50")}
    (OUT / "results.json").write_text(json.dumps(summary, indent=1))

# %% [markdown]
# ## Conclusions
#
# Test set: 34 images with 82 pedestrians that were never used for training.
#
# | Model | Parameters | AP50 | AP75 | mAP@[.5:.95] | Training |
# |---|---|---|---|---|---|
# | Custom, tutorial backbone (4 conv), from scratch | 29.6 M | 0.804 | 0.252 | 0.384 | 60 epochs, 187 s |
# | Custom, deeper backbone (10 conv + GroupNorm), from scratch | 32.8 M | **0.957** | **0.631** | **0.585** | 60 epochs, 296 s |
# | Reference: COCO-pretrained ResNet50-FPN, fine-tuned | 41.3 M | 0.989 | 0.916 | 0.807 | 10 epochs, 59 s |
#
# **Task 1 — changing the number of layers.** Going from 4 to 10 convolution layers (and adding
# GroupNorm) raised AP50 from 0.80 to 0.96 and more than doubled AP75 (0.25 → 0.63) for only 11 % more
# parameters. The training loss shows why: the tutorial backbone is still at 0.89 after 60 epochs while
# the deeper one reaches 0.18 — the shallow model *underfits*. A likely reason is the receptive field:
# one output cell of the tutorial backbone sees a 38 × 38 px patch, the deeper one 140 × 140 px, while a
# pedestrian is typically 170–330 px tall at the 384 px test size. Depth and normalisation were changed
# together, so this experiment does not say how much each contributes.
#
# **Task 2 — untrained model on real data.** Every ROI gets ≈ 0.50 / 0.50 class probabilities and the
# RPN objectness stays between 0.49 and 0.51 everywhere: the outputs have the right shape but carry no
# information (tutorial mAP 0.00).
#
# **Task 3 — own model, trained and tested.**
#
# * The custom Faster R-CNN with the tutorial layers does learn to find pedestrians (AP50 0.80), but its
#   boxes are loose: AP75 is only 0.25, and the detection figure shows duplicate and misplaced boxes.
# * The deeper custom model finds almost every pedestrian (AP50 0.96); its remaining weakness is box
#   tightness (AP75 0.63).
# * Both from-scratch curves were still rising at epoch 60, so longer training would probably add a little.
# * The pretrained reference reaches AP50 0.99 after 2 epochs and ends with much tighter boxes (AP75 0.92)
#   in a fifth of the training time. With only 136 training images, transfer learning matters more than
#   any architecture change tried here.
#
# **The tutorial's `calculate_map`** gives 0.70 / 0.80 / 1.00 for the three models — the same ranking as
# AP50 (0.80 / 0.96 / 0.99) but not the same quantity. It builds the curve from one precision/recall
# pair *per image* in dataset order, so the result depends on the order of the images:
# `calculate_ap([1, 1], [1, 0.5])` is 0.5 while `calculate_ap([1, 1], [0.5, 1])` is 1.0. With
# `num_classes=80` it also averages in the classes that are absent (Step 11). The ranked
# precision–recall AP used above does not have these problems.
#
# **Limits of these numbers.** One training run per model (no repeated seeds) and a test set of 34
# images: differences of a few AP points are within noise; the gaps between the three models are much
# larger than that. The boxes come from the dataset's own annotations, not from hand-labelling with a
# labelling tool (see the note in Part D).
