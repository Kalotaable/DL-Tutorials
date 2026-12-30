# %% [markdown]
# # Tutorial 8_B — Object Detection using Faster R-CNN (Pre-Trained Model, PyTorch)
#
# **Objectives:** understand pretrained detection models, load one, and evaluate it on images.
#
# The tutorial loads a Faster R-CNN from TensorFlow Hub. The PyTorch counterpart is
# `torchvision.models.detection`, which ships Faster R-CNN models pretrained on the same COCO dataset.
#
# | Part | Content |
# |---|---|
# | A | Tutorial steps 1–6: load the pretrained model, detect, draw the boxes |
# | B | Task 1: test it on your own images |
# | C | Task 2: two more models with different backbones |
# | D | Task 3: evaluate on a set of images and compute the mAP |
# | E | The worked example from "Maths for Faster R-CNN", checked numerically |

# %% [markdown]
# ## Part A — the tutorial in PyTorch
# ### Step 1 — Import libraries

# %%
import contextlib
import io
import json
import math
import os
import time
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np
import torch
import torchvision
from PIL import Image
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
from torchvision.models import detection
from torchvision.transforms.functional import to_tensor

QUICK = os.environ.get("QUICK") == "1"          # smoke-test switch: evaluate on 20 images only
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("torch", torch.__version__, "| torchvision", torchvision.__version__, "| device:", device)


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
# ### Step 2 — Load the pretrained Faster R-CNN model
# Faster R-CNN with a ResNet50-FPN backbone, trained on COCO train2017. The class labels come with the
# weights. torchvision keeps the original COCO category ids (1–90 with gaps, 0 = background), so the
# label list has 91 entries of which 80 are real classes.

# %%
weights = detection.FasterRCNN_ResNet50_FPN_Weights.COCO_V1
model = detection.fasterrcnn_resnet50_fpn(weights=weights).to(device).eval()

COCO_CLASSES = weights.meta["categories"]
real_classes = [c for c in COCO_CLASSES if c not in ("__background__", "N/A")]
print(len(COCO_CLASSES), "label slots,", len(real_classes), "object classes:")
print(", ".join(real_classes))

# %% [markdown]
# ### Step 3 — Function for performing object detection
# torchvision detection models take a list of RGB image tensors in [0, 1] (any size — resizing and
# normalisation happen inside the model) and return, per image, `boxes` (x1, y1, x2, y2 in pixels),
# `labels` and `scores`, already sorted by score and filtered by non-maximum suppression.

# %%
@torch.no_grad()
def detect_objects(image_path, model, threshold=0.5):
    print(f"Loading image from: {image_path}")
    if not Path(image_path).exists():
        raise FileNotFoundError(f"Could not load image at {image_path}. Please check the file path.")
    image_rgb = Image.open(image_path).convert("RGB")           # load as RGB

    input_tensor = to_tensor(image_rgb).to(device)               # (3, H, W) float in [0, 1]
    detections = model([input_tensor])[0]                        # run object detection

    boxes = detections["boxes"].cpu().numpy()                    # bounding boxes
    class_indices = detections["labels"].cpu().numpy()           # class indices
    scores = detections["scores"].cpu().numpy()                  # confidence scores

    valid_detections = scores >= threshold                       # filter out low-confidence detections
    return np.array(image_rgb), boxes[valid_detections], class_indices[valid_detections], scores[valid_detections]

# %% [markdown]
# ### Step 4 — Function for displaying the image with bounding boxes

# %%
def draw_detections(ax, image, boxes, class_indices, scores, threshold=0.5, title=None):
    ax.imshow(image)
    for box, cls, score in zip(boxes, class_indices, scores):
        if score >= threshold:
            left, top, right, bottom = box
            ax.add_patch(patches.Rectangle((left, top), right - left, bottom - top, fill=False,
                                           edgecolor=PALETTE[0], linewidth=2))
            ax.text(left, top - 3, f"{COCO_CLASSES[cls]}: {score:.2f}", color="white", fontsize=8, va="bottom",
                    bbox=dict(facecolor=PALETTE[0], edgecolor="none", pad=1.5))
    ax.axis("off")
    if title:
        ax.set_title(title, fontsize=10)


def display_image_with_detections(image, boxes, class_indices, scores, threshold=0.5, save_as=None):
    fig, ax = plt.subplots(figsize=(12, 8))
    draw_detections(ax, image, boxes, class_indices, scores, threshold)
    if save_as:
        fig.savefig(OUT / save_as)
    plt.show()

# %% [markdown]
# ### Step 6 — Evaluating the model with the given image

# %%
image_path = DATA / "sample_images" / "street.jpg"
try:
    image_rgb, detected_boxes, detected_classes, detected_scores = detect_objects(image_path, model, threshold=0.5)
    display_image_with_detections(image_rgb, detected_boxes, detected_classes, detected_scores, save_as="tutorial_detection.png")
    for c, s in zip(detected_classes, detected_scores):
        print(f"  {COCO_CLASSES[c]:15s} {s:.2f}")
except FileNotFoundError as e:
    print(e)

# %% [markdown]
# ## Part B — Task 1: test it with your own images
# Put your own photos in the list below. The pictures used here are the sample images in `data/sample_images`.

# %%
MY_IMAGES = [DATA / "sample_images" / n for n in ["cats_on_couch.jpg", "dog.jpg", "zebra.jpg", "pizza.jpg"]]
MY_IMAGES = [p for p in MY_IMAGES if p.exists()]

fig, axes = plt.subplots(1, len(MY_IMAGES), figsize=(5 * len(MY_IMAGES), 4.6), squeeze=False)
for ax, path in zip(axes[0], MY_IMAGES):
    img, boxes, classes, scores = detect_objects(path, model, threshold=0.5)
    draw_detections(ax, img, boxes, classes, scores, title=f"{path.name}: {len(boxes)} detections")
fig.tight_layout()
fig.savefig(OUT / "own_images.png")
plt.show()

# %% [markdown]
# #### Effect of the confidence threshold
# The threshold trades precision for recall: a low value keeps doubtful boxes (more false positives),
# a high value keeps only the detections the model is sure about (more misses).

# %%
image_np, all_boxes, all_classes, all_scores = detect_objects(image_path, model, threshold=0.0)
fig, axes = plt.subplots(1, 3, figsize=(17, 4.8))
for ax, thr in zip(axes, [0.2, 0.5, 0.9]):
    draw_detections(ax, image_np, all_boxes, all_classes, all_scores, threshold=thr,
                    title=f"threshold {thr}: {(all_scores >= thr).sum()} detections")
fig.tight_layout()
fig.savefig(OUT / "threshold_effect.png")
plt.show()

# %% [markdown]
# ## Part C — Task 2: two more models with different backbones
#
# torchvision provides COCO-pretrained Faster R-CNN weights for two backbone families:
#
# | Model | Backbone |
# |---|---|
# | Faster R-CNN ResNet50-FPN (the tutorial model above) | ResNet50 + feature pyramid |
# | **Faster R-CNN MobileNetV3-Large-FPN** | MobileNetV3-Large + feature pyramid — a light, mobile backbone |
# | **Faster R-CNN ResNet50-FPN v2** | ResNet50 + feature pyramid, improved backbone weights, heads and training recipe |
# | Faster R-CNN MobileNetV3-Large-320-FPN | the MobileNetV3 backbone again, run on low-resolution (320 px) images |
#
# The two models in bold are the "two more models"; the 320 px variant is added to show how input
# resolution alone changes the picture.

# %%
MODEL_ZOO = {
    "ResNet50-FPN": (detection.fasterrcnn_resnet50_fpn, detection.FasterRCNN_ResNet50_FPN_Weights.COCO_V1),
    "MobileNetV3-L-FPN": (detection.fasterrcnn_mobilenet_v3_large_fpn, detection.FasterRCNN_MobileNet_V3_Large_FPN_Weights.COCO_V1),
    "ResNet50-FPN v2": (detection.fasterrcnn_resnet50_fpn_v2, detection.FasterRCNN_ResNet50_FPN_V2_Weights.COCO_V1),
    "MobileNetV3-L-320-FPN": (detection.fasterrcnn_mobilenet_v3_large_320_fpn, detection.FasterRCNN_MobileNet_V3_Large_320_FPN_Weights.COCO_V1),
}
MODELS = {"ResNet50-FPN": model}
for name, (builder, w) in MODEL_ZOO.items():
    if name not in MODELS:
        MODELS[name] = builder(weights=w).to(device).eval()
    print(f"{name:24s} {sum(p.numel() for p in MODELS[name].parameters()) / 1e6:5.1f} M parameters")

# %%
compare_images = [DATA / "sample_images" / "street.jpg", DATA / "sample_images" / "cats_on_couch.jpg"]
fig, axes = plt.subplots(len(compare_images), len(MODELS), figsize=(5.2 * len(MODELS), 4.0 * len(compare_images)), squeeze=False)
for r, path in enumerate(compare_images):
    for c, (name, m) in enumerate(MODELS.items()):
        img, boxes, classes, scores = detect_objects(path, m, threshold=0.5)
        draw_detections(axes[r, c], img, boxes, classes, scores, title=f"{name}: {len(boxes)} detections")
fig.tight_layout()
fig.savefig(OUT / "backbone_comparison.png")
plt.show()

# %% [markdown]
# ## Part D — Task 3: evaluate on a set of images and find the mAP
#
# **Data.** 500 images drawn at random (fixed seed) from **COCO val2017**, with their official
# annotations. The models were trained on COCO *train*2017, so these images are unseen.
#
# **Metric.** The official COCO evaluation (`pycocotools`): detections are ranked by confidence per
# class, matched to ground truth by IoU, and the area under the precision–recall curve is the AP.
#
# * **mAP@[.5:.95]** — mean over the 80 classes and over IoU thresholds 0.50 … 0.95 (the COCO headline number);
# * **AP50 / AP75** — mean over classes at a single IoU threshold of 0.5 / 0.75;
# * **AP small / medium / large** — by object size.
#
# All detections with a score above 0.05 are kept for the evaluation (at most 100 per image); thresholding
# at 0.5 as in the visualisations would cut off the low-confidence end of the precision–recall curve.

# %%
ann_file = DATA / "coco" / "instances_val2017_subset.json"
with contextlib.redirect_stdout(io.StringIO()):
    coco_gt = COCO(str(ann_file))
img_ids = sorted(coco_gt.getImgIds())
if QUICK:
    img_ids = img_ids[:20]
print(len(img_ids), "images,", len(coco_gt.getAnnIds(imgIds=img_ids)), "annotated objects")


@torch.no_grad()
def run_on_coco(model, img_ids, batch_size=4):
    """Returns COCO-format detections and the mean inference time per image (ms)."""
    results, seconds = [], 0.0
    for s in range(0, len(img_ids), batch_size):
        ids = img_ids[s:s + batch_size]
        images = [to_tensor(Image.open(DATA / "coco" / "val2017" / coco_gt.imgs[i]["file_name"]).convert("RGB")).to(device)
                  for i in ids]
        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        outputs = model(images)
        if device.type == "cuda":
            torch.cuda.synchronize()
        seconds += time.perf_counter() - t0
        for i, out in zip(ids, outputs):
            for box, label, score in zip(out["boxes"].tolist(), out["labels"].tolist(), out["scores"].tolist()):
                x1, y1, x2, y2 = box
                results.append({"image_id": i, "category_id": label, "bbox": [x1, y1, x2 - x1, y2 - y1], "score": score})
    return results, seconds / len(img_ids) * 1000


def coco_map(results, img_ids):
    with contextlib.redirect_stdout(io.StringIO()):          # hide pycocotools' progress messages
        coco_dt = coco_gt.loadRes(results)
        ev = COCOeval(coco_gt, coco_dt, "bbox")
        ev.params.imgIds = img_ids
        ev.evaluate()
        ev.accumulate()
    ev.summarize()                                            # prints the 12 standard COCO numbers
    return ev


EVAL = {}
for name, m in MODELS.items():
    print(f"\n================ Faster R-CNN {name} ================")
    run_on_coco(m, img_ids[:8])                                   # warm-up (cuDNN autotuning)
    results, ms = run_on_coco(m, img_ids)
    ev = coco_map(results, img_ids)
    published = MODEL_ZOO[name][1].meta["_metrics"]["COCO-val2017"]["box_map"]
    EVAL[name] = {"mAP": ev.stats[0] * 100, "AP50": ev.stats[1] * 100, "AP75": ev.stats[2] * 100,
                  "AP_small": ev.stats[3] * 100, "AP_medium": ev.stats[4] * 100, "AP_large": ev.stats[5] * 100,
                  "ms_per_image": ms, "published_mAP_full_val": published,
                  "params_M": sum(p.numel() for p in m.parameters()) / 1e6, "eval": ev}

# %%
print(f"{'Faster R-CNN backbone':24s} {'params':>7s} {'ms/img':>7s} {'mAP':>6s} {'AP50':>6s} {'AP75':>6s} "
      f"{'small':>6s} {'medium':>7s} {'large':>6s} {'published mAP (5000 imgs)':>26s}")
for name, r in EVAL.items():
    print(f"{name:24s} {r['params_M']:6.1f}M {r['ms_per_image']:7.1f} {r['mAP']:6.1f} {r['AP50']:6.1f} {r['AP75']:6.1f} "
          f"{r['AP_small']:6.1f} {r['AP_medium']:7.1f} {r['AP_large']:6.1f} {r['published_mAP_full_val']:26.1f}")

names = list(EVAL)
fig, axes = plt.subplots(1, 2, figsize=(12, 3.8))
x = np.arange(len(names))
for k, (key, lab) in enumerate([("mAP", "mAP@[.5:.95]"), ("AP50", "AP50"), ("AP75", "AP75")]):
    axes[0].bar(x + (k - 1) * 0.26, [EVAL[n][key] for n in names], width=0.22, color=PALETTE[k], label=lab)
axes[0].set_xticks(x)
axes[0].set_xticklabels(names, fontsize=8)
axes[0].set_ylabel("average precision (%)")
axes[0].set_title(f"Accuracy on {len(img_ids)} COCO val2017 images", fontsize=10)
axes[0].grid(axis="x", visible=False)
axes[0].legend(frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.12))

for k, n in enumerate(names):
    axes[1].scatter(EVAL[n]["ms_per_image"], EVAL[n]["mAP"], s=70, color=PALETTE[0], zorder=3)
    axes[1].annotate(n, (EVAL[n]["ms_per_image"], EVAL[n]["mAP"]), xytext=(7, 4), textcoords="offset points", fontsize=8)
axes[1].set_xlabel("inference time per image (ms)")
axes[1].set_ylabel("mAP@[.5:.95] (%)")
axes[1].set_title("Speed vs. accuracy", fontsize=10)
axes[1].set_xlim(0, max(EVAL[n]["ms_per_image"] for n in names) * 1.35)
fig.tight_layout()
fig.savefig(OUT / "map_comparison.png")
plt.show()

# %% [markdown]
# #### Per-class AP of the tutorial model (ResNet50-FPN)
# mAP is a mean over classes, and the classes are far from equally easy. The chart lists the best and
# worst classes among those with at least 10 objects in the 500-image subset.

# %%
ev = EVAL["ResNet50-FPN"]["eval"]
precision = ev.eval["precision"]                  # [IoU thresholds, recall points, classes, areas, max-dets]
cat_ids = ev.params.catIds
rows = []
for k, cid in enumerate(cat_ids):
    p = precision[:, :, k, 0, -1]
    n_obj = len(coco_gt.getAnnIds(imgIds=img_ids, catIds=[cid], iscrowd=False))
    if n_obj >= 10 and (p > -1).any():
        rows.append((coco_gt.cats[cid]["name"], p[p > -1].mean() * 100, n_obj))
rows.sort(key=lambda r: r[1])
show = rows[:8] + rows[-8:] if len(rows) > 16 else rows

fig, ax = plt.subplots(figsize=(7.5, 0.3 * len(show) + 1))
ax.barh(range(len(show)), [r[1] for r in show], height=0.55, color=PALETTE[0])
ax.set_yticks(range(len(show)))
ax.set_yticklabels([f"{r[0]}  (n={r[2]})" for r in show], fontsize=8)
ax.set_xlabel("AP@[.5:.95] (%)")
ax.set_xlim(0, 100)
ax.grid(axis="y", visible=False)
if len(rows) > 16:
    ax.axhline(7.5, color="#b0b0b0", linewidth=1)
ax.set_title("Faster R-CNN ResNet50-FPN: 8 hardest and 8 easiest classes", fontsize=10)
fig.tight_layout()
fig.savefig(OUT / "per_class_ap.png")
plt.show()

if not QUICK:
    (OUT / "results.json").write_text(json.dumps(
        {n: {k: v for k, v in r.items() if k != "eval"} for n, r in EVAL.items()}, indent=1))

# %% [markdown]
# ## Part E — "Maths for Faster R-CNN": the worked example, checked numerically
#
# The notes work through one anchor by hand. The same numbers computed in code:

# %%
# Ground-truth box and anchor box as (x, y, w, h)
x_gt, y_gt, w_gt, h_gt = 100, 100, 100, 100
x_a, y_a, w_a, h_a = 80, 80, 120, 120

# Step 2: regression targets the RPN should predict for this anchor
dx, dy = (x_gt - x_a) / w_a, (y_gt - y_a) / h_a
dw, dh = math.log(w_gt / w_a), math.log(h_gt / h_a)
print(f"targets   dx={dx:.3f}  dy={dy:.3f}  dw={dw:.3f}  dh={dh:.3f}")

# Step 3: applying the (rounded) adjustments to the anchor gives the region proposal
dx_r, dy_r, dw_r, dh_r = round(dx, 3), round(dy, 3), round(dw, 3), round(dh, 3)
x_p, y_p = x_a + dx_r * w_a, y_a + dy_r * h_a
w_p, h_p = w_a * math.exp(dw_r), h_a * math.exp(dh_r)
print(f"proposal  x={x_p:.2f}  y={y_p:.2f}  w={w_p:.2f}  h={h_p:.2f}   (notes: 100.04, 100.04, 99.96, 99.96)")

# Step 5: the detection head refines the proposal with dx=dy=0.05, dw=dh=-0.1
ddx, ddy, ddw, ddh = 0.05, 0.05, -0.1, -0.1
print(f"refined box, same formulas as Step 3:  x={x_p + ddx * w_p:.2f}  y={y_p + ddy * h_p:.2f}  "
      f"w={w_p * math.exp(ddw):.2f}  h={h_p * math.exp(ddh):.2f}")
print(f"refined box as written in the notes:   x={x_p + ddx:.2f}  y={y_p + ddy:.2f}  w=90.38  h=90.38")


# Smooth L1 (Huber) loss used for both box-regression losses
def smooth_l1(x):
    return 0.5 * x ** 2 if abs(x) < 1 else abs(x) - 0.5


# Losses for this anchor: objectness 0.9 with label 1, and an imperfect box prediction
p_obj = 0.9
bce = -(1 * math.log(p_obj) + (1 - 1) * math.log(1 - p_obj))
pred_deltas, target_deltas = (0.10, 0.20, -0.10, -0.25), (dx, dy, dw, dh)
box_loss = sum(smooth_l1(p - t) for p, t in zip(pred_deltas, target_deltas))
print(f"\nRPN classification loss (BCE) for p_object = 0.9, label = 1:  {bce:.4f}")
print(f"RPN box loss (smooth L1) for predicted deltas {pred_deltas}:  {box_loss:.4f}")
print(f"smooth_L1(0.5) = {smooth_l1(0.5):.3f}   smooth_L1(2.0) = {smooth_l1(2.0):.3f}")

# %% [markdown]
# The regression targets match the notes. The proposal width comes out as 100.03 rather than the notes'
# 99.96 only because the notes round exp(−0.182) to 0.833; without any rounding the proposal is exactly
# the ground-truth box (100, 100, 100, 100), as it must be. Two small slips in the last step of the notes:
#
# * the notes add the centre adjustment directly (100.04 + 0.05); with the formula from Step 3,
#   $x = x_{prop} + \Delta x \cdot w_{prop}$, the centre moves by 0.05 × 99.96 ≈ 5 px;
# * 99.96 × exp(−0.1) is 90.45, not 90.38.
#
# ## Conclusions
#
# **Pretrained model on single images (Parts A and B).** Faster R-CNN ResNet50-FPN finds 19 objects with
# confidence ≥ 0.5 in the street scene: people, cars, a bus, a truck, a bicycle — and seven "cows". The
# animals are water buffalo, which is not one of the 80 COCO classes, so the detector answers with the
# closest class it knows. A pretrained detector can only ever name the classes it was trained on.
# On the other test images it finds both cats, both remote controls and the couch, the dog (0.97), the
# zebra (1.00) and the pizza (0.98).
#
# **Confidence threshold.** On the street scene the same model returns 40 boxes at a threshold of 0.2,
# 19 at 0.5 and 11 at 0.9. Lowering the threshold adds duplicate and doubtful boxes; raising it drops
# real but partly hidden objects.
#
# **Different backbones and mAP (Parts C and D)** — 500 COCO val2017 images, 3 431 annotated objects:
#
# | Faster R-CNN backbone | Parameters | Time / image | mAP@[.5:.95] | AP50 | AP75 | AP small | AP large | Published mAP (full val set) |
# |---|---|---|---|---|---|---|---|---|
# | ResNet50-FPN (tutorial model) | 41.8 M | 142 ms | 36.9 | 58.7 | 39.6 | 26.6 | 48.5 | 37.0 |
# | MobileNetV3-Large-FPN | 19.4 M | 23 ms | 32.8 | 52.7 | 34.1 | 16.0 | 50.5 | 32.8 |
# | ResNet50-FPN v2 | 43.7 M | 173 ms | 47.3 | 68.1 | 50.9 | 38.3 | 59.9 | 46.7 |
# | MobileNetV3-Large-320-FPN | 19.4 M | 8 ms | 23.7 | 39.2 | 23.9 | 4.5 | 45.8 | 22.8 |
#
# * **The 500-image estimate is trustworthy:** for every model it is within one point of the mAP published
#   for the full 5 000-image validation set.
# * **Backbone = speed/accuracy trade-off.** Swapping ResNet50 for MobileNetV3-Large makes the detector
#   about 6× faster and half the size for 4 points of mAP. Running the same mobile backbone on 320 px
#   images is 3× faster again but costs another 9 points.
# * **The loss is almost entirely on small objects.** AP for large objects is similar for the first three
#   models (48–60) and still 46 for the 320 px model, while AP for small objects falls from 26.6 to 16.0
#   to 4.5 — a light backbone and, above all, a low input resolution throw away the detail small objects need.
# * **Training matters as much as architecture.** ResNet50-FPN v2 uses the same backbone architecture as
#   the tutorial model but better pretrained backbone weights, improved heads and a longer training
#   schedule, and gains 10 points of mAP for 20 % more time.
# * **Classes differ a lot.** For the tutorial model the per-class AP ranges from about 74 (frisbee) and
#   68 (stop sign) — compact, distinctive objects — down to about 4 (carrot) and 10 (spoon, book), which are
#   small, thin, or occur in cluttered groups.
#
# *Timings: batch of 4 images on an RTX 4070 laptop GPU, model only (image loading excluded).*
