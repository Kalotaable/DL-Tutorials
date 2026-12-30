# %% [markdown]
# # Tutorial 11 — Semantic Segmentation using a Pre-Trained Model (DeepLabV3, PyTorch)
#
# **Objectives:** understand the architecture of DeepLabV3, understand semantic segmentation and
# visualise the results.
#
# | Part | Content |
# |---|---|
# | A | The tutorial: DeepLabV3 with a ResNet-101 backbone on an image, decoded and visualised |
# | B | Task 1: test some models on the developed data (the pedestrian data of Tutorials 8–10) |
# | C | Task 2: implement Mask R-CNN — pretrained, then trained and tested on the same data |
# | D | Summary |

# %% [markdown]
# ## Part A — the tutorial
# ### Import libraries
# (The tutorial also imports `cv2`, which its code never uses; it is left out.)

# %%
import json
import os
import random
import time
from pathlib import Path

import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image
from torchvision import models, transforms
from torchvision.ops import box_iou

QUICK = os.environ.get("QUICK") == "1"          # smoke-test switch: few images, 1 epoch
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("torch", torch.__version__, "| device:", device)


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
# ### Load the pretrained model
# `pretrained=True` from the tutorial is written `weights=...` in current torchvision; it loads the same
# weights. Two remarks on the tutorial text:
#
# * The title says DeepLabV3**+**, but `deeplabv3_resnet101` is DeepLabV3 (torchvision has no V3+). V3+
#   adds a decoder with a low-level skip connection on top of the same encoder.
# * The weights were trained on the subset of COCO images that contain the **20 Pascal-VOC categories**,
#   so the model predicts 21 classes (background + 20), which is why the tutorial uses the VOC palette.

# %%
# Load DeepLabV3 with a ResNet-101 backbone pretrained on COCO (VOC categories)
weights = models.segmentation.DeepLabV3_ResNet101_Weights.DEFAULT
model = models.segmentation.deeplabv3_resnet101(weights=weights)
model.eval()        # Set model to evaluation mode
model.to(device)

VOC_CLASSES = weights.meta["categories"]
print(len(VOC_CLASSES), "classes:", ", ".join(VOC_CLASSES))
print(f"parameters: {sum(p.numel() for p in model.parameters()) / 1e6:.1f} M")

# %% [markdown]
# #### The architecture in three steps
# 1. **Backbone (ResNet-101).** In the last two stages the stride-2 convolutions are replaced by
#    **dilated (atrous) convolutions**, so the feature map stays at 1/8 of the input resolution instead
#    of 1/32 while the receptive field keeps growing.
# 2. **ASPP — Atrous Spatial Pyramid Pooling.** Five parallel branches look at the same feature map at
#    different scales: a 1×1 convolution, three 3×3 convolutions with dilation 12, 24 and 36, and a
#    global-average-pooling branch. Their outputs are concatenated and fused by a 1×1 convolution.
# 3. **Classifier.** A 3×3 convolution and a 1×1 convolution give 21 score maps, which are up-sampled
#    bilinearly ×8 to the input size. The class of a pixel is the arg-max over the 21 scores.

# %%
x = torch.zeros(1, 3, 480, 640, device=device)
with torch.no_grad():
    feats = model.backbone(x)["out"]
    aspp = model.classifier[0](feats)
    scores = model.classifier(feats)
print("input                 ", tuple(x.shape))
print("backbone feature map  ", tuple(feats.shape), "-> 1/8 of the input resolution")
print("after ASPP            ", tuple(aspp.shape))
print("class scores          ", tuple(scores.shape), "-> up-sampled x8 to", tuple(model(x)["out"].shape))
print("\nASPP branches:")
for branch in model.classifier[0].convs:
    conv = branch[0]
    print("  ", type(branch).__name__.ljust(12),
          f"{conv.kernel_size[0]}x{conv.kernel_size[1]} conv, dilation {conv.dilation[0]}" if isinstance(conv, torch.nn.Conv2d)
          else "global average pooling + 1x1 conv")

# %% [markdown]
# ### Load and preprocess an image
# Any image can be used: change `image_path`. The preprocessing is the tutorial's: convert to a tensor
# and normalise with the ImageNet mean and standard deviation.

# %%
# Load an image
image_path = DATA / "sample_images" / "street.jpg"
image = Image.open(image_path).convert("RGB")

# Define preprocessing pipeline
preprocess = transforms.Compose([
    transforms.ToTensor(),                                                          # Convert image to Tensor
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),    # Normalize as required by the model
])

# Preprocess the image
input_tensor = preprocess(image).unsqueeze(0)       # Add batch dimension
print("image size (W, H):", image.size, "| input tensor:", tuple(input_tensor.shape))

# %% [markdown]
# ### Perform segmentation

# %%
# Perform inference
with torch.no_grad():
    output = model(input_tensor.to(device))["out"][0]       # Extract segmentation output

# Convert output to class predictions
output_predictions = output.argmax(0).cpu()                 # Take the class with the highest score
print("output:", tuple(output.shape), "-> predictions:", tuple(output_predictions.shape))

# %% [markdown]
# ### Visualise the segmentation results

# %%
# Map class predictions to colors
def decode_segmentation(mask, num_classes=21):
    # Define color palette for Pascal VOC (21 classes)
    colors = np.array([
        [0, 0, 0], [128, 0, 0], [0, 128, 0], [128, 128, 0],
        [0, 0, 128], [128, 0, 128], [0, 128, 128], [128, 128, 128],
        [64, 0, 0], [192, 0, 0], [64, 128, 0], [192, 128, 0],
        [64, 0, 128], [192, 0, 128], [64, 128, 128], [192, 128, 128],
        [0, 64, 0], [128, 64, 0], [0, 192, 0], [128, 192, 0],
        [0, 64, 128],
    ])
    r = np.zeros_like(mask, dtype=np.uint8)
    g = np.zeros_like(mask, dtype=np.uint8)
    b = np.zeros_like(mask, dtype=np.uint8)

    for cls in range(num_classes):
        idx = mask == cls
        r[idx] = colors[cls, 0]
        g[idx] = colors[cls, 1]
        b[idx] = colors[cls, 2]

    return np.stack([r, g, b], axis=2)


# Decode the segmentation map
segmentation_map = decode_segmentation(output_predictions.numpy())

# Plot the original image and the segmentation
plt.figure(figsize=(10, 5))

plt.subplot(1, 2, 1)
plt.title("Original Image")
plt.imshow(image)
plt.axis("off")

plt.subplot(1, 2, 2)
plt.title("Segmentation")
plt.imshow(segmentation_map)
plt.axis("off")

plt.savefig(OUT / "tutorial_segmentation.png")
plt.show()

# %% [markdown]
# The colours alone do not say which class is which, so the next cell lists the classes that were
# found and adds a legend. The same is then done for the other sample images.

# %%
VOC_COLORS = decode_segmentation(np.arange(21)[None])[0] / 255


@torch.no_grad()
def segment(net, pil_image):
    """Class index per pixel for one PIL image."""
    return net(preprocess(pil_image).unsqueeze(0).to(device))["out"][0].argmax(0).cpu().numpy()


def class_shares(pred, min_share=0.002):
    ids, counts = np.unique(pred, return_counts=True)
    shares = sorted(((c / pred.size, int(i)) for i, c in zip(ids, counts)), reverse=True)
    return [(i, s) for s, i in shares if s >= min_share]


def show_segmentation(ax_img, ax_seg, pil_image, pred, title=None):
    ax_img.imshow(pil_image)
    ax_img.axis("off")
    if title:
        ax_img.set_title(title, fontsize=9, loc="left")
    ax_seg.imshow(decode_segmentation(pred))
    ax_seg.axis("off")
    handles = [patches.Patch(facecolor=VOC_COLORS[i], edgecolor="#888888", label=f"{VOC_CLASSES[i]} {s:.0%}")
               for i, s in class_shares(pred)]
    ax_seg.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.02), ncol=3, fontsize=7.5,
                  frameon=False, handlelength=1.2, columnspacing=1.0)


print("classes found in", image_path.name)
for i, s in class_shares(output_predictions.numpy()):
    print(f"  {VOC_CLASSES[i]:12s} {s:6.1%} of the pixels")

sample_paths = sorted((DATA / "sample_images").glob("*.jpg"))
fig, axes = plt.subplots(2, len(sample_paths), figsize=(3.1 * len(sample_paths), 5.4))
for c, p in enumerate(sample_paths):
    im = Image.open(p).convert("RGB")
    show_segmentation(axes[0, c], axes[1, c], im, segment(model, im), title=p.name)
fig.tight_layout()
fig.savefig(OUT / "sample_images_segmentation.png")
plt.show()

# %% [markdown]
# **What the results show.**
#
# * Every pixel gets exactly one of the 21 labels, and all objects of a class share one colour —
#   semantic segmentation does not separate individual objects (the buffaloes standing side by side in
#   the street scene merge into one "cow" region).
# * Objects of a class the model was trained on are outlined well: the cats and the sofa, the dog, and
#   in the street scene the bus, the car, the people, the bicycle and the buffaloes (as "cow", the
#   nearest class it knows). The white van is labelled "bus" — there is no van class.
# * The elephant and the zebra are **not** among the 21 classes, and the model labels them as
#   background almost completely (100 % and 99 %); it does not substitute a similar animal. The pizza
#   photo becomes 99 % "diningtable". A segmentation model can only output the classes it was trained
#   with, and anything else mostly disappears into the background.

# %% [markdown]
# ## Part B — Task 1: test some models on the developed data
#
# **Data.** The pedestrian data used in Tutorials 8, 9 and 10 (Penn-Fudan, 170 images with a mask for
# every pedestrian) and the same 34 test images. Three pretrained semantic-segmentation models from
# torchvision are tested **as they are, without any training on this data**:
#
# * DeepLabV3 with ResNet-101 (the tutorial model),
# * DeepLabV3 with MobileNetV3-Large (a small, fast backbone),
# * FCN with ResNet-50 (the predecessor of DeepLab: no ASPP).
#
# A pixel counts as "person" if the model's arg-max class is *person* (class 15). The metrics are those
# of Tutorial 10 — pixel accuracy, IoU and Dice of the person class, pooled over all test pixels. They
# are computed twice: at the **original resolution**, and after resizing prediction and mask to
# **192×192** exactly as in Tutorial 10, so that the numbers can be set next to the U-Net results.
#
# > **Note on the labels.** As in Tutorials 8–10, the masks are the annotations distributed with the
# > dataset, not hand-labelled ones. To test on your own data, make `load_pf` return your image and its
# > instance mask (0 = background, 1, 2, … = objects).

# %%
PF_ROOT = DATA / "PennFudan" / "PennFudanPed"
image_files = sorted((PF_ROOT / "PNGImages").glob("*.png"))
mask_files = sorted((PF_ROOT / "PedMasks").glob("*.png"))


def load_pf(i):
    """PIL image and instance mask (H, W) with 0 = background, 1..N = pedestrians."""
    return Image.open(image_files[i]).convert("RGB"), np.array(Image.open(mask_files[i]))


order = torch.randperm(len(image_files), generator=torch.Generator().manual_seed(0)).tolist()
test_ids, train_ids = sorted(order[:34]), sorted(order[34:])          # identical to Tutorials 8, 9 and 10
if QUICK:
    train_ids, test_ids = train_ids[:12], test_ids[:6]
TEST = {i: load_pf(i) for i in test_ids}
print(f"train: {len(train_ids)} images | test: {len(test_ids)} images, "
      f"{sum(len(np.unique(m)) - 1 for _, m in TEST.values())} pedestrians")
PERSON = VOC_CLASSES.index("person")


class BinaryStats:
    """Pooled pixel accuracy, IoU and Dice of the foreground class."""

    def __init__(self):
        self.correct = self.total = self.inter = self.pred = self.true = 0

    def add(self, pred, true):
        pred, true = np.asarray(pred, bool), np.asarray(true, bool)
        self.correct += int((pred == true).sum())
        self.total += pred.size
        self.inter += int((pred & true).sum())
        self.pred += int(pred.sum())
        self.true += int(true.sum())

    def result(self):
        union = self.pred + self.true - self.inter
        return {"accuracy": self.correct / self.total, "iou": self.inter / union if union else 0.0,
                "dice": 2 * self.inter / (self.pred + self.true) if self.pred + self.true else 0.0,
                "precision": self.inter / self.pred if self.pred else 0.0,      # share of predicted person pixels that are right
                "recall": self.inter / self.true if self.true else 0.0}         # share of true person pixels that are found


def resize_mask(mask, size=192):
    return np.array(Image.fromarray(mask.astype(np.uint8) * 255).resize((size, size), Image.NEAREST)) > 0


def evaluate_semantic(predict_person):
    """predict_person(pil_image) -> boolean (H, W) array. Returns metrics at full and at 192x192 resolution."""
    full, small, preds = BinaryStats(), BinaryStats(), {}
    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.time()
    for i, (im, inst) in TEST.items():
        preds[i] = predict_person(im)
    if device.type == "cuda":
        torch.cuda.synchronize()
    ms = (time.time() - t0) / len(TEST) * 1000
    for i, (im, inst) in TEST.items():
        full.add(preds[i], inst > 0)
        small.add(resize_mask(preds[i]), resize_mask(inst > 0))
    return {"full": full.result(), "r192": small.result(), "ms": ms, "preds": preds}


SEMANTIC = {}
zoo = {
    "DeepLabV3 ResNet-101": lambda: model,
    "DeepLabV3 MobileNetV3-Large": lambda: models.segmentation.deeplabv3_mobilenet_v3_large(
        weights=models.segmentation.DeepLabV3_MobileNet_V3_Large_Weights.DEFAULT),
    "FCN ResNet-50": lambda: models.segmentation.fcn_resnet50(weights=models.segmentation.FCN_ResNet50_Weights.DEFAULT),
}
for name, build in zoo.items():
    net = build().to(device).eval()
    segment(net, TEST[test_ids[0]][0])                                    # warm-up, not timed
    res = evaluate_semantic(lambda im: segment(net, im) == PERSON)
    res["params"] = sum(p.numel() for p in net.parameters())
    SEMANTIC[name] = res
    f = res["full"]
    print(f"{name:28s} {res['params'] / 1e6:5.1f} M params | {res['ms']:5.1f} ms/image | accuracy {f['accuracy']:.4f} | "
          f"IoU {f['iou']:.4f} | Dice {f['dice']:.4f} | precision {f['precision']:.3f} | recall {f['recall']:.3f} | "
          f"IoU at 192x192 {res['r192']['iou']:.4f}")
    if net is not model:
        del net

# %%
def overlay(pil_image, person, color=(37, 125, 224), alpha=0.55):
    arr = np.asarray(pil_image).astype(float)
    arr[person] = (1 - alpha) * arr[person] + alpha * np.array(color)
    return arr.astype(np.uint8)


show_ids = test_ids[:6]
rows = [("Test image", lambda i: TEST[i][0]),
        ("True mask", lambda i: TEST[i][1] > 0)]
rows += [(f"{n} (not trained on this data)", lambda i, n=n: overlay(TEST[i][0], SEMANTIC[n]["preds"][i])) for n in SEMANTIC]
fig, axes = plt.subplots(len(rows), len(show_ids), figsize=(2.6 * len(show_ids), 2.25 * len(rows)))
for r, (title, get) in enumerate(rows):
    for c, i in enumerate(show_ids):
        axes[r, c].imshow(get(i), cmap="gray")
        axes[r, c].axis("off")
    axes[r, 0].set_title(title, fontsize=9, loc="left")
fig.tight_layout()
fig.savefig(OUT / "pretrained_semantic_on_pedestrians.png")
plt.show()

# %% [markdown]
# **Where do the errors come from?** For the tutorial model every predicted "person" pixel is put in one
# of three groups: correct, wrong but within 7 pixels of an annotated person (the outline is drawn too
# wide), or wrong and further away (something else was called a person, or a person who is not
# annotated). The three test images with the lowest IoU are shown with the errors coloured.

# %%
import torch.nn.functional as F


def error_breakdown(name, margin=7):
    totals, per_image = {"correct": 0, "near": 0, "far": 0, "missed": 0}, {}
    for i, (im, inst) in TEST.items():
        true, pred = inst > 0, SEMANTIC[name]["preds"][i]
        near = F.max_pool2d(torch.from_numpy(true)[None, None].float(), 2 * margin + 1, stride=1, padding=margin)[0, 0].numpy() > 0
        maps = {"correct": pred & true, "near": pred & ~true & near, "far": pred & ~near, "missed": true & ~pred}
        for k, m in maps.items():
            totals[k] += int(m.sum())
        union = (pred | true).sum()
        per_image[i] = ((pred & true).sum() / union if union else 1.0, maps)
    return totals, per_image


totals, per_image = error_breakdown("DeepLabV3 ResNet-101")
predicted = totals["correct"] + totals["near"] + totals["far"]
print("DeepLabV3 ResNet-101, all pixels predicted as person on the test images:")
print(f"  correct                                      {totals['correct'] / predicted:6.1%}")
print(f"  wrong, within 7 px of an annotated person    {totals['near'] / predicted:6.1%}")
print(f"  wrong, further away                          {totals['far'] / predicted:6.1%}")
print(f"annotated person pixels that were missed:      {totals['missed'] / (totals['correct'] + totals['missed']):6.1%}")

worst = sorted(per_image, key=lambda i: per_image[i][0])[:3]
ERROR_COLORS = {"correct": PALETTE[0], "near": PALETTE[3], "far": PALETTE[1], "missed": PALETTE[4]}
ERROR_LABELS = {"correct": "correct", "near": "wrong, within 7 px of an annotated person",
                "far": "wrong, further away", "missed": "annotated person, missed"}
fig, axes = plt.subplots(2, 3, figsize=(13, 7))
for c, i in enumerate(worst):
    pil = TEST[i][0]
    arr = np.asarray(pil).astype(float)
    for k, m in per_image[i][1].items():
        rgb = np.array([int(ERROR_COLORS[k][j:j + 2], 16) for j in (1, 3, 5)])
        arr[m] = 0.3 * arr[m] + 0.7 * rgb
    axes[0, c].imshow(pil)
    axes[0, c].set_title(f"{image_files[i].name}  —  IoU {per_image[i][0]:.2f}", fontsize=9, loc="left")
    axes[1, c].imshow(arr.astype(np.uint8))
    axes[0, c].axis("off")
    axes[1, c].axis("off")
fig.legend(handles=[patches.Patch(color=ERROR_COLORS[k], label=ERROR_LABELS[k]) for k in ERROR_COLORS],
           loc="lower center", ncol=4, frameon=False, fontsize=9, bbox_to_anchor=(0.5, -0.03))
fig.suptitle("DeepLabV3 ResNet-101: the three test images with the lowest IoU", fontsize=10, x=0.01, ha="left")
fig.tight_layout()
fig.savefig(OUT / "deeplab_error_analysis.png")
plt.show()

# %% [markdown]
# ## Part C — Task 2: implement Mask R-CNN
#
# **Semantic vs instance segmentation.** DeepLab answers "which class is this pixel?". Mask R-CNN
# answers "which *object* is this pixel part of?": it first detects every object and then predicts a
# separate mask for each one, so two people standing together get two masks.
#
# **Architecture.** Mask R-CNN is the Faster R-CNN of Tutorial 8 with one extra branch:
#
# | Stage | What it does |
# |---|---|
# | Backbone + FPN | ResNet-50 features at several resolutions (feature pyramid) |
# | RPN | proposes boxes that may contain an object (objectness + box regression per anchor) |
# | RoIAlign | cuts every proposal out of the feature map at a fixed size — 7×7 for the box head, 14×14 for the mask head; unlike RoI pooling it does not round coordinates, which matters for pixel-accurate masks |
# | Box head | class scores and refined box for every proposal (as in Faster R-CNN) |
# | **Mask head** | four 3×3 convolutions, a transposed convolution (14×14 → 28×28) and a 1×1 convolution that outputs one 28×28 mask **per class**; the mask of the predicted class is resized to the box |
#
# The training loss is $\mathcal{L} = \mathcal{L}_{RPN} + \mathcal{L}_{cls} + \mathcal{L}_{box} + \mathcal{L}_{mask}$,
# where $\mathcal{L}_{mask}$ is a per-pixel binary cross-entropy on the mask of the true class.
#
# ### C1 — the COCO-pretrained Mask R-CNN on an image

# %%
from torchvision.models.detection import MaskRCNN_ResNet50_FPN_Weights, maskrcnn_resnet50_fpn
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchvision.models.detection.mask_rcnn import MaskRCNNPredictor

TRAIN_SIZES = (320, 352, 416, 448, 384)       # shorter image side; same setting as the detectors of Tutorial 8
mask_weights = MaskRCNN_ResNet50_FPN_Weights.COCO_V1
COCO_CLASSES = mask_weights.meta["categories"]
to_tensor = transforms.ToTensor()

coco_maskrcnn = maskrcnn_resnet50_fpn(weights=mask_weights).to(device).eval()
print(f"Mask R-CNN ResNet50-FPN: {sum(p.numel() for p in coco_maskrcnn.parameters()) / 1e6:.1f} M parameters, "
      f"{len(COCO_CLASSES)} COCO classes\n")
print("mask head:", coco_maskrcnn.roi_heads.mask_head)
print("mask predictor:", coco_maskrcnn.roi_heads.mask_predictor)

# %%
def instance_overlay(pil_image, masks, alpha=0.55):
    """Paint every instance mask (K, H, W) bool in its own colour."""
    arr = np.asarray(pil_image).astype(float)
    for k, m in enumerate(masks):
        rgb = np.array([int(PALETTE[k % len(PALETTE)][j:j + 2], 16) for j in (1, 3, 5)])
        arr[m] = (1 - alpha) * arr[m] + alpha * rgb
    return arr.astype(np.uint8)


def draw_boxes(ax, boxes, labels=None, lw=1.5):
    for k, b in enumerate(boxes):
        color = PALETTE[k % len(PALETTE)]
        x1, y1, x2, y2 = [float(v) for v in b]
        ax.add_patch(patches.Rectangle((x1, y1), x2 - x1, y2 - y1, fill=False, edgecolor=color, linewidth=lw))
        if labels is not None:
            ax.text(x1, y1 - 3, labels[k], color="white", fontsize=7, va="bottom",
                    bbox=dict(facecolor=color, edgecolor="none", pad=1))


@torch.no_grad()
def predict_instances(net, pil_image, score_threshold=0.5, label=None):
    out = net([to_tensor(pil_image).to(device)])[0]
    keep = out["scores"] >= score_threshold
    if label is not None:
        keep &= out["labels"] == label
    return {"boxes": out["boxes"][keep].cpu(), "scores": out["scores"][keep].cpu(), "labels": out["labels"][keep].cpu(),
            "masks": (out["masks"][keep, 0] > 0.5).cpu().numpy()}


demo = Image.open(image_path).convert("RGB")
inst = predict_instances(coco_maskrcnn, demo, 0.7)
fig, axes = plt.subplots(1, 3, figsize=(15, 4.3))
axes[0].imshow(demo)
axes[0].set_title("Image", fontsize=10, loc="left")
axes[1].imshow(decode_segmentation(segment(model, demo)))
axes[1].set_title("DeepLabV3: semantic segmentation — one colour per class", fontsize=10, loc="left")
axes[2].imshow(instance_overlay(demo, inst["masks"]))
draw_boxes(axes[2], inst["boxes"], [COCO_CLASSES[l] for l in inst["labels"]])
axes[2].set_title(f"Mask R-CNN: instance segmentation — {len(inst['boxes'])} objects, one colour each", fontsize=10, loc="left")
for ax in axes:
    ax.axis("off")
fig.tight_layout()
fig.savefig(OUT / "semantic_vs_instance.png")
plt.show()
names, counts = np.unique([COCO_CLASSES[l] for l in inst["labels"]], return_counts=True)
print("objects with score >= 0.7:", ", ".join(f"{c} x {n}" for n, c in zip(names, counts)))

# %% [markdown]
# ### C2 — Mask R-CNN on the developed data
#
# **Data.** Each Penn-Fudan mask image numbers the pedestrians 1, 2, 3, …, so it gives one binary mask
# per person, from which the bounding box follows. 136 images are used for training and the same 34
# as before for testing.

# %%
def load_instances(i):
    """Image tensor (3, H, W) in [0, 1], boxes (N, 4) as x1, y1, x2, y2 and masks (N, H, W)."""
    im, inst = load_pf(i)
    ids = np.unique(inst)[1:]
    masks = torch.from_numpy(np.stack([inst == k for k in ids]).astype(np.uint8))
    boxes = []
    for m in masks:
        ys, xs = torch.where(m > 0)
        boxes.append([xs.min().item(), ys.min().item(), xs.max().item() + 1, ys.max().item() + 1])
    return to_tensor(im), torch.tensor(boxes, dtype=torch.float32), masks


SAMPLES = {i: load_instances(i) for i in train_ids + test_ids}


class PedestrianInstances(torch.utils.data.Dataset):
    """(image, target) in the format torchvision's Mask R-CNN expects."""

    def __init__(self, ids, train):
        self.ids, self.train = ids, train

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, k):
        img, boxes, masks = SAMPLES[self.ids[k]]
        if self.train:
            if random.random() < 0.5:                                # horizontal flip of image, boxes and masks
                img, masks = img.flip(-1), masks.flip(-1)
                boxes = boxes.clone()
                boxes[:, [0, 2]] = img.shape[-1] - boxes[:, [2, 0]]
            img = (img * random.uniform(0.75, 1.25)).clamp(0, 1)     # brightness
        return img, {"boxes": boxes, "labels": torch.ones(len(boxes), dtype=torch.int64), "masks": masks}


collate = lambda batch: tuple(zip(*batch))
train_loader = torch.utils.data.DataLoader(PedestrianInstances(train_ids, True), batch_size=4, shuffle=True,
                                           collate_fn=collate, drop_last=True)
test_ds = PedestrianInstances(test_ids, False)

fig, axes = plt.subplots(1, 4, figsize=(13, 3.6))
for ax, i in zip(axes, train_ids[:4]):
    img, boxes, masks = SAMPLES[i]
    ax.imshow(instance_overlay(transforms.functional.to_pil_image(img), masks.numpy().astype(bool)))
    draw_boxes(ax, boxes)
    ax.set_title(f"{image_files[i].name}  ({len(boxes)} instances)", fontsize=8)
    ax.axis("off")
fig.suptitle("Training images with their instance masks and boxes", fontsize=10)
fig.tight_layout()
fig.savefig(OUT / "instance_training_data.png")
plt.show()

# %% [markdown]
# **Evaluation.** The detection metrics of Tutorial 8 (all detections ranked by confidence →
# precision–recall curve → AP), computed twice: with the IoU of the **boxes** and with the IoU of the
# **masks**. AP50 and AP75 use IoU thresholds 0.5 and 0.75; mAP is the mean over 0.50, 0.55, …, 0.95.
# In addition the instance masks with confidence ≥ 0.5 are merged into one person/background map, which
# gives the semantic IoU of Part B.

# %%
def mask_iou(a, b):
    """IoU matrix between boolean masks a (N, H, W) and b (M, H, W)."""
    a, b = a.flatten(1).float(), b.flatten(1).float()
    inter = a @ b.T
    return inter / (a.sum(1)[:, None] + b.sum(1)[None] - inter).clamp(min=1)


@torch.no_grad()
def run_instances(net, dataset, label=1):
    """Per test image: scores and the IoU of every detection with every ground-truth object (boxes and masks)."""
    net.eval()
    records, stats, small, preds = [], BinaryStats(), BinaryStats(), {}
    for k in range(len(dataset)):
        img, target = dataset[k]
        out = net([img.to(device)])[0]
        keep = out["labels"] == label
        boxes, scores, masks = out["boxes"][keep], out["scores"][keep], out["masks"][keep, 0] > 0.5
        gt_masks = target["masks"].to(device) > 0
        records.append({"scores": scores.cpu(), "n_gt": len(target["boxes"]),
                        "box": box_iou(boxes, target["boxes"].to(device)).cpu(),
                        "mask": mask_iou(masks, gt_masks).cpu()})
        confident = scores >= 0.5
        person = masks[confident].any(0).cpu().numpy() if confident.any() else np.zeros(img.shape[1:], bool)
        truth = gt_masks.any(0).cpu().numpy()
        stats.add(person, truth)
        small.add(resize_mask(person), resize_mask(truth))
        preds[dataset.ids[k]] = {"boxes": boxes[confident].cpu(), "scores": scores[confident].cpu(),
                                 "masks": masks[confident].cpu().numpy()}
    return records, {"full": stats.result(), "r192": small.result()}, preds


def precision_recall_curve(records, kind, iou_threshold):
    scores, is_tp = [], []
    for r in records:
        matched = torch.zeros(r["n_gt"], dtype=torch.bool)
        for i in r["scores"].argsort(descending=True).tolist():        # most confident detection first
            hit = False
            if r["n_gt"]:
                iou = r[kind][i].masked_fill(matched, -1.0)             # each ground-truth object is matched once
                j = int(iou.argmax())
                if iou[j] >= iou_threshold:
                    matched[j], hit = True, True
            scores.append(float(r["scores"][i]))
            is_tp.append(hit)
    rank = np.argsort(-np.array(scores), kind="stable")
    tp = np.cumsum(np.array(is_tp, dtype=float)[rank]) if len(rank) else np.zeros(0)
    return tp / np.arange(1, len(tp) + 1), tp / max(sum(r["n_gt"] for r in records), 1)


def average_precision(precision, recall):
    """Area under the precision envelope, sampled at 101 recall points (COCO convention)."""
    if len(precision) == 0:
        return 0.0
    envelope = np.maximum.accumulate(precision[::-1])[::-1]
    idx = np.searchsorted(recall, np.linspace(0, 1, 101), side="left")
    return float(np.mean([envelope[i] if i < len(envelope) else 0.0 for i in idx]))


def evaluate_instances(net, dataset, label=1):
    records, semantic, preds = run_instances(net, dataset, label)
    result = {"semantic": semantic, "preds": preds}
    for kind in ("box", "mask"):
        aps = {round(t, 2): average_precision(*precision_recall_curve(records, kind, t)) for t in np.arange(0.5, 0.96, 0.05)}
        result[kind] = {"AP50": aps[0.5], "AP75": aps[0.75], "mAP": float(np.mean(list(aps.values())))}
    return result


def report(name, r):
    print(f"{name}\n    boxes: AP50 {r['box']['AP50']:.3f} | AP75 {r['box']['AP75']:.3f} | mAP {r['box']['mAP']:.3f}"
          f"\n    masks: AP50 {r['mask']['AP50']:.3f} | AP75 {r['mask']['AP75']:.3f} | mAP {r['mask']['mAP']:.3f}"
          f"\n    merged into person/background: IoU {r['semantic']['full']['iou']:.3f}, Dice {r['semantic']['full']['dice']:.3f}, "
          f"precision {r['semantic']['full']['precision']:.3f}, recall {r['semantic']['full']['recall']:.3f}")


INSTANCE = {}
coco_maskrcnn.transform.min_size, coco_maskrcnn.transform.max_size = (TRAIN_SIZES[-1],), 640
INSTANCE["Mask R-CNN, COCO weights (not trained on this data)"] = evaluate_instances(coco_maskrcnn, test_ds, label=COCO_CLASSES.index("person"))
report("Mask R-CNN, COCO weights (not trained on this data)", INSTANCE["Mask R-CNN, COCO weights (not trained on this data)"])
del coco_maskrcnn

# %% [markdown]
# **Building the model for our data.** The backbone, FPN, RPN and the convolutional part of the mask
# head start from the COCO weights. The two output layers are replaced by new ones for 2 classes
# (background, person): the box predictor (class scores + box regression) and the mask predictor
# (transposed convolution + 1×1 convolution). Everything is then trained on the 136 training images.

# %%
def build_maskrcnn(num_classes=2):
    net = maskrcnn_resnet50_fpn(weights=mask_weights, min_size=TRAIN_SIZES, max_size=640)
    # new box predictor
    in_features = net.roi_heads.box_predictor.cls_score.in_features
    net.roi_heads.box_predictor = FastRCNNPredictor(in_features, num_classes)
    # new mask predictor
    in_channels = net.roi_heads.mask_predictor.conv5_mask.in_channels
    net.roi_heads.mask_predictor = MaskRCNNPredictor(in_channels, 256, num_classes)
    return net


def train_maskrcnn(net, epochs, lr=0.01, eval_every=2):
    seed_everything(0)
    net.to(device)
    params = [p for p in net.parameters() if p.requires_grad]
    optimizer = torch.optim.SGD(params, lr=lr, momentum=0.9, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=lr, total_steps=epochs * len(train_loader), pct_start=0.1)
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler(enabled=use_amp)
    print(f"{sum(p.numel() for p in params):,} trainable parameters, {epochs} epochs")
    history = {"parts": [], "eval_epochs": [], "box_ap50": [], "mask_ap50": []}
    t0 = time.time()
    for epoch in range(1, epochs + 1):
        net.train()
        sums, n = {}, 0
        for images, targets in train_loader:
            images = [im.to(device) for im in images]
            targets = [{k: v.to(device) for k, v in t.items()} for t in targets]
            with torch.autocast(device.type, enabled=use_amp):
                loss_dict = net(images, targets)
                loss = sum(loss_dict.values())
            if not torch.isfinite(loss):
                raise RuntimeError(f"loss became {loss.item()} at epoch {epoch}")
            optimizer.zero_grad()
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(params, 10.0)
            scale_before = scaler.get_scale()
            scaler.step(optimizer)
            scaler.update()
            if scaler.get_scale() >= scale_before:                   # the optimizer step was not skipped by AMP
                scheduler.step()
            for k, v in loss_dict.items():
                sums[k] = sums.get(k, 0.0) + v.item()
            n += 1
        parts = {k: v / n for k, v in sums.items()}
        history["parts"].append(parts)
        line = (f"  epoch {epoch:2d}/{epochs}  loss {sum(parts.values()):.3f}  (rpn {parts['loss_objectness'] + parts['loss_rpn_box_reg']:.3f}, "
                f"class {parts['loss_classifier']:.3f}, box {parts['loss_box_reg']:.3f}, mask {parts['loss_mask']:.3f})")
        if epoch % eval_every == 0 or epoch == epochs:
            r = evaluate_instances(net, test_ds)
            history["eval_epochs"].append(epoch)
            history["box_ap50"].append(r["box"]["AP50"])
            history["mask_ap50"].append(r["mask"]["AP50"])
            line += f"  held-out AP50: boxes {r['box']['AP50']:.3f}, masks {r['mask']['AP50']:.3f}"
        print(line + f"  [{time.time() - t0:3.0f}s]")
    history["seconds"] = time.time() - t0
    return history


maskrcnn = build_maskrcnn()
history = train_maskrcnn(maskrcnn, epochs=1 if QUICK else 10)
INSTANCE["Mask R-CNN, trained on the 136 images"] = evaluate_instances(maskrcnn, test_ds)
print()
report("Mask R-CNN, trained on the 136 images (test set)", INSTANCE["Mask R-CNN, trained on the 136 images"])

# %%
fig, axes = plt.subplots(1, 2, figsize=(11, 3.6))
ep = np.arange(1, len(history["parts"]) + 1)
for key, label in [("loss_mask", "mask"), ("loss_box_reg", "box regression"), ("loss_classifier", "classification"),
                   ("loss_objectness", "RPN objectness"), ("loss_rpn_box_reg", "RPN box")]:
    axes[0].plot(ep, [p[key] for p in history["parts"]], label=label)
axes[0].set(xlabel="epoch", ylabel="loss", title="The five loss terms of Mask R-CNN (training)")
axes[0].legend(frameon=False, fontsize=8)
axes[1].plot(history["eval_epochs"], history["box_ap50"], marker="o", markersize=5, label="boxes")
axes[1].plot(history["eval_epochs"], history["mask_ap50"], marker="o", markersize=5, label="masks")
axes[1].set(xlabel="epoch", ylabel="AP50", ylim=(0, 1.02), title="AP50 on the held-out images during training")
axes[1].legend(frameon=False, fontsize=8, loc="lower right")
fig.tight_layout()
fig.savefig(OUT / "maskrcnn_training.png")
plt.show()

# %%
trained_preds = INSTANCE["Mask R-CNN, trained on the 136 images"]["preds"]
fig, axes = plt.subplots(3, len(show_ids), figsize=(2.6 * len(show_ids), 6.9))
for c, i in enumerate(show_ids):
    pil = TEST[i][0]
    gt = np.stack([TEST[i][1] == k for k in np.unique(TEST[i][1])[1:]])
    axes[0, c].imshow(pil)
    axes[1, c].imshow(instance_overlay(pil, gt))
    p = trained_preds[i]
    axes[2, c].imshow(instance_overlay(pil, p["masks"]))
    draw_boxes(axes[2, c], p["boxes"], [f"{s:.2f}" for s in p["scores"]], lw=1.2)
    for r in range(3):
        axes[r, c].axis("off")
axes[0, 0].set_title("Test image", fontsize=9, loc="left")
axes[1, 0].set_title("True instance masks", fontsize=9, loc="left")
axes[2, 0].set_title("Trained Mask R-CNN: masks, boxes and confidence", fontsize=9, loc="left")
fig.tight_layout()
fig.savefig(OUT / "maskrcnn_test_predictions.png")
plt.show()

# %% [markdown]
# ## Part D — Summary

# %%
t10 = {}
try:
    t10 = json.loads((find_up("Tutorial_10_UNet_Segmentation") / "outputs" / "results.json").read_text())["test"]
except (FileNotFoundError, KeyError):
    pass

rows = [(f"U-Net from Tutorial 10: {n}", "trained on 116 images", None, v["iou"], v["dice"]) for n, v in t10.items()]
rows += [(n, "pretrained only", r["full"], r["r192"]["iou"], r["r192"]["dice"]) for n, r in SEMANTIC.items()]
rows += [(n.split(",")[0] + (", COCO weights" if "COCO" in n else ", fine-tuned"),
          "pretrained only" if "COCO" in n else "trained on 136 images",
          r["semantic"]["full"], r["semantic"]["r192"]["iou"], r["semantic"]["r192"]["dice"]) for n, r in INSTANCE.items()]
print(f"Person / background segmentation of the {len(test_ids)} test images\n")
print(f"{'model':54s} {'training on this data':22s} {'IoU':>7s} {'Dice':>7s}   {'IoU 192x192':>11s} {'Dice 192x192':>12s}")
for name, trained, full, iou192, dice192 in rows:
    a = f"{full['iou']:7.3f} {full['dice']:7.3f}" if full else f"{'':7s} {'':7s}"
    print(f"{name:54s} {trained:22s} {a}   {iou192:11.3f} {dice192:12.3f}")

fig, ax = plt.subplots(figsize=(8.6, 0.42 * len(rows) + 1.2))
labels = [r[0] for r in rows][::-1]
values = [r[3] for r in rows][::-1]
colors = [PALETTE[0] if "pretrained" in r[1] else PALETTE[1] for r in rows][::-1]
bars = ax.barh(labels, values, color=colors, height=0.62)
for b, v in zip(bars, values):
    ax.text(v + 0.01, b.get_y() + b.get_height() / 2, f"{v:.3f}", va="center", fontsize=9, color="#333333")
ax.set(xlim=(0, 1.08), xlabel=f"IoU of the person class on the {len(test_ids)} test images (192×192 protocol of Tutorial 10)")
ax.grid(axis="y", visible=False)
ax.legend(handles=[patches.Patch(color=PALETTE[1], label="trained on this data"),
                   patches.Patch(color=PALETTE[0], label="pretrained only")],
          frameon=False, fontsize=9, loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=2)
fig.savefig(OUT / "summary_iou.png")
plt.show()

if not QUICK:
    summary = {
        "semantic": {n: {k: r[k] for k in ("full", "r192", "ms", "params")} for n, r in SEMANTIC.items()},
        "instance": {n: {k: r[k] for k in ("box", "mask", "semantic")} for n, r in INSTANCE.items()},
        "maskrcnn_history": history,
    }
    (OUT / "results.json").write_text(json.dumps(summary, indent=1))

# %% [markdown]
# ## Conclusions
#
# **The tutorial (Part A).** DeepLabV3 with a ResNet-101 backbone (61.0 M parameters, 21 classes) labels
# every pixel of an image. Classes it knows are outlined well; objects outside its 21 classes (elephant,
# zebra) are labelled background almost completely.
#
# **Task 1 — models tested on the developed data** (34 pedestrian test images, person vs background,
# no training on this data):
#
# | Model | Parameters | Time / image | Pixel accuracy | IoU | Dice | Precision | Recall |
# |---|---|---|---|---|---|---|---|
# | DeepLabV3 ResNet-101 (tutorial model) | 61.0 M | 36 ms | 95.1 % | 0.765 | 0.867 | 0.80 | 0.94 |
# | DeepLabV3 MobileNetV3-Large | 11.0 M | 13 ms | 93.5 % | 0.697 | 0.821 | 0.77 | 0.88 |
# | FCN ResNet-50 | 35.3 M | 21 ms | 95.2 % | 0.769 | 0.870 | 0.81 | 0.94 |
#
# * Without seeing a single image of this dataset, DeepLabV3 ResNet-101 and FCN ResNet-50 already
#   match the best U-Net of Tutorial 10, which was trained on it (IoU 0.775 and 0.779 against 0.750
#   under the 192×192 protocol of Tutorial 10; the tutorial U-Net had 0.575).
# * DeepLabV3 and FCN with ResNet backbones are tied here (0.765 vs 0.769); the MobileNetV3 version is
#   almost three times faster and 0.07 IoU lower.
# * **The IoU understates these models.** They find 94 % of the annotated person pixels; what lowers
#   the score is precision. Of all pixels DeepLabV3 calls "person", 80.2 % are correct, 10.1 % lie
#   within 7 px of an annotated person (outlines drawn slightly too wide) and 9.7 % lie further away.
#   The error maps of the three worst images show what that last group is: **real people whom the
#   dataset does not annotate** (people in the background, partly hidden people). The model is right
#   and is counted as wrong.
#
# **Task 2 — Mask R-CNN.**
#
# | Mask R-CNN ResNet50-FPN | Box AP50 | Box AP75 | Box mAP | Mask AP50 | Mask AP75 | Mask mAP | Merged person IoU |
# |---|---|---|---|---|---|---|---|
# | COCO weights, not trained on this data | 0.990 | 0.918 | 0.814 | 0.984 | 0.865 | 0.715 | 0.789 |
# | trained on the 136 images (10 epochs, 72 s) | 0.994 | 0.912 | 0.818 | 0.994 | 0.884 | 0.740 | **0.849** |
#
# * Mask R-CNN gives one mask per person instead of one "person" region, which semantic segmentation
#   cannot do (compare the two panels of the street scene).
# * "Person" is a COCO class, so the pretrained model is already very good on this data: training on
#   the 136 images leaves the boxes unchanged (mAP 0.814 → 0.818) and improves the masks a little
#   (mask mAP 0.715 → 0.740).
# * Merged into a person/background map, the trained Mask R-CNN has the best IoU of all models tested
#   on this data (0.849). The gain over the pretrained version is mostly precision (0.82 → 0.90): it
#   has adapted to which people this dataset annotates and how tightly.
# * Its box results equal those of the fine-tuned Faster R-CNN of Tutorial 8 (AP50 0.989, mAP 0.807),
#   as expected — the detection part is the same network.
#
# **Limits of these numbers.** 34 test images and one training run; a repeated run changed the Mask
# R-CNN results in the third decimal (GPU training is not bit-reproducible). The annotations leave out
# some people, which penalises every model that was not trained on this dataset, so the comparison
# "pretrained vs trained here" is tilted towards the trained models. The masks are the annotations
# distributed with the dataset, not hand-labelled ones. Times are for single images on the GPU,
# including preprocessing.
