# %% [markdown]
# # Tutorial 6 — Predicting Top-5 Labels with Pretrained Models (PyTorch)
#
# **Objectives:** employ VGG16 and ResNet50, classify images with transfer learning,
# predict with pretrained models and interpret the results.
#
# The original tutorial is written in TensorFlow/Keras. Task 1 asks for PyTorch, so every step
# below is the PyTorch (`torchvision`) equivalent.
#
# | Part | Content |
# |---|---|
# | A | Tutorial steps 1–6: top-5 predictions with VGG16 and ResNet50 |
# | B | Task 2: AlexNet, ResNet101 and MobileNet |
# | C | Task 3: transfer learning on a downloaded dataset (ants vs. bees) |

# %% [markdown]
# ## Part A — the tutorial in PyTorch
# ### Step 1 — Import libraries

# %%
import os
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torchvision import datasets, models, transforms

QUICK = os.environ.get("QUICK") == "1"          # smoke-test switch (fewer epochs)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
torch.manual_seed(0)
np.random.seed(0)
print("torch", torch.__version__, "| device:", device,
      "|", torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU")


def find_up(name: str) -> Path:
    """Locate a folder (e.g. the shared `data` directory) in this or any parent directory."""
    for d in [Path.cwd(), *Path.cwd().parents]:
        if (d / name).exists():
            return d / name
    raise FileNotFoundError(f"'{name}' not found - run tools/prepare_data.py first")


DATA = find_up("data")
os.environ.setdefault("TORCH_HOME", str(DATA / "torch_cache"))   # pretrained weights are cached here
OUT = Path("outputs")
OUT.mkdir(exist_ok=True)

# Plot style: fixed colour order, thin lines, light grid.
PALETTE = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
plt.rcParams.update({
    "axes.prop_cycle": plt.cycler(color=PALETTE), "lines.linewidth": 2,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "axes.axisbelow": True,
    "grid.color": "#e6e6e6", "grid.linewidth": 0.8, "axes.edgecolor": "#b0b0b0",
    "axes.labelcolor": "#444444", "xtick.color": "#666666", "ytick.color": "#666666",
    "figure.dpi": 110, "savefig.dpi": 150, "savefig.bbox": "tight", "font.size": 10,
})

# %% [markdown]
# ### Step 2 — Load and preprocess the image
#
# Keras ships one `preprocess_input` per network. In torchvision the preprocessing recipe is attached
# to the weights object (`weights.transforms()`): resize to 256, centre-crop 224×224, scale to [0, 1]
# and normalise with the ImageNet mean / std. It is the same recipe for all five networks used here.

# %%
WEIGHTS = {
    "vgg": models.VGG16_Weights.IMAGENET1K_V1,
    "resnet": models.ResNet50_Weights.IMAGENET1K_V1,
}


def load_and_preprocess_image(img_path, model_name):
    """Load an image and return a (1, 3, 224, 224) tensor preprocessed for `model_name`."""
    img = Image.open(img_path).convert("RGB")       # load as RGB
    preprocess = WEIGHTS[model_name].transforms()    # resize -> crop 224 -> tensor -> normalise
    img_tensor = preprocess(img)
    return img_tensor.unsqueeze(0)                   # add batch dimension


print(WEIGHTS["vgg"].transforms())

# %% [markdown]
# ### Step 3 — Load pretrained models
# VGG16 and ResNet50 with ImageNet-1k weights. `eval()` switches dropout / batch-norm to inference mode.

# %%
vgg_model = models.vgg16(weights=WEIGHTS["vgg"]).to(device).eval()
resnet_model = models.resnet50(weights=WEIGHTS["resnet"]).to(device).eval()
MODELS = {"vgg": vgg_model, "resnet": resnet_model}
for name, m in MODELS.items():
    print(f"{name:8s} {sum(p.numel() for p in m.parameters()) / 1e6:6.1f} M parameters")

# %% [markdown]
# ### Step 4 — Make predictions
# The network outputs 1000 logits; `softmax` turns them into probabilities and `topk` picks the best five.
# Class names come from `weights.meta["categories"]` (the PyTorch counterpart of `decode_predictions`).

# %%
@torch.no_grad()
def make_predictions(model, img_tensor, model_name, top=5):
    """Return [(class_name, probability), ...] for the `top` most likely classes."""
    logits = model(img_tensor.to(device))
    probs = torch.softmax(logits, dim=1)[0]
    top_p, top_i = probs.topk(top)
    categories = WEIGHTS[model_name].meta["categories"]
    return [(categories[i], p.item()) for p, i in zip(top_p, top_i)]


def print_top_5_predictions(model, img_path, model_name):
    img_tensor = load_and_preprocess_image(img_path, model_name)
    predictions = make_predictions(model, img_tensor, model_name)
    print(f"Top 5 predictions for {model_name.upper()} model:")
    for i, (label, prob) in enumerate(predictions):
        print(f"{i + 1}. {label} ({prob * 100:.2f}% probability)")
    return predictions

# %% [markdown]
# ### Step 5 — Define the image path
# Change this to any image on your computer.

# %%
img_path = DATA / "sample_images" / "dog.jpg"
plt.figure(figsize=(4, 4))
plt.imshow(Image.open(img_path))
plt.axis("off")
plt.title(img_path.name)
plt.show()

# %% [markdown]
# ### Step 6 — Predictions from VGG16 and ResNet50

# %%
vgg_predictions = print_top_5_predictions(vgg_model, img_path, "vgg")
print()
resnet_predictions = print_top_5_predictions(resnet_model, img_path, "resnet")

# %% [markdown]
# **Interpretation.** Both networks give the same answer with high confidence — *Samoyed*, 84 % (VGG16)
# and 87 % (ResNet50), which is the correct breed. The other guesses (Pomeranian, Eskimo dog,
# white wolf, Great Pyrenees, keeshond) all receive under 4 % and are all white or spitz-type dogs: the
# networks' second choices are visually similar classes, not random ones.

# %% [markdown]
# ## Part B — Task 2: experiment with different architectures
# AlexNet (2012), ResNet101 (2015) and MobileNetV2 (2018) are added to the two tutorial models.

# %%
WEIGHTS.update({
    "alexnet": models.AlexNet_Weights.IMAGENET1K_V1,
    "resnet101": models.ResNet101_Weights.IMAGENET1K_V1,
    "mobilenet": models.MobileNet_V2_Weights.IMAGENET1K_V1,
})
MODELS.update({
    "alexnet": models.alexnet(weights=WEIGHTS["alexnet"]).to(device).eval(),
    "resnet101": models.resnet101(weights=WEIGHTS["resnet101"]).to(device).eval(),
    "mobilenet": models.mobilenet_v2(weights=WEIGHTS["mobilenet"]).to(device).eval(),
})
ORDER = ["alexnet", "vgg", "resnet", "resnet101", "mobilenet"]
TITLES = {"alexnet": "AlexNet", "vgg": "VGG16", "resnet": "ResNet50",
          "resnet101": "ResNet101", "mobilenet": "MobileNetV2"}

# %%
for name in ["alexnet", "resnet101", "mobilenet"]:
    print_top_5_predictions(MODELS[name], img_path, name)
    print()

# %% [markdown]
# ### All five models on several images
# One row per image, one panel per model; bar length is the predicted probability.

# %%
image_paths = sorted((DATA / "sample_images").glob("*.jpg"))
if QUICK:
    image_paths = image_paths[:2]
all_preds = {}   # (image, model) -> top-5 list

fig, axes = plt.subplots(len(image_paths), len(ORDER) + 1,
                         figsize=(3.5 * (len(ORDER) + 1), 2.3 * len(image_paths)),
                         gridspec_kw={"width_ratios": [0.9] + [1] * len(ORDER)}, squeeze=False)
for r, path in enumerate(image_paths):
    axes[r, 0].imshow(Image.open(path).convert("RGB"))
    axes[r, 0].set_title(path.name, fontsize=9)
    axes[r, 0].axis("off")
    for c, name in enumerate(ORDER, start=1):
        preds = make_predictions(MODELS[name], load_and_preprocess_image(path, name), name)
        all_preds[(path.name, name)] = preds
        ax = axes[r, c]
        labels = [p[0] for p in preds][::-1]
        probs = [p[1] * 100 for p in preds][::-1]
        ax.barh(range(5), probs, height=0.55, color=PALETTE[0])
        ax.set_yticks(range(5))
        ax.set_yticklabels([l[:20] for l in labels], fontsize=8)
        ax.set_xlim(0, 100)
        ax.grid(axis="y", visible=False)
        ax.tick_params(axis="x", labelsize=7)
        inside = probs[-1] > 75            # label inside the bar when there is no room to its right
        ax.text(probs[-1] - 2 if inside else probs[-1] + 2, 4, f"{probs[-1]:.0f}%", va="center",
                ha="right" if inside else "left", fontsize=8, color="white" if inside else "#191919")
        if r == 0:
            ax.set_title(TITLES[name], fontsize=10)
        if r == len(image_paths) - 1:
            ax.set_xlabel("probability (%)", fontsize=8)
fig.tight_layout()
fig.savefig(OUT / "top5_all_models.png")
plt.show()

# %% [markdown]
# ### Model comparison: size, speed and agreement

# %%
@torch.no_grad()
def time_model(model, reps=50):
    x = torch.randn(1, 3, 224, 224, device=device)
    for _ in range(20):                      # warm-up
        model(x)
    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(reps):
        model(x)
    if device.type == "cuda":
        torch.cuda.synchronize()
    return (time.perf_counter() - t0) / reps * 1000


print(f"{'model':12s} {'params (M)':>10s} {'ImageNet top-1':>15s} {'top-5':>7s} {'ms / image':>11s}")
summary_rows = []
for name in ORDER:
    meta = WEIGHTS[name].meta
    acc = meta["_metrics"]["ImageNet-1K"]
    ms = time_model(MODELS[name])
    summary_rows.append((TITLES[name], meta["num_params"] / 1e6, acc["acc@1"], acc["acc@5"], ms))
    print(f"{TITLES[name]:12s} {meta['num_params'] / 1e6:10.1f} {acc['acc@1']:14.2f}% {acc['acc@5']:6.2f}% {ms:11.2f}")

print("\nTop-1 prediction per image:")
print(f"{'image':20s} " + " ".join(f"{TITLES[n]:>22s}" for n in ORDER))
for path in image_paths:
    cells = [f"{all_preds[(path.name, n)][0][0][:14]} {all_preds[(path.name, n)][0][1] * 100:3.0f}%" for n in ORDER]
    print(f"{path.name:20s} " + " ".join(f"{c:>22s}" for c in cells))

# %% [markdown]
# **Reading the results**
#
# * **Accuracy** (the ImageNet figures stored with each set of weights): AlexNet 56.5 % → VGG16 71.6 % →
#   ResNet50 76.1 % → ResNet101 77.4 % top-1. MobileNetV2 matches VGG16 (71.9 %) with 40× fewer parameters
#   (3.5 M against 138 M), which is why it is the usual choice for phones and embedded boards.
# * **The same ranking shows on the test images.** On the dog, confidence in the correct breed rises from
#   72 % (AlexNet) to 95 % (ResNet101), and AlexNet's second guess is a wallaby. AlexNet is also the only
#   model that gets images wrong: it calls the pizza a "Dutch oven" and the street scene a "horse cart".
# * **Easy and hard images.** All five models are 100 % sure about the zebra. The elephant is "tusker" for
#   four models and "African elephant" for one — ImageNet has three overlapping elephant classes, so this
#   disagreement is about the labels rather than about the image.
# * **One label per image.** The street scene contains buffalo, cars, a bus, people and a bicycle, yet a
#   classifier must answer with a single class ("water buffalo", at only 48–60 %). The two cats lie next
#   to two remote controls, but every model says "tabby". Naming and locating *every* object is what
#   object detection adds (Tutorials 8 and 9).
# * **Speed** (measured here, one 224×224 image on the GPU): AlexNet 1.9 ms, VGG16 4.8 ms, MobileNetV2
#   5.5 ms, ResNet50 6.5 ms, ResNet101 14.0 ms. For a single image on a GPU the time follows the number of
#   layers rather than the number of parameters, so MobileNetV2 is small but not faster than VGG16 here;
#   its advantage is memory and CPU / mobile inference.

# %% [markdown]
# ## Part C — Task 3: transfer learning on a downloaded dataset
#
# Dataset: **hymenoptera** (ants vs. bees) — 244 training and 153 validation photos, downloaded from
# the PyTorch tutorials site. That is far too little data to train a deep CNN from scratch, so we reuse
# the ImageNet features: the pretrained backbone is frozen and only a new 2-class output layer is trained.

# %%
data_dir = DATA / "hymenoptera" / "hymenoptera_data"
mean, std = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
train_tf = transforms.Compose([
    transforms.RandomResizedCrop(224), transforms.RandomHorizontalFlip(),
    transforms.ToTensor(), transforms.Normalize(mean, std)])
val_tf = transforms.Compose([
    transforms.Resize(256), transforms.CenterCrop(224),
    transforms.ToTensor(), transforms.Normalize(mean, std)])

train_ds = datasets.ImageFolder(data_dir / "train", train_tf)
val_ds = datasets.ImageFolder(data_dir / "val", val_tf)
class_names = train_ds.classes
train_loader = torch.utils.data.DataLoader(train_ds, batch_size=32, shuffle=True)
val_loader = torch.utils.data.DataLoader(val_ds, batch_size=64)
print("classes:", class_names, "| train:", len(train_ds), "| val:", len(val_ds))

# %%
def build_transfer_model(arch: str) -> nn.Module:
    """ImageNet backbone with all weights frozen and a fresh 2-class output layer."""
    if arch == "resnet50":
        m = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V1)
    elif arch == "mobilenet_v2":
        m = models.mobilenet_v2(weights=models.MobileNet_V2_Weights.IMAGENET1K_V1)
    elif arch == "alexnet":
        m = models.alexnet(weights=models.AlexNet_Weights.IMAGENET1K_V1)
    for p in m.parameters():
        p.requires_grad = False                       # freeze the pretrained network
    if arch == "resnet50":
        m.fc = nn.Linear(m.fc.in_features, len(class_names))
    else:
        m.classifier[-1] = nn.Linear(m.classifier[-1].in_features, len(class_names))
    return m.to(device)


@torch.no_grad()
def evaluate(model, loader):
    model.eval()
    loss_sum, correct, n = 0.0, 0, 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        out = model(x)
        loss_sum += nn.functional.cross_entropy(out, y, reduction="sum").item()
        correct += (out.argmax(1) == y).sum().item()
        n += len(y)
    return loss_sum / n, correct / n


def train_transfer(arch: str, epochs: int = 10):
    torch.manual_seed(0)
    model = build_transfer_model(arch)
    trainable = [p for p in model.parameters() if p.requires_grad]
    print(f"\n{arch}: training {sum(p.numel() for p in trainable):,} of "
          f"{sum(p.numel() for p in model.parameters()):,} parameters")
    optimizer = torch.optim.Adam(trainable, lr=1e-3)
    history = {"train_acc": [], "val_acc": [], "train_loss": [], "val_loss": []}
    for epoch in range(epochs):
        model.eval()   # frozen backbone: keep batch-norm statistics and dropout in inference mode
        loss_sum, correct, n = 0.0, 0, 0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            out = model(x)
            loss = nn.functional.cross_entropy(out, y)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            loss_sum += loss.item() * len(y)
            correct += (out.argmax(1) == y).sum().item()
            n += len(y)
        val_loss, val_acc = evaluate(model, val_loader)
        for k, v in zip(history, [correct / n, val_acc, loss_sum / n, val_loss]):
            history[k].append(v)
        print(f"  epoch {epoch + 1:2d}/{epochs}  train loss {loss_sum / n:.3f} acc {correct / n:.3f}"
              f" | val loss {val_loss:.3f} acc {val_acc:.3f}")
    return model, history


EPOCHS = 2 if QUICK else 10
ARCHS = ["alexnet", "mobilenet_v2", "resnet50"]
ARCH_TITLES = {"alexnet": "AlexNet", "mobilenet_v2": "MobileNetV2", "resnet50": "ResNet50"}
tl_models, tl_hist = {}, {}
for arch in ARCHS:
    tl_models[arch], tl_hist[arch] = train_transfer(arch, EPOCHS)

# %%
fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), sharex=True)
xs = range(1, EPOCHS + 1)
for arch in ARCHS:
    axes[0].plot(xs, tl_hist[arch]["val_loss"], marker="o", ms=4, label=ARCH_TITLES[arch])
    axes[1].plot(xs, [a * 100 for a in tl_hist[arch]["val_acc"]], marker="o", ms=4, label=ARCH_TITLES[arch])
axes[0].set(title="Validation loss", xlabel="epoch", ylabel="cross-entropy")
axes[1].set(title="Validation accuracy", xlabel="epoch", ylabel="accuracy (%)")
axes[1].legend(frameon=False)
fig.suptitle("Ants vs. bees — frozen ImageNet backbone, new output layer", fontsize=11)
fig.tight_layout()
fig.savefig(OUT / "transfer_learning_curves.png")
plt.show()

print("Final validation accuracy after", EPOCHS, "epochs")
for arch in ARCHS:
    print(f"  {ARCH_TITLES[arch]:12s} {tl_hist[arch]['val_acc'][-1] * 100:5.1f}%"
          f"   (best epoch {max(tl_hist[arch]['val_acc']) * 100:5.1f}%)")

# %% [markdown]
# ### Predictions of the transfer-learned ResNet50 on validation images

# %%
model = tl_models["resnet50"].eval()
rng = np.random.default_rng(1)
idx = rng.choice(len(val_ds), size=8, replace=False)
fig, axes = plt.subplots(2, 4, figsize=(11, 6))
with torch.no_grad():
    for ax, i in zip(axes.ravel(), idx):
        x, y = val_ds[i]
        prob = torch.softmax(model(x.unsqueeze(0).to(device)), 1)[0]
        pred = prob.argmax().item()
        img = (x.permute(1, 2, 0).numpy() * std + mean).clip(0, 1)
        ax.imshow(img)
        ax.axis("off")
        mark = "correct" if pred == y else "WRONG"
        ax.set_title(f"pred: {class_names[pred]} ({prob[pred] * 100:.0f}%)\ntrue: {class_names[y]} — {mark}",
                     fontsize=9)
fig.tight_layout()
fig.savefig(OUT / "transfer_learning_predictions.png")
plt.show()

# Confusion matrix on the whole validation set
conf = np.zeros((2, 2), dtype=int)
with torch.no_grad():
    for x, y in val_loader:
        for t, p in zip(y.tolist(), model(x.to(device)).argmax(1).tolist()):
            conf[t, p] += 1
print("Confusion matrix (rows = true, columns = predicted):")
print(f"{'':8s}" + "".join(f"{c:>8s}" for c in class_names))
for i, c in enumerate(class_names):
    print(f"{c:8s}" + "".join(f"{v:8d}" for v in conf[i]))

# %% [markdown]
# ## Summary
#
# * **Part A — the tutorial in PyTorch.** VGG16 and ResNet50 both classify the test image as *Samoyed*
#   (84 % and 87 %), with visually similar dog breeds as the other four guesses.
# * **Part B — other architectures.** AlexNet, ResNet101 and MobileNetV2 were added. Deeper, newer networks
#   are more accurate and more confident (ResNet101: 95 % on the same image); AlexNet is the only one that
#   misclassifies test images. All models agree on single-object images; scenes with several objects
#   show the limit of single-label classification.
# * **Part C — transfer learning on a downloaded dataset** (ants vs. bees, 244 training images). With the
#   pretrained network frozen and only the last layer trained (2 562 – 8 194 weights) for 10 epochs,
#   validation accuracy is 91.5 % with AlexNet, 95.4 % with MobileNetV2 and 94.1 % with ResNet50 (ResNet50
#   and MobileNetV2 both peak at 96.7 % during training). With only 153 validation images one image is
#   0.65 points, so the two best models are indistinguishable. The ResNet50 model misclassifies 9 of the
#   153 validation images (2 ants, 7 bees).
