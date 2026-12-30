# %% [markdown]
# # Tutorial 10 — Segmentation using U-Net (Custom Model, PyTorch)
#
# **Objectives:** understand the U-Net architecture, implement it from scratch and visualise the results.
#
# The tutorial code is Keras; it is ported to PyTorch here, like the previous tutorials.
#
# | Part | Content |
# |---|---|
# | A | The tutorial: synthetic dataset, U-Net, training, evaluation, visualisation |
# | B | Task 1: a real labelled dataset (pedestrian masks) |
# | C | Task 3: different learning rates, visualised |
# | D | Task 2: the model on the real data, with changed layers |
# | E | Final test results |

# %% [markdown]
# ## Part A — the tutorial in PyTorch
# ### Import libraries

# %%
import json
import os
import random
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

QUICK = os.environ.get("QUICK") == "1"          # smoke-test switch: 2 epochs per run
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
# ### Prepare the dataset
# The tutorial's synthetic dataset: 100 black 128×128 images, each with one white 64×64 square at a
# random position; the mask is 1 inside the square and 0 elsewhere.

# %%
def create_sample_data(img_size=128, num_samples=100):
    images, masks = [], []
    for _ in range(num_samples):
        img = np.zeros((img_size, img_size, 3), dtype=np.uint8)
        mask = np.zeros((img_size, img_size, 1), dtype=np.uint8)
        # add a random rectangle
        x1, y1 = np.random.randint(0, img_size // 2, 2)
        x2, y2 = x1 + img_size // 2, y1 + img_size // 2
        img[y1:y2 + 1, x1:x2 + 1] = 255            # same pixels as cv2.rectangle(..., -1): corners inclusive
        mask[y1:y2 + 1, x1:x2 + 1] = 1
        images.append(img)
        masks.append(mask)
    return np.array(images) / 255.0, np.array(masks)      # normalise to [0, 1]


seed_everything(0)
images, masks = create_sample_data()
print("images", images.shape, images.dtype, "| masks", masks.shape, "| mask pixels that are 1:", f"{masks.mean():.1%}")

# PyTorch layout: (N, C, H, W) float tensors
to_t = lambda a: torch.from_numpy(a).permute(0, 3, 1, 2).float().to(device)
images_t, masks_t = to_t(images), to_t(masks)

# %% [markdown]
# ### Define the U-Net model
# * **Encoder** — two blocks of two 3×3 convolutions (64, then 128 filters), each followed by 2×2 max-pooling.
# * **Bottleneck** — two 3×3 convolutions with 256 filters at ¼ resolution.
# * **Decoder** — up-sample ×2, **concatenate with the encoder feature map of the same resolution**
#   (the skip connection that gives U-Net its sharp boundaries), two 3×3 convolutions; twice.
# * **Output** — a 1×1 convolution to one channel.
#
# The Keras model ends in a sigmoid and is trained with `binary_crossentropy`. Here the network outputs
# the logit and `BCEWithLogitsLoss` applies the sigmoid inside the loss — the same computation, done in
# the numerically stable way. Predictions are `sigmoid(logit) > 0.5`.

# %%
def double_conv(cin, cout):
    return nn.Sequential(nn.Conv2d(cin, cout, 3, padding=1), nn.ReLU(inplace=True),
                         nn.Conv2d(cout, cout, 3, padding=1), nn.ReLU(inplace=True))


class UNet(nn.Module):
    def __init__(self, in_channels=3):
        super().__init__()
        # Encoder
        self.c1 = double_conv(in_channels, 64)
        self.c2 = double_conv(64, 128)
        # Bottleneck
        self.c3 = double_conv(128, 256)
        # Decoder
        self.c4 = double_conv(256 + 128, 128)
        self.c5 = double_conv(128 + 64, 64)
        self.outputs = nn.Conv2d(64, 1, 1)

    def forward(self, inputs):
        c1 = self.c1(inputs)
        p1 = F.max_pool2d(c1, 2)
        c2 = self.c2(p1)
        p2 = F.max_pool2d(c2, 2)

        c3 = self.c3(p2)

        u1 = F.interpolate(c3, scale_factor=2, mode="nearest")      # UpSampling2D((2, 2))
        u1 = torch.cat([u1, c2], dim=1)                             # skip connection
        c4 = self.c4(u1)

        u2 = F.interpolate(c4, scale_factor=2, mode="nearest")
        u2 = torch.cat([u2, c1], dim=1)
        c5 = self.c5(u2)

        return self.outputs(c5)                                      # logits; sigmoid is applied in the loss


def count_params(model):
    return sum(p.numel() for p in model.parameters())


# Build the model
seed_everything(0)
model = UNet().to(device)
print(model)
print(f"\nTotal params: {count_params(model):,}")
print("output for a (1, 3, 128, 128) input:", tuple(model(torch.zeros(1, 3, 128, 128, device=device)).shape))

# %% [markdown]
# ### Train the model
# The equivalent of `model.compile(Adam(1e-4), 'binary_crossentropy', ['accuracy'])` and `model.fit(...)`.
# Besides the tutorial's pixel **accuracy**, two overlap metrics are tracked, because accuracy is flattered
# by the background (predicting "all background" already scores 75–85 %):
#
# * **IoU** = |prediction ∩ truth| / |prediction ∪ truth| of the foreground pixels;
# * **Dice** = 2 |prediction ∩ truth| / (|prediction| + |truth|).

# %%
@torch.no_grad()
def evaluate(model, x, y, batch_size=16):
    """Returns loss, pixel accuracy, IoU and Dice of the foreground over the whole set."""
    model.eval()
    loss_sum, correct, inter, pred_sum, true_sum = 0.0, 0, 0.0, 0.0, 0.0
    for i in range(0, len(x), batch_size):
        logits = model(x[i:i + batch_size])
        yb = y[i:i + batch_size]
        loss_sum += F.binary_cross_entropy_with_logits(logits, yb, reduction="sum").item()
        pred = (logits > 0).float()                       # sigmoid(logit) > 0.5
        correct += (pred == yb).sum().item()
        inter += (pred * yb).sum().item()
        pred_sum += pred.sum().item()
        true_sum += yb.sum().item()
    union = pred_sum + true_sum - inter
    return {"loss": loss_sum / y.numel(), "accuracy": correct / y.numel(),
            "iou": inter / union if union else 0.0,
            "dice": 2 * inter / (pred_sum + true_sum) if pred_sum + true_sum else 0.0}


def fit(model, train_x, train_y, val_x, val_y, epochs, lr, batch_size=8, augment=False, verbose=True):
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    history = {"loss": [], "val_loss": [], "val_accuracy": [], "val_iou": []}
    t0 = time.time()
    for epoch in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(len(train_x), device=train_x.device)
        loss_sum = 0.0
        for i in range(0, len(perm), batch_size):
            idx = perm[i:i + batch_size]
            xb, yb = train_x[idx], train_y[idx]
            if augment:
                flip = torch.rand(len(idx), device=xb.device) < 0.5                 # horizontal flip
                xb = torch.where(flip.view(-1, 1, 1, 1), xb.flip(-1), xb)
                yb = torch.where(flip.view(-1, 1, 1, 1), yb.flip(-1), yb)
                xb = (xb * (0.75 + 0.5 * torch.rand(len(idx), 1, 1, 1, device=xb.device))).clamp(0, 1)   # brightness
            loss = F.binary_cross_entropy_with_logits(model(xb), yb)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            loss_sum += loss.item() * len(idx)
        val = evaluate(model, val_x, val_y)
        history["loss"].append(loss_sum / len(train_x))
        history["val_loss"].append(val["loss"])
        history["val_accuracy"].append(val["accuracy"])
        history["val_iou"].append(val["iou"])
        if verbose and (epoch % max(1, epochs // 10) == 0 or epoch == 1):
            print(f"Epoch {epoch:3d}/{epochs} - loss: {history['loss'][-1]:.4f} - val_loss: {val['loss']:.4f}"
                  f" - val_accuracy: {val['accuracy']:.4f} - val_iou: {val['iou']:.4f}")
    history["seconds"] = time.time() - t0
    return history


# Split data into training and validation sets
train_images, val_images = images_t[:80], images_t[80:]
train_masks, val_masks = masks_t[:80], masks_t[80:]

# Train the U-Net model
history = fit(model, train_images, train_masks, val_images, val_masks, epochs=2 if QUICK else 20, lr=1e-4, batch_size=8)

# %% [markdown]
# ### Evaluate and visualise results
# #### Evaluate the model

# %%
val = evaluate(model, val_images, val_masks)
print(f"Validation Loss: {val['loss']}, Validation Accuracy: {val['accuracy']}")
print(f"Validation IoU: {val['iou']:.4f}, Dice: {val['dice']:.4f}")

fig, axes = plt.subplots(1, 2, figsize=(10, 3.4))
xs = range(1, len(history["loss"]) + 1)
axes[0].plot(xs, history["loss"], label="training")
axes[0].plot(xs, history["val_loss"], label="validation")
axes[0].set(title="Loss (binary cross-entropy)", xlabel="epoch", ylabel="loss")
axes[0].legend(frameon=False)
axes[1].plot(xs, history["val_accuracy"], label="pixel accuracy")
axes[1].plot(xs, history["val_iou"], label="IoU")
axes[1].set(title="Validation metrics", xlabel="epoch", ylim=(0, 1.02))
axes[1].legend(frameon=False)
fig.suptitle("Tutorial U-Net on the synthetic squares", fontsize=11)
fig.tight_layout()
fig.savefig(OUT / "synthetic_training_curves.png")
plt.show()

# %% [markdown]
# #### Visualise predictions

# %%
# Predict on the validation samples
with torch.no_grad():
    pred_masks = torch.sigmoid(model(val_images))


# Plot the results
def plot_sample(image, true_mask, pred_mask):
    plt.figure(figsize=(10, 4))

    plt.subplot(1, 3, 1)
    plt.title("Input Image")
    plt.imshow(image.permute(1, 2, 0).cpu())
    plt.axis("off")

    plt.subplot(1, 3, 2)
    plt.title("True Mask")
    plt.imshow(true_mask.squeeze().cpu(), cmap="gray")
    plt.axis("off")

    plt.subplot(1, 3, 3)
    plt.title("Predicted Mask")
    plt.imshow((pred_mask.squeeze() > 0.5).cpu().numpy().astype(np.uint8), cmap="gray")
    plt.axis("off")


# Show a sample result
for i in range(3):          # show 3 examples
    plot_sample(val_images[i], val_masks[i], pred_masks[i])
    plt.savefig(OUT / f"synthetic_prediction_{i}.png")
    plt.show()

# %% [markdown]
# The synthetic task is easy — white pixels are the object — so the U-Net segments the squares
# almost perfectly within a few epochs. It confirms that the model and the training loop work; a real
# dataset is needed to learn anything about the architecture.
#
# ## Part B — Task 1: a real labelled dataset
#
# **Data.** The Penn-Fudan pedestrian dataset: 170 street photos in which every pedestrian has been
# outlined by hand (pixel-accurate instance masks). All instances are merged into one binary mask:
# person = 1, background = 0. Images and masks are resized to 192×192.
#
# > **Note on the labels.** The task asks for data labelled by yourself with a labelling tool. The masks
# > used here are the annotations distributed with Penn-Fudan. To use your own labelled images, replace
# > `load_pair` so that it returns your image and its binary mask — the rest of the notebook is unchanged.
#
# **Split.** 136 training / 34 test images, the same split as in Tutorials 8 and 9. Twenty of the
# training images are set aside as a **validation set**: the learning rate (Part C) and the architecture
# (Part D) are chosen on the validation images, and the test images are used only once, in Part E.

# %%
PF_ROOT = DATA / "PennFudan" / "PennFudanPed"
image_files = sorted((PF_ROOT / "PNGImages").glob("*.png"))
mask_files = sorted((PF_ROOT / "PedMasks").glob("*.png"))
SIZE = 192


def load_pair(i, size=SIZE):
    """Image (3, size, size) in [0, 1] and binary mask (1, size, size)."""
    img = Image.open(image_files[i]).convert("RGB").resize((size, size), Image.BILINEAR)
    mask = Image.open(mask_files[i]).resize((size, size), Image.NEAREST)     # instance ids: 0 = background
    img = torch.from_numpy(np.array(img)).permute(2, 0, 1).float() / 255
    mask = (torch.from_numpy(np.array(mask)) > 0).float()[None]
    return img, mask


order = torch.randperm(len(image_files), generator=torch.Generator().manual_seed(0)).tolist()
test_ids, trainval_ids = sorted(order[:34]), sorted(order[34:])               # identical to Tutorials 8 and 9
rng = random.Random(0)
val_ids = sorted(rng.sample(trainval_ids, 20))
train_ids = [i for i in trainval_ids if i not in val_ids]
if QUICK:
    train_ids, val_ids, test_ids = train_ids[:16], val_ids[:8], test_ids[:8]


def stack(ids):
    pairs = [load_pair(i) for i in ids]
    return torch.stack([p[0] for p in pairs]).to(device), torch.stack([p[1] for p in pairs]).to(device)


X_train, Y_train = stack(train_ids)
X_val, Y_val = stack(val_ids)
X_test, Y_test = stack(test_ids)
print(f"train {tuple(X_train.shape)} | val {tuple(X_val.shape)} | test {tuple(X_test.shape)}")
print(f"person pixels: {Y_train.mean().item():.1%} of the training pixels "
      f"-> predicting 'all background' would score {1 - Y_val.mean().item():.1%} pixel accuracy on the validation set")

fig, axes = plt.subplots(2, 5, figsize=(13, 5.2))
for c in range(5):
    axes[0, c].imshow(X_train[c].permute(1, 2, 0).cpu())
    axes[1, c].imshow(Y_train[c, 0].cpu(), cmap="gray")
    axes[0, c].axis("off")
    axes[1, c].axis("off")
axes[0, 0].set_title("training images", fontsize=10, loc="left")
axes[1, 0].set_title("hand-labelled masks", fontsize=10, loc="left")
fig.tight_layout()
fig.savefig(OUT / "real_data_samples.png")
plt.show()

# %% [markdown]
# ## Part C — Task 3: different learning rates
#
# The tutorial U-Net is trained on the real data with four learning rates — 1e-2, 1e-3, 1e-4 (the
# tutorial value) and 1e-5 — everything else identical (Adam, batch 8, flip + brightness augmentation,
# same initial weights).

# %%
EPOCHS = 2 if QUICK else 60
LEARNING_RATES = [1e-2, 1e-3, 1e-4, 1e-5]
RUNS = {}          # name -> {"model", "history", "val"}


def run(name, model, lr, epochs=EPOCHS):
    print(f"=== {name}  (lr = {lr:g}, {count_params(model):,} parameters) ===")
    history = fit(model, X_train, Y_train, X_val, Y_val, epochs=epochs, lr=lr, batch_size=8, augment=True)
    val = evaluate(model, X_val, Y_val)
    print(f"    validation: loss {val['loss']:.4f} | accuracy {val['accuracy']:.4f} | IoU {val['iou']:.4f} | "
          f"Dice {val['dice']:.4f}   ({history['seconds']:.0f}s)\n")
    RUNS[name] = {"model": model, "history": history, "val": val, "lr": lr, "params": count_params(model)}
    return model


for lr in LEARNING_RATES:
    seed_everything(0)                       # identical initial weights and batch order for every run
    run(f"U-Net (tutorial), lr={lr:g}", UNet().to(device), lr)

# %%
lr_names = [f"U-Net (tutorial), lr={lr:g}" for lr in LEARNING_RATES]
fig, axes = plt.subplots(1, 3, figsize=(15, 3.8))
for k, (n, lr) in enumerate(zip(lr_names, LEARNING_RATES)):
    h = RUNS[n]["history"]
    xs = range(1, len(h["loss"]) + 1)
    axes[0].plot(xs, h["loss"], color=PALETTE[k], label=f"lr = {lr:g}")
    axes[1].plot(xs, h["val_loss"], color=PALETTE[k], label=f"lr = {lr:g}")
    axes[2].plot(xs, h["val_iou"], color=PALETTE[k], label=f"lr = {lr:g}")
axes[0].set(title="Training loss", xlabel="epoch", ylabel="binary cross-entropy", yscale="log")
axes[1].set(title="Validation loss", xlabel="epoch", ylabel="binary cross-entropy", yscale="log")
axes[2].set(title="Validation IoU", xlabel="epoch", ylabel="IoU", ylim=(0, 1))
axes[2].legend(frameon=False)
fig.suptitle("Effect of the learning rate — tutorial U-Net on the pedestrian data", fontsize=11)
fig.tight_layout()
fig.savefig(OUT / "learning_rate_curves.png")
plt.show()

print(f"{'learning rate':>13s} {'val loss':>9s} {'val accuracy':>13s} {'val IoU':>8s} {'val Dice':>9s} {'best IoU (epoch)':>17s}")
for n, lr in zip(lr_names, LEARNING_RATES):
    v, h = RUNS[n]["val"], RUNS[n]["history"]
    best = int(np.argmax(h["val_iou"]))
    print(f"{lr:13g} {v['loss']:9.4f} {v['accuracy']:13.4f} {v['iou']:8.4f} {v['dice']:9.4f} "
          f"{h['val_iou'][best]:10.4f} ({best + 1:3d})")

# %%
def show_predictions(models, x, y, fname, n=4, title=None):
    """One row per image: input, true mask, then the predicted mask of every model."""
    n = min(n, len(x))
    cols = 2 + len(models)
    fig, axes = plt.subplots(n, cols, figsize=(2.3 * cols, 2.3 * n), squeeze=False)
    with torch.no_grad():
        preds = {name: (m.eval()(x[:n]) > 0).float().cpu() for name, m in models.items()}
    for r in range(n):
        axes[r, 0].imshow(x[r].permute(1, 2, 0).cpu())
        axes[r, 1].imshow(y[r, 0].cpu(), cmap="gray")
        for c, name in enumerate(models, start=2):
            axes[r, c].imshow(preds[name][r, 0], cmap="gray")
        for ax in axes[r]:
            ax.axis("off")
    for c, t in enumerate(["Input image", "True mask"] + list(models)):
        axes[0, c].set_title(t, fontsize=9)
    if title:
        fig.suptitle(title, fontsize=11)
    fig.tight_layout()
    fig.savefig(OUT / fname)
    plt.show()


show_predictions({f"lr = {lr:g}": RUNS[n]["model"] for n, lr in zip(lr_names, LEARNING_RATES)}, X_val, Y_val,
                 "learning_rate_predictions.png", title="Predicted masks on validation images for each learning rate")

best_lr_name = max(lr_names, key=lambda n: RUNS[n]["val"]["iou"])
BEST_LR = RUNS[best_lr_name]["lr"]
print(f"Best learning rate on the validation set: {BEST_LR:g}")

# %% [markdown]
# ## Part D — Task 2: the model on the real data, with changed layers
#
# `FlexibleUNet` builds the same architecture for any list of channel widths, one entry per resolution
# level (the last entry is the bottleneck). `widths=(64, 128, 256)` is exactly the tutorial network.
#
# | Variant | Widths | What changes |
# |---|---|---|
# | shallow | 64, 128 | one pooling step instead of two — fewer layers, smaller receptive field |
# | tutorial | 64, 128, 256 | — |
# | deep | 64, 128, 256, 512 | three pooling steps — more layers, larger receptive field |
# | deep + BatchNorm | 32, 64, 128, 256, 512 | four pooling steps as in the original U-Net paper, half the width, batch normalisation after every convolution |
#
# All four are trained with the learning rate selected in Part C.

# %%
class FlexibleUNet(nn.Module):
    def __init__(self, widths=(64, 128, 256), batch_norm=False, in_channels=3):
        super().__init__()

        def block(cin, cout):
            layers = []
            for a, b in ((cin, cout), (cout, cout)):
                layers.append(nn.Conv2d(a, b, 3, padding=1, bias=not batch_norm))
                if batch_norm:
                    layers.append(nn.BatchNorm2d(b))
                layers.append(nn.ReLU(inplace=True))
            return nn.Sequential(*layers)

        self.encoders = nn.ModuleList()
        cin = in_channels
        for w in widths[:-1]:
            self.encoders.append(block(cin, w))
            cin = w
        self.bottleneck = block(cin, widths[-1])
        self.decoders = nn.ModuleList()
        cin = widths[-1]
        for w in reversed(widths[:-1]):
            self.decoders.append(block(cin + w, w))
            cin = w
        self.outputs = nn.Conv2d(cin, 1, 1)

    def forward(self, x):
        skips = []
        for enc in self.encoders:
            x = enc(x)
            skips.append(x)
            x = F.max_pool2d(x, 2)
        x = self.bottleneck(x)
        for dec in self.decoders:
            x = F.interpolate(x, scale_factor=2, mode="nearest")
            x = dec(torch.cat([x, skips.pop()], dim=1))
        return self.outputs(x)


assert count_params(FlexibleUNet((64, 128, 256))) == count_params(UNet())      # same network as the tutorial

VARIANTS = {
    "shallow (64-128)": dict(widths=(64, 128)),
    "tutorial (64-128-256)": dict(widths=(64, 128, 256)),
    "deep (64-128-256-512)": dict(widths=(64, 128, 256, 512)),
    "deep + BatchNorm (32-...-512)": dict(widths=(32, 64, 128, 256, 512), batch_norm=True),
}
for name, kw in VARIANTS.items():
    if name.startswith("tutorial"):
        RUNS[name] = RUNS[best_lr_name]          # already trained in Part C with this learning rate
        continue
    seed_everything(0)
    run(name, FlexibleUNet(**kw).to(device), BEST_LR)

# %%
arch_names = list(VARIANTS)
fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
for k, n in enumerate(arch_names):
    h = RUNS[n]["history"]
    xs = range(1, len(h["loss"]) + 1)
    axes[0].plot(xs, h["val_loss"], color=PALETTE[k], label=n)
    axes[1].plot(xs, h["val_iou"], color=PALETTE[k], label=n)
axes[0].set(title="Validation loss", xlabel="epoch", ylabel="binary cross-entropy", yscale="log")
axes[1].set(title="Validation IoU", xlabel="epoch", ylabel="IoU", ylim=(0, 1))
axes[1].legend(frameon=False, fontsize=8, loc="lower right")
fig.suptitle(f"Effect of the number of layers (learning rate {BEST_LR:g})", fontsize=11)
fig.tight_layout()
fig.savefig(OUT / "architecture_curves.png")
plt.show()

print(f"{'variant':32s} {'conv layers':>11s} {'params':>11s} {'val loss':>9s} {'val acc':>8s} {'val IoU':>8s} {'val Dice':>9s} {'time':>6s}")
for n in arch_names:
    r = RUNS[n]
    n_conv = sum(isinstance(m, nn.Conv2d) for m in r["model"].modules())
    print(f"{n:32s} {n_conv:11d} {r['params']:11,d} {r['val']['loss']:9.4f} {r['val']['accuracy']:8.4f} "
          f"{r['val']['iou']:8.4f} {r['val']['dice']:9.4f} {r['history']['seconds']:5.0f}s")

show_predictions({n.split(" (")[0]: RUNS[n]["model"] for n in arch_names}, X_val, Y_val,
                 "architecture_predictions.png", title="Predicted masks on validation images for each architecture")

# %% [markdown]
# ## Part E — Final test results
# The variant with the highest validation IoU is evaluated once on the 34 test images, next to the
# tutorial network for reference.

# %%
best_arch = max(arch_names, key=lambda n: RUNS[n]["val"]["iou"])
print("Selected on the validation set:", best_arch, f"(learning rate {BEST_LR:g})\n")
print(f"{'model':32s} {'test loss':>10s} {'test accuracy':>14s} {'test IoU':>9s} {'test Dice':>10s}")
TEST = {}
for n in dict.fromkeys(["tutorial (64-128-256)", best_arch]):
    TEST[n] = evaluate(RUNS[n]["model"], X_test, Y_test)
    t = TEST[n]
    print(f"{n:32s} {t['loss']:10.4f} {t['accuracy']:14.4f} {t['iou']:9.4f} {t['dice']:10.4f}")
print(f"{'(all background)':32s} {'':10s} {1 - Y_test.mean().item():14.4f} {0:9.4f} {0:10.4f}")

# Overlay: predicted mask of the selected model on test images
best_model = RUNS[best_arch]["model"].eval()
n_show = min(6, len(X_test))
with torch.no_grad():
    pred = (best_model(X_test[:n_show]) > 0).float().cpu()
fig, axes = plt.subplots(3, n_show, figsize=(2.3 * n_show, 7), squeeze=False)
for c in range(n_show):
    img = X_test[c].permute(1, 2, 0).cpu().numpy()
    overlay = img.copy()
    m = pred[c, 0].numpy().astype(bool)
    overlay[m] = 0.45 * overlay[m] + 0.55 * np.array([0.145, 0.490, 0.878])       # blue tint on predicted person pixels
    axes[0, c].imshow(img)
    axes[1, c].imshow(Y_test[c, 0].cpu(), cmap="gray")
    axes[2, c].imshow(overlay)
    for r in range(3):
        axes[r, c].axis("off")
axes[0, 0].set_title("Test image", fontsize=10, loc="left")
axes[1, 0].set_title("True mask", fontsize=10, loc="left")
axes[2, 0].set_title(f"Prediction of '{best_arch.split(' (')[0]}' (blue)", fontsize=10, loc="left")
fig.tight_layout()
fig.savefig(OUT / "test_predictions.png")
plt.show()

if not QUICK:
    (OUT / "results.json").write_text(json.dumps({
        "synthetic_val": val, "best_lr": BEST_LR, "best_arch": best_arch, "test": TEST,
        "runs": {n: {"lr": r["lr"], "params": r["params"], "val": r["val"], "history": r["history"]}
                 for n, r in RUNS.items()}}, indent=1))

# %% [markdown]
# ## Conclusions
#
# **The tutorial (Part A).** On the synthetic squares the U-Net reaches 99.95 % validation accuracy and
# IoU 0.998 after 20 epochs (IoU 0.98 already after the second epoch).
#
# **Task 1 — real labelled data.** 170 pedestrian images with binary masks at 192×192: 116 for training,
# 20 for validation, 34 for testing. Only 17.6 % of the pixels are "person", so a model that predicts
# background everywhere already has 84.5 % pixel accuracy — IoU and Dice are the numbers to read.
#
# **Task 3 — learning rates** (tutorial U-Net, 60 epochs, validation set):
#
# | Learning rate | Val loss | Val accuracy | Val IoU | Val Dice | What happens |
# |---|---|---|---|---|---|
# | 1e-2 | 0.427 | 84.5 % | 0.000 | 0.000 | the first updates are far too large (training loss 149 in epoch 1); the network collapses to "all background" and never recovers |
# | **1e-3** | **0.189** | **91.8 %** | **0.571** | **0.727** | fastest stable learning, best result |
# | 1e-4 (tutorial value) | 0.230 | 90.2 % | 0.515 | 0.680 | learns, but more slowly; still behind after 60 epochs |
# | 1e-5 | 0.320 | 84.5 % | 0.000 | 0.000 | too slow: the loss is still falling, but no pixel has crossed the 0.5 threshold yet |
#
# Too large and too small a learning rate give the same score for opposite reasons, and pixel accuracy
# (84.5 % for both) hides the failure completely. The tutorial's 1e-4 is a safe value; 1e-3 is better
# here.
#
# **Task 2 — changing the layers** (learning rate 1e-3, validation set):
#
# | Variant | Conv layers | Parameters | Val IoU | Val Dice |
# |---|---|---|---|---|
# | shallow (64-128) | 7 | 0.41 M | 0.488 | 0.656 |
# | tutorial (64-128-256) | 11 | 1.88 M | 0.571 | 0.727 |
# | deep (64-128-256-512) | 15 | 7.78 M | 0.627 | 0.770 |
# | deep + BatchNorm (32-64-128-256-512) | 19 | 7.85 M | **0.720** | **0.837** |
#
# Every added resolution level improved the validation IoU, and removing one made it worse. The largest
# step came from the last variant, which adds a fourth pooling level *and* batch normalisation — the two
# changes were made together, so their separate effects are not known. It also learns much faster
# (IoU 0.5 after 6 epochs instead of about 20).
#
# **Final test (Part E), 34 unseen images:**
#
# | Model | Test accuracy | Test IoU | Test Dice |
# |---|---|---|---|
# | all background | 82.9 % | 0.000 | 0.000 |
# | tutorial U-Net, lr 1e-3 | 91.1 % | 0.575 | 0.730 |
# | deep + BatchNorm U-Net, lr 1e-3 | **95.3 %** | **0.750** | **0.857** |
#
# The test numbers agree with the validation numbers (0.575 vs 0.571 and 0.750 vs 0.720), so the
# choices made on the validation set did not overfit to it. The predicted masks cover the pedestrians'
# bodies and legs well; thin parts, people in the background and tightly grouped people are where the
# remaining errors are.
#
# **Limits of these numbers.** One training run per setting; with 20 validation images the IoU moves
# by 0.05–0.1 from epoch to epoch, so the differences between neighbouring variants (shallow, tutorial,
# deep) are suggestive rather than established, while the learning-rate failures and the gain of the
# deepest variant are far larger than that. Most runs had not converged at epoch 60. The masks are the
# annotations distributed with the dataset, not hand-labelled ones (see the note in Part B).
