# %% [markdown]
# # Tutorial 12 — Basic Autoencoders (PyTorch)
#
# **Objectives:** understand the architecture of a basic autoencoder, implement it and visualise the
# results.
#
# The tutorial code is Keras; it is ported to PyTorch here, like the previous tutorials.
#
# | Part | Content |
# |---|---|
# | A | The tutorial: MNIST, the convolutional autoencoder, training, original vs reconstructed digits |
# | B | Task: improve the model — different architectures compared at the same amount of compression |
# | C | How much can be compressed: the size of the latent space |
# | D | Summary |

# %% [markdown]
# ## Part A — the tutorial in PyTorch
# ### Import libraries

# %%
import gzip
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

QUICK = os.environ.get("QUICK") == "1"          # smoke-test switch: small subset, 1 epoch
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
torch.backends.cudnn.benchmark = True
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
# ### Load the data set
# MNIST: grayscale images of handwritten digits, 28×28 pixels. As in the tutorial the pixel values are
# scaled to [0, 1] and a channel dimension is added. (`mnist.load_data()` is replaced by reading the
# original MNIST files; PyTorch puts the channel first: `(N, 1, 28, 28)`.)
#
# The tutorial passes the test set as `validation_data`. Here 5 000 training images are set aside for
# validation instead, so the 10 000 test images are only used for the final numbers.

# %%
def load_idx(name, offset):
    with gzip.open(DATA / "mnist" / name, "rb") as f:
        return np.frombuffer(f.read(), dtype=np.uint8, offset=offset)


# Load the dataset (MNIST)
x_train = load_idx("train-images-idx3-ubyte.gz", 16).reshape(-1, 28, 28)
x_test = load_idx("t10k-images-idx3-ubyte.gz", 16).reshape(-1, 28, 28)
y_test = load_idx("t10k-labels-idx1-ubyte.gz", 8)
x_train = x_train.astype("float32") / 255.
x_test = x_test.astype("float32") / 255.

# Add an extra dimension for the channel (since MNIST is grayscale)
x_train = np.expand_dims(x_train, axis=1)
x_test = np.expand_dims(x_test, axis=1)
print("x_train", x_train.shape, "| x_test", x_test.shape, "| value range", x_train.min(), "to", x_train.max())

seed_everything(0)
perm = np.random.permutation(len(x_train))
x_val = torch.from_numpy(x_train[perm[:5000]]).to(device)
x_train = torch.from_numpy(x_train[perm[5000:]]).to(device)
x_test = torch.from_numpy(x_test).to(device)
if QUICK:
    x_train, x_val = x_train[:6000], x_val[:1000]
print("train", tuple(x_train.shape), "| validation", tuple(x_val.shape), "| test", tuple(x_test.shape))

# %% [markdown]
# ### Define the autoencoder model
# * **Encoder** — two 3×3 convolutions (32 and 64 filters), each followed by 2×2 max-pooling: 28×28 → 14×14 → 7×7.
# * **Decoder** — two 3×3 convolutions (64 and 32 filters), each followed by ×2 up-sampling, and a final
#   3×3 convolution with a sigmoid that returns one channel of 28×28 values in [0, 1].

# %%
class TutorialAutoencoder(nn.Module):
    def __init__(self):
        super().__init__()
        # Encoder part
        self.encoder = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1), nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(),
            nn.MaxPool2d(2),
        )
        # Decoder part
        self.decoder = nn.Sequential(
            nn.Conv2d(64, 64, 3, padding=1), nn.ReLU(),
            nn.Upsample(scale_factor=2),
            nn.Conv2d(64, 32, 3, padding=1), nn.ReLU(),
            nn.Upsample(scale_factor=2),
            nn.Conv2d(32, 1, 3, padding=1), nn.Sigmoid(),
        )

    def forward(self, x):
        return self.decoder(self.encoder(x))


count = lambda m: sum(p.numel() for p in m.parameters())
autoencoder = TutorialAutoencoder().to(device)
print(autoencoder)
encoded = autoencoder.encoder(x_test[:1])
print(f"\nparameters: {count(autoencoder):,}")
print(f"input {tuple(x_test[:1].shape)} = {x_test[0].numel()} values  ->  encoded {tuple(encoded.shape)} = {encoded[0].numel()} values")

# %% [markdown]
# **A remark on this model.** The tutorial text describes "a dense layer to create the latent space",
# but the code has none: the encoded representation is the 7×7×64 feature map, i.e. **3 136 numbers for
# an image of 784 pixels**. This autoencoder does not compress — its "bottleneck" is four times larger
# than its input — so reconstructing well is easy for it. This matters for the task in Part B.
#
# ### Train the autoencoder
# The tutorial's compile step is not shown; Tutorial 13 uses `optimizer='adam'` and
# `loss='binary_crossentropy'` for the same network, and the same is used here.
# `fit(x_train, x_train, epochs=50, batch_size=128, shuffle=True)`: input and target are the same image.

# %%
@torch.no_grad()
def reconstruct(model, x, batch_size=1000):
    model.eval()
    return torch.cat([model(x[i:i + batch_size]) for i in range(0, len(x), batch_size)])


@torch.no_grad()
def evaluate(model, x, target=None):
    """Binary cross-entropy, mean squared error and PSNR between the model output and the target images."""
    target = x if target is None else target
    out = reconstruct(model, x)
    mse = F.mse_loss(out, target).item()
    return {"bce": F.binary_cross_entropy(out, target).item(), "mse": mse, "psnr": 10 * np.log10(1 / mse)}


def fit(model, x, x_val, epochs, batch_size=128, lr=1e-3, verbose=True):
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)          # Keras' 'adam' default learning rate
    history = {"loss": [], "val_loss": [], "val_mse": []}
    t0 = time.time()
    for epoch in range(1, epochs + 1):
        model.train()
        order = torch.randperm(len(x), device=x.device)               # shuffle=True
        total = 0.0
        for i in range(0, len(order), batch_size):
            xb = x[order[i:i + batch_size]]
            loss = F.binary_cross_entropy(model(xb), xb)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total += loss.item() * len(xb)
        val = evaluate(model, x_val)
        history["loss"].append(total / len(x))
        history["val_loss"].append(val["bce"])
        history["val_mse"].append(val["mse"])
        if verbose and (epoch == 1 or epoch % max(1, epochs // 10) == 0):
            print(f"Epoch {epoch:2d}/{epochs} - loss: {history['loss'][-1]:.4f} - val_loss: {val['bce']:.4f} - val_mse: {val['mse']:.5f}")
    history["seconds"] = time.time() - t0
    return history


# Train the autoencoder
seed_everything(0)
autoencoder = TutorialAutoencoder().to(device)
EPOCHS_TUTORIAL = 1 if QUICK else 50
history_tutorial = fit(autoencoder, x_train, x_val, epochs=EPOCHS_TUTORIAL, batch_size=128)
test_tutorial = evaluate(autoencoder, x_test)
print(f"\ntest set: binary cross-entropy {test_tutorial['bce']:.4f} | MSE {test_tutorial['mse']:.5f} | PSNR {test_tutorial['psnr']:.1f} dB"
      f"   ({history_tutorial['seconds']:.0f}s)")

# %% [markdown]
# ### Visualise the results
# Original test digits (top) and their reconstructions (bottom).

# %%
decoded_imgs = reconstruct(autoencoder, x_test[:10]).cpu().numpy()

# Visualize the original and reconstructed images side by side
n = 10      # How many digits we will display
plt.figure(figsize=(20, 4))
for i in range(n):
    # Display original image
    ax = plt.subplot(2, n, i + 1)
    plt.imshow(x_test[i].cpu().numpy().reshape(28, 28), cmap="gray")
    ax.axis("off")
    plt.title("Original")

    # Display reconstructed image
    ax = plt.subplot(2, n, i + 1 + n)
    plt.imshow(decoded_imgs[i].reshape(28, 28), cmap="gray")
    ax.axis("off")
    plt.title("Reconstructed")

plt.savefig(OUT / "tutorial_reconstructions.png")
plt.show()

fig, ax = plt.subplots(figsize=(6.5, 3.4))
ep = np.arange(1, len(history_tutorial["loss"]) + 1)
ax.plot(ep, history_tutorial["loss"], label="training")
ax.plot(ep, history_tutorial["val_loss"], label="validation")
ax.set(xlabel="epoch", ylabel="binary cross-entropy", title="Tutorial autoencoder: reconstruction loss")
ax.legend(frameon=False)
fig.savefig(OUT / "tutorial_loss.png")
plt.show()

# %% [markdown]
# ## Part B — Task: improve the model with different architectures
#
# **What "better" has to mean.** An autoencoder is useful because of its bottleneck: it has to describe
# the image with fewer numbers than it has pixels. The tutorial model keeps 3 136 numbers per image, so
# its reconstruction error says little — with that much room an image can be passed through almost
# unchanged. The architectures are therefore compared **at the same compression: a latent vector of
# 32 numbers (24.5× fewer than the 784 pixels)**, with the same optimiser, batch size and number of epochs.
#
# | Model | Encoder → 32 numbers → decoder |
# |---|---|
# | Dense (single layer) | 784 → **32** → 784 — the simplest possible autoencoder |
# | Deep dense | 784 → 512 → 128 → **32** → 128 → 512 → 784 — "adding more layers" |
# | Convolutional | two stride-2 convolutions (32, 64 filters) → dense **32** → dense → two transposed convolutions — the architecture the tutorial text describes |
# | Deep convolutional + BatchNorm | five convolutions (32-32-64-64-128) with batch normalisation → dense **32** → mirrored decoder |
#
# Reference points: the tutorial model (3 136 numbers, no compression) and the trivial "model" that
# outputs the average training image for every input.

# %%
class DenseAE(nn.Module):
    def __init__(self, latent=32):
        super().__init__()
        self.encoder = nn.Sequential(nn.Flatten(), nn.Linear(784, latent), nn.ReLU())
        self.decoder = nn.Sequential(nn.Linear(latent, 784), nn.Sigmoid(), nn.Unflatten(1, (1, 28, 28)))

    def forward(self, x):
        return self.decoder(self.encoder(x))


class DeepDenseAE(nn.Module):
    def __init__(self, latent=32):
        super().__init__()
        self.encoder = nn.Sequential(nn.Flatten(), nn.Linear(784, 512), nn.ReLU(), nn.Linear(512, 128), nn.ReLU(),
                                     nn.Linear(128, latent))
        self.decoder = nn.Sequential(nn.Linear(latent, 128), nn.ReLU(), nn.Linear(128, 512), nn.ReLU(),
                                     nn.Linear(512, 784), nn.Sigmoid(), nn.Unflatten(1, (1, 28, 28)))

    def forward(self, x):
        return self.decoder(self.encoder(x))


class ConvAE(nn.Module):
    """Convolutional encoder, dense latent layer, transposed-convolution decoder."""

    def __init__(self, latent=32):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(1, 32, 3, stride=2, padding=1), nn.ReLU(),            # 28 -> 14
            nn.Conv2d(32, 64, 3, stride=2, padding=1), nn.ReLU(),           # 14 -> 7
            nn.Flatten(), nn.Linear(64 * 7 * 7, latent),
        )
        self.decoder = nn.Sequential(
            nn.Linear(latent, 64 * 7 * 7), nn.ReLU(), nn.Unflatten(1, (64, 7, 7)),
            nn.ConvTranspose2d(64, 32, 4, stride=2, padding=1), nn.ReLU(),  # 7 -> 14
            nn.ConvTranspose2d(32, 1, 4, stride=2, padding=1), nn.Sigmoid(),  # 14 -> 28
        )

    def forward(self, x):
        return self.decoder(self.encoder(x))


def conv_bn(cin, cout, stride=1):
    return [nn.Conv2d(cin, cout, 3, stride=stride, padding=1), nn.BatchNorm2d(cout), nn.ReLU()]


def deconv_bn(cin, cout):
    return [nn.ConvTranspose2d(cin, cout, 4, stride=2, padding=1), nn.BatchNorm2d(cout), nn.ReLU()]


class DeepConvAE(nn.Module):
    def __init__(self, latent=32):
        super().__init__()
        self.encoder = nn.Sequential(
            *conv_bn(1, 32), *conv_bn(32, 32, stride=2),                    # 28 -> 14
            *conv_bn(32, 64), *conv_bn(64, 64, stride=2),                   # 14 -> 7
            *conv_bn(64, 128),
            nn.Flatten(), nn.Linear(128 * 7 * 7, latent),
        )
        self.decoder = nn.Sequential(
            nn.Linear(latent, 128 * 7 * 7), nn.ReLU(), nn.Unflatten(1, (128, 7, 7)),
            *conv_bn(128, 64), *deconv_bn(64, 64),                          # 7 -> 14
            *conv_bn(64, 32), *deconv_bn(32, 32),                           # 14 -> 28
            nn.Conv2d(32, 1, 3, padding=1), nn.Sigmoid(),
        )

    def forward(self, x):
        return self.decoder(self.encoder(x))


ARCHITECTURES = {
    "Dense (single layer)": DenseAE,
    "Deep dense": DeepDenseAE,
    "Convolutional": ConvAE,
    "Deep convolutional + BatchNorm": DeepConvAE,
}
for name, cls in ARCHITECTURES.items():
    m = cls(32).to(device)
    z = m.encoder(x_test[:2])
    print(f"{name:32s} latent {tuple(z.shape[1:])} | {count(m):>9,} parameters | output {tuple(m(x_test[:2]).shape[1:])}")

# %%
EPOCHS = 1 if QUICK else 20
RESULTS, MODELS = {}, {}

mean_image = x_train.mean(0, keepdim=True).expand_as(x_test)
mse = F.mse_loss(mean_image, x_test).item()
RESULTS["Average training image (no model)"] = {"latent": 0, "params": 0, "seconds": 0.0, "history": None,
                                                "bce": F.binary_cross_entropy(mean_image, x_test).item(),
                                                "mse": mse, "psnr": 10 * np.log10(1 / mse)}


def run(name, model, latent, epochs=EPOCHS):
    seed_everything(0)
    model.to(device)
    print(f"=== {name}: latent {latent}, {count(model):,} parameters, {epochs} epochs ===")
    history = fit(model, x_train, x_val, epochs=epochs)
    RESULTS[name] = {"latent": latent, "params": count(model), "seconds": history.pop("seconds"), "history": history,
                     **evaluate(model, x_test)}
    MODELS[name] = model
    r = RESULTS[name]
    print(f"    test: binary cross-entropy {r['bce']:.4f} | MSE {r['mse']:.5f} | PSNR {r['psnr']:.1f} dB   ({r['seconds']:.0f}s)\n")


for name, cls in ARCHITECTURES.items():
    run(name, cls(32), latent=32)

# the tutorial model trained for the same number of epochs, as the no-compression reference
run("Tutorial model (3136 numbers, no compression)", TutorialAutoencoder(), latent=3136)

# %%
compared = list(ARCHITECTURES)
print(f"{'model':46s} {'latent':>6s} {'params':>10s} {'test BCE':>9s} {'test MSE':>9s} {'PSNR':>8s} {'time':>6s}")
for name, r in RESULTS.items():
    print(f"{name:46s} {r['latent']:6d} {r['params']:10,} {r['bce']:9.4f} {r['mse']:9.5f} {r['psnr']:6.1f} dB {r['seconds']:5.0f}s")

fig, axes = plt.subplots(1, 2, figsize=(12.5, 3.8))
for name in compared:
    h = RESULTS[name]["history"]
    axes[0].plot(np.arange(1, len(h["val_mse"]) + 1), h["val_mse"], label=name)
axes[0].set(xlabel="epoch", ylabel="mean squared error", yscale="log",
            title="Validation reconstruction error — all with a 32-number latent vector")
axes[0].xaxis.set_major_locator(plt.MaxNLocator(integer=True))
axes[0].legend(frameon=False, fontsize=8)
names = compared[::-1]
vals = [RESULTS[n]["mse"] for n in names]
bars = axes[1].barh(names, vals, color=PALETTE[0], height=0.6)
for b, v in zip(bars, vals):
    axes[1].text(v + max(vals) * 0.015, b.get_y() + b.get_height() / 2, f"{v:.4f}", va="center", fontsize=9, color="#333333")
axes[1].set(xlim=(0, max(vals) * 1.15), xlabel="test mean squared error (lower is better)", title="Test reconstruction error")
axes[1].grid(axis="y", visible=False)
fig.tight_layout()
fig.savefig(OUT / "architecture_comparison.png")
plt.show()

# %%
def image_rows(rows, path, title=None, n=10, tile=0.95, vmax=1.0):
    """Rows of images with a label above each row. Positions are set by hand (in inches)."""
    label_h, pad = 0.28, 0.05
    top = 0.42 if title else pad
    width, height = n * tile + 2 * pad, len(rows) * (tile + label_h) + top + pad
    fig = plt.figure(figsize=(width, height))
    if title:
        fig.text(pad / width, 1 - 0.2 / height, title, fontsize=10.5, va="center", color="#222222")
    for r, (name, imgs) in enumerate(rows):
        y_top = height - top - r * (tile + label_h)
        fig.text(pad / width, (y_top - 0.5 * label_h) / height, name, fontsize=8.5, va="center", color="#444444")
        for c in range(n):
            ax = fig.add_axes([(pad + c * tile) / width, (y_top - label_h - tile) / height,
                               (tile - 0.04) / width, (tile - 0.04) / height])
            ax.imshow(imgs[c, 0], cmap="gray", vmin=0, vmax=vmax)
            ax.axis("off")
    fig.savefig(path)
    plt.show()


def show_reconstructions(models, x, title, path, n=10):
    rows = [("Original", x[:n].cpu().numpy())]
    rows += [(name, reconstruct(m, x[:n]).cpu().numpy()) for name, m in models.items()]
    image_rows(rows, path, title, n)


show_reconstructions({n: MODELS[n] for n in compared}, x_test,
                     "Test digits reconstructed from 32 numbers", OUT / "architecture_reconstructions.png")

# %% [markdown]
# The differences are easier to see in the **error images** |original − reconstruction|, shown for the
# same ten digits. Brighter means a larger error; the grey scale ends at 0.5, so a pixel that is wrong
# by half the brightness range or more is white.

# %%
image_rows([(f"{name}  —  test MSE {RESULTS[name]['mse']:.4f}",
             (reconstruct(MODELS[name], x_test[:10]) - x_test[:10]).abs().cpu().numpy()) for name in compared],
           OUT / "architecture_errors.png", "Error images |original − reconstruction| (white = 0.5 or more)", vmax=0.5)

# %% [markdown]
# ## Part C — how much can be compressed: the size of the latent space
#
# The convolutional autoencoder of Part B is trained again with latent vectors of 2, 4, 8, 16, 32 and
# 64 numbers (everything else unchanged) to see how the reconstruction error depends on the size of the
# bottleneck.

# %%
LATENTS = [2, 4, 8, 16, 32, 64]
SWEEP = {}
for d in LATENTS:
    if d == 32:
        SWEEP[d] = RESULTS["Convolutional"], MODELS["Convolutional"]
        continue
    seed_everything(0)
    m = ConvAE(d).to(device)
    h = fit(m, x_train, x_val, epochs=EPOCHS, verbose=False)
    SWEEP[d] = {**evaluate(m, x_test), "seconds": h["seconds"]}, m
    print(f"latent {d:3d}: test MSE {SWEEP[d][0]['mse']:.5f} | PSNR {SWEEP[d][0]['psnr']:.1f} dB   ({h['seconds']:.0f}s)")
print(f"latent  32: test MSE {SWEEP[32][0]['mse']:.5f} | PSNR {SWEEP[32][0]['psnr']:.1f} dB   (from Part B)")

fig, ax = plt.subplots(figsize=(6.5, 3.6))
ax.plot(LATENTS, [SWEEP[d][0]["mse"] for d in LATENTS], marker="o", markersize=6)
for d in LATENTS:
    ax.annotate(f"{SWEEP[d][0]['mse']:.4f}", (d, SWEEP[d][0]["mse"]), textcoords="offset points", xytext=(6, 6), fontsize=8, color="#444444")
ax.set_xscale("log", base=2)
ax.set_xticks(LATENTS, [str(d) for d in LATENTS])
ax.set(xlabel="size of the latent vector (numbers per image)", ylabel="test mean squared error",
       title="Convolutional autoencoder: error vs. bottleneck size", ylim=(0, None))
fig.savefig(OUT / "latent_size_curve.png")
plt.show()

show_reconstructions({f"latent {d}": SWEEP[d][1] for d in LATENTS}, x_test,
                     "The same test digits reconstructed from 2 … 64 numbers", OUT / "latent_size_reconstructions.png")

# %% [markdown]
# ## Part D — Summary

# %%
print(f"{'model':46s} {'latent':>6s} {'compression':>11s} {'test MSE':>9s} {'PSNR':>8s}")
for name, r in RESULTS.items():
    comp = f"{784 / r['latent']:.1f}x" if 0 < r["latent"] < 784 else ("none" if r["latent"] else "-")
    print(f"{name:46s} {r['latent']:6d} {comp:>11s} {r['mse']:9.5f} {r['psnr']:6.1f} dB")
print(f"\nTutorial model after {EPOCHS_TUTORIAL} epochs (Part A): test MSE {test_tutorial['mse']:.5f}, PSNR {test_tutorial['psnr']:.1f} dB")

if not QUICK:
    summary = {"tutorial_50_epochs": {**test_tutorial, "history": history_tutorial},
               "architectures": RESULTS,
               "latent_sweep": {str(d): SWEEP[d][0] if d != 32 else {k: RESULTS["Convolutional"][k] for k in ("bce", "mse", "psnr")}
                                for d in LATENTS}}
    (OUT / "results.json").write_text(json.dumps(summary, indent=1))

# %% [markdown]
# ## Conclusions
#
# **The tutorial (Part A).** The convolutional autoencoder (74,497 parameters), trained for 50 epochs,
# reconstructs the test digits almost perfectly: MSE 0.00095, PSNR 30.2 dB; originals and
# reconstructions cannot be told apart by eye. But its encoded representation is a 7×7×64 map —
# **3 136 numbers for a 784-pixel image**. The network never has to compress anything, so the low
# error is easy to reach and says little about what it has learned.
#
# **Task — improving the model with different architectures.** All compared at the same compression
# (32 numbers per image), 20 epochs, test set:
#
# | Model | Latent size (compression) | Parameters | Test MSE | PSNR |
# |---|---|---|---|---|
# | Average training image (no model) | — | 0 | 0.0675 | 11.7 dB |
# | Dense (single layer) | 32 (24.5×) | 50,992 | 0.0125 | 19.0 dB |
# | Deep dense | 32 (24.5×) | 944,176 | 0.0057 | 22.4 dB |
# | Convolutional | 32 (24.5×) | 256,001 | 0.0037 | 24.3 dB |
# | Deep convolutional + BatchNorm | 32 (24.5×) | 722,145 | **0.0025** | 26.0 dB |
# | Tutorial model, 20 epochs | 3 136 (none) | 74,497 | 0.0012 | 29.2 dB |
#
# * **More layers help.** Going from one dense layer to the deep dense network cuts the error by
#   54 % (0.0125 → 0.0057).
# * **Convolutions help more, with fewer parameters.** The convolutional autoencoder has
#   36 % less error than the deep dense one (0.0037) with about a quarter of its
#   parameters (256 k against 944 k): filters that are reused across the image suit strokes
#   better than one weight per pixel.
# * **The deeper convolutional network with batch normalisation is the best compressing model**
#   (0.0025, 26.0 dB): 5.0 times less error than the single dense layer and 27 times less
#   than outputting the average digit. In the error images its remaining mistakes are thin, faint
#   outlines of the strokes; the single dense layer has bright errors along whole strokes.
# * **The tutorial model still has the lowest error** (0.0012 after the same 20 epochs), but it is not
#   comparable: it keeps 98 times as many numbers per image. Whether the reconstruction quality can be
#   "improved" therefore depends on what is held fixed. Without a bottleneck the tutorial model is
#   already close to perfect and only longer training moves it (0.00121 after 20 epochs,
#   0.00095 after 50). With a real bottleneck the architecture matters a great deal.
#
# **The size of the latent space (Part C)**, convolutional autoencoder:
#
# | Latent size | 2 | 4 | 8 | 16 | 32 | 64 |
# |---|---|---|---|---|---|---|
# | Test MSE | 0.0430 | 0.0297 | 0.0164 | 0.0076 | 0.0037 | 0.0018 |
#
# * The error falls steadily with the size of the bottleneck; from 8 numbers upwards every doubling
#   roughly halves it (2.2×, 2.1×, 2.1×), with no sign of levelling off at 64.
# * Even two numbers per image are better than the average digit (0.043 against 0.067), but the
#   reconstructions are blurry prototypes of a digit class, sometimes of the wrong class (both 4s of
#   the example row come out as 9s); from 16 numbers upwards the individual handwriting is recognisable.
#
# **Limits of these numbers.** Every model was trained once, with one seed, for 20 epochs; the
# validation curves were still falling slowly, so longer training would lower all errors a little and
# might change the gaps between the models. The architectures differ in their number of parameters,
# and no attempt was made to equalise it. MSE and PSNR measure pixel differences, not whether the
# digit is still readable. Repeating the run changes the results in the third significant digit
# (GPU training is not bit-reproducible).
