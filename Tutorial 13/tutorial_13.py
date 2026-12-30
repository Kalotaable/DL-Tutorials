# %% [markdown]
# # Tutorial 13 — Denoising Autoencoders (PyTorch)
#
# **Objectives:** understand the architecture of a denoising autoencoder, implement it and visualise
# the results.
#
# The tutorial code is Keras; it is ported to PyTorch here, like the previous tutorials.
#
# | Part | Content |
# |---|---|
# | A | The tutorial: MNIST, added noise, the convolutional denoising autoencoder, results |
# | B | Task 1: implement the deep autoencoder |
# | C | Task 2: implement the variational autoencoder (VAE) |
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
# MNIST, pixel values scaled to [0, 1], with a channel dimension (`(N, 1, 28, 28)` in PyTorch).
# As in Tutorial 12, 5 000 training images are set aside for validation so that the 10 000 test images
# are used only for the final numbers (the tutorial passes the test set as `validation_data`).

# %%
def load_idx(name, offset):
    with gzip.open(DATA / "mnist" / name, "rb") as f:
        return np.frombuffer(f.read(), dtype=np.uint8, offset=offset)


# Load the MNIST dataset
x_train = load_idx("train-images-idx3-ubyte.gz", 16).reshape(-1, 28, 28)
x_test = load_idx("t10k-images-idx3-ubyte.gz", 16).reshape(-1, 28, 28)
y_test = load_idx("t10k-labels-idx1-ubyte.gz", 8).astype(np.int64)

# Normalize the images to be between 0 and 1
x_train = x_train.astype("float32") / 255.
x_test = x_test.astype("float32") / 255.

# Reshape the data to include the channel dimension (for grayscale images, channel = 1)
x_train = np.reshape(x_train, (x_train.shape[0], 1, 28, 28))
x_test = np.reshape(x_test, (x_test.shape[0], 1, 28, 28))

seed_everything(0)
perm = np.random.permutation(len(x_train))
x_val, x_train = x_train[perm[:5000]], x_train[perm[5000:]]
if QUICK:
    x_train, x_val = x_train[:6000], x_val[:1000]
print("train", x_train.shape, "| validation", x_val.shape, "| test", x_test.shape)

# %% [markdown]
# ### Add noise to the images
# Gaussian noise with standard deviation `noise_factor = 0.5` is added to every pixel and the result is
# clipped back to [0, 1]. This is strong noise, although the digits can still be made out.

# %%
# Function to add random noise
def add_noise(images, noise_factor=0.5):
    noisy_images = images + noise_factor * np.random.normal(loc=0.0, scale=1.0, size=images.shape)
    noisy_images = np.clip(noisy_images, 0., 1.)       # Keep values between 0 and 1
    return noisy_images.astype("float32")


# Add noise to training and test images
x_train_noisy = add_noise(x_train)
x_val_noisy = add_noise(x_val)
x_test_noisy = add_noise(x_test)

to_gpu = lambda a: torch.from_numpy(a).to(device)
x_train, x_val, x_test = to_gpu(x_train), to_gpu(x_val), to_gpu(x_test)
x_train_noisy, x_val_noisy, x_test_noisy = to_gpu(x_train_noisy), to_gpu(x_val_noisy), to_gpu(x_test_noisy)

fig, axes = plt.subplots(2, 10, figsize=(12, 2.7))
for i in range(10):
    axes[0, i].imshow(x_test[i, 0].cpu(), cmap="gray")
    axes[1, i].imshow(x_test_noisy[i, 0].cpu(), cmap="gray")
    axes[0, i].axis("off")
    axes[1, i].axis("off")
axes[0, 0].set_title("clean test images", fontsize=9, loc="left")
axes[1, 0].set_title("with noise (noise_factor = 0.5)", fontsize=9, loc="left")
fig.tight_layout()
plt.show()

# %% [markdown]
# ### Build the denoising autoencoder
# The same convolutional network as in Tutorial 12. What makes it a *denoising* autoencoder is not the
# architecture but the training data: the **input is the noisy image and the target is the clean one**.

# %%
class ConvDenoiser(nn.Module):
    def __init__(self):
        super().__init__()
        # Convolutional layers for encoding
        self.encoder = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1), nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(),
            nn.MaxPool2d(2),
        )
        # Define the decoder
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
autoencoder = ConvDenoiser().to(device)
print(autoencoder)
print(f"\nparameters: {count(autoencoder):,}")

# %% [markdown]
# ### Train the autoencoder
# `compile(optimizer='adam', loss='binary_crossentropy')` and
# `fit(x_train_noisy, x_train, epochs=10, batch_size=128, shuffle=True)`.

# %%
@torch.no_grad()
def predict(model, x, batch_size=1000):
    model.eval()
    return torch.cat([model(x[i:i + batch_size]) for i in range(0, len(x), batch_size)])


def quality(output, target):
    """Binary cross-entropy, mean squared error and PSNR of `output` against the clean `target`."""
    mse = F.mse_loss(output, target).item()
    return {"bce": F.binary_cross_entropy(output.clamp(0, 1), target).item(), "mse": mse,
            "psnr": 10 * np.log10(1 / mse) if mse > 0 else float("inf")}


def fit(model, x_in, x_target, val_in, val_target, epochs, batch_size=128, lr=1e-3, verbose=True):
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    history = {"loss": [], "val_loss": []}
    t0 = time.time()
    for epoch in range(1, epochs + 1):
        model.train()
        order = torch.randperm(len(x_in), device=x_in.device)          # shuffle=True
        total = 0.0
        for i in range(0, len(order), batch_size):
            idx = order[i:i + batch_size]
            loss = F.binary_cross_entropy(model(x_in[idx]), x_target[idx])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total += loss.item() * len(idx)
        history["loss"].append(total / len(x_in))
        history["val_loss"].append(quality(predict(model, val_in), val_target)["bce"])
        if verbose and (epoch == 1 or epoch % max(1, epochs // 10) == 0):
            print(f"Epoch {epoch:2d}/{epochs} - loss: {history['loss'][-1]:.4f} - val_loss: {history['val_loss'][-1]:.4f}")
    history["seconds"] = time.time() - t0
    return history


# Train the autoencoder
seed_everything(0)
autoencoder = ConvDenoiser().to(device)
history_conv = fit(autoencoder, x_train_noisy, x_train, x_val_noisy, x_val, epochs=1 if QUICK else 10, batch_size=128)

# %% [markdown]
# ### Visualise the results
# The tutorial shows the noisy inputs and the reconstructions; the clean originals are added as a
# third row so that the result can be judged.

# %%
# Reconstruct noisy images
decoded_imgs = predict(autoencoder, x_test_noisy)

# Plot some of the noisy and reconstructed images
n = 10      # Number of images to display
plt.figure(figsize=(20, 6))
for i in range(n):
    # Display noisy images
    ax = plt.subplot(3, n, i + 1)
    plt.imshow(x_test_noisy[i].cpu().numpy().reshape(28, 28), cmap="gray")
    ax.get_xaxis().set_visible(False)
    ax.get_yaxis().set_visible(False)
    if i == 0:
        ax.set_title("Noisy input", loc="left")

    # Display reconstructed images
    ax = plt.subplot(3, n, i + 1 + n)
    plt.imshow(decoded_imgs[i].cpu().numpy().reshape(28, 28), cmap="gray")
    ax.get_xaxis().set_visible(False)
    ax.get_yaxis().set_visible(False)
    if i == 0:
        ax.set_title("Reconstructed (denoised)", loc="left")

    # Display the clean originals
    ax = plt.subplot(3, n, i + 1 + 2 * n)
    plt.imshow(x_test[i].cpu().numpy().reshape(28, 28), cmap="gray")
    ax.get_xaxis().set_visible(False)
    ax.get_yaxis().set_visible(False)
    if i == 0:
        ax.set_title("Clean original", loc="left")

plt.savefig(OUT / "tutorial_denoising.png")
plt.show()

# %% [markdown]
# **How much noise is removed?** The error against the clean test images is measured for the noisy
# input itself (doing nothing), for a simple 3×3 mean filter (the classical way to reduce noise) and
# for the autoencoder.

# %%
DENOISE = {
    "Noisy input (no denoising)": quality(x_test_noisy, x_test),
    "3×3 mean filter": quality(F.avg_pool2d(x_test_noisy, 3, stride=1, padding=1), x_test),
    "Convolutional denoising autoencoder (tutorial)": quality(decoded_imgs, x_test),
}
for name, q in DENOISE.items():
    print(f"{name:48s} MSE {q['mse']:.5f} | PSNR {q['psnr']:5.1f} dB")

# %% [markdown]
# **Other noise levels.** The autoencoder was trained only with `noise_factor = 0.5`. The same trained
# model is now given test images with less and with more noise.

# %%
levels = [0.0, 0.25, 0.5, 0.75, 1.0]
seed_everything(1)
ROBUST = {}
for nf in levels:
    noisy = to_gpu(add_noise(x_test.cpu().numpy(), nf))
    ROBUST[nf] = {"input": quality(noisy, x_test)["mse"], "output": quality(predict(autoencoder, noisy), x_test)["mse"]}
    print(f"noise_factor {nf:4.2f}: MSE of the input {ROBUST[nf]['input']:.5f} -> after the autoencoder {ROBUST[nf]['output']:.5f}")

fig, ax = plt.subplots(figsize=(6.3, 3.5))
ax.plot(levels, [ROBUST[nf]["input"] for nf in levels], marker="o", markersize=6, label="noisy input")
ax.plot(levels, [ROBUST[nf]["output"] for nf in levels], marker="o", markersize=6, label="after the autoencoder")
ax.axvline(0.5, color="#999999", linewidth=1, linestyle=":")
ax.text(0.51, ax.get_ylim()[1] * 0.93, "trained at 0.5", fontsize=8, color="#666666")
ax.set(xlabel="noise_factor of the test images", ylabel="mean squared error against the clean image",
       title="Tutorial model at noise levels it was not trained on", ylim=(0, None))
ax.legend(frameon=False, loc="upper left")
fig.savefig(OUT / "noise_levels.png")
plt.show()

# %% [markdown]
# ## Part B — Task 1: implement the deep autoencoder
#
# A **deep autoencoder** stacks several fully connected layers on each side of a small bottleneck.
# The encoder narrows step by step, 784 → 512 → 256 → 128 → 64 → **32**, and the decoder mirrors it,
# so the whole image has to be described by 32 numbers (the convolutional model above keeps
# 7×7×64 = 3 136). It is trained in two ways:
#
# * as a plain autoencoder (clean → clean), compared with a **shallow** autoencoder 784 → 32 → 784 to
#   see what the extra layers buy;
# * as a denoising autoencoder (noisy → clean), compared with the convolutional model of Part A.
#
# **Weight initialisation.** A 10-layer ReLU network is sensitive to how its weights are initialised.
# PyTorch's default for `nn.Linear` draws weights from a narrower range than is ideal for ReLU, and the
# signal shrinks a little at every layer. The class therefore uses **He initialisation**
# (`kaiming_normal_`, designed for ReLU) by default; the plain autoencoder is also trained once with
# PyTorch's default so the difference can be seen.

# %%
class DeepAutoencoder(nn.Module):
    def __init__(self, sizes=(784, 512, 256, 128, 64, 32), init="he"):
        super().__init__()
        enc, dec = [nn.Flatten()], []
        for a, b in zip(sizes[:-1], sizes[1:]):
            enc += [nn.Linear(a, b), nn.ReLU()]
        enc.pop()                                               # no activation on the code itself
        rev = sizes[::-1]
        for a, b in zip(rev[:-1], rev[1:]):
            dec += [nn.Linear(a, b), nn.ReLU()]
        dec[-1] = nn.Sigmoid()                                  # pixel values in [0, 1]
        self.encoder = nn.Sequential(*enc)
        self.decoder = nn.Sequential(*dec, nn.Unflatten(1, (1, 28, 28)))
        if init == "he":                                        # otherwise: PyTorch's default initialisation
            for layer in self.modules():
                if isinstance(layer, nn.Linear):
                    nn.init.kaiming_normal_(layer.weight, nonlinearity="relu")
                    nn.init.zeros_(layer.bias)

    def forward(self, x):
        return self.decoder(self.encoder(x))


deep = DeepAutoencoder().to(device)
print(deep)
print(f"\nparameters: {count(deep):,} | code: {tuple(deep.encoder(x_test[:1]).shape)}")

# %%
EPOCHS = 1 if QUICK else 20
PLAIN, HIST = {}, {}

DEEP = (784, 512, 256, 128, 64, 32)
for name, sizes, init in [("Shallow autoencoder (784-32-784)", (784, 32), "he"),
                          ("Deep autoencoder, PyTorch default initialisation", DEEP, "default"),
                          ("Deep autoencoder, He initialisation", DEEP, "he")]:
    seed_everything(0)
    m = DeepAutoencoder(sizes, init=init).to(device)
    print(f"=== {name}: clean -> clean, {count(m):,} parameters, {EPOCHS} epochs ===")
    HIST[name] = fit(m, x_train, x_train, x_val, x_val, epochs=EPOCHS)
    PLAIN[name] = {**quality(predict(m, x_test), x_test), "params": count(m), "model": m}
    print(f"    test: MSE {PLAIN[name]['mse']:.5f} | PSNR {PLAIN[name]['psnr']:.1f} dB   ({HIST[name]['seconds']:.0f}s)\n")

seed_everything(0)
deep_denoiser = DeepAutoencoder().to(device)
print(f"=== Deep autoencoder trained as a denoiser: noisy -> clean, {EPOCHS} epochs ===")
HIST["deep denoiser"] = fit(deep_denoiser, x_train_noisy, x_train, x_val_noisy, x_val, epochs=EPOCHS)
DENOISE["Deep denoising autoencoder (32-number code)"] = quality(predict(deep_denoiser, x_test_noisy), x_test)
print()
for name, q in DENOISE.items():
    print(f"{name:48s} MSE {q['mse']:.5f} | PSNR {q['psnr']:5.1f} dB")

# %%
def image_rows(rows, path, title=None, n=10, tile=0.95):
    """Rows of images with a label above each row. Positions are set by hand (in inches)."""
    label_h, pad = 0.28, 0.05
    top = 0.42 if title else pad
    width, height = n * tile + 2 * pad, len(rows) * (tile + label_h) + top + pad
    fig = plt.figure(figsize=(width, height))
    if title:
        fig.text(pad / width, 1 - 0.2 / height, title, fontsize=10.5, va="center", color="#222222")
    for r, (name, imgs) in enumerate(rows):
        imgs = imgs[:n].detach().cpu().numpy()
        y_top = height - top - r * (tile + label_h)
        fig.text(pad / width, (y_top - 0.5 * label_h) / height, name, fontsize=8.5, va="center", color="#444444")
        for c in range(n):
            ax = fig.add_axes([(pad + c * tile) / width, (y_top - label_h - tile) / height,
                               (tile - 0.04) / width, (tile - 0.04) / height])
            ax.imshow(imgs[c, 0], cmap="gray", vmin=0, vmax=1)
            ax.axis("off")
    fig.savefig(path)
    plt.show()


image_rows([("Original", x_test)] + [(f"{n}  —  test MSE {r['mse']:.4f}", predict(r["model"], x_test[:10])) for n, r in PLAIN.items()],
           OUT / "deep_autoencoder_reconstructions.png", "Reconstruction from a 32-number code")
image_rows([("Noisy input", x_test_noisy),
            ("Convolutional denoising autoencoder (tutorial)", decoded_imgs),
            ("Deep denoising autoencoder", predict(deep_denoiser, x_test_noisy[:10])),
            ("Clean original", x_test)],
           OUT / "deep_autoencoder_denoising.png", "Denoising: convolutional vs deep (fully connected) autoencoder")

fig, ax = plt.subplots(figsize=(6.5, 3.4))
for name in PLAIN:
    ax.plot(np.arange(1, EPOCHS + 1), HIST[name]["val_loss"], label=name)
ax.set(xlabel="epoch", ylabel="validation binary cross-entropy", title="Shallow vs deep autoencoder (clean → clean)")
ax.xaxis.set_major_locator(plt.MaxNLocator(integer=True))
ax.legend(frameon=False, fontsize=8)
fig.savefig(OUT / "deep_vs_shallow_loss.png")
plt.show()

# %% [markdown]
# ## Part C — Task 2: implement the variational autoencoder (VAE)
#
# An ordinary autoencoder maps an image to one point in the latent space. Nothing forces these points to
# be arranged in any regular way, so decoding a *random* point usually gives nonsense. A **variational
# autoencoder** changes two things:
#
# 1. The encoder outputs a **distribution** for each image — a mean $\mu$ and a log-variance
#    $\log\sigma^2$ per latent dimension — and the decoder receives a **sample**
#    $z = \mu + \sigma \cdot \varepsilon$ with $\varepsilon \sim \mathcal{N}(0, 1)$. Writing the sample
#    this way (the *reparameterisation trick*) keeps it differentiable with respect to $\mu$ and $\sigma$.
# 2. The loss has two terms:
#    $\mathcal{L} = \underbrace{\text{BCE}(x, \hat{x})}_{\text{reconstruction}} +
#    \underbrace{-\tfrac{1}{2}\sum_j \left(1 + \log\sigma_j^2 - \mu_j^2 - \sigma_j^2\right)}_{\text{KL divergence to } \mathcal{N}(0, I)}$.
#    The KL term pulls every encoded distribution towards the standard normal, which packs the codes
#    of all images into one continuous region around the origin.
#
# After training, new images can be **generated** by decoding $z \sim \mathcal{N}(0, I)$.
#
# Two VAEs are trained: one with a 2-dimensional latent space (so it can be plotted) and one with 16
# dimensions (better images).

# %%
class VAE(nn.Module):
    def __init__(self, latent=2, hidden=(400, 200)):
        super().__init__()
        self.latent = latent
        self.encoder = nn.Sequential(nn.Flatten(), nn.Linear(784, hidden[0]), nn.ReLU(),
                                     nn.Linear(hidden[0], hidden[1]), nn.ReLU())
        self.fc_mu = nn.Linear(hidden[1], latent)              # mean of q(z | x)
        self.fc_logvar = nn.Linear(hidden[1], latent)          # log-variance of q(z | x)
        self.decoder = nn.Sequential(nn.Linear(latent, hidden[1]), nn.ReLU(),
                                     nn.Linear(hidden[1], hidden[0]), nn.ReLU(),
                                     nn.Linear(hidden[0], 784), nn.Sigmoid(), nn.Unflatten(1, (1, 28, 28)))

    def encode(self, x):
        h = self.encoder(x)
        return self.fc_mu(h), self.fc_logvar(h)

    def reparameterize(self, mu, logvar):
        eps = torch.randn_like(mu)                             # epsilon ~ N(0, 1)
        return mu + torch.exp(0.5 * logvar) * eps              # z = mu + sigma * epsilon

    def forward(self, x):
        mu, logvar = self.encode(x)
        z = self.reparameterize(mu, logvar) if self.training else mu
        return self.decoder(z), mu, logvar


def vae_loss(x_hat, x, mu, logvar):
    """Reconstruction term and KL term, both summed over the image / latent dimensions and averaged over the batch."""
    recon = F.binary_cross_entropy(x_hat, x, reduction="sum") / len(x)
    kl = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp()) / len(x)
    return recon, kl


@torch.no_grad()
def evaluate_vae(model, x, batch_size=1000):
    model.eval()
    recon = kl = mse = 0.0
    for i in range(0, len(x), batch_size):
        xb = x[i:i + batch_size]
        x_hat, mu, logvar = model(xb)
        r, k = vae_loss(x_hat, xb, mu, logvar)
        recon, kl, mse = recon + r.item() * len(xb), kl + k.item() * len(xb), mse + F.mse_loss(x_hat, xb).item() * len(xb)
    return {"recon": recon / len(x), "kl": kl / len(x), "loss": (recon + kl) / len(x), "mse": mse / len(x)}


def fit_vae(model, x, x_val, epochs, batch_size=128, lr=1e-3):
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    history = {"recon": [], "kl": [], "val_recon": [], "val_kl": []}
    t0 = time.time()
    for epoch in range(1, epochs + 1):
        model.train()
        order = torch.randperm(len(x), device=x.device)
        recon_sum = kl_sum = 0.0
        for i in range(0, len(order), batch_size):
            xb = x[order[i:i + batch_size]]
            x_hat, mu, logvar = model(xb)
            recon, kl = vae_loss(x_hat, xb, mu, logvar)
            optimizer.zero_grad()
            (recon + kl).backward()
            optimizer.step()
            recon_sum, kl_sum = recon_sum + recon.item() * len(xb), kl_sum + kl.item() * len(xb)
        val = evaluate_vae(model, x_val)
        history["recon"].append(recon_sum / len(x))
        history["kl"].append(kl_sum / len(x))
        history["val_recon"].append(val["recon"])
        history["val_kl"].append(val["kl"])
        if epoch == 1 or epoch % max(1, epochs // 10) == 0:
            print(f"Epoch {epoch:2d}/{epochs} - loss: {history['recon'][-1] + history['kl'][-1]:7.2f} "
                  f"(reconstruction {history['recon'][-1]:7.2f} + KL {history['kl'][-1]:5.2f}) - val_loss: {val['loss']:7.2f}")
    history["seconds"] = time.time() - t0
    return history


VAE_EPOCHS = 1 if QUICK else 30
VAES, VAE_HIST, VAE_TEST = {}, {}, {}
for latent in (2, 16):
    seed_everything(0)
    VAES[latent] = VAE(latent).to(device)
    print(f"=== VAE with a {latent}-dimensional latent space: {count(VAES[latent]):,} parameters, {VAE_EPOCHS} epochs ===")
    VAE_HIST[latent] = fit_vae(VAES[latent], x_train, x_val, VAE_EPOCHS)
    VAE_TEST[latent] = evaluate_vae(VAES[latent], x_test)
    t = VAE_TEST[latent]
    print(f"    test: loss {t['loss']:.2f} = reconstruction {t['recon']:.2f} + KL {t['kl']:.2f} | MSE {t['mse']:.5f}"
          f"   ({VAE_HIST[latent]['seconds']:.0f}s)\n")

# %%
fig, axes = plt.subplots(1, 2, figsize=(11, 3.5), sharex=True)
ep = np.arange(1, VAE_EPOCHS + 1)
for k, latent in enumerate((2, 16)):
    axes[0].plot(ep, VAE_HIST[latent]["val_recon"], color=PALETTE[k], label=f"latent {latent}")
    axes[1].plot(ep, VAE_HIST[latent]["val_kl"], color=PALETTE[k], label=f"latent {latent}")
axes[0].set(xlabel="epoch", ylabel="nats per image", title="Reconstruction term (validation)")
axes[1].set(xlabel="epoch", ylabel="nats per image", title="KL term (validation)", ylim=(0, None))
axes[0].legend(frameon=False)
axes[0].xaxis.set_major_locator(plt.MaxNLocator(integer=True))
fig.tight_layout()
fig.savefig(OUT / "vae_loss_terms.png")
plt.show()

image_rows([("Original", x_test),
            (f"VAE, 2 latent dimensions  —  test MSE {VAE_TEST[2]['mse']:.4f}", VAES[2].eval()(x_test[:10])[0]),
            (f"VAE, 16 latent dimensions  —  test MSE {VAE_TEST[16]['mse']:.4f}", VAES[16].eval()(x_test[:10])[0])],
           OUT / "vae_reconstructions.png", "VAE reconstructions of test digits (decoded from the mean μ)")

# %% [markdown]
# ### The latent space of the 2-dimensional VAE
# Left: where the test digits are encoded (their means μ), one panel per digit — the digit is blue, all
# other test images grey. Right: the decoder's output for a regular grid of latent points; each small
# image is *generated* from two numbers.

# %%
with torch.no_grad():
    mu_test = VAES[2].eval().encode(x_test)[0].cpu().numpy()

fig, axes = plt.subplots(2, 5, figsize=(12.5, 5.3), sharex=True, sharey=True)
lim = np.abs(mu_test).max() * 1.05
rng = np.random.default_rng(0)
background = rng.choice(len(mu_test), size=min(3000, len(mu_test)), replace=False)
for d, ax in enumerate(axes.flat):
    ax.scatter(mu_test[background, 0], mu_test[background, 1], s=3, color="#d5d5d5", linewidths=0)
    sel = y_test == d
    ax.scatter(mu_test[sel, 0], mu_test[sel, 1], s=4, color=PALETTE[0], linewidths=0)
    ax.set_title(f"digit {d}", fontsize=9, loc="left")
    ax.set(xlim=(-lim, lim), ylim=(-lim, lim))
    ax.set_aspect("equal")
fig.supxlabel("latent dimension 1", fontsize=9, color="#444444")
fig.supylabel("latent dimension 2", fontsize=9, color="#444444")
fig.tight_layout()
fig.savefig(OUT / "vae_latent_space.png")
plt.show()

grid_n = 20
q = torch.distributions.Normal(0.0, 1.0).icdf(torch.linspace(0.03, 0.97, grid_n))      # evenly spaced in probability
zz = torch.stack(torch.meshgrid(q, q.flip(0), indexing="xy"), dim=-1).reshape(-1, 2).to(device)
with torch.no_grad():
    generated = VAES[2].decoder(zz).cpu().numpy().reshape(grid_n, grid_n, 28, 28)
canvas = generated.transpose(0, 2, 1, 3).reshape(grid_n * 28, grid_n * 28)
fig, ax = plt.subplots(figsize=(7, 7))
ax.imshow(canvas, cmap="gray", extent=(float(q[0]), float(q[-1]), float(q[0]), float(q[-1])))
ax.grid(False)
ax.set(xlabel="latent dimension 1", ylabel="latent dimension 2", title="Digits generated by the decoder over the 2-D latent space")
fig.savefig(OUT / "vae_manifold.png")
plt.show()

# %% [markdown]
# ### Generating new digits: VAE vs ordinary autoencoder
# Random latent vectors are decoded by the 16-dimensional VAE ($z \sim \mathcal{N}(0, I)$) and, for
# comparison, by an ordinary deep autoencoder with a 16-number code, whose random codes are drawn from
# a normal distribution with the mean and standard deviation its own codes have on the training set.
# The last row moves in a straight line through the VAE's latent space from one test digit to another.

# %%
seed_everything(0)
plain16 = DeepAutoencoder((784, 400, 200, 16)).to(device)
print("=== Ordinary deep autoencoder with a 16-number code (for comparison) ===")
fit(plain16, x_train, x_train, x_val, x_val, epochs=EPOCHS)
plain16_test = quality(predict(plain16, x_test), x_test)

seed_everything(3)
with torch.no_grad():
    codes = torch.cat([plain16.encoder(x_train[i:i + 5000]) for i in range(0, len(x_train), 5000)])
    z_plain = codes.mean(0) + codes.std(0) * torch.randn(10, 16, device=device)
    z_vae = torch.randn(10, 16, device=device)
    samples_plain = plain16.decoder(z_plain)
    samples_vae = VAES[16].decoder(z_vae)
    a, b = VAES[16].encode(x_test[[1, 0]])[0]                       # the test digits "2" and "7"
    steps = torch.linspace(0, 1, 10, device=device)[:, None]
    walk = VAES[16].decoder((1 - steps) * a + steps * b)

image_rows([("Ordinary autoencoder: decoded random codes", samples_plain),
            ("VAE: decoded z ~ N(0, I)", samples_vae),
            ("VAE: straight line in latent space between two test digits", walk)],
           OUT / "vae_generation.png", "Generating images from the latent space (16 dimensions)")
print(f"reconstruction MSE on the test set: ordinary autoencoder {plain16_test['mse']:.5f} | VAE {VAE_TEST[16]['mse']:.5f}")

# %% [markdown]
# ## Part D — Summary

# %%
print("Denoising (test images with noise_factor 0.5, error against the clean image)")
for name, q in DENOISE.items():
    print(f"  {name:48s} MSE {q['mse']:.5f} | PSNR {q['psnr']:5.1f} dB")
print("\nReconstruction of clean test images")
for name, r in PLAIN.items():
    print(f"  {name:48s} MSE {r['mse']:.5f} | PSNR {r['psnr']:5.1f} dB | {r['params']:,} parameters")
print(f"  {'Ordinary deep autoencoder, 16-number code':48s} MSE {plain16_test['mse']:.5f} | PSNR {plain16_test['psnr']:5.1f} dB")
for latent, t in VAE_TEST.items():
    print(f"  {f'VAE, {latent} latent dimensions':48s} MSE {t['mse']:.5f} | PSNR {10 * np.log10(1 / t['mse']):5.1f} dB | "
          f"loss {t['loss']:.2f} = reconstruction {t['recon']:.2f} + KL {t['kl']:.2f}")

if not QUICK:
    summary = {"denoising": DENOISE, "noise_levels": {str(k): v for k, v in ROBUST.items()},
               "plain": {n: {k: v for k, v in r.items() if k != "model"} for n, r in PLAIN.items()},
               "plain16": plain16_test, "vae": {str(k): v for k, v in VAE_TEST.items()},
               "history": {"conv_denoiser": history_conv, **HIST, **{f"vae{k}": v for k, v in VAE_HIST.items()}}}
    (OUT / "results.json").write_text(json.dumps(summary, indent=1))

# %% [markdown]
# ## Conclusions
#
# **The tutorial (Part A).** The convolutional autoencoder, trained for 10 epochs to turn noisy digits
# (`noise_factor = 0.5`) back into clean ones, removes most of the noise:
#
# | Test images, error against the clean image | MSE | PSNR |
# |---|---|---|
# | Noisy input (doing nothing) | 0.1157 | 9.4 dB |
# | 3×3 mean filter | 0.0552 | 12.6 dB |
# | Convolutional denoising autoencoder (tutorial) | **0.0110** | **19.6 dB** |
# | Deep denoising autoencoder, 32-number code (Task 1) | 0.0178 | 17.5 dB |
#
# * The autoencoder's error is 10.5 times lower than that of the noisy input and 5 times lower than
#   that of the mean filter. A filter can only average neighbouring pixels; the autoencoder has learned
#   what digits look like and redraws the strokes.
# * **Other noise levels.** The model trained at 0.5 still helps at levels it never saw
#   (0.25: MSE 0.033 → 0.006; 0.75: 0.195 → 0.025; 1.0: 0.253 → 0.046), but the output error grows
#   with the noise. Given a **clean** image it makes it slightly worse (0 → 0.005): it always redraws
#   the digit instead of passing it through.
#
# **Task 1 — the deep autoencoder** (784-512-256-128-64-**32** and back, 1.15 M parameters, 20 epochs):
#
# | Reconstruction of clean test images from 32 numbers | Parameters | MSE | PSNR |
# |---|---|---|---|
# | Shallow autoencoder (784-32-784) | 50,992 | 0.0096 | 20.2 dB |
# | Deep autoencoder, PyTorch default initialisation | 1,153,712 | 0.0136 | 18.7 dB |
# | Deep autoencoder, He initialisation | 1,153,712 | **0.0067** | **21.7 dB** |
#
# * With a suitable initialisation the deep autoencoder reconstructs better than the shallow one
#   (error 30 % lower) from the same 32 numbers: several non-linear layers can describe the digits more
#   compactly than a single linear projection.
# * **Depth alone was not enough.** With PyTorch's default initialisation the same ten-layer network
#   was *worse* than the shallow one after 20 epochs (0.0136 against 0.0096), although it has 23 times
#   as many parameters. Its loss curve is still falling: it is not a worse model, it trains much more
#   slowly. He initialisation removes the problem from the first epoch (validation loss 0.120 after
#   epoch 1 against 0.182).
# * **As a denoiser** the deep autoencoder reaches MSE 0.0178, clearly better than the mean filter but
#   behind the convolutional model (0.0110), which has 15 times fewer parameters (74 k). Two reasons:
#   it has to squeeze everything through 32 numbers, while the convolutional model keeps a 7×7×64 map;
#   and its validation loss stops improving after about 10 epochs (0.119) while the training loss keeps
#   falling (0.112 → 0.102). The tutorial adds the noise once, so the network sees the same noisy
#   copies every epoch, and this large network starts to memorise them.
#
# **Task 2 — the variational autoencoder.**
#
# | Model | Test loss = reconstruction + KL (nats per image) | Reconstruction MSE |
# |---|---|---|
# | VAE, 2 latent dimensions | 138.9 = 132.2 + 6.7 | 0.0358 |
# | VAE, 16 latent dimensions | 95.4 = 76.1 + 19.3 | 0.0116 |
# | Ordinary deep autoencoder, 16-number code | — | 0.0090 |
#
# * **Reconstruction is not what a VAE is for.** At the same code size the ordinary autoencoder
#   reconstructs a little better (0.0090 against 0.0116): the KL term costs the VAE some accuracy.
# * **What the KL term buys is a latent space that can be sampled.** Decoding random codes gives
#   digit-like images for the VAE in most cases (some are ambiguous shapes), while the ordinary
#   autoencoder gives fragments or smudges for about half of its random codes, although those codes
#   were drawn with the mean and spread of its own codes.
# * **The 2-D latent space is organised.** The test digits are packed around the origin within about
#   ±4, and each digit has its own region (0 on the left, 1 on the right, 3 at the top, 7 at the
#   bottom). Digits that look alike share a region: 4 and 9 lie on top of each other, and 2, 6 and 8
#   meet in the centre. The decoder grid shows one digit changing smoothly into its neighbours.
# * Moving in a straight line between the codes of a "2" and a "7" gives plausible intermediate images
#   (it passes through a 3-like shape) instead of a cross-fade of the two pictures.
# * Two latent dimensions are enough to plot but not to draw well (MSE 0.036, blurry digits); with 16
#   dimensions the VAE uses more KL (19.3 against 6.7 nats) and reconstructs three times better.
#
# **Limits of these numbers.** Every model was trained once, with one random seed, for a fixed number
# of epochs (10, 20 or 30); several curves were still falling, so the differences between architectures
# would shrink or grow with longer training — the initialisation result above shows how much training
# speed can matter. The "generated digits" comparison is a judgement by eye on ten samples per model,
# not a measured score. The noise-level test uses the same kind of noise as the training (Gaussian);
# nothing here says how the model handles other kinds of corruption.
