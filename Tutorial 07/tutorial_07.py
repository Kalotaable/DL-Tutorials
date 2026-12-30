# %% [markdown]
# # Tutorial 7 — Feature Extraction vs. Fine-Tuning (PyTorch)
#
# **Objectives:** understand transfer learning, explore feature extraction and fine-tuning, work with
# pretrained models and evaluate them.
#
# The original tutorial is written in TensorFlow/Keras; Task 1 asks for PyTorch, so everything here
# uses `torch` / `torchvision`.
#
# | Part | Content |
# |---|---|
# | A | Tutorial steps 1–5: feature extraction with VGG16 vs. fine-tuning with ResNet50 on CIFAR-10 |
# | B | Task 2: improving the fine-tuning result, one hint at a time |
# | C | Task 3: feature extraction with ResNet50 compared with a custom CNN and VGG16 |
# | D | Task 4: fine-tuning VGG16 (and feature extraction with ResNet50) |
# | E | Summary of every experiment |

# %% [markdown]
# ## Part A — the tutorial in PyTorch
# ### Step 1 — Import libraries

# %%
import copy
import json
import os
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import datasets, models

QUICK = os.environ.get("QUICK") == "1"          # smoke-test switch: tiny subsets, 1 epoch
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
torch.backends.cudnn.benchmark = True
print("torch", torch.__version__, "| device:", device,
      "|", torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU")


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
# ### Step 2 — Load and preprocess the dataset
#
# CIFAR-10: 50 000 training and 10 000 test images, 32×32 RGB, 10 classes. As in the tutorial the pixels
# are scaled to [0, 1]. One-hot labels are not needed: `CrossEntropyLoss` takes integer class indices
# (and applies the softmax itself, so the networks below output raw logits).
#
# Two practical changes compared with the Keras code:
#
# * **A validation split.** The tutorial passes the *test* set as `validation_data`. Part B uses early
#   stopping, and choosing the stopping epoch on the test set would leak it, so 5 000 training images are
#   held out for validation and the test set is only used once per model, for the final number.
# * **The whole dataset lives on the GPU** as a `uint8` tensor (180 MB) and batches are sliced from it,
#   which avoids slow Windows `DataLoader` workers.

# %%
train_full = datasets.CIFAR10(DATA / "cifar10", train=True, download=True)
test_set = datasets.CIFAR10(DATA / "cifar10", train=False, download=True)
class_names = train_full.classes

to_tensor = lambda a: torch.from_numpy(a).permute(0, 3, 1, 2).contiguous()   # NHWC uint8 -> NCHW uint8
x_all, y_all = to_tensor(train_full.data), torch.tensor(train_full.targets)
x_test, y_test = to_tensor(test_set.data).to(device), torch.tensor(test_set.targets).to(device)

perm = torch.randperm(len(x_all), generator=torch.Generator().manual_seed(0))
val_idx, train_idx = perm[:5000], perm[5000:]
x_train, y_train = x_all[train_idx].to(device), y_all[train_idx].to(device)
x_val, y_val = x_all[val_idx].to(device), y_all[val_idx].to(device)

if QUICK:
    x_train, y_train = x_train[:1500], y_train[:1500]
    x_val, y_val, x_test, y_test = x_val[:500], y_val[:500], x_test[:500], y_test[:500]
print(f"train {tuple(x_train.shape)}  val {tuple(x_val.shape)}  test {tuple(x_test.shape)}")

fig, axes = plt.subplots(2, 10, figsize=(12, 2.8))
for c in range(10):
    for r, i in enumerate(torch.nonzero(y_train == c)[:2, 0].tolist()):
        axes[r, c].imshow(x_train[i].permute(1, 2, 0).cpu().numpy())
        axes[r, c].axis("off")
    axes[0, c].set_title(class_names[c], fontsize=9)
fig.tight_layout()
plt.show()

# %% [markdown]
# #### Batch preprocessing and the training loop
#
# `make_prep` builds the preprocessing applied to each batch: scaling to [0, 1] (tutorial), and
# optionally random-crop / flip augmentation, ImageNet mean/std normalisation and up-scaling — the last
# three are switched on in Part B.
#
# `run_experiment` is the PyTorch counterpart of `model.compile(...)` + `model.fit(...)` +
# `model.evaluate(...)`. Every experiment in this notebook goes through it, so the numbers are comparable.

# %%
IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)


def random_crop_flip(x):
    """Random horizontal flip + random 32x32 crop from a 4-pixel reflect-padded image (on the GPU)."""
    n = x.shape[0]
    flip = torch.rand(n, device=x.device) < 0.5
    x = torch.where(flip.view(n, 1, 1, 1), x.flip(3), x)
    x = F.pad(x, (4, 4, 4, 4), mode="reflect")
    i = torch.arange(32, device=x.device)
    rows = (torch.randint(0, 9, (n, 1), device=x.device) + i).view(n, 1, 32, 1)
    cols = (torch.randint(0, 9, (n, 1), device=x.device) + i).view(n, 1, 1, 32)
    return x[torch.arange(n, device=x.device).view(n, 1, 1, 1), torch.arange(3, device=x.device).view(1, 3, 1, 1), rows, cols]


def make_prep(size=32, imagenet_norm=False, augment=False):
    def prep(x_uint8, train=False):
        x = x_uint8.float() / 255.0                      # tutorial: pixels in [0, 1]
        if augment and train:
            x = random_crop_flip(x)
        if imagenet_norm:
            x = (x - IMAGENET_MEAN) / IMAGENET_STD
        if size != 32:
            x = F.interpolate(x, size=(size, size), mode="bilinear", align_corners=False)
        return x
    return prep


def set_train_mode(model):
    """model.train(), but frozen batch-norm layers stay in inference mode (what Keras does for
    `layer.trainable = False`)."""
    model.train()
    for m in model.modules():
        if isinstance(m, nn.BatchNorm2d) and not m.weight.requires_grad:
            m.eval()


@torch.no_grad()
def evaluate(model, x, y, prep, batch_size=500):
    model.eval()
    loss_sum, correct = 0.0, 0
    for i in range(0, len(x), batch_size):
        with torch.autocast(device.type, enabled=device.type == "cuda"):
            out = model(prep(x[i:i + batch_size]))
        loss_sum += F.cross_entropy(out.float(), y[i:i + batch_size], reduction="sum").item()
        correct += (out.argmax(1) == y[i:i + batch_size]).sum().item()
    return loss_sum / len(x), correct / len(x)


RESULTS = {}   # name -> result dict (filled by run_experiment)


def run_experiment(name, model, *, group, prep, epochs=10, batch_size=32, lr_head=1e-3, lr_base=None,
                   weight_decay=0.0, label_smoothing=0.0, cosine=False, patience=None, notes=""):
    """Train `model`, track validation accuracy, evaluate once on the test set.

    lr_head / lr_base : learning rates for the new classifier and for unfrozen backbone layers.
    patience          : early stopping - stop after this many epochs without a better validation
                        accuracy and restore the best weights. None = train all epochs (tutorial).
    """
    epochs = 1 if QUICK else epochs
    model = model.to(device).to(memory_format=torch.channels_last)
    head_params = [p for p in model.head.parameters() if p.requires_grad]
    base_params = [p for p in model.base.parameters() if p.requires_grad]
    groups = [{"params": head_params, "lr": lr_head}]
    if base_params:
        groups.append({"params": base_params, "lr": lr_base if lr_base is not None else lr_head})
    optimizer = torch.optim.AdamW(groups, weight_decay=weight_decay) if weight_decay else torch.optim.Adam(groups)
    steps_per_epoch = (len(x_train) + batch_size - 1) // batch_size
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs * steps_per_epoch) if cosine else None
    scaler = torch.amp.GradScaler(enabled=device.type == "cuda")
    n_train = sum(p.numel() for p in head_params + base_params)
    n_total = sum(p.numel() for p in model.parameters())
    print(f"=== {name} ===\n    trainable parameters: {n_train:,} of {n_total:,}")

    hist = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}
    best_acc, best_state, bad_epochs, t0 = -1.0, None, 0, time.time()
    for epoch in range(epochs):
        set_train_mode(model)
        order = torch.randperm(len(x_train), device=device)
        loss_sum, correct = 0.0, 0
        for i in range(0, len(order), batch_size):
            j = order[i:i + batch_size]
            xb, yb = prep(x_train[j], train=True), y_train[j]
            with torch.autocast(device.type, enabled=device.type == "cuda"):
                out = model(xb)
                loss = F.cross_entropy(out.float(), yb, label_smoothing=label_smoothing)
            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            if scheduler:
                scheduler.step()
            loss_sum += loss.item() * len(j)
            correct += (out.argmax(1) == yb).sum().item()
        val_loss, val_acc = evaluate(model, x_val, y_val, prep)
        for k, v in zip(hist, [loss_sum / len(order), correct / len(order), val_loss, val_acc]):
            hist[k].append(v)
        print(f"    epoch {epoch + 1:2d}/{epochs}  loss {hist['train_loss'][-1]:.4f}  acc {hist['train_acc'][-1]:.4f}"
              f"  |  val_loss {val_loss:.4f}  val_acc {val_acc:.4f}  [{time.time() - t0:5.0f}s]")
        if val_acc > best_acc:
            best_acc, bad_epochs = val_acc, 0
            if patience is not None:
                best_state = copy.deepcopy(model.state_dict())
        else:
            bad_epochs += 1
            if patience is not None and bad_epochs >= patience:
                print(f"    early stopping: no improvement for {patience} epochs")
                break
    if best_state is not None:
        model.load_state_dict(best_state)          # restore the best epoch
    test_loss, test_acc = evaluate(model, x_test, y_test, prep)
    print(f"    TEST  loss {test_loss:.4f}  accuracy {test_acc * 100:.2f}%   ({time.time() - t0:.0f}s)\n")
    RESULTS[name] = {"group": group, "notes": notes, "history": hist, "epochs_run": len(hist["val_acc"]),
                     "trainable_params": n_train, "best_val_acc": best_acc, "test_loss": test_loss,
                     "test_acc": test_acc, "seconds": time.time() - t0}
    return model

# %% [markdown]
# ### Step 3 — Load pretrained models
# #### Feature extraction using pretrained VGG16
#
# In feature extraction **all** layers of the pretrained network are frozen and only the new
# classification layers are trained.
#
# * `models.vgg16(...).features` is the convolutional part — the equivalent of Keras
#   `VGG16(include_top=False)`. A 32×32 input leaves it as a 512×1×1 tensor.
# * The new classifier is the tutorial's `Flatten → Dense(512, relu) → Dense(10)`. (A global average pool
#   in front of `Flatten` is a no-op at 32×32 and lets the same model accept larger images in Part B.)

# %%
class TransferNet(nn.Module):
    """Pretrained convolutional base + new classification head (Flatten -> Dense 512 -> Dense 10)."""

    def __init__(self, base: nn.Module, feat_dim: int, num_classes: int = 10, dropout: float = 0.0):
        super().__init__()
        self.base = base
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.head = nn.Sequential(
            nn.Flatten(), nn.Linear(feat_dim, 512), nn.ReLU(inplace=True),
            nn.Dropout(dropout), nn.Linear(512, num_classes))

    def forward(self, x):
        return self.head(self.pool(self.base(x)))


def freeze(module: nn.Module):
    for p in module.parameters():
        p.requires_grad = False


def unfreeze(*modules: nn.Module):
    for m in modules:
        for p in m.parameters():
            p.requires_grad = True


def vgg16_base():
    return models.vgg16(weights=models.VGG16_Weights.IMAGENET1K_V1).features


# Feature extraction with VGG16: freeze every layer of the base
torch.manual_seed(0)
base_model = vgg16_base()
freeze(base_model)
model_feature_extraction = TransferNet(base_model, feat_dim=512)

tutorial_prep = make_prep()      # only x / 255, exactly as in the tutorial
model_feature_extraction = run_experiment(
    "FE VGG16 (tutorial)", model_feature_extraction, group="Feature extraction", prep=tutorial_prep,
    epochs=10, batch_size=32, lr_head=1e-3, notes="32px, x/255, Adam 1e-3")

# %% [markdown]
# #### Fine-tuning using pretrained ResNet50
#
# In fine-tuning some layers of the pretrained network are unfrozen and retrained together with the new
# head. The tutorial freezes all of ResNet50, adds the same head, then unfreezes **the last 5 layers**
# and trains with Adam at a learning rate of 1e-5.
#
# The last five Keras layers are `conv5_block3_2_relu`, `conv5_block3_3_conv`, `conv5_block3_3_bn`,
# `conv5_block3_add` and `conv5_block3_out`. Only two of them have weights — the final 1×1 convolution
# and its batch-norm — and in torchvision these are `layer4[2].conv3` and `layer4[2].bn3`.

# %%
def resnet50_base():
    r = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V1)
    # everything except the average pool and the 1000-class fc layer  (= include_top=False)
    return nn.Sequential(r.conv1, r.bn1, r.relu, r.maxpool, r.layer1, r.layer2, r.layer3, r.layer4)


def resnet50_model(unfreeze_what="last5", dropout=0.0):
    """ResNet50 transfer model. unfreeze_what: none | last5 | layer4 | all"""
    base = resnet50_base()
    freeze(base)
    layer4 = base[7]
    if unfreeze_what == "last5":
        unfreeze(layer4[2].conv3, layer4[2].bn3)
    elif unfreeze_what == "layer4":
        unfreeze(layer4)
    elif unfreeze_what == "all":
        unfreeze(base)
    return TransferNet(base, feat_dim=2048, dropout=dropout)


torch.manual_seed(0)
model_finetune = resnet50_model("last5")
model_finetune = run_experiment(
    "FT ResNet50 (tutorial)", model_finetune, group="Fine-tuning", prep=tutorial_prep,
    epochs=10, batch_size=32, lr_head=1e-5, lr_base=1e-5, notes="32px, x/255, last 5 layers, Adam 1e-5")

# %% [markdown]
# ### Step 4 — Evaluate both models

# %%
loss_feature_extraction, acc_feature_extraction = evaluate(model_feature_extraction, x_test, y_test, tutorial_prep)
loss_finetune, acc_finetune = evaluate(model_finetune, x_test, y_test, tutorial_prep)

# %% [markdown]
# ### Step 5 — Compare results

# %%
print(f"Feature Extraction Accuracy: {acc_feature_extraction * 100:.2f}%")
print(f"Fine-Tuning Accuracy: {acc_finetune * 100:.2f}%")


def plot_histories(names, title, fname, labels=None):
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    for k, name in enumerate(names):
        h = RESULTS[name]["history"]
        xs = range(1, len(h["val_acc"]) + 1)
        lab = labels[k] if labels else name
        axes[0].plot(xs, h["val_loss"], marker="o", ms=4, color=PALETTE[k], label=lab)
        axes[1].plot(xs, [a * 100 for a in h["val_acc"]], marker="o", ms=4, color=PALETTE[k], label=lab)
    axes[0].set(title="Validation loss", xlabel="epoch", ylabel="cross-entropy")
    axes[1].set(title="Validation accuracy", xlabel="epoch", ylabel="accuracy (%)")
    axes[1].legend(frameon=False, fontsize=8, loc="center left", bbox_to_anchor=(1.01, 0.5))
    fig.suptitle(title, fontsize=11)
    fig.tight_layout()
    fig.savefig(OUT / fname)
    plt.show()


plot_histories(["FE VGG16 (tutorial)", "FT ResNet50 (tutorial)"],
               "Tutorial setting: feature extraction (VGG16) vs. fine-tuning (ResNet50)", "tutorial_curves.png")

# %% [markdown]
# **Reading the result.** The two models finish level at about 62 % — fine-tuning, the more powerful
# technique, shows no advantage, and both numbers are low for CIFAR-10. The curves show two different
# failure modes:
#
# * **VGG16 feature extraction over-fits.** Its head is trained with Adam's default learning rate (1e-3):
#   training accuracy climbs to 85 % while validation accuracy stops at about 63–64 % after the fourth epoch.
#   The frozen features simply do not carry more information than that in this setting.
# * **ResNet50 fine-tuning under-fits.** Its learning rate of 1e-5 is also applied to the brand-new,
#   randomly initialised head, so after 10 epochs the training accuracy is still only 67 % and both
#   curves are still rising. In addition only one convolution of the 50-layer network is unfrozen.
#
# Both share a third handicap: the images are 32×32 and only divided by 255, while the ImageNet weights
# expect 224×224 inputs normalised with the ImageNet mean / std. ResNet50 down-samples by 32, so a 32×32
# image is reduced to a single 1×1 feature position, and the frozen batch-norm statistics do not match
# the new inputs.
#
# Part B removes these handicaps one at a time.
#
# ## Part B — Task 2: how to improve the fine-tuning result
#
# Each run adds **one** change to the previous run, so the effect of every hint can be read off directly.
#
# | Run | Change | Hint from the task sheet |
# |---|---|---|
# | B1 | subtract ImageNet mean, divide by std | preprocessing formatting |
# | B2 | learning rate 1e-3 for the head, 1e-4 for the backbone | changing learning rate |
# | B3 | unfreeze the whole last stage (`layer4`) | unfreeze more layers |
# | B4 | unfreeze the entire network | unfreeze more / different layers |
# | B5 | up-scale the images from 32×32 to 96×96 | preprocessing formatting |
# | B6 | crop/flip augmentation, dropout, weight decay, label smoothing, cosine learning-rate decay, up to 15 epochs with early stopping | prevent overfitting, early stopping, number of epochs |

# %%
imagenet_prep = make_prep(imagenet_norm=True)

torch.manual_seed(0)
run_experiment("B1 + ImageNet normalisation", resnet50_model("last5"), group="Fine-tuning", prep=imagenet_prep,
               epochs=10, batch_size=32, lr_head=1e-5, lr_base=1e-5, notes="32px, last 5 layers, Adam 1e-5")

torch.manual_seed(0)
run_experiment("B2 + higher learning rate", resnet50_model("last5"), group="Fine-tuning", prep=imagenet_prep,
               epochs=10, batch_size=32, lr_head=1e-3, lr_base=1e-4, notes="32px, last 5 layers, lr 1e-3 / 1e-4")

torch.manual_seed(0)
run_experiment("B3 + unfreeze layer4", resnet50_model("layer4"), group="Fine-tuning", prep=imagenet_prep,
               epochs=10, batch_size=32, lr_head=1e-3, lr_base=1e-4, notes="32px, layer4, lr 1e-3 / 1e-4")

torch.manual_seed(0)
run_experiment("B4 + unfreeze all layers", resnet50_model("all"), group="Fine-tuning", prep=imagenet_prep,
               epochs=10, batch_size=32, lr_head=1e-3, lr_base=1e-4, notes="32px, all layers, lr 1e-3 / 1e-4")

# %% [markdown]
# From B5 onwards the images are up-scaled to 96×96 (9× more pixels per image), so the batch size is
# raised from 32 to 64 to keep the run time reasonable.

# %%
SIZE = 96
torch.manual_seed(0)
run_experiment("B5 + upscale to 96px", resnet50_model("all"), group="Fine-tuning",
               prep=make_prep(size=SIZE, imagenet_norm=True),
               epochs=10, batch_size=64, lr_head=1e-3, lr_base=1e-4, notes="96px, all layers, lr 1e-3 / 1e-4")

torch.manual_seed(0)
best_prep = make_prep(size=SIZE, imagenet_norm=True, augment=True)
best_model = run_experiment(
    "B6 + regularisation + early stopping", resnet50_model("all", dropout=0.3), group="Fine-tuning",
    prep=best_prep, epochs=15, batch_size=64, lr_head=1e-3, lr_base=1e-4, weight_decay=0.01,
    label_smoothing=0.1, cosine=True, patience=3,
    notes="96px, all layers, aug + dropout 0.3 + wd + label smoothing, cosine, early stopping")

# %%
ladder = ["FT ResNet50 (tutorial)", "B1 + ImageNet normalisation", "B2 + higher learning rate",
          "B3 + unfreeze layer4", "B4 + unfreeze all layers", "B5 + upscale to 96px",
          "B6 + regularisation + early stopping"]
ladder_labels = ["Tutorial recipe"] + [n.split(" ", 1)[1] for n in ladder[1:]]

fig, ax = plt.subplots(figsize=(8, 3.6))
accs = [RESULTS[n]["test_acc"] * 100 for n in ladder]
ypos = np.arange(len(ladder))[::-1]
ax.barh(ypos, accs, height=0.5, color=PALETTE[0])
ax.set_yticks(ypos)
ax.set_yticklabels(ladder_labels)
ax.set_xlim(0, 100)
ax.set_xlabel("test accuracy (%)")
ax.grid(axis="y", visible=False)
for y, a in zip(ypos, accs):
    ax.text(a + 1, y, f"{a:.1f}", va="center", fontsize=9, color="#191919")
ax.set_title("Fine-tuning ResNet50 on CIFAR-10 — each row adds one change to the row above", fontsize=10)
fig.tight_layout()
fig.savefig(OUT / "finetuning_improvements.png")
plt.show()

plot_histories(ladder, "Fine-tuning ResNet50: validation curves of the improvement steps",
               "finetuning_improvement_curves.png", labels=ladder_labels)

print(f"{'run':40s} {'test acc':>9s} {'gain':>7s}")
prev = None
for n, lab in zip(ladder, ladder_labels):
    a = RESULTS[n]["test_acc"] * 100
    print(f"{lab:40s} {a:8.2f}% {'' if prev is None else f'{a - prev:+6.2f}'}")
    prev = a

# %% [markdown]
# #### Over-fitting check for the last two runs
# Training accuracy against validation accuracy; the gap between the two curves is the over-fitting.
# Without regularisation (B5) the validation accuracy reaches its level in the first epochs and then only
# fluctuates (92.5–94.7 %) while the training accuracy keeps climbing to 99 %. With augmentation, dropout,
# weight decay, label smoothing and a decaying learning rate (B6) the validation accuracy keeps improving
# for all 15 epochs and ends 2.5 points higher. In the first epochs of B6 the training accuracy is *below*
# the validation accuracy because it is measured on augmented images with dropout active.
#
# Early stopping (patience 3) was armed in B6 but never triggered: the best validation accuracy came in
# the last epoch, so the run used its full budget of 15 epochs.

# %%
fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), sharey=True)
for ax, n, lab in zip(axes, ladder[-2:], ["B5: no regularisation", "B6: regularised + early stopping"]):
    h = RESULTS[n]["history"]
    xs = range(1, len(h["val_acc"]) + 1)
    ax.plot(xs, [a * 100 for a in h["train_acc"]], marker="o", ms=4, color=PALETTE[0], label="training")
    ax.plot(xs, [a * 100 for a in h["val_acc"]], marker="o", ms=4, color=PALETTE[1], label="validation")
    ax.set(title=lab, xlabel="epoch")
axes[0].set_ylabel("accuracy (%)")
axes[0].legend(frameon=False)
fig.tight_layout()
fig.savefig(OUT / "overfitting_check.png")
plt.show()

# %% [markdown]
# #### Per-class results of the best fine-tuned model

# %%
@torch.no_grad()
def predict(model, x, prep, batch_size=500):
    model.eval()
    preds = []
    for i in range(0, len(x), batch_size):
        with torch.autocast(device.type, enabled=device.type == "cuda"):
            preds.append(model(prep(x[i:i + batch_size])).argmax(1))
    return torch.cat(preds)


pred = predict(best_model, x_test, best_prep)
conf = torch.zeros(10, 10, dtype=torch.long)
for t, p in zip(y_test.tolist(), pred.tolist()):
    conf[t, p] += 1
per_class = conf.diag().float() / conf.sum(1).clamp(min=1) * 100

fig, ax = plt.subplots(figsize=(6.2, 5.2))
im = ax.imshow(conf.numpy(), cmap="Blues")
ax.set_xticks(range(10))
ax.set_yticks(range(10))
ax.set_xticklabels(class_names, rotation=45, ha="right")
ax.set_yticklabels(class_names)
ax.set_xlabel("predicted")
ax.set_ylabel("true")
ax.grid(False)
for i in range(10):
    for j in range(10):
        v = conf[i, j].item()
        if v:
            ax.text(j, i, v, ha="center", va="center", fontsize=7,
                    color="white" if v > conf.max().item() / 2 else "#191919")
ax.set_title("Confusion matrix — best fine-tuned ResNet50 (test set)", fontsize=10)
fig.colorbar(im, fraction=0.046)
fig.tight_layout()
fig.savefig(OUT / "confusion_matrix_best.png")
plt.show()
print("Per-class test accuracy:")
for c, a in zip(class_names, per_class.tolist()):
    print(f"  {c:11s} {a:5.1f}%")

del best_model
torch.cuda.empty_cache()

# %% [markdown]
# ## Part C — Task 3: feature extraction with ResNet50 vs. a custom model and VGG16
#
# Three models, same data and same 10 epochs:
#
# * **VGG16 feature extraction** — already trained in Part A;
# * **ResNet50 feature extraction** — the whole backbone frozen, only the new head is trained;
# * **Custom CNN** — a small network (3 convolution blocks) trained from scratch, no pretraining.

# %%
torch.manual_seed(0)
run_experiment("FE ResNet50 (tutorial setting)", resnet50_model("none"), group="Feature extraction",
               prep=tutorial_prep, epochs=10, batch_size=32, lr_head=1e-3, notes="32px, x/255, Adam 1e-3")


class CustomCNN(nn.Module):
    """Small CNN trained from scratch: 3 x [conv-bn-relu, conv-bn-relu, maxpool] + dense head."""

    def __init__(self, num_classes=10):
        super().__init__()

        def block(cin, cout):
            return nn.Sequential(
                nn.Conv2d(cin, cout, 3, padding=1), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
                nn.Conv2d(cout, cout, 3, padding=1), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
                nn.MaxPool2d(2))

        self.base = nn.Sequential(block(3, 32), block(32, 64), block(64, 128))     # 32 -> 4
        self.head = nn.Sequential(
            nn.Flatten(), nn.Linear(128 * 4 * 4, 256), nn.ReLU(inplace=True),
            nn.Dropout(0.3), nn.Linear(256, num_classes))

    def forward(self, x):
        return self.head(self.base(x))


torch.manual_seed(0)
run_experiment("Custom CNN (from scratch)", CustomCNN(), group="From scratch", prep=tutorial_prep,
               epochs=10, batch_size=32, lr_head=1e-3, notes="32px, x/255, Adam 1e-3")

# %% [markdown]
# #### The same two feature extractors with ImageNet-style preprocessing
# The tutorial setting (32×32, no normalisation) is far from what the frozen filters were trained on.
# Nothing in a frozen backbone can adapt to that, so the fair way to judge feature extraction is to feed
# the images the way the pretrained networks expect them: ImageNet normalisation and a larger input
# (96×96 here). The backbones stay completely frozen.

# %%
fe_prep = make_prep(size=SIZE, imagenet_norm=True)
torch.manual_seed(0)
base_model = vgg16_base()
freeze(base_model)
run_experiment("FE VGG16 (96px, ImageNet norm)", TransferNet(base_model, 512), group="Feature extraction",
               prep=fe_prep, epochs=5, batch_size=64, lr_head=1e-3, notes="96px, ImageNet norm, Adam 1e-3")
torch.manual_seed(0)
run_experiment("FE ResNet50 (96px, ImageNet norm)", resnet50_model("none"), group="Feature extraction",
               prep=fe_prep, epochs=5, batch_size=64, lr_head=1e-3, notes="96px, ImageNet norm, Adam 1e-3")

# %%
part_c = ["FE VGG16 (tutorial)", "FE ResNet50 (tutorial setting)", "Custom CNN (from scratch)",
          "FE VGG16 (96px, ImageNet norm)", "FE ResNet50 (96px, ImageNet norm)"]
plot_histories(part_c, "Feature extraction (VGG16, ResNet50) vs. custom CNN", "feature_extraction_comparison.png")
print(f"{'model':38s} {'trainable':>11s} {'test acc':>9s}")
for n in part_c:
    print(f"{n:38s} {RESULTS[n]['trainable_params']:11,d} {RESULTS[n]['test_acc'] * 100:8.2f}%")

# %% [markdown]
# ## Part D — Task 4: fine-tuning VGG16 and feature extraction with ResNet50
#
# This swaps the roles of the two networks in the tutorial. Feature extraction with ResNet50 was run in
# Part C. For VGG16 the tutorial's rule "unfreeze the last 5 layers" selects `block4_pool`,
# `block5_conv1`, `block5_conv2`, `block5_conv3` and `block5_pool`, i.e. the three convolutions of the
# last block (`features[24]`, `[26]`, `[28]` in torchvision).
#
# Two versions are trained: the tutorial recipe (32×32, x/255, Adam 1e-5) and the improved recipe from
# Part B (ImageNet normalisation, 96×96, learning rate 1e-3 for the head and 1e-4 for the unfrozen block).

# %%
def vgg16_model(unfreeze_last_block=True, dropout=0.0):
    base = vgg16_base()
    freeze(base)
    if unfreeze_last_block:
        unfreeze(base[24], base[26], base[28])       # block5_conv1..3
    return TransferNet(base, feat_dim=512, dropout=dropout)


torch.manual_seed(0)
run_experiment("FT VGG16 (tutorial recipe)", vgg16_model(), group="Fine-tuning", prep=tutorial_prep,
               epochs=10, batch_size=32, lr_head=1e-5, lr_base=1e-5, notes="32px, x/255, block5, Adam 1e-5")

torch.manual_seed(0)
run_experiment("FT VGG16 (improved recipe)", vgg16_model(), group="Fine-tuning",
               prep=make_prep(size=SIZE, imagenet_norm=True, augment=True),
               epochs=8, batch_size=64, lr_head=1e-3, lr_base=1e-4, cosine=True, patience=3,
               notes="96px, ImageNet norm, aug, block5, lr 1e-3 / 1e-4, cosine, early stopping")

# %%
part_d = ["FT VGG16 (tutorial recipe)", "FE ResNet50 (tutorial setting)",
          "FT VGG16 (improved recipe)", "FE ResNet50 (96px, ImageNet norm)"]
plot_histories(part_d, "Roles swapped: fine-tuning VGG16 vs. feature extraction with ResNet50", "vgg_ft_vs_resnet_fe.png")
print(f"{'model':38s} {'trainable':>11s} {'test acc':>9s}")
for n in part_d:
    print(f"{n:38s} {RESULTS[n]['trainable_params']:11,d} {RESULTS[n]['test_acc'] * 100:8.2f}%")

# %% [markdown]
# ## Part E — Summary of all experiments

# %%
GROUP_COLOR = {"Feature extraction": PALETTE[0], "Fine-tuning": PALETTE[1], "From scratch": PALETTE[2]}
names = list(RESULTS)
print(f"{'experiment':40s} {'group':19s} {'trainable':>11s} {'epochs':>6s} {'val acc':>8s} {'test acc':>9s} {'time':>6s}")
for n in names:
    r = RESULTS[n]
    print(f"{n:40s} {r['group']:19s} {r['trainable_params']:11,d} {r['epochs_run']:6d} "
          f"{r['best_val_acc'] * 100:7.2f}% {r['test_acc'] * 100:8.2f}% {r['seconds']:5.0f}s")

fig, ax = plt.subplots(figsize=(8.5, 0.42 * len(names) + 1.2))
ypos = np.arange(len(names))[::-1]
accs = [RESULTS[n]["test_acc"] * 100 for n in names]
ax.barh(ypos, accs, height=0.55, color=[GROUP_COLOR[RESULTS[n]["group"]] for n in names])
ax.set_yticks(ypos)
ax.set_yticklabels(names)
ax.set_xlim(0, 100)
ax.set_xlabel("test accuracy (%)")
ax.grid(axis="y", visible=False)
for y, a in zip(ypos, accs):
    ax.text(a + 1, y, f"{a:.1f}", va="center", fontsize=9, color="#191919")
ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=c) for c in GROUP_COLOR.values()],
          labels=list(GROUP_COLOR), frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=3)
ax.set_title("CIFAR-10 test accuracy of every experiment", fontsize=10)
fig.tight_layout()
fig.savefig(OUT / "all_experiments.png")
plt.show()

if not QUICK:
    (OUT / "results.json").write_text(json.dumps(RESULTS, indent=1))

# %% [markdown]
# ## Conclusions
#
# All numbers are CIFAR-10 **test** accuracy; model selection (early stopping) used the separate
# 5 000-image validation split.
#
# **1. The tutorial comparison (Part A).** Feature extraction with VGG16 gives 61.7 %, fine-tuning the last
# five layers of ResNet50 gives 62.3 % — a tie. Neither is a fair picture of the technique: the first
# over-fits its head, the second barely trains at a learning rate of 1e-5, and both are fed 32×32 images
# without ImageNet normalisation.
#
# **2. How to improve the fine-tuning result (Part B).** Each row adds one change to the row above:
#
# | Step | Test accuracy | Change |
# |---|---|---|
# | Tutorial recipe | 62.3 % | |
# | + ImageNet normalisation | 70.9 % | +8.6 |
# | + learning rate 1e-3 (head) / 1e-4 (backbone) | 69.0 % | −1.9 |
# | + unfreeze `layer4` | 77.7 % | +8.7 |
# | + unfreeze all layers | 84.8 % | +7.1 |
# | + up-scale 32 → 96 px | 94.0 % | +9.2 |
# | + augmentation, dropout, weight decay, label smoothing, cosine schedule, 15 epochs | 96.6 % | +2.6 |
#
# * The three big gains come from **preprocessing** (normalising the way the pretrained network expects,
#   and giving it enough pixels) and from **unfreezing more layers**. Together they take the model from
#   62 % to 94 %.
# * Raising the **learning rate** did not help while only the last convolution was trainable (−1.9 points,
#   a small difference from a single run): the bottleneck at that stage was the frozen network, not the
#   optimiser. The higher rate is nevertheless what makes the later steps work — unfrozen layers would
#   hardly move in 10 epochs at 1e-5.
# * **Regularisation and a longer, decaying schedule** add the last 2.6 points and remove most of the
#   over-fitting. Early stopping did not trigger within 15 epochs.
# * The best model is weakest on *dog* (92.7 %) and *cat* (93.4 %), which it mostly confuses with each
#   other, and strongest on *automobile* (98.7 %).
#
# **3. Feature extraction with ResNet50 vs. a custom CNN and VGG16 (Part C).**
#
# | Model | Trainable parameters | Test accuracy |
# |---|---|---|
# | VGG16 feature extraction (tutorial setting) | 0.27 M | 61.7 % |
# | ResNet50 feature extraction (tutorial setting) | 1.05 M | 62.2 % |
# | Custom CNN trained from scratch | 0.82 M | 83.1 % |
# | VGG16 feature extraction, 96 px + ImageNet normalisation | 0.27 M | 84.9 % |
# | ResNet50 feature extraction, 96 px + ImageNet normalisation | 1.05 M | 85.0 % |
#
# In the tutorial setting both frozen ImageNet networks lose by more than 20 points to a small CNN
# trained from scratch on the 32×32 images. Pretrained features are only useful when the input looks
# like what the network was trained on: with proper preprocessing the same frozen networks reach 85 %
# after 5 epochs, slightly ahead of the custom CNN. ResNet50 and VGG16 are equally good as frozen
# feature extractors here.
#
# **4. Fine-tuning VGG16 and feature extraction with ResNet50 (Part D).** With the roles swapped,
# fine-tuning wins clearly: VGG16 with its last convolution block unfrozen reaches 78.1 % with the
# tutorial recipe (against 62.2 % for ResNet50 feature extraction) and 92.9 % with the improved recipe
# (against 85.0 %). VGG16 has no batch-norm layers, which makes it more forgiving than ResNet50 when
# the tutorial recipe is applied unchanged.
#
# **Overall.** Fine-tuning beats feature extraction once it is set up properly (96.6 % vs. 85.0 % for
# ResNet50), at the price of training 24.6 M instead of 1.1 M parameters. Feature extraction remains the
# cheap option: a few minutes of training for a result on par with a CNN trained from scratch.
#
# *Note on the "time" column of the summary table: other jobs were using the same GPU during parts of
# this run (roughly B1–B5), so the times are indicative only and should not be compared between rows.*
