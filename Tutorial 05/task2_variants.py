"""Side experiment for Task 2 of Tutorial 5 (not part of the notebook).

In the first full run of the notebook the "Improved CNN" had one convolution layer per block. It ended
at 75.2 % test accuracy with a training accuracy of only 69 %, no better than the regularized baseline
(75.6 %). This script trains that network with one setting changed, to see what held it back:

    python task2_variants.py patient_lr      # one convolution per block, learning rate halved after 4
                                             # epochs without improvement instead of 2: 77.2 %
    python task2_variants.py two_convs       # two convolutions per block: what the notebook uses now (85.8 %)
    python task2_variants.py as_supplied     # one convolution per block, no change: the first run (75.2 %)

Only patient_lr was run to the end with this script (outputs/task2_variant_patient_lr.json). The
other two results come from the two full runs of the notebook: outputs/results.json (two
convolutions) and outputs/results_first_run_convs_per_block_1.json (one).

Data, seed, augmentation, dropout, batch size, validation split and early stopping are the notebook's.
The result is written to outputs/task2_variant_<name>.json. Start it from this folder.
"""
import json
import sys
import time

import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau

VARIANTS = {
    "as_supplied": dict(convs_per_block=1, lr_patience=2),
    "two_convs": dict(convs_per_block=2, lr_patience=2),
    "patient_lr": dict(convs_per_block=1, lr_patience=4),
}
name = sys.argv[1]
cfg = VARIANTS[name]
MAX_EPOCHS = int(sys.argv[2]) if len(sys.argv) > 2 else 40

(train_images, train_labels), (test_images, test_labels) = tf.keras.datasets.cifar10.load_data()
train_images = train_images.astype("float32") / 255.0
test_images = test_images.astype("float32") / 255.0


def make_improved(convs_per_block):
    net = models.Sequential()
    net.add(layers.Input(shape=(32, 32, 3)))
    net.add(layers.RandomFlip("horizontal"))
    net.add(layers.RandomTranslation(0.1, 0.1))
    for filters in (32, 64, 128):
        for _ in range(convs_per_block):
            net.add(layers.Conv2D(filters, (3, 3), padding="same", use_bias=False))
            net.add(layers.BatchNormalization())
            net.add(layers.Activation("relu"))
        net.add(layers.MaxPooling2D((2, 2)))
        net.add(layers.Dropout(0.2))
    net.add(layers.Flatten())
    net.add(layers.Dense(128, activation="relu"))
    net.add(layers.Dropout(0.4))
    net.add(layers.Dense(10, activation="softmax"))
    return net


tf.keras.utils.set_random_seed(42)
net = make_improved(cfg["convs_per_block"])
net.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])
callbacks = [
    ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=cfg["lr_patience"], min_lr=1e-5),
    EarlyStopping(monitor="val_loss", patience=6, restore_best_weights=True),
]
start = time.time()
h = net.fit(train_images, train_labels, epochs=MAX_EPOCHS, batch_size=64, validation_split=0.1,
            callbacks=callbacks, verbose=2).history
seconds = time.time() - start
k = int(np.argmin(h["val_loss"]))
test_loss, test_acc = net.evaluate(test_images, test_labels, verbose=0)
result = {
    "variant": name, **cfg, "parameters": net.count_params(), "epochs_run": len(h["loss"]),
    "weights_from_epoch": k + 1, "train_acc": h["accuracy"][k], "val_acc": h["val_accuracy"][k],
    "val_loss": h["val_loss"][k], "test_acc": float(test_acc), "sec_per_epoch": seconds / len(h["loss"]),
    "learning_rate_last_epoch": float(h["learning_rate"][-1]),
    "history": {key: [float(v) for v in values] for key, values in h.items()},
}
with open(f"outputs/task2_variant_{name}.json", "w", encoding="utf-8") as f:
    json.dump(result, f, indent=2)
print({key: value for key, value in result.items() if key != "history"})
