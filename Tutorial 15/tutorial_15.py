# %% [markdown]
# # Tutorial 15 — Long Short-Term Memory (LSTM) (PyTorch)
#
# **Objectives:** understand the architecture of an LSTM, implement it and visualise the results.
#
# A Simple RNN has one state vector that is completely rewritten at every time step,
# $h_t = \tanh(W x_t + U h_{t-1} + b)$, so information from many steps ago fades (and so does its
# gradient during training). An **LSTM** adds a second state, the *cell state* $c_t$, which is changed
# only by three learned gates:
#
# * forget gate $f_t = \sigma(W_f x_t + U_f h_{t-1} + b_f)$ — how much of the old cell state to keep;
# * input gate $i_t = \sigma(W_i x_t + U_i h_{t-1} + b_i)$ and candidate $g_t = \tanh(W_g x_t + U_g h_{t-1} + b_g)$ — what to add;
# * output gate $o_t = \sigma(W_o x_t + U_o h_{t-1} + b_o)$ — how much of the cell state to show.
#
# $c_t = f_t \odot c_{t-1} + i_t \odot g_t$ and $h_t = o_t \odot \tanh(c_t)$. Because the cell state is
# updated by addition, information (and gradient) can pass through many time steps unchanged.
#
# The tutorial code is Keras; it is ported to PyTorch here, like the previous tutorials.
#
# | Part | Content |
# |---|---|
# | A | The tutorial: GOOGL prices, scaling, 60-day sequences, the LSTM, predictions, next-day price |
# | B | Task 1: compare it with a Simple RNN — and with simply repeating yesterday's price |
# | C | Task 2: an LSTM for sentiment analysis (IMDB film reviews), again compared with a Simple RNN |
# | D | Summary |

# %% [markdown]
# ## Part A — the tutorial in PyTorch
# ### Import libraries
# `MinMaxScaler` (scikit-learn in the tutorial) is three lines and is re-implemented below.

# %%
import json
import os
import random
import re
import time
from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.rnn import pack_padded_sequence

QUICK = os.environ.get("QUICK") == "1"          # smoke-test switch: fewer epochs, seeds and reviews
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("torch", torch.__version__, "| device:", device)


def seed_everything(seed=0):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def find_up(name: str) -> Path:
    for d in [Path.cwd(), *Path.cwd().parents]:
        if (d / name).exists():
            return d / name
    raise FileNotFoundError(f"'{name}' not found - run tools/prepare_data.py first")


def count(model):
    return sum(p.numel() for p in model.parameters())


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


class MinMaxScaler:
    """sklearn.preprocessing.MinMaxScaler for one feature range."""

    def __init__(self, feature_range=(0, 1)):
        self.low, self.high = feature_range

    def fit(self, x):
        self.data_min_, self.data_max_ = x.min(axis=0), x.max(axis=0)
        return self

    def transform(self, x):
        return (x - self.data_min_) / (self.data_max_ - self.data_min_) * (self.high - self.low) + self.low

    def fit_transform(self, x):
        return self.fit(x).transform(x)

    def inverse_transform(self, x):
        return (x - self.low) / (self.high - self.low) * (self.data_max_ - self.data_min_) + self.data_min_

# %% [markdown]
# ### Fetch Google stock data
# The tutorial downloads the prices with `yf.download('GOOGL', start='2010-01-01', end='2024-12-01')`.
# `tools/prepare_data.py` runs exactly that call once and stores the result as `data/stocks/GOOGL.csv`,
# so the notebook gives the same numbers every time and also runs without an internet connection.
# The prices are the adjusted closing prices that current versions of `yfinance` return by default.

# %%
# Download GOOGL stock data (cached copy of yf.download('GOOGL', start='2010-01-01', end='2024-12-01'))
df = pd.read_csv(DATA / "stocks" / "GOOGL.csv", parse_dates=["Date"], index_col="Date")
print(df.head())
print(f"\n{len(df):,} trading days from {df.index[0].date()} to {df.index[-1].date()}")

# Focus on the 'Close' price for prediction
data = df["Close"].values.reshape(-1, 1)

# %% [markdown]
# ### Preprocess data
# Normalise the data and create sequences for the LSTM model: each input is the closing price of 60
# consecutive days and the target is the price of the following day.

# %%
# Scale data to the range [0, 1]
scaler = MinMaxScaler(feature_range=(0, 1))
scaled_data = scaler.fit_transform(data)

# Split into training (80%) and testing (20%) data
train_size = int(len(scaled_data) * 0.8)
train_data = scaled_data[:train_size]
test_data = scaled_data[train_size:]


# Create sequences
def create_sequences(data, sequence_length):
    X, y = [], []
    for i in range(len(data) - sequence_length):
        X.append(data[i:i + sequence_length])
        y.append(data[i + sequence_length])
    return np.array(X), np.array(y)


sequence_length = 60    # Use the past 60 days to predict the next day's price
X_train, y_train = create_sequences(train_data, sequence_length)
X_test, y_test = create_sequences(test_data, sequence_length)

# Reshape input for LSTM
print(f"X_train shape: {X_train.shape}, y_train shape: {y_train.shape}")
print(f"X_test shape: {X_test.shape}, y_test shape: {y_test.shape}")

train_dates, test_dates = df.index[:train_size], df.index[train_size:]
print(f"\ntraining period {train_dates[0].date()} to {train_dates[-1].date()}: ${data[:train_size].min():.2f} – ${data[:train_size].max():.2f}")
print(f"test period     {test_dates[0].date()} to {test_dates[-1].date()}: ${data[train_size:].min():.2f} – ${data[train_size:].max():.2f}")
print(f"test days above the highest training price: {(data[train_size:] > data[:train_size].max()).mean():.0%}")

fig, ax = plt.subplots(figsize=(10, 3.4))
ax.plot(train_dates, data[:train_size, 0], label="training data (80 %)")
ax.plot(test_dates, data[train_size:, 0], label="test data (20 %)")
ax.set(ylabel="closing price (US$)", title="GOOGL closing price, 2010 – 2024")
ax.legend(frameon=False, loc="upper left")
fig.savefig(OUT / "price_history.png")
plt.show()

# %% [markdown]
# ### Build and compile the LSTM model
# `LSTM(50, return_sequences=True)` → `LSTM(50)` → `Dense(25)` → `Dense(1)`, compiled with
# `optimizer='adam', loss='mean_squared_error'`. The class takes the type of recurrent layer as an
# argument so that the same network can be built with a Simple RNN in Part B.

# %%
class PriceModel(nn.Module):
    def __init__(self, cell="lstm", units=50):
        super().__init__()
        layer = {"lstm": nn.LSTM, "rnn": nn.RNN}[cell]
        self.rnn1 = layer(1, units, batch_first=True)         # LSTM(50, return_sequences=True, input_shape=(sequence_length, 1))
        self.rnn2 = layer(units, units, batch_first=True)     # LSTM(50, return_sequences=False)
        self.dense1 = nn.Linear(units, 25)                    # Dense(25)
        self.dense2 = nn.Linear(25, 1)                        # Dense(1)

    def forward(self, x):
        out, _ = self.rnn1(x)
        out, _ = self.rnn2(out)
        return self.dense2(self.dense1(out[:, -1]))           # the last time step only


seed_everything(0)
model = PriceModel("lstm").to(device)
print(model)
print(f"\nparameters: {count(model):,}")
print("(Keras reports 31,901 for the same network: PyTorch keeps two bias vectors per LSTM layer, Keras one.)")

# %% [markdown]
# ### Train the model
# `fit(X_train, y_train, batch_size=32, epochs=10, validation_data=(X_test, y_test))`.
# As in the tutorial, the "validation" data is the test data.

# %%
def to_dollars(scaled, used_scaler=None):
    return (used_scaler or scaler).inverse_transform(np.asarray(scaled).reshape(-1, 1))[:, 0]


@torch.no_grad()
def predict(net, X):
    net.eval()
    return net(torch.as_tensor(X, dtype=torch.float32, device=device)).cpu().numpy()


def price_metrics(predicted, actual, previous):
    """All arguments in dollars; `previous` is the last price the model was given."""
    error = predicted - actual
    return {"rmse": float(np.sqrt(np.mean(error ** 2))), "mae": float(np.mean(np.abs(error))),
            "mape": float(np.mean(np.abs(error) / actual) * 100),
            "direction": float(np.mean(np.sign(predicted - previous) == np.sign(actual - previous)))}


def fit_price(net, X_tr, y_tr, X_te, y_te, epochs=10, batch_size=32, lr=1e-3, used_scaler=None, keep_epochs=(), verbose=True):
    """Adam + mean squared error. After every epoch the test error is also recorded in dollars."""
    optimizer = torch.optim.Adam(net.parameters(), lr=lr)
    X_t = torch.as_tensor(X_tr, dtype=torch.float32, device=device)
    y_t = torch.as_tensor(y_tr, dtype=torch.float32, device=device)
    actual, previous = to_dollars(y_te, used_scaler), to_dollars(X_te[:, -1], used_scaler)
    history = {"loss": [], "val_loss": [], "test_rmse": [], "test_mae": [], "test_direction": [], "predictions": {}}
    start = time.time()
    for epoch in range(1, epochs + 1):
        net.train()
        order = torch.randperm(len(X_t), device=device)
        total = 0.0
        for i in range(0, len(order), batch_size):
            idx = order[i:i + batch_size]
            loss = F.mse_loss(net(X_t[idx]), y_t[idx])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total += loss.item() * len(idx)
        scaled_prediction = predict(net, X_te)
        m = price_metrics(to_dollars(scaled_prediction, used_scaler), actual, previous)
        history["loss"].append(total / len(X_t))
        history["val_loss"].append(float(np.mean((scaled_prediction - y_te) ** 2)))
        history["test_rmse"].append(m["rmse"])
        history["test_mae"].append(m["mae"])
        history["test_direction"].append(m["direction"])
        if epoch in keep_epochs:
            history["predictions"][epoch] = to_dollars(scaled_prediction, used_scaler)
        if verbose:
            print(f"Epoch {epoch}/{epochs} - loss: {history['loss'][-1]:.6f} - val_loss: {history['val_loss'][-1]:.6f}")
    history["seconds"] = time.time() - start
    return history


# Train the model
EPOCHS = 2 if QUICK else 10
history = fit_price(model, X_train, y_train, X_test, y_test, epochs=EPOCHS, batch_size=32)
print(f"\ntraining time: {history['seconds']:.1f}s")

# %% [markdown]
# ### Evaluate and visualise predictions

# %%
# Predict on the test data
predictions = predict(model, X_test)
predictions = scaler.inverse_transform(predictions)     # Convert back to original scale

# Convert y_test to original scale
y_test_scaled = scaler.inverse_transform(y_test.reshape(-1, 1))

# Plot predictions and actual prices
plt.figure(figsize=(12, 5))
plt.plot(y_test_scaled, label="Actual Price", color=PALETTE[0])
plt.plot(predictions, label="Predicted Price", color=PALETTE[1])
plt.title("GOOGL Stock Price Prediction")
plt.xlabel("Days")
plt.ylabel("Price")
plt.legend(frameon=False)
plt.savefig(OUT / "tutorial_prediction.png")
plt.show()

# %% [markdown]
# ### Predict future prices

# %%
# Use the last sequence from the scaled data
last_sequence = scaled_data[-sequence_length:].reshape(1, sequence_length, 1)

# Predict the next day's price
next_day_prediction = predict(model, last_sequence)
next_day_price = scaler.inverse_transform(next_day_prediction)
print(f"Predicted next day's price for GOOGL: ${next_day_price[0][0]:.2f}")
print(f"(last known closing price, {df.index[-1].date()}: ${data[-1, 0]:.2f})")

# %% [markdown]
# ### How good is this prediction?
# The two curves in the tutorial's figure lie close together, which looks like a good result. But
# tomorrow's price is almost always close to today's, so *any* forecast that stays near the last known
# price produces such a figure. The honest reference is the **naive forecast "tomorrow = today"**, which
# needs no model at all. The errors are measured in dollars:
#
# * **RMSE** and **MAE** — root mean squared and mean absolute error;
# * **direction** — how often the forecast is on the right side of today's price (does it say "up" when
#   the price goes up?). The naive forecast predicts no change, so it has no direction; guessing gives 50 %.

# %%
actual = y_test_scaled[:, 0]
previous = to_dollars(X_test[:, -1])                       # the last price in each input window = "today"
LSTM_A = price_metrics(predictions[:, 0], actual, previous)
NAIVE = price_metrics(previous, actual, previous)

print(f"{'forecast for the next day':34s}{'RMSE':>9s}{'MAE':>9s}{'MAPE':>8s}{'direction':>11s}")
print(f"{'naive: tomorrow = today':34s}{'$%.2f' % NAIVE['rmse']:>9s}{'$%.2f' % NAIVE['mae']:>9s}{NAIVE['mape']:7.2f}%{'—':>11s}")
print(f"{f'LSTM (tutorial, {EPOCHS} epochs)':34s}{'$%.2f' % LSTM_A['rmse']:>9s}{'$%.2f' % LSTM_A['mae']:>9s}{LSTM_A['mape']:7.2f}%{LSTM_A['direction']:11.1%}")
up_days = float(np.mean(actual > previous))
print(f"\nshare of test days on which the price rose: {up_days:.1%}")

bias = predictions[:, 0] - actual
high = actual > data[:train_size].max()
print(f"mean error (prediction − actual) in US$: {bias.mean():+.2f} overall | {bias[~high].mean():+.2f} on days within the training price range"
      f" | {bias[high].mean():+.2f} on the {int(high.sum())} days above it")

# correlation of the LSTM forecast with today's and with tomorrow's price change
lag_same = np.corrcoef(predictions[1:, 0] - predictions[:-1, 0], actual[1:] - actual[:-1])[0, 1]
lag_prev = np.corrcoef(predictions[1:, 0] - predictions[:-1, 0], previous[1:] - previous[:-1])[0, 1]
print(f"day-to-day changes of the forecast: correlation {lag_same:+.2f} with the change it should predict, {lag_prev:+.2f} with the change of the day before")

# %% [markdown]
# ## Part B — Task 1: compare the LSTM with a Simple RNN
#
# The same network is built with `SimpleRNN` layers instead of `LSTM` layers (`nn.RNN` in PyTorch);
# everything else is unchanged. Because one training run of such a small network depends noticeably on
# the random initialisation, **each model is trained with five seeds**, for 30 epochs, and the test error
# is recorded after every epoch. The tutorial's setting (10 epochs) is read from the same runs.
#
# One more variant addresses a flaw of the tutorial's preprocessing: the scaler is fitted on **all**
# prices, including the test period, so the highest future price is already known to the preprocessing
# (information leakage). The LSTM is therefore also trained with a scaler fitted on the training prices
# only.

# %%
SEEDS = [0] if QUICK else [0, 1, 2, 3, 4]
LONG_EPOCHS = 3 if QUICK else 30
MARK = min(10, LONG_EPOCHS)                                  # the tutorial's number of epochs

RUNS = {}
for name, cell in [("LSTM", "lstm"), ("Simple RNN", "rnn")]:
    RUNS[name] = []
    for seed in SEEDS:
        seed_everything(seed)
        net = PriceModel(cell).to(device)
        RUNS[name].append(fit_price(net, X_train, y_train, X_test, y_test, epochs=LONG_EPOCHS, keep_epochs=(MARK,), verbose=False))
    params = count(net)
    r = np.array([h["test_rmse"] for h in RUNS[name]])
    print(f"{name:11s} {params:6,} parameters | {np.mean([h['seconds'] for h in RUNS[name]]) / LONG_EPOCHS:.2f}s per epoch | "
          f"test RMSE after {MARK} epochs: ${r[:, MARK - 1].mean():.2f} ({r[:, MARK - 1].min():.2f}–{r[:, MARK - 1].max():.2f}) | "
          f"after {LONG_EPOCHS} epochs: ${r[:, -1].mean():.2f} ({r[:, -1].min():.2f}–{r[:, -1].max():.2f})")
    RUNS[name + " params"] = params

# The LSTM with a scaler that has only seen the training prices
scaler_train = MinMaxScaler().fit(data[:train_size])
scaled_clean = scaler_train.transform(data)
Xc_train, yc_train = create_sequences(scaled_clean[:train_size], sequence_length)
Xc_test, yc_test = create_sequences(scaled_clean[train_size:], sequence_length)
RUNS["LSTM, scaler fitted on training data only"] = []
for seed in SEEDS:
    seed_everything(seed)
    net = PriceModel("lstm").to(device)
    RUNS["LSTM, scaler fitted on training data only"].append(
        fit_price(net, Xc_train, yc_train, Xc_test, yc_test, epochs=LONG_EPOCHS, used_scaler=scaler_train, keep_epochs=(MARK,), verbose=False))
print(f"\nlargest scaled input in the test period: {scaled_data[train_size:].max():.2f} with the tutorial's scaler, "
      f"{scaled_clean[train_size:].max():.2f} with the training-only scaler (training data: at most "
      f"{scaled_data[:train_size].max():.2f} and {scaled_clean[:train_size].max():.2f})")

MODELS_B = ["LSTM", "Simple RNN", "LSTM, scaler fitted on training data only"]
print(f"\ntest set, errors in US$, mean of {len(SEEDS)} seeds (min – max)")
print(f"{'':44s}{'RMSE after ' + str(MARK) + ' epochs':>24s}{'RMSE after ' + str(LONG_EPOCHS) + ' epochs':>24s}{'MAE after ' + str(LONG_EPOCHS):>14s}{'direction':>11s}")
print(f"{'naive: tomorrow = today':44s}{NAIVE['rmse']:24.2f}{NAIVE['rmse']:24.2f}{NAIVE['mae']:14.2f}{'—':>11s}")
TABLE_B = {}
for name in MODELS_B:
    r = np.array([h["test_rmse"] for h in RUNS[name]])
    mae = np.mean([h["test_mae"][-1] for h in RUNS[name]])
    direction = np.mean([h["test_direction"][-1] for h in RUNS[name]])
    TABLE_B[name] = {"rmse_mark": [r[:, MARK - 1].mean(), r[:, MARK - 1].min(), r[:, MARK - 1].max()],
                     "rmse_long": [r[:, -1].mean(), r[:, -1].min(), r[:, -1].max()], "mae_long": mae, "direction_long": direction}
    print(f"{name:44s}{f'{r[:, MARK - 1].mean():.2f} ({r[:, MARK - 1].min():.2f}–{r[:, MARK - 1].max():.2f})':>24s}"
          f"{f'{r[:, -1].mean():.2f} ({r[:, -1].min():.2f}–{r[:, -1].max():.2f})':>24s}{mae:14.2f}{direction:11.1%}")
print(f"\nseed runs that beat the naive forecast after {LONG_EPOCHS} epochs: " + ", ".join(
    f"{name}: {sum(h['test_rmse'][-1] < NAIVE['rmse'] for h in RUNS[name])} of {len(SEEDS)}" for name in MODELS_B))

# %%
fig, axes = plt.subplots(1, 2, figsize=(13, 4))
epochs_axis = np.arange(1, LONG_EPOCHS + 1)
for k, name in enumerate(["LSTM", "Simple RNN"]):
    r = np.array([h["test_rmse"] for h in RUNS[name]])
    axes[0].fill_between(epochs_axis, r.min(0), r.max(0), color=PALETTE[k], alpha=0.18, linewidth=0)
    axes[0].plot(epochs_axis, r.mean(0), color=PALETTE[k], label=f"{name} (mean and range of {len(SEEDS)} seeds)")
axes[0].axhline(NAIVE["rmse"], color="#555555", linestyle="--", linewidth=1.4, label="naive: tomorrow = today")
axes[0].axvline(MARK, color="#999999", linestyle=":", linewidth=1)
axes[0].set(xlabel="epoch", ylabel="test RMSE (US$)", title="Next-day forecast error on the test period", ylim=(0, None))
axes[0].text(MARK + 0.3, axes[0].get_ylim()[1] * 0.6, f"tutorial: {MARK} epochs", fontsize=8.5, color="#666666", va="top")
axes[0].xaxis.set_major_locator(plt.MaxNLocator(integer=True))
axes[0].legend(frameon=False, fontsize=8.5, loc="upper right")

window = slice(-60, None)                                    # the last 60 trading days of the test period
days = test_dates[sequence_length:][window]
axes[1].plot(days, actual[window], color="#333333", label="actual price")
axes[1].plot(days, previous[window], color="#999999", linestyle="--", linewidth=1.5, label="naive: yesterday's price")
axes[1].plot(days, RUNS["LSTM"][0]["predictions"][MARK][window], color=PALETTE[0], label=f"LSTM ({MARK} epochs, seed 0)")
axes[1].plot(days, RUNS["Simple RNN"][0]["predictions"][MARK][window], color=PALETTE[1], label=f"Simple RNN ({MARK} epochs, seed 0)")
axes[1].set(ylabel="closing price (US$)", title="The last 60 trading days of the test period")
axes[1].tick_params(axis="x", labelrotation=30)
axes[1].legend(frameon=False, fontsize=8.5)
fig.tight_layout()
fig.savefig(OUT / "lstm_vs_simple_rnn_stock.png")
plt.show()

# %% [markdown]
# ## Part C — Task 2: an LSTM for sentiment analysis
#
# **Data:** the IMDB film-review data set (Maas et al., 2011): 25 000 training and 25 000 test reviews,
# half positive and half negative. 5 000 training reviews are set aside for validation.
#
# **Preprocessing:** lower-case, split into words, keep the 20 000 most frequent words of the training
# reviews (all others become `<unk>`), and cut every longer review to its **last** 200 words (this is
# also what Keras' `pad_sequences` does by default).
#
# **Model** (a **many-to-one** RNN): `Embedding(20 000, 100)` → `LSTM(128)` → `Dropout(0.3)` →
# `Dense(1)` with a sigmoid; the state after the last word of the review is used for the decision.
# Loss: binary cross-entropy, optimiser: Adam.
#
# Two other models are trained in exactly the same way for comparison:
#
# * the same network with a **Simple RNN** instead of the LSTM (continuing Task 1);
# * an **average of the word embeddings** → `Dense(1)`: a model that sees which words occur but not
#   their order — the reference for what word order adds.
#
# Each is trained with three seeds for 10 epochs with batch size 32; for every run the epoch with the
# best validation accuracy is the one evaluated on the test set.
#
# Two of these settings were chosen in a preliminary run on the validation set, which is not part of
# this notebook: keeping the last 200 words instead of the first 200 (LSTM validation accuracy 0.855
# against 0.845 with otherwise equal settings), and 10 epochs instead of 6 (the LSTM was still
# improving after 6).

# %%
def read_reviews(path):
    labels, texts = [], []
    with open(path, encoding="utf-8") as f:
        for line in f:
            label, text = line.rstrip("\n").split("\t", 1)
            labels.append(int(label))
            texts.append(text)
    return texts, labels


def tokenize(text):
    return re.findall(r"[a-z0-9']+", text.lower())


train_texts, train_labels = read_reviews(DATA / "imdb" / "train.tsv")
test_texts, test_labels = read_reviews(DATA / "imdb" / "test.tsv")

order = np.random.default_rng(0).permutation(len(train_texts))
if QUICK:
    order = order[:3000]
    test_texts, test_labels = test_texts[::25], test_labels[::25]
n_val = 500 if QUICK else 5000
val_idx, train_idx = order[:n_val], order[n_val:]

train_tokens = [tokenize(train_texts[i]) for i in train_idx]
val_tokens = [tokenize(train_texts[i]) for i in val_idx]
test_tokens = [tokenize(t) for t in test_texts]

VOCAB_SIZE, MAX_LEN = 20000, 200
word_counts = Counter(w for tokens in train_tokens for w in tokens)
itos = ["<pad>", "<unk>"] + [w for w, _ in word_counts.most_common(VOCAB_SIZE - 2)]
stoi = {w: i for i, w in enumerate(itos)}


def encode_reviews(token_lists):
    x = torch.zeros(len(token_lists), MAX_LEN, dtype=torch.long)
    lengths = torch.zeros(len(token_lists), dtype=torch.long)
    for i, tokens in enumerate(token_lists):
        ids = [stoi.get(w, 1) for w in tokens[-MAX_LEN:]] or [1]        # the last MAX_LEN words
        x[i, :len(ids)] = torch.tensor(ids)
        lengths[i] = len(ids)
    return x.to(device), lengths


Xs_train, Ls_train = encode_reviews(train_tokens)
Xs_val, Ls_val = encode_reviews(val_tokens)
Xs_test, Ls_test = encode_reviews(test_tokens)
ys_train = torch.tensor([train_labels[i] for i in train_idx], dtype=torch.float32, device=device)
ys_val = torch.tensor([train_labels[i] for i in val_idx], dtype=torch.float32, device=device)
ys_test = torch.tensor(test_labels, dtype=torch.float32, device=device)

full_lengths = np.array([len(t) for t in test_tokens])
known = sum(word_counts[w] for w in itos[2:]) / sum(word_counts.values())
print(f"reviews: train {len(train_tokens):,} | validation {len(val_tokens):,} | test {len(test_tokens):,}")
print(f"positive share: train {ys_train.mean().item():.3f} | validation {ys_val.mean().item():.3f} | test {ys_test.mean().item():.3f}")
print(f"different words in the training reviews: {len(word_counts):,}; the {VOCAB_SIZE:,} kept cover {known:.1%} of all words")
print(f"review length: median {int(np.median(full_lengths))} words, mean {full_lengths.mean():.0f}, longest {full_lengths.max()}; "
      f"{(full_lengths > MAX_LEN).mean():.0%} of the test reviews are cut to their last {MAX_LEN} words")
print("\nexample (label", int(ys_train[0].item()), "):", " ".join(train_tokens[0][:40]), "…")

# %%
class SentimentRNN(nn.Module):
    def __init__(self, cell="lstm", vocab_size=VOCAB_SIZE, embedding_dim=100, units=128, dropout=0.3):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=0)
        self.rnn = {"lstm": nn.LSTM, "rnn": nn.RNN}[cell](embedding_dim, units, batch_first=True)
        self.dropout = nn.Dropout(dropout)
        self.dense = nn.Linear(units, 1)

    def forward(self, x, lengths):
        packed = pack_padded_sequence(self.embedding(x), lengths.cpu(), batch_first=True, enforce_sorted=False)
        _, state = self.rnn(packed)                                    # the state after the last real word
        hidden = state[0][-1] if isinstance(state, tuple) else state[-1]
        return self.dense(self.dropout(hidden)).squeeze(1)             # one score (logit) per review


class AverageEmbedding(nn.Module):
    """Mean of the word vectors -> Dense(1). Knows which words occur, not in which order."""

    def __init__(self, vocab_size=VOCAB_SIZE, embedding_dim=100, dropout=0.3):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=0)
        self.dropout = nn.Dropout(dropout)
        self.dense = nn.Linear(embedding_dim, 1)

    def forward(self, x, lengths):
        mean = self.embedding(x).sum(1) / lengths.to(x.device).unsqueeze(1)
        return self.dense(self.dropout(mean)).squeeze(1)


def build_sentiment(kind):
    return AverageEmbedding() if kind == "average" else SentimentRNN(kind)


@torch.no_grad()
def sentiment_logits(net, x, lengths, batch_size=500):
    net.eval()
    return torch.cat([net(x[i:i + batch_size], lengths[i:i + batch_size]) for i in range(0, len(x), batch_size)])


def train_sentiment(kind, seed=0, epochs=10, batch_size=32, lr=1e-3, verbose=False):
    seed_everything(seed)
    net = build_sentiment(kind).to(device)
    optimizer = torch.optim.Adam(net.parameters(), lr=lr)
    history = {"loss": [], "val_accuracy": []}
    best_accuracy, best_state = -1.0, None
    start = time.time()
    for epoch in range(1, epochs + 1):
        net.train()
        order = torch.randperm(len(Xs_train), device=device)
        total = 0.0
        for i in range(0, len(order), batch_size):
            idx = order[i:i + batch_size]
            loss = F.binary_cross_entropy_with_logits(net(Xs_train[idx], Ls_train[idx.cpu()]), ys_train[idx])
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 5.0)
            optimizer.step()
            total += loss.item() * len(idx)
        accuracy = ((sentiment_logits(net, Xs_val, Ls_val) > 0).float() == ys_val).float().mean().item()
        history["loss"].append(total / len(Xs_train))
        history["val_accuracy"].append(accuracy)
        if accuracy > best_accuracy:
            best_accuracy, best_state = accuracy, {k: v.clone() for k, v in net.state_dict().items()}
        if verbose:
            print(f"Epoch {epoch}/{epochs} - loss: {history['loss'][-1]:.4f} - val_accuracy: {accuracy:.4f}")
    history["seconds"] = time.time() - start
    net.load_state_dict(best_state)
    correct = ((sentiment_logits(net, Xs_test, Ls_test) > 0).float() == ys_test).cpu().numpy()
    history.update(best_epoch=int(np.argmax(history["val_accuracy"])) + 1, test_accuracy=float(correct.mean()))
    return net, history, correct


S_EPOCHS = 1 if QUICK else 10
S_SEEDS = [0] if QUICK else [0, 1, 2]
KINDS = {"LSTM": "lstm", "Simple RNN": "rnn", "Average of word embeddings (no word order)": "average"}

print("=== LSTM, seed 0 ===")
SENT, SENT_NETS, CORRECT = {}, {}, {}
for name, kind in KINDS.items():
    SENT[name], CORRECT[name] = [], []
    for seed in S_SEEDS:
        net, hist, correct = train_sentiment(kind, seed=seed, epochs=S_EPOCHS, verbose=(name == "LSTM" and seed == 0))
        SENT[name].append(hist)
        CORRECT[name].append(correct)
        if seed == 0:
            SENT_NETS[name] = net
    SENT[name + " params"] = count(net)

print(f"\ntest accuracy on {len(ys_test):,} reviews, mean of {len(S_SEEDS)} seeds (min – max); guessing gives 50 %")
print(f"{'model':46s}{'parameters':>12s}{'test accuracy':>26s}{'best epoch':>12s}{'time per epoch':>16s}")
TABLE_C = {}
for name in KINDS:
    acc = np.array([h["test_accuracy"] for h in SENT[name]])
    TABLE_C[name] = {"mean": acc.mean(), "min": acc.min(), "max": acc.max(), "params": SENT[name + " params"],
                     "seconds_per_epoch": float(np.mean([h["seconds"] for h in SENT[name]]) / S_EPOCHS)}
    print(f"{name:46s}{SENT[name + ' params']:12,}{acc.mean():13.1%} ({acc.min():.1%}–{acc.max():.1%})"
          f"{'/'.join(str(h['best_epoch']) for h in SENT[name]):>12s}{TABLE_C[name]['seconds_per_epoch']:15.1f}s")

# %%
fig, axes = plt.subplots(1, 2, figsize=(13, 3.9))
ep = np.arange(1, S_EPOCHS + 1)
for k, name in enumerate(KINDS):
    runs = np.array([h["val_accuracy"] for h in SENT[name]])
    axes[0].fill_between(ep, runs.min(0), runs.max(0), color=PALETTE[k], alpha=0.18, linewidth=0)
    axes[0].plot(ep, runs.mean(0), color=PALETTE[k], marker="o", markersize=5, label=name)
axes[0].set(xlabel="epoch", ylabel="validation accuracy", title=f"Validation accuracy (mean and range of {len(S_SEEDS)} seeds)", ylim=(0.45, 1.0))
axes[0].xaxis.set_major_locator(plt.MaxNLocator(integer=True))
axes[0].legend(frameon=False, fontsize=8.5, loc="lower right")

BUCKETS = [("up to 100 words", full_lengths <= 100), ("101 – 200 words", (full_lengths > 100) & (full_lengths <= 200)),
           (f"more than {MAX_LEN} words (cut)", full_lengths > MAX_LEN)]
BY_LENGTH = {name: [float(np.mean([c[mask].mean() for c in CORRECT[name]])) for _, mask in BUCKETS] for name in KINDS}
positions = np.arange(len(BUCKETS))
for k, name in enumerate(KINDS):
    bars = axes[1].bar(positions + (k - 1) * 0.27, BY_LENGTH[name], 0.25, color=PALETTE[k], label=name)
    for x_, v in zip(positions + (k - 1) * 0.27, BY_LENGTH[name]):
        axes[1].text(x_, v + 0.008, f"{v:.0%}", ha="center", fontsize=8, color="#333333")
axes[1].set_xticks(positions, [f"{label}\n{int(mask.sum()):,} reviews" for label, mask in BUCKETS], fontsize=9)
axes[1].set(ylabel="test accuracy", title="Test accuracy by length of the review", ylim=(0, 1.0))
axes[1].grid(axis="x", visible=False)
fig.tight_layout()
fig.savefig(OUT / "sentiment_results.png")
plt.show()

print("test accuracy by review length:")
for name in KINDS:
    print(f"    {name:46s}" + " | ".join(f"{label}: {v:.1%}" for (label, _), v in zip(BUCKETS, BY_LENGTH[name])))

# %% [markdown]
# ### The trained models on new sentences
# The number is the predicted probability that the sentence is positive. The last two pairs contain
# exactly the same words in a different order.

# %%
OWN_SENTENCES = [
    "This movie was absolutely wonderful, I loved every minute of it",
    "What a waste of time, the plot was boring and the acting was terrible",
    "The film was not good",
    "The film was not bad at all",
    "I expected it to be terrible but it turned out to be great",
    "I expected it to be great but it turned out to be terrible",
    "The beginning is awful and slow but the ending is brilliant",
    "The beginning is brilliant but the ending is awful and slow",
]
own_x, own_l = encode_reviews([tokenize(s) for s in OWN_SENTENCES])
OWN = {name: torch.sigmoid(sentiment_logits(SENT_NETS[name], own_x, own_l)).cpu().numpy() for name in KINDS}
print(f"{'predicted probability that the sentence is positive':72s}{'LSTM':>8s}{'Simple RNN':>13s}{'Average':>10s}")
for i, sentence in enumerate(OWN_SENTENCES):
    print(f"{sentence:72s}" + "".join(f"{OWN[name][i]:{w}.2f}" for name, w in zip(KINDS, (8, 13, 10))))

# %% [markdown]
# ## Part D — Summary

# %%
print("Next-day GOOGL price, test period (RMSE in US$, lower is better)")
print(f"  {'naive: tomorrow = today':44s} {NAIVE['rmse']:.2f}")
for name in MODELS_B:
    t = TABLE_B[name]
    print(f"  {name:44s} {t['rmse_mark'][0]:.2f} after {MARK} epochs | {t['rmse_long'][0]:.2f} after {LONG_EPOCHS} epochs   (mean of {len(SEEDS)} seeds)")
print("\nIMDB sentiment, test accuracy (higher is better)")
for name in KINDS:
    print(f"  {name:44s} {TABLE_C[name]['mean']:.1%}   (mean of {len(S_SEEDS)} seeds)")

if not QUICK:
    summary = {
        "stock": {"naive": NAIVE, "lstm_tutorial_run": LSTM_A, "next_day_price": float(next_day_price[0][0]), "last_close": float(data[-1, 0]),
                  "table": TABLE_B, "params": {n: RUNS[n + " params"] for n in ("LSTM", "Simple RNN")},
                  "test_rmse_per_epoch": {n: [h["test_rmse"] for h in RUNS[n]] for n in MODELS_B}},
        "sentiment": {"table": TABLE_C, "by_length": BY_LENGTH, "bucket_sizes": [int(m.sum()) for _, m in BUCKETS],
                      "val_accuracy": {n: [h["val_accuracy"] for h in SENT[n]] for n in KINDS},
                      "own_sentences": {n: [float(v) for v in OWN[n]] for n in KINDS}},
    }
    (OUT / "results.json").write_text(json.dumps(summary, indent=1))

# %% [markdown]
# ## Conclusions
#
# **The tutorial (Part A).** The LSTM (two layers of 50 units, 32,301 parameters) trained for 10 epochs
# produces the figure the tutorial aims for: the predicted curve follows the actual GOOGL price through
# the whole test period, and the predicted next-day price is $167.08 (last known close: $167.64).
#
# Measured against the simplest possible forecast, the result looks different:
#
# | Next-day forecast, 691 test days | RMSE | MAE | Direction correct |
# |---|---|---|---|
# | Naive: tomorrow = today (no model) | **$2.54** | **$1.87** | — |
# | LSTM, tutorial settings (this run) | $4.88 | $3.95 | 49.9 % |
#
# * **The LSTM's error is almost twice that of repeating yesterday's price.** The curves lie close
#   together only because tomorrow's price is always close to today's.
# * **It does not predict the direction.** It is on the right side of today's price on 49.9 % of the
#   days, which is a coin toss (the price rose on 53 % of the days).
# * **The forecast is a smoothed, delayed copy of the past.** Its day-to-day changes correlate with the
#   price change of the day *before* (+0.22), not with the change it is supposed to predict (−0.06). The
#   close-up of the last 60 days shows it trailing behind the price and missing the peaks.
# * **It cannot extrapolate.** On 177 of the 691 forecast days the price is higher than any price in
#   the training period (above $148.31). On those days the LSTM is $3.50 too low on average; on the
#   other days it is $0.63 too high.
#
# **Task 1 — LSTM compared with a Simple RNN** (same network, recurrent layers exchanged; test RMSE in
# US$, mean of 5 seeds with the lowest and highest seed):
#
# | Model | Parameters | After 10 epochs | After 30 epochs |
# |---|---|---|---|
# | Naive: tomorrow = today | 0 | 2.54 | 2.54 |
# | LSTM | 32,301 | 5.16 (4.77–5.70) | 3.93 (3.76–4.18) |
# | Simple RNN | 9,051 | **4.02** (3.79–4.35) | **3.20** (3.08–3.31) |
# | LSTM, scaler fitted on the training prices only | 32,301 | 5.18 (4.71–5.51) | 3.93 (3.74–4.28) |
#
# * **On this task the Simple RNN is better than the LSTM**, after 10 and after 30 epochs, and the
#   ranges of the five seeds do not overlap. It has 3.6 times fewer parameters and takes the same time
#   per epoch (0.22 s against 0.25 s).
# * A likely reason: tomorrow's price depends almost entirely on the last few prices. Nothing has to
#   be remembered over many steps, so the LSTM's gates have nothing to contribute here, and the larger
#   model needs longer to learn what amounts to "repeat the last value".
# * **Neither model beats the naive forecast** — in none of the 15 training runs, at any number of
#   epochs. Both approach it from above as training goes on. Past prices alone give these networks
#   nothing to predict a daily change from.
# * **The scaler.** The tutorial fits `MinMaxScaler` on all prices, including the test period, which
#   lets information about the future into the preprocessing. Fitting it on the training prices only
#   changes nothing measurable here (5.18 against 5.16, 3.93 against 3.93). It should still be done
#   that way; the flaw just is not what limits this model.
#
# **Task 2 — LSTM for sentiment analysis** (IMDB film reviews, 20 000 training / 5 000 validation /
# 25 000 test reviews, last 200 words of each review, 10 epochs, mean of 3 seeds):
#
# | Model | Parameters | Test accuracy | Time per epoch |
# |---|---|---|---|
# | LSTM (Embedding 100 → LSTM 128 → Dense 1) | 2.12 M | 85.8 % (85.1–86.2) | 12.5 s |
# | Simple RNN, same sizes | 2.03 M | 77.6 % (76.0–79.1) | 12.5 s |
# | Average of the word embeddings (no word order) | 2.00 M | **87.5 %** (87.4–87.6) | 1.1 s |
#
# * **The LSTM classifies 85.8 % of the test reviews correctly**, against 50 % for guessing.
# * **Here the LSTM is clearly better than the Simple RNN** (+8 points, and less variation between
#   seeds) — the opposite of the stock task. A review is up to 200 words long and the words that decide
#   the sentiment can be anywhere in it. This is the situation the cell state and gates were designed
#   for; the Simple RNN overwrites its state at every word.
# * **A model that ignores word order is still the most accurate, and eleven times faster.** For most
#   reviews it is enough to know which words occur. The LSTM also overfits: its training loss falls to
#   0.05 while its validation accuracy stays near 0.86 from epoch 6 on.
# * **What word order adds shows on sentences built to need it.** The averaging model gives *The film
#   was not good* a probability of 0.97 of being positive and *The film was not bad at all* 0.00, and it
#   necessarily gives the same answer to two sentences with the same words in a different order. The
#   LSTM gets both negations right (0.20 and 0.66) and separates *the beginning is awful … but the
#   ending is brilliant* (0.97) from its reverse (0.00). It is wrong on one of the eight sentences
#   (*I expected it to be great but it turned out to be terrible*: 0.79).
# * All three models are a little worse on reviews longer than 200 words, which are cut (LSTM 84.1 %
#   against 87.5 % for reviews of up to 100 words).
#
# **Limits of these numbers.** The stock experiment uses one share and one split in time; as in the
# tutorial, the "validation" data is the test data, so the per-epoch test errors show the trend and
# must not be used to pick a stopping point. The comparison says that these two networks, given only
# past closing prices, do not beat the naive forecast — not that no model could. For the sentiment
# task, two settings (which 200 words to keep, the number of epochs) were chosen on the validation set
# in a preliminary run; layer sizes and dropout were not tuned for any of the three models, so the
# 1.7-point gap between the LSTM and the averaging model could change with tuning. The eight
# hand-written sentences illustrate a difference between the models; they are not a measurement.
