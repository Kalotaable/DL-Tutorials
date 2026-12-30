# %% [markdown]
# # Tutorial 14_A — Building a Simple RNN for Named Entity Recognition (PyTorch)
#
# **Objectives:** understand the architecture of an RNN, implement it and visualise the results.
#
# Named entity recognition (NER) gives every word of a sentence a label: `PERSON`, `LOCATION`,
# `ORGANIZATION`, or `O` for "not an entity". It is a **many-to-many** RNN task: one input word, one
# output label, at every time step.
#
# The tutorial code is Keras; it is ported to PyTorch here, like the previous tutorials.
#
# | Part | Content |
# |---|---|
# | A | The tutorial: the two example sentences, the Simple RNN, training, a new sentence — and what goes wrong |
# | B | Task 1: make your own data set and test it with the model |
# | C | Task 2: change the number of units, the epochs and the learning rate |
# | D | Names the model has never seen: what a one-directional RNN cannot do |
# | E | Summary |

# %% [markdown]
# ## Part A — the tutorial in PyTorch
# ### Import libraries
# The Keras helpers the tutorial uses (`Tokenizer`, `pad_sequences`) and scikit-learn's `LabelEncoder`
# are a few lines each; they are re-implemented below with the same behaviour and the same defaults,
# so that the tutorial code can be followed line by line.

# %%
import json
import os
import random
import time
from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn

QUICK = os.environ.get("QUICK") == "1"          # smoke-test switch: fewer epochs and seeds
device = torch.device("cpu")                    # the models are tiny: the CPU is fast enough and gives reproducible numbers
torch.set_num_threads(4)
print("torch", torch.__version__, "| device:", device)


def seed_everything(seed=0):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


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


class Tokenizer:
    """keras.preprocessing.text.Tokenizer: lower-cases, strips punctuation, numbers words by frequency (1 = most frequent)."""
    FILTERS = '!"#$%&()*+,-./:;<=>?@[\\]^_`{|}~\t\n'

    def __init__(self, lower=True):
        self.lower, self.word_index, self.index_word = lower, {}, {}

    def _split(self, text):
        text = text.lower() if self.lower else text
        return text.translate(str.maketrans(self.FILTERS, " " * len(self.FILTERS))).split()

    def fit_on_texts(self, texts):
        counts = Counter(w for t in texts for w in self._split(t))
        for i, (w, _) in enumerate(sorted(counts.items(), key=lambda kv: -kv[1]), start=1):   # stable: ties keep first-seen order
            self.word_index[w], self.index_word[i] = i, w

    def texts_to_sequences(self, texts):
        return [[self.word_index[w] for w in self._split(t) if w in self.word_index] for t in texts]   # unknown words are dropped


def pad_sequences(sequences, maxlen=None, padding="pre", truncating="pre", value=0):
    """keras.preprocessing.sequence.pad_sequences with its defaults (note: truncating='pre')."""
    maxlen = maxlen or max(len(s) for s in sequences)
    out = np.full((len(sequences), maxlen), value, dtype=np.int64)
    for i, s in enumerate(sequences):
        s = list(s)
        if len(s) > maxlen:
            s = s[-maxlen:] if truncating == "pre" else s[:maxlen]
        if padding == "post":
            out[i, :len(s)] = s
        else:
            out[i, maxlen - len(s):] = s
    return out


class LabelEncoder:
    """sklearn.preprocessing.LabelEncoder: classes are sorted alphabetically and numbered from 0."""

    def fit(self, labels):
        self.classes_ = sorted(set(labels))
        return self

    def transform(self, labels):
        return [self.classes_.index(l) for l in labels]

    def inverse_transform(self, ids):
        return [self.classes_[int(i)] for i in ids]

# %% [markdown]
# ### Prepare the dataset
# The tutorial's two sentences and labels, exactly as given.

# %%
# Sample data
sentences = [
    "Barack Obama was born in Hawaii",
    "Google is based in Mountain View",
]

labels = [
    ["PERSON", "PERSON", "O", "O", "O", "LOCATION", "O"],       # Labels for the first sentence
    ["ORGANIZATION", "O", "O", "O", "LOCATION", "O"],           # Labels for the second sentence
]

# Tokenizing the sentences (converting words into integers)
tokenizer = Tokenizer(lower=True)
tokenizer.fit_on_texts(sentences)
X = tokenizer.texts_to_sequences(sentences)

# Padding the sequences to have the same length
X = pad_sequences(X, padding="post")

# Encode the labels
label_encoder = LabelEncoder()
label_encoder.fit(["O", "PERSON", "LOCATION", "ORGANIZATION"])

# Convert labels to numerical values
y = [label_encoder.transform(label) for label in labels]

# Pad the labels so that they match the shape of the input sequences (X)
y = pad_sequences(y, padding="post", maxlen=X.shape[1])

# Reshape y to match the shape of the input sequence (for time-step labeling)
y = np.expand_dims(y, -1)

print("word index:", tokenizer.word_index)
print("label classes:", dict(enumerate(label_encoder.classes_)))
print("X shape", X.shape, "| y shape", y.shape)
print(X)

# %% [markdown]
# Before training, it is worth looking at **which label each word actually ended up with**:

# %%
for s in range(len(sentences)):
    print(sentences[s])
    for w, l in zip(X[s], y[s, :, 0]):
        print(f"    {tokenizer.index_word[w]:10s} -> {label_encoder.classes_[l]}")

# %% [markdown]
# **Two labelling problems in the tutorial data** (visible above):
#
# 1. The first sentence has 6 words but 7 labels (the last `O` was meant for the full stop, which the
#    tokenizer removes). `pad_sequences(..., maxlen=6)` has to cut one label, and its default
#    `truncating='pre'` cuts the **first** one. All labels of sentence 1 shift by one position:
#    *obama* becomes `O`, *in* becomes `LOCATION`, *hawaii* becomes `O`.
# 2. In the second sentence *Mountain View* is two words but has one `LOCATION` label, so *view* is
#    labelled `O`.
#
# A third issue would appear with sentences of different length: labels are padded with 0, and class 0
# is `LOCATION` (the classes are sorted alphabetically), so padding positions would be trained as
# locations.
#
# ### Build the RNN model
# `Embedding(vocab, 50)` → `SimpleRNN(50, return_sequences=True)` → `Dropout(0.1)` →
# `TimeDistributed(Dense(4, softmax))`. In PyTorch, `nn.RNN` is the Simple RNN
# ($h_t = \tanh(W x_t + U h_{t-1} + b)$), a `Linear` layer applied to a `(batch, time, features)` tensor
# is already "time-distributed", and the softmax is part of the cross-entropy loss.

# %%
class RNNTagger(nn.Module):
    def __init__(self, vocab_size, num_labels, embedding_dim=50, units=50, dropout=0.1, bidirectional=False):
        super().__init__()
        # Embedding layer: convert words into dense vectors
        self.embedding = nn.Embedding(vocab_size, embedding_dim)
        # Simple RNN layer (return_sequences=True: one output per time step)
        self.rnn = nn.RNN(embedding_dim, units, batch_first=True, bidirectional=bidirectional)
        # Dropout to avoid overfitting
        self.dropout = nn.Dropout(dropout)
        # TimeDistributed Dense layer for making predictions at each time step
        self.dense = nn.Linear(units * (2 if bidirectional else 1), num_labels)

    def forward(self, x):
        h, _ = self.rnn(self.embedding(x))
        return self.dense(self.dropout(h))            # logits: (batch, time, num_labels)


count = lambda m: sum(p.numel() for p in m.parameters())
seed_everything(0)
model = RNNTagger(vocab_size=len(tokenizer.word_index) + 1, num_labels=len(label_encoder.classes_))
print(model)
print(f"\nparameters: {count(model):,}")
print("output for X:", tuple(model(torch.from_numpy(X)).shape), "= (sentences, time steps, labels)")

# %% [markdown]
# ### Train the model
# `compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])` and
# `fit(X, y, epochs=3, batch_size=2)`.

# %%
def fit_tutorial(model, X, y, epochs, lr=1e-3, verbose=True):
    X_t, y_t = torch.from_numpy(X), torch.from_numpy(y[..., 0])
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    for epoch in range(1, epochs + 1):
        model.train()
        logits = model(X_t)                                    # batch_size=2: both sentences in one batch
        loss = nn.functional.cross_entropy(logits.reshape(-1, logits.shape[-1]), y_t.reshape(-1))
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        acc = (logits.argmax(-1) == y_t).float().mean().item()
        if verbose and (epochs <= 10 or epoch % (epochs // 10) == 0):
            print(f"Epoch {epoch}/{epochs} - loss: {loss.item():.4f} - accuracy: {acc:.4f}")


# Train the model
fit_tutorial(model, X, y, epochs=3)

# %% [markdown]
# ### Test the model with a new sentence

# %%
# Test with a new sentence
test_sentence = ["Barack Obama went to Hawaii"]
test_sequence = tokenizer.texts_to_sequences(test_sentence)
test_sequence = pad_sequences(test_sequence, padding="post", maxlen=X.shape[1])

# Predicting the NER labels for the test sentence
model.eval()
with torch.no_grad():
    predictions = model(torch.from_numpy(test_sequence)).softmax(-1).numpy()

# Decode predictions
decoded_predictions = label_encoder.inverse_transform(np.argmax(predictions, axis=-1)[0])

# Display results
for word, label in zip(test_sentence[0].split(), decoded_predictions):
    print(f"Word: {word} - Predicted Label: {label}")

print("\nwhat the model was actually given:", test_sequence[0], "=",
      [tokenizer.index_word.get(i, "<padding>") for i in test_sequence[0]])

# %% [markdown]
# **What this output shows.** Three epochs on two sentences change the randomly initialised weights
# very little, so the predictions are close to arbitrary. And the printed pairs are **misaligned**: *went*
# and *to* are not in the vocabulary, the tokenizer silently drops them, and the model receives
# `barack obama hawaii <pad> <pad> <pad>`. The loop then pairs the third word of the sentence (*went*)
# with the prediction for *hawaii*, and *to* and *Hawaii* with predictions for padding.
#
# ### The tutorial example with these problems fixed
# * labels aligned word by word (6 labels for 6 words; *Mountain* and *View* both `LOCATION`);
# * index 0 is reserved for padding and index 1 for unknown words (`<unk>`), so no word is dropped;
# * padding positions are excluded from the loss;
# * 100 epochs instead of 3.

# %%
PAD, UNK = "<pad>", "<unk>"
LABELS = ["O", "PERSON", "LOCATION", "ORGANIZATION"]
IGNORE = -100                                       # label of padding positions: ignored by the loss


def build_vocab(token_lists):
    words = sorted({w for toks in token_lists for w in toks})
    return {PAD: 0, UNK: 1, **{w: i + 2 for i, w in enumerate(words)}}


def encode(token_lists, label_lists, vocab, maxlen):
    X = np.zeros((len(token_lists), maxlen), dtype=np.int64)
    Y = np.full((len(token_lists), maxlen), IGNORE, dtype=np.int64)
    for i, (toks, labs) in enumerate(zip(token_lists, label_lists)):
        assert len(toks) == len(labs), (toks, labs)                # one label per word
        X[i, :len(toks)] = [vocab.get(w, vocab[UNK]) for w in toks]
        Y[i, :len(labs)] = [LABELS.index(l) for l in labs]
    return torch.from_numpy(X), torch.from_numpy(Y)


@torch.no_grad()
def tag(model, vocab, sentence):
    words = sentence.lower().split()
    ids = torch.tensor([[vocab.get(w, vocab[UNK]) for w in words]])
    model.eval()
    return list(zip(sentence.split(), [LABELS[i] for i in model(ids).argmax(-1)[0].tolist()],
                    [w in vocab for w in words]))


fixed_tokens = [s.lower().split() for s in sentences]
fixed_labels = [["PERSON", "PERSON", "O", "O", "O", "LOCATION"],
                ["ORGANIZATION", "O", "O", "O", "LOCATION", "LOCATION"]]
vocab_fixed = build_vocab(fixed_tokens)
Xf, Yf = encode(fixed_tokens, fixed_labels, vocab_fixed, maxlen=6)

seed_everything(0)
model_fixed = RNNTagger(len(vocab_fixed), len(LABELS))
optimizer = torch.optim.Adam(model_fixed.parameters(), lr=1e-3)
for epoch in range(1, 101):
    model_fixed.train()
    logits = model_fixed(Xf)
    loss = nn.functional.cross_entropy(logits.reshape(-1, len(LABELS)), Yf.reshape(-1), ignore_index=IGNORE)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    if epoch % 20 == 0:
        print(f"Epoch {epoch}/100 - loss: {loss.item():.4f} - accuracy: {(logits.argmax(-1) == Yf).float().mean().item():.4f}")

print()
for s in sentences + test_sentence:
    print(s)
    for word, label, known in tag(model_fixed, vocab_fixed, s):
        print(f"    Word: {word:10s} Predicted Label: {label}" + ("" if known else "    (word not in the vocabulary)"))

# %% [markdown]
# With aligned labels and enough epochs the model reproduces the two training sentences. Two sentences
# are of course not a data set: the model has memorised eleven words. Whether an RNN can *learn the
# task* needs more data — Part B.

# %% [markdown]
# ## Part B — Task 1: make your own data set and test it with the model
#
# **The data set** is generated from sentence templates such as `{PERSON} works for {ORGANIZATION} in
# {LOCATION}`, filled with names of people, places and organisations. Every word gets its label
# automatically from the slot it fills, so words and labels are aligned by construction. Three things
# make it more than a look-up exercise:
#
# * **Multi-word names** (*New York*, *Habib Bank*, *Sara Malik*): every word of the name gets the label.
# * **Ambiguous words** that belong to two classes — *Jordan*, *Paris*, *Victoria*, *Sydney*,
#   *Washington*, *Austin* can be a person or a place; *Ford* and *Dell* a person or a company. Only the
#   context decides.
# * **Unseen names**: a quarter of the names never appear in the training data. They are used for a
#   separate test set in Part D.
#
# Split: 800 training, 200 validation and 300 test sentences from the same names, plus 300 test
# sentences with unseen names.

# %%
FIRST = ["Ali", "Ayesha", "Bilal", "Fatima", "Hamza", "Sara", "Usman", "Zainab", "Omar", "Maryam", "Hassan", "Noor",
         "Imran", "Sana", "John", "Emma", "David", "Maria", "James", "Anna", "Peter", "Linda", "Carlos", "Sofia",
         "Chen", "Mei", "Yuki", "Kenji", "Tariq", "Hina", "Lucas", "Nadia"]
LAST = ["Khan", "Malik", "Hussain", "Sheikh", "Qureshi", "Raza", "Butt", "Siddiqui", "Smith", "Brown", "Miller",
        "Garcia", "Wilson", "Taylor", "Lopez", "Wang", "Tanaka", "Kim", "Farooq", "Aziz"]
LOCS = ["Islamabad", "Lahore", "Karachi", "Peshawar", "Quetta", "Multan", "Pakistan", "London", "Berlin", "Tokyo",
        "Dubai", "Toronto", "Hawaii", "Chicago", "Boston", "Cairo", "Istanbul", "Beijing", "Madrid", "Nairobi",
        "New York", "Mountain View", "Saudi Arabia", "Sri Lanka", "Hong Kong", "New Delhi", "Los Angeles",
        "Cape Town", "San Francisco", "Kuala Lumpur", "Rome", "Vienna"]
ORGS = ["Google", "Microsoft", "Amazon", "Toyota", "Samsung", "Nestle", "Unilever", "Siemens", "Intel", "Nokia",
        "Engro", "Telenor", "Careem", "Daraz", "Habib Bank", "Tesla Motors", "Stanford University",
        "Punjab University", "Lucky Cement", "National Bank", "General Electric", "Red Crescent", "World Bank",
        "United Nations", "Honda", "Netflix", "Oracle", "Huawei"]
# words that can be two things
AMBIG_PERSON_LOC = ["Jordan", "Paris", "Victoria", "Sydney", "Washington", "Austin"]
AMBIG_PERSON_ORG = ["Ford", "Dell"]

TEMPLATES = [
    "{P} was born in {L}", "{O} is based in {L}", "{P} works at {O}", "{P} works for {O} in {L}", "{P} went to {L}",
    "{P} lives in {L}", "{P} moved from {L} to {L}", "{O} opened a new office in {L}", "{O} hired {P} last year",
    "{P} is the manager of {O}", "{P} and {P} founded {O}", "{P} met {P} in {L}", "the headquarters of {O} are in {L}",
    "{P} studied at {O}", "{O} and {O} signed a deal in {L}", "{P} travelled from {L} to {L} with {P}",
    "yesterday {P} visited the {O} office in {L}", "{L} is the home of {O}", "{P} left {O} and joined {O}",
    "in {L} {P} gave a talk at {O}", "{O} was founded by {P} in {L}", "{P} wants to visit {L} next summer",
    "the weather in {L} is very hot today", "{P} bought a car from {O}", "many people in {L} work for {O}",
    "{P} is a teacher", "it was raining all day", "the meeting starts at nine", "{L} and {L} are far apart",
    "{O} sells phones in {L} and {L}", "{P} called {P} from {L}", "{L} is a beautiful place",
    "{O} is a large company", "{P} likes to read books",
]
SLOT_LABEL = {"{P}": "PERSON", "{L}": "LOCATION", "{O}": "ORGANIZATION"}


def split_pool(items, rng, unseen_share=0.25):
    items = items[:]
    rng.shuffle(items)
    k = round(len(items) * unseen_share)
    return items[k:], items[:k]                                   # seen, unseen


def make_sentence(rng, pools):
    words, labs = [], []
    for part in rng.choice(TEMPLATES).split():
        if part not in SLOT_LABEL:
            words.append(part)
            labs.append("O")
            continue
        if part == "{P}":
            first = rng.choice(pools["first"] + pools["amb_pl"] + pools["amb_po"])
            name = [first] if rng.random() < 0.4 else [first, rng.choice(pools["last"] + pools["amb_pl"][-2:] + pools["amb_po"])]
        elif part == "{L}":
            name = rng.choice(pools["loc"] + pools["amb_pl"] * 2).split()
        else:
            name = rng.choice(pools["org"] + pools["amb_po"] * 3).split()
        words += [w.lower() for w in name]
        labs += [SLOT_LABEL[part]] * len(name)
    return words, labs


def make_dataset(n, rng, pools):
    data, seen = [], set()
    while len(data) < n:
        words, labs = make_sentence(rng, pools)
        if " ".join(words) not in seen:                           # no duplicate sentences
            seen.add(" ".join(words))
            data.append((words, labs))
    return data


rng = random.Random(0)
seen_pools, unseen_pools = {}, {}
for key, items in [("first", FIRST), ("last", LAST), ("loc", LOCS), ("org", ORGS)]:
    seen_pools[key], unseen_pools[key] = split_pool(items, rng)
for key, items in [("amb_pl", AMBIG_PERSON_LOC), ("amb_po", AMBIG_PERSON_ORG)]:    # ambiguous words stay in both
    seen_pools[key] = unseen_pools[key] = items

all_seen = make_dataset(1300, rng, seen_pools)
train_data, val_data, test_data = all_seen[:800], all_seen[800:1000], all_seen[1000:]
train_sentences = {" ".join(w) for w, _ in train_data}
unseen_data = make_dataset(300, rng, unseen_pools)
assert not any(" ".join(w) in train_sentences for w, _ in val_data + test_data)

vocab = build_vocab([w for w, _ in train_data])
MAXLEN = max(len(w) for w, _ in all_seen + unseen_data)
enc = lambda data: encode([w for w, _ in data], [l for _, l in data], vocab, MAXLEN)
X_train, Y_train = enc(train_data)
X_val, Y_val = enc(val_data)
X_test, Y_test = enc(test_data)
X_unseen, Y_unseen = enc(unseen_data)

print(f"train {len(train_data)} | validation {len(val_data)} | test {len(test_data)} | test with unseen names {len(unseen_data)}")
print(f"vocabulary: {len(vocab)} words (incl. <pad>, <unk>) | longest sentence: {MAXLEN} words")
label_counts = Counter(l for _, labs in train_data for l in labs)
print("labels in the training data:", ", ".join(f"{l} {label_counts[l]} ({label_counts[l] / sum(label_counts.values()):.0%})" for l in LABELS))
print(f"words of the unseen-name test set that are not in the vocabulary: {(X_unseen == vocab[UNK]).sum().item()} of {(Y_unseen != IGNORE).sum().item()}")
print("\nexamples:")
for words, labs in train_data[:6]:
    print("   ", "  ".join(f"{w}/{l[:3]}" if l != "O" else w for w, l in zip(words, labs)))

# %% [markdown]
# **How the results are measured.** About half of all words are `O`, so plain accuracy is flattered
# by the easy words. Besides accuracy, precision, recall and F1 are computed for each of the three entity
# classes, and their mean (**macro-F1**) is the headline number.
#
# A **look-up baseline** shows what can be done without any model: give every word the label it had
# most often in the training data (`O` for unknown words).

# %%
@torch.no_grad()
def predict(model, X):
    model.eval()
    return model(X).argmax(-1)


def scores(pred, Y):
    mask = Y != IGNORE
    out = {"accuracy": (pred[mask] == Y[mask]).float().mean().item()}
    f1s = []
    for c in range(1, len(LABELS)):
        tp = ((pred == c) & (Y == c) & mask).sum().item()
        fp = ((pred == c) & (Y != c) & mask).sum().item()
        fn = ((pred != c) & (Y == c) & mask).sum().item()
        p, r = tp / (tp + fp) if tp + fp else 0.0, tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * p * r / (p + r) if p + r else 0.0
        out[LABELS[c]] = {"precision": p, "recall": r, "f1": f1}
        f1s.append(f1)
    out["macro_f1"] = float(np.mean(f1s))
    return out


word_label = {}
for words, labs in train_data:
    for w, l in zip(words, labs):
        word_label.setdefault(w, Counter())[l] += 1
lookup = torch.zeros(len(vocab), dtype=torch.int64)                 # default: O
for w, c in word_label.items():
    lookup[vocab[w]] = LABELS.index(c.most_common(1)[0][0])
BASELINE = {"test": scores(lookup[X_test], Y_test), "unseen": scores(lookup[X_unseen], Y_unseen)}
print(f"look-up baseline | test: accuracy {BASELINE['test']['accuracy']:.3f}, macro-F1 {BASELINE['test']['macro_f1']:.3f}"
      f" | unseen names: accuracy {BASELINE['unseen']['accuracy']:.3f}, macro-F1 {BASELINE['unseen']['macro_f1']:.3f}")

# %%
def train(units=50, epochs=3, lr=1e-3, seed=0, batch_size=32, bidirectional=False, word_dropout=0.0, embedding_dim=50):
    """Trains a tagger on the training set; returns the model and the validation macro-F1 after every epoch."""
    seed_everything(seed)
    model = RNNTagger(len(vocab), len(LABELS), embedding_dim=embedding_dim, units=units, bidirectional=bidirectional)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    history = {"loss": [], "val_f1": [], "val_accuracy": []}
    for epoch in range(epochs):
        model.train()
        order = torch.randperm(len(X_train))
        total = 0.0
        for i in range(0, len(order), batch_size):
            xb, yb = X_train[order[i:i + batch_size]], Y_train[order[i:i + batch_size]]
            if word_dropout:                                        # replace random words by <unk> (Part D)
                drop = (torch.rand(xb.shape) < word_dropout) & (xb != vocab[PAD])
                xb = xb.masked_fill(drop, vocab[UNK])
            logits = model(xb)
            loss = nn.functional.cross_entropy(logits.reshape(-1, len(LABELS)), yb.reshape(-1), ignore_index=IGNORE)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total += loss.item() * len(xb)
        s = scores(predict(model, X_val), Y_val)
        history["loss"].append(total / len(X_train))
        history["val_f1"].append(s["macro_f1"])
        history["val_accuracy"].append(s["accuracy"])
    return model, history


# The tutorial model with the tutorial settings: 50 units, 3 epochs, Adam with learning rate 0.001
tutorial_model, h = train(units=50, epochs=3, lr=1e-3)
for e in range(3):
    print(f"Epoch {e + 1}/3 - loss: {h['loss'][e]:.4f} - val_accuracy: {h['val_accuracy'][e]:.4f} - val_macro_f1: {h['val_f1'][e]:.4f}")
B_TEST = scores(predict(tutorial_model, X_test), Y_test)
print(f"\ntest set ({len(test_data)} new sentences): accuracy {B_TEST['accuracy']:.3f} | macro-F1 {B_TEST['macro_f1']:.3f}")
for c in LABELS[1:]:
    print(f"    {c:13s} precision {B_TEST[c]['precision']:.3f} | recall {B_TEST[c]['recall']:.3f} | F1 {B_TEST[c]['f1']:.3f}")

print("\nnew sentences:")
NEW_SENTENCES = ["Barack Obama went to Hawaii", "Sara Malik works for Google in Lahore", "Jordan lives in Paris",
                 "Paris moved from Jordan to New York", "Ford hired Ali Khan last year", "the weather in Karachi is very hot today"]
for s in NEW_SENTENCES:
    print("   ", "  ".join(f"{w}/{l[:3]}" + ("" if known else "*") if l != "O" else w + ("" if known else "*")
                          for w, l, known in tag(tutorial_model, vocab, s)))
print("    (PER / LOC / ORG = predicted label, no mark = O, * = word not in the vocabulary)")

# %% [markdown]
# ## Part C — Task 2: change the number of units, the epochs and the learning rate
#
# One setting is changed at a time, starting from the tutorial values (50 units, learning rate 0.001).
# Every configuration is trained for 30 epochs with **three different random seeds**, and the validation
# macro-F1 is recorded after every epoch, so the effect of the number of epochs can be read from the
# same curves. Lines are the mean of the three seeds; the shaded band is their range.

# %%
MAX_EPOCHS = 4 if QUICK else 30
SEEDS = [0] if QUICK else [0, 1, 2]
UNITS = [2, 8, 50, 128]
LRS = [1e-4, 1e-3, 1e-2, 1e-1]


def sweep(**kwargs):
    curves = np.array([train(epochs=MAX_EPOCHS, seed=s, **kwargs)[1]["val_f1"] for s in SEEDS])
    return {"mean": curves.mean(0), "min": curves.min(0), "max": curves.max(0)}


t0 = time.time()
SWEEP_UNITS = {u: sweep(units=u) for u in UNITS}
SWEEP_LR = {lr: sweep(lr=lr) for lr in LRS}
print(f"{(len(UNITS) + len(LRS)) * len(SEEDS)} training runs in {time.time() - t0:.0f}s\n")

checkpoints = [e for e in (1, 3, 10, 30) if e <= MAX_EPOCHS]
for title, table, fmt in [("units (learning rate 0.001)", SWEEP_UNITS, "{:>6d}"), ("learning rate (50 units)", SWEEP_LR, "{:>6g}")]:
    print(f"validation macro-F1, mean of {len(SEEDS)} seeds (min – max)")
    print(f"{title:28s}" + "".join(f"{'after ' + str(e) + ' epochs':>26s}" for e in checkpoints))
    for key, c in table.items():
        print(f"{fmt.format(key):28s}" + "".join(f"{c['mean'][e - 1]:14.3f} ({c['min'][e - 1]:.3f}–{c['max'][e - 1]:.3f})" for e in checkpoints))
    print()

# %%
fig, axes = plt.subplots(1, 2, figsize=(12.5, 4), sharey=True)
ep = np.arange(1, MAX_EPOCHS + 1)
for ax, table, label, title in [(axes[0], SWEEP_UNITS, "{} units", "Number of RNN units (learning rate 0.001)"),
                                (axes[1], SWEEP_LR, "learning rate {:g}", "Learning rate (50 units)")]:
    for k, (key, c) in enumerate(table.items()):
        ax.fill_between(ep, c["min"], c["max"], color=PALETTE[k], alpha=0.18, linewidth=0)
        ax.plot(ep, c["mean"], color=PALETTE[k], label=label.format(key))
    if MAX_EPOCHS >= 3:
        ax.axvline(3, color="#999999", linewidth=1, linestyle=":")
        ax.text(3.3, 0.03, "tutorial: 3 epochs", fontsize=8, color="#666666")
    ax.set(xlabel="epoch", title=title, ylim=(0, 1.03))
    ax.legend(frameon=False, fontsize=8, loc="lower right")
axes[0].set_ylabel("validation macro-F1")
fig.tight_layout()
fig.savefig(OUT / "units_epochs_learning_rate.png")
plt.show()

# %% [markdown]
# ### The tutorial model trained for 30 epochs, on the test set

# %%
final_model, final_hist = train(units=50, epochs=MAX_EPOCHS, lr=1e-3)
C_TEST = scores(predict(final_model, X_test), Y_test)
print(f"test set: accuracy {C_TEST['accuracy']:.3f} | macro-F1 {C_TEST['macro_f1']:.3f}   "
      f"(look-up baseline: accuracy {BASELINE['test']['accuracy']:.3f}, macro-F1 {BASELINE['test']['macro_f1']:.3f})")
for c in LABELS[1:]:
    print(f"    {c:13s} precision {C_TEST[c]['precision']:.3f} | recall {C_TEST[c]['recall']:.3f} | F1 {C_TEST[c]['f1']:.3f}")

pred = predict(final_model, X_test)
mask = Y_test != IGNORE
confusion = np.zeros((len(LABELS), len(LABELS)), dtype=int)
for t, p in zip(Y_test[mask].tolist(), pred[mask].tolist()):
    confusion[t, p] += 1

fig, ax = plt.subplots(figsize=(5.2, 4.2))
share = confusion / confusion.sum(1, keepdims=True)
ax.imshow(share, cmap="Blues", vmin=0, vmax=1)
for i in range(len(LABELS)):
    for j in range(len(LABELS)):
        ax.text(j, i, str(confusion[i, j]), ha="center", va="center", fontsize=10,
                color="white" if share[i, j] > 0.55 else "#333333")
ax.set_xticks(range(len(LABELS)), LABELS, fontsize=8)
ax.set_yticks(range(len(LABELS)), LABELS, fontsize=8)
ax.set(xlabel="predicted label", ylabel="true label", title="Test set: words per true / predicted label")
ax.grid(False)
fig.savefig(OUT / "confusion_matrix.png")
plt.show()

# where does it still go wrong?
first_word_wrong = sum(int(pred[i, 0] != Y_test[i, 0]) for i in range(len(X_test)))
errors = int((pred[mask] != Y_test[mask]).sum())
print(f"\n{errors} wrong words in the test set; {first_word_wrong} of them are the first word of a sentence")
print("\nnew sentences:")
for s in NEW_SENTENCES:
    print("   ", "  ".join(f"{w}/{l[:3]}" + ("" if known else "*") if l != "O" else w + ("" if known else "*")
                          for w, l, known in tag(final_model, vocab, s)))

# %% [markdown]
# ## Part D — names the model has never seen
#
# A Simple RNN reads the sentence from left to right: its state at word *t* contains the words up to
# *t* and nothing after it. For a name it already knows this hardly matters. But for an **unknown name
# at the start of a sentence** — "`<unk>` is based in …" versus "`<unk>` was born in …" — everything
# that could identify it comes *after* the word.
#
# Three models are trained (30 epochs, 3 seeds) and tested on the 300 sentences whose names never
# occurred in training:
#
# 1. the Simple RNN of Part C;
# 2. the same with **word dropout** — during training 15 % of the words are replaced by `<unk>`, so the
#    model learns what to do with unknown words (otherwise the `<unk>` vector is never trained);
# 3. a **bidirectional** Simple RNN with word dropout: a second RNN reads the sentence from right to
#    left and both states are used for the label.

# %%
VARIANTS = {
    "Simple RNN": dict(),
    "Simple RNN + word dropout": dict(word_dropout=0.15),
    "Bidirectional RNN + word dropout": dict(word_dropout=0.15, bidirectional=True),
}
unk_mask = (X_unseen == vocab[UNK]) & (Y_unseen != IGNORE)
first_unk = unk_mask[:, 0]
PART_D = {}
for name, kw in VARIANTS.items():
    rows = []
    for s in SEEDS:
        m, _ = train(units=50, epochs=MAX_EPOCHS, lr=1e-3, seed=s, **kw)
        p = predict(m, X_unseen)
        rows.append([scores(predict(m, X_test), Y_test)["macro_f1"], scores(p, Y_unseen)["macro_f1"],
                     (p[unk_mask] == Y_unseen[unk_mask]).float().mean().item(),
                     (p[:, 0][first_unk] == Y_unseen[:, 0][first_unk]).float().mean().item()])
    rows = np.array(rows)
    PART_D[name] = {"mean": rows.mean(0).tolist(), "min": rows.min(0).tolist(), "max": rows.max(0).tolist(), "model": m}

cols = ["test macro-F1", "unseen names macro-F1", "accuracy on unknown words", "… unknown first word"]
print(f"mean of {len(SEEDS)} seeds (min – max)\n")
print(f"{'model':34s}" + "".join(f"{c:>28s}" for c in cols))
print(f"{'look-up baseline':34s}{BASELINE['test']['macro_f1']:28.3f}{BASELINE['unseen']['macro_f1']:28.3f}"
      f"{(lookup[X_unseen][unk_mask] == Y_unseen[unk_mask]).float().mean().item():28.3f}"
      f"{(lookup[X_unseen][:, 0][first_unk] == Y_unseen[:, 0][first_unk]).float().mean().item():28.3f}")
for name, r in PART_D.items():
    print(f"{name:34s}" + "".join(f"{r['mean'][k]:14.3f} ({r['min'][k]:.3f}–{r['max'][k]:.3f})" for k in range(4)))
print(f"\n{int(unk_mask.sum())} unknown words in the unseen-name test set, {int(first_unk.sum())} of them at the start of a sentence")

fig, ax = plt.subplots(figsize=(8.5, 3.6))
width = 0.26
xs = np.arange(len(cols))
for k, (name, r) in enumerate(PART_D.items()):
    pos = xs + (k - 1) * (width + 0.02)
    bars = ax.bar(pos, r["mean"], width, color=PALETTE[k], label=name)
    ax.errorbar(pos, r["mean"], yerr=[np.array(r["mean"]) - np.array(r["min"]), np.array(r["max"]) - np.array(r["mean"])],
                fmt="none", ecolor="#444444", elinewidth=1, capsize=2)
    for x_, v in zip(pos, r["max"]):
        ax.text(x_, v + 0.02, f"{r['mean'][list(pos).index(x_)]:.2f}", ha="center", fontsize=8, color="#333333")
ax.set_xticks(xs, ["test set\nmacro-F1", "unseen names\nmacro-F1", "unknown words\naccuracy", "unknown first word\naccuracy"], fontsize=9)
ax.set(ylim=(0, 1.12), ylabel="score")
ax.set_title("Known vs unseen names (bar = mean of 3 seeds, line = lowest to highest seed)", fontsize=10, loc="left")
ax.grid(axis="x", visible=False)
ax.legend(frameon=False, fontsize=8.5, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=3)
fig.savefig(OUT / "unseen_names.png")
plt.show()

print("sentences with names that are not in the vocabulary (* = unknown word):")
for s in ["Tariq Aziz was born in Vienna", "Oracle is based in Rome", "Lucas works for Huawei in Madrid", "Netflix hired Nadia Farooq last year"]:
    for name in ("Simple RNN", "Bidirectional RNN + word dropout"):
        print(f"    {name:34s}", "  ".join(f"{w}/{l[:3]}" + ("" if known else "*") if l != "O" else w + ("" if known else "*")
                                           for w, l, known in tag(PART_D[name]["model"], vocab, s)))

# %% [markdown]
# ## Part E — Summary

# %%
print(f"{'model':46s} {'test accuracy':>14s} {'test macro-F1':>14s}")
print(f"{'look-up baseline (no model)':46s} {BASELINE['test']['accuracy']:14.3f} {BASELINE['test']['macro_f1']:14.3f}")
print(f"{'tutorial settings: 50 units, lr 0.001, 3 epochs':46s} {B_TEST['accuracy']:14.3f} {B_TEST['macro_f1']:14.3f}")
print(f"{f'same model, {MAX_EPOCHS} epochs':46s} {C_TEST['accuracy']:14.3f} {C_TEST['macro_f1']:14.3f}")

if not QUICK:
    as_list = lambda t: {str(k): {a: b.tolist() for a, b in v.items()} for k, v in t.items()}
    summary = {"baseline": BASELINE, "tutorial_3_epochs": B_TEST, "tutorial_30_epochs": C_TEST,
               "sweep_units": as_list(SWEEP_UNITS), "sweep_lr": as_list(SWEEP_LR),
               "unseen_names": {n: {k: v for k, v in r.items() if k != "model"} for n, r in PART_D.items()},
               "unseen_columns": cols, "confusion": confusion.tolist()}
    (OUT / "results.json").write_text(json.dumps(summary, indent=1))

# %% [markdown]
# ## Conclusions
#
# **The tutorial (Part A).**
#
# * Run as given (two sentences, 3 epochs) the model learns almost nothing: the loss goes from 1.40 to
#   1.32 and 3 of the 12 training words are labelled correctly. Its labels for the new sentence are
#   arbitrary (*Barack* → ORGANIZATION).
# * The tutorial data has three labelling problems: 7 labels for a 6-word sentence, which
#   `pad_sequences` resolves by cutting the **first** label, so every label of sentence 1 moves one word
#   to the left; one label for the two words *Mountain View*; and label padding with 0, which is the
#   class `LOCATION`.
# * The test loop prints wrong pairs: *went* and *to* are not in the vocabulary and are dropped, so the
#   model receives three words and the loop pairs five words with predictions for other positions.
# * With aligned labels, an `<unk>` token, padding excluded from the loss and 100 epochs, the same
#   network reproduces both sentences and labels *Barack Obama went to Hawaii* correctly — but it has
#   memorised eleven words, nothing more.
#
# **Task 1 — own data set** (1 600 generated sentences: 800 training, 200 validation, 300 test, and
# 300 test sentences with names that never occur in training; 178 different words; 53 % of the words
# are `O`):
#
# | 300 test sentences | Accuracy | Macro-F1 |
# |---|---|---|
# | Look-up baseline (most frequent label of each word, no model) | 0.950 | 0.907 |
# | Tutorial settings: 50 units, learning rate 0.001, **3 epochs** | 0.816 | 0.724 |
# | Same model, **30 epochs** | **0.992** | **0.984** |
#
# * **With the tutorial's 3 epochs the RNN is worse than a look-up table.** Three epochs are 75 weight
#   updates here; the model is simply not trained yet.
# * After 30 epochs it is clearly better than the look-up table. The difference is context: *Jordan
#   lives in Paris* and *Paris moved from Jordan to New York* are both labelled correctly, which no
#   word-by-word rule can do.
# * **Where it still fails: the first word.** Of the 16 wrong words in the test set, 14 are the first
#   word of their sentence (11 of the 16 are a person labelled as an organisation). A Simple RNN reads
#   from left to right, so at the first word it has seen no context: *Ford hired …* and *Ford lives …*
#   look the same at that point.
#
# **Task 2 — units, epochs, learning rate** (validation macro-F1, mean of 3 seeds):
#
# | Units (learning rate 0.001) | 1 epoch | 3 epochs | 10 epochs | 30 epochs |
# |---|---|---|---|---|
# | 2 | 0.16 | 0.20 | 0.27 | 0.48 |
# | 8 | 0.19 | 0.28 | 0.77 | 0.975 |
# | 50 (tutorial) | 0.44 | 0.75 | 0.96 | 0.980 |
# | 128 | 0.62 | 0.87 | 0.97 | 0.976 |
#
# | Learning rate (50 units) | 1 epoch | 3 epochs | 10 epochs | 30 epochs |
# |---|---|---|---|---|
# | 0.0001 | 0.21 | 0.28 | 0.44 | 0.79 |
# | 0.001 (default) | 0.44 | 0.75 | 0.96 | 0.980 |
# | 0.01 | 0.92 | 0.979 | 0.97 | 0.978 |
# | 0.1 | 0.97 | 0.975 | 0.97 | 0.954 |
#
# * **Units.** Two units are too few (0.48 after 30 epochs). Eight units end at the same score as 50
#   (0.975 against 0.980) but need more epochs to get there. 128 units learn faster at the start
#   (0.87 against 0.75 after 3 epochs) and end no better. A 178-word vocabulary with four labels does
#   not need a large state.
# * **Epochs.** With the default learning rate the score is 0.75 after 3 epochs, 0.96 after 10 and
#   0.98 after 30: most of the gain comes in the first 10 epochs, and the tutorial's 3 are too few.
# * **Learning rate** has the largest effect. 0.0001 is too slow (0.79 after 30 epochs, still rising).
#   0.01 reaches the final score after 3 epochs — with it, the tutorial's 3 epochs would have been
#   enough. 0.1 is fastest in the first epoch but then gets worse (0.954 after 30 epochs, with the
#   largest spread between seeds).
#
# **Names the model has never seen (Part D)**, mean of 3 seeds (lowest – highest):
#
# | Model (30 epochs) | Test macro-F1 | Unseen names macro-F1 | Accuracy on unknown words | … on an unknown first word |
# |---|---|---|---|---|
# | Look-up baseline | 0.907 | 0.414 | 0 % | 0 % |
# | Simple RNN | 0.985 | 0.760 (0.683–0.803) | 49 % (25–64) | 42 % (0–63) |
# | Simple RNN + word dropout | 0.984 | 0.844 (0.840–0.851) | 69 % (65–71) | 63 % (63–63) |
# | Bidirectional RNN + word dropout | **0.999** | **0.974** (0.968–0.979) | **95 %** (93–96) | **95 %** (92–98) |
#
# * A model that scores 0.985 on names it knows drops to 0.76 on new names, and the result depends
#   strongly on the seed: the `<unk>` vector is never trained, so what the model does with an unknown
#   word is left to chance.
# * **Word dropout** trains that vector and makes the result stable (0.84 in every seed).
# * It cannot fix the first word. A left-to-right RNN that sees `<unk>` at the start of a sentence has
#   the same input every time and therefore gives the same label every time; the 63 % in all three
#   seeds is simply how often that one label happens to be right.
# * The **bidirectional** RNN also reads the sentence from the end, so *… is based in* or *… was born
#   in* is known when the first word is labelled: 95 % of unknown first words are correct, and the
#   first-word errors on the ordinary test set disappear as well (macro-F1 0.999).
#
# **Limits of these numbers.** The data set is generated from 34 sentence templates, and the test
# sentences come from the same templates. Scores close to 1 mean the model has learned these
# templates, not named entity recognition in general. The hand-written sentences show it: even the
# 30-epoch model leaves *Barack Obama* unlabelled (unknown words at the start of the sentence) and
# labels *Khan* in *Ford hired Ali Khan* as an organisation. The settings in Task 2 were compared on
# the validation set with 3 seeds; the test sets were used for the final models only. The Part D
# models were not tuned, so the size of the bidirectional gain is specific to this data set.
