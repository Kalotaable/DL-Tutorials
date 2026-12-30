# %% [markdown]
# # Tutorial 14_B — English to Urdu Translation Using an RNN (PyTorch)
#
# **Objectives:** understand the architecture of an RNN, implement it and visualise the results.
#
# Translation is a **many-to-many** task in which input and output have different lengths and a
# different word order, so it is solved with two RNNs: an **encoder** reads the English sentence and
# compresses it into its final hidden state, and a **decoder** starts from that state and writes the
# Urdu sentence word by word.
#
# The tutorial code is Keras; it is ported to PyTorch here, like the previous tutorials.
#
# | Part | Content |
# |---|---|
# | A | The tutorial: four sentence pairs, the SimpleRNN encoder–decoder, training, `translate` — and what the model really learns |
# | B | Task 1: make your own data set and test it with the model |
# | C | Task 2: change the number of units, the epochs and the learning rate |
# | D | Task 3: a one-to-many RNN that generates baby names |
# | E | Summary |

# %% [markdown]
# ## Part A — the tutorial in PyTorch
# ### Import libraries
# The two Keras helpers of the tutorial (`Tokenizer`, `pad_sequences`) are re-implemented with the same
# behaviour, so the tutorial code can be followed line by line.

# %%
import itertools
import json
import os
import random
import re
import string
import time
from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

QUICK = os.environ.get("QUICK") == "1"          # smoke-test switch: fewer epochs and seeds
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


class Tokenizer:
    """keras.preprocessing.text.Tokenizer: lower-cases, removes the characters in `filters`, splits on
    spaces and numbers the words by frequency (1 = most frequent)."""

    def __init__(self, filters='!"#$%&()*+,-./:;<=>?@[\\]^_`{|}~\t\n', lower=True):
        self.filters, self.lower, self.word_index, self.index_word = filters, lower, {}, {}

    def _split(self, text):
        text = text.lower() if self.lower else text
        return text.translate(str.maketrans(self.filters, " " * len(self.filters))).split()

    def fit_on_texts(self, texts):
        counts = Counter(w for t in texts for w in self._split(t))
        for i, (w, _) in enumerate(sorted(counts.items(), key=lambda kv: -kv[1]), start=1):   # ties keep first-seen order
            self.word_index[w], self.index_word[i] = i, w

    def texts_to_sequences(self, texts):
        return [[self.word_index[w] for w in self._split(t) if w in self.word_index] for t in texts]   # unknown words are dropped


def pad_sequences(sequences, maxlen=None, padding="pre", truncating="pre", value=0):
    """keras.preprocessing.sequence.pad_sequences."""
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

# %% [markdown]
# ### Prepare data
# The tutorial's four sentence pairs. `Tokenizer(filters='')` keeps the punctuation, so it stays
# attached to the word in front of it: `hello,`, `you?` and `programming.` are vocabulary entries.

# %%
# Sample English and Urdu data (you would load a full dataset here)
english_sentences = [
    "Hello, how are you?",
    "I am fine, thank you!",
    "What is your name?",
    "I love programming.",
]

urdu_sentences = [
    "ہیلو، آپ کیسے ہیں؟",
    "میں ٹھیک ہوں، شکریہ۔",
    "آپ کا نام کیا ہے؟",
    "مجھے پروگرامنگ پسند ہے۔",
]

# Tokenizer setup for English and Urdu
tokenizer_en = Tokenizer(filters="")    # No filters to retain punctuation
tokenizer_ur = Tokenizer(filters="")

# Fit tokenizers on the data
tokenizer_en.fit_on_texts(english_sentences)
tokenizer_ur.fit_on_texts(urdu_sentences)

# Convert sentences to integer sequences
X = tokenizer_en.texts_to_sequences(english_sentences)
y = tokenizer_ur.texts_to_sequences(urdu_sentences)

# Padding the sequences so they have the same length
max_len = 10    # Maximum length of sentences
X_pad = pad_sequences(X, maxlen=max_len, padding="post")
y_pad = pad_sequences(y, maxlen=max_len, padding="post")

# Vocabulary sizes
vocab_size_en = len(tokenizer_en.word_index) + 1
vocab_size_ur = len(tokenizer_ur.word_index) + 1

print(f"English Vocabulary Size: {vocab_size_en}")
print(f"Urdu Vocabulary Size: {vocab_size_ur}")
print("\nEnglish word index:", tokenizer_en.word_index)
print("\nX_pad:\n", X_pad)
print("\ny_pad:\n", y_pad)

# %% [markdown]
# ### Build the encoder–decoder model
# Encoder: `Embedding(vocab_en, 128)` → `SimpleRNN(256, return_state=True)`; only its final state is
# kept. Decoder: `Embedding(vocab_ur, 128)` → `SimpleRNN(256, return_sequences=True)` started from the
# encoder state → `Dense(vocab_ur, softmax)`. In PyTorch `nn.RNN` is the SimpleRNN and the softmax is
# part of the cross-entropy loss.

# %%
class TutorialSeq2Seq(nn.Module):
    def __init__(self, vocab_size_en, vocab_size_ur, embedding_dim=128, units=256):
        super().__init__()
        # Encoder: processes English sentences
        self.encoder_embedding = nn.Embedding(vocab_size_en, embedding_dim)
        self.encoder_rnn = nn.RNN(embedding_dim, units, batch_first=True)
        # Decoder: processes Urdu sentences
        self.decoder_embedding = nn.Embedding(vocab_size_ur, embedding_dim)
        self.decoder_rnn = nn.RNN(embedding_dim, units, batch_first=True)
        self.decoder_dense = nn.Linear(units, vocab_size_ur)

    def forward(self, encoder_inputs, decoder_inputs):
        _, state_h = self.encoder_rnn(self.encoder_embedding(encoder_inputs))               # final hidden state
        decoder_out, _ = self.decoder_rnn(self.decoder_embedding(decoder_inputs), state_h)    # initial_state=state_h
        return self.decoder_dense(decoder_out)                                                # logits per time step


def count(model):
    return sum(p.numel() for p in model.parameters())


seed_everything(0)
model = TutorialSeq2Seq(vocab_size_en, vocab_size_ur).to(device)
print(model)
print(f"\nparameters: {count(model):,}")

# %% [markdown]
# ### Train the model
# `compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])` and
# `fit([X_pad, y_pad], y_shifted, epochs=100)`: the four sentences form one batch, so 100 epochs are 100
# weight updates. As in Keras, padding positions count in the loss and in the accuracy.
#
# The tutorial plots loss and accuracy on one axis; they are shown side by side here.

# %%
# Prepare the training data (we need to shift the Urdu target by one position)
y_shifted = np.zeros_like(y_pad)
y_shifted[:, 1:] = y_pad[:, :-1]    # Shift Urdu sequence by one token

X_t, y_in_t, y_out_t = (torch.from_numpy(a).to(device) for a in (X_pad, y_pad, y_shifted))

# Train the model
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
history = {"loss": [], "accuracy": []}
EPOCHS_A = 5 if QUICK else 100
for epoch in range(1, EPOCHS_A + 1):
    model.train()
    logits = model(X_t, y_in_t)
    loss = F.cross_entropy(logits.reshape(-1, vocab_size_ur), y_out_t.reshape(-1))
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    history["loss"].append(loss.item())
    history["accuracy"].append((logits.argmax(-1) == y_out_t).float().mean().item())
    if epoch % 20 == 0 or epoch == 1:
        print(f"Epoch {epoch}/{EPOCHS_A} - loss: {history['loss'][-1]:.4f} - accuracy: {history['accuracy'][-1]:.4f}")

# Plot the loss and accuracy
fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.2))
axes[0].plot(np.arange(1, EPOCHS_A + 1), history["loss"])
axes[0].set(xlabel="epoch", ylabel="loss", title="Train loss")
axes[1].plot(np.arange(1, EPOCHS_A + 1), history["accuracy"], color=PALETTE[1])
axes[1].set(xlabel="epoch", ylabel="accuracy", title="Train accuracy", ylim=(0, 1.03))
fig.tight_layout()
fig.savefig(OUT / "tutorial_training.png")
plt.show()

# %% [markdown]
# ### Generate translations

# %%
def translate(sentence):
    # Tokenize the input sentence
    sequence = tokenizer_en.texts_to_sequences([sentence])
    sequence = pad_sequences(sequence, maxlen=max_len, padding="post")
    sequence = torch.from_numpy(sequence).to(device)

    # Predict the output sequence
    model.eval()
    with torch.no_grad():
        output = model(sequence, torch.zeros_like(sequence))

    # Convert the predicted sequence back to words
    translated_sentence = " ".join([tokenizer_ur.index_word.get(i, "") for i in output[0].argmax(-1).tolist()])

    return translated_sentence


# Example Translation
result = translate(" I love Programming")
print("translate(' I love Programming') returns:", repr(result))

# %% [markdown]
# ### What did the model learn?
# The accuracy reaches 100 %, and still `translate` returns nothing useful. The cell below looks at
# three things:
#
# 1. what the decoder is given and what it is asked to output during training;
# 2. whether the output depends on the English sentence at all — every Urdu sentence is fed to the
#    decoder together with each of the four English sentences;
# 3. what `translate` returns for the four *training* sentences, and what the tokenizer makes of the
#    test sentence.

# %%
def words(ids):
    return [tokenizer_ur.index_word.get(int(i), "·") for i in ids]      # "·" = padding (index 0)


model.eval()
with torch.no_grad():
    trained_output = model(X_t, y_in_t).argmax(-1).cpu().numpy()

print("1) Training pair 4, position by position ('·' is padding):")
print("   English input  :", english_sentences[3])
print("   decoder input  :", " | ".join(words(y_pad[3])))
print("   training target:", " | ".join(words(y_shifted[3])))
print("   model output   :", " | ".join(words(trained_output[3])))

same = total = 0
with torch.no_grad():
    for i in range(4):                      # English sentence i ...
        for j in range(4):                  # ... with the Urdu sentence j as decoder input
            out = model(X_t[i:i + 1], y_in_t[j:j + 1]).argmax(-1)[0]
            same += int((out == y_out_t[j]).sum())
            total += max_len
print(f"\n2) Decoder fed Urdu sentence j together with English sentence i (all 16 combinations):")
print(f"   {same} of {total} output words are simply the previous decoder input word, whatever the English sentence is.")

print("\n3) translate() on the four training sentences:")
for s in english_sentences:
    print(f"   {s:24s} -> {translate(s)!r}")
print("\n   The test sentence ' I love Programming' becomes", tokenizer_en._split(" I love Programming"),
      "->", tokenizer_en.texts_to_sequences([" I love Programming"])[0],
      "\n   ('programming' is not in the vocabulary, only 'programming.' with the full stop is, so the word is dropped)")

# %% [markdown]
# **What goes wrong in the tutorial code.**
#
# * **The target is shifted the wrong way.** The decoder receives `y_pad` and has to output
#   `y_shifted`, which is `y_pad` moved one step to the *right*: at every step the target is the word
#   the decoder was given one step *earlier*. That is a copy-with-delay task. It can be solved
#   perfectly without the encoder, which is why the accuracy reaches 100 % — it says nothing about
#   translation. For translation the target has to be the **next** word: decoder input
#   `<sos> w1 w2 …`, target `w1 w2 … <eos>`.
# * **`translate` feeds zeros to the decoder.** The model has learned "output what you were just given",
#   so with padding as input it outputs padding, which is printed as an empty string.
# * **No start and end tokens**, so there is no way to start decoding or to know when to stop.
# * **Punctuation is glued to the words**, so `Programming` and `programming.` are different words, and
#   words that are not in the vocabulary are silently dropped.
# * Four sentences are an example, not a data set.
#
# ### The tutorial example with these problems fixed
# * punctuation is split off into its own tokens; unknown words become `<unk>` instead of disappearing;
# * the Urdu side gets `<sos>` and `<eos>`; decoder input is `<sos> w1 … wn`, the target is `w1 … wn <eos>`;
# * padding is excluded from the loss, and the encoder state is taken at the last real word;
# * `translate` decodes **greedily**: it starts with `<sos>`, feeds each predicted word back in as the
#   next input, and stops at `<eos>`.
#
# The architecture is unchanged: embedding 128, SimpleRNN 256 in the encoder and in the decoder.

# %%
PAD, SOS, EOS, UNK = 0, 1, 2, 3


def tokenize(text):
    return re.findall(r"\w+|[^\w\s]", text.lower())         # words and punctuation marks as separate tokens


class Vocab:
    def __init__(self, texts):
        self.itos = ["<pad>", "<sos>", "<eos>", "<unk>"] + sorted({w for t in texts for w in tokenize(t)})
        self.stoi = {w: i for i, w in enumerate(self.itos)}

    def __len__(self):
        return len(self.itos)

    def encode(self, text):
        return [self.stoi.get(w, UNK) for w in tokenize(text)]

    def decode(self, ids):
        out = []
        for i in ids:
            if i == EOS:
                break
            if i != PAD:
                out.append(self.itos[i])
        return " ".join(out)


def pad_batch(seqs):
    out = torch.zeros(len(seqs), max(len(s) for s in seqs), dtype=torch.long)
    for i, s in enumerate(seqs):
        out[i, :len(s)] = torch.tensor(s)
    return out.to(device)


def make_tensors(pairs, vocab_en, vocab_ur):
    """English ids | decoder input (<sos> + Urdu) | decoder target (Urdu + <eos>) | reference id lists"""
    refs = [vocab_ur.encode(u) for _, u in pairs]
    return (pad_batch([vocab_en.encode(e) for e, _ in pairs]),
            pad_batch([[SOS] + r for r in refs]), pad_batch([r + [EOS] for r in refs]), refs)


class Seq2Seq(nn.Module):
    """The tutorial's encoder-decoder with <sos>/<eos> decoding. cell = 'rnn' (SimpleRNN) or 'gru'."""

    def __init__(self, vocab_en, vocab_ur, embedding_dim=128, units=256, cell="rnn"):
        super().__init__()
        rnn = {"rnn": nn.RNN, "gru": nn.GRU}[cell]
        self.encoder_embedding = nn.Embedding(vocab_en, embedding_dim, padding_idx=PAD)
        self.encoder_rnn = rnn(embedding_dim, units, batch_first=True)
        self.decoder_embedding = nn.Embedding(vocab_ur, embedding_dim, padding_idx=PAD)
        self.decoder_rnn = rnn(embedding_dim, units, batch_first=True)
        self.decoder_dense = nn.Linear(units, vocab_ur)

    def encode(self, src):
        lengths = (src != PAD).sum(1).clamp(min=1)
        states, _ = self.encoder_rnn(self.encoder_embedding(src))
        return states[torch.arange(len(src), device=src.device), lengths - 1].unsqueeze(0)     # state at the last real word

    def forward(self, src, decoder_inputs):
        out, _ = self.decoder_rnn(self.decoder_embedding(decoder_inputs), self.encode(src))
        return self.decoder_dense(out)

    @torch.no_grad()
    def greedy(self, src, max_len=14):
        state = self.encode(src)
        token = torch.full((len(src), 1), SOS, dtype=torch.long, device=src.device)
        result = []
        for _ in range(max_len):
            out, state = self.decoder_rnn(self.decoder_embedding(token), state)
            token = self.decoder_dense(out).argmax(-1)          # the predicted word is the next input
            result.append(token)
        return torch.cat(result, dim=1)


def translate_fixed(net, vocab_en, vocab_ur, sentence):
    net.eval()
    return vocab_ur.decode(net.greedy(pad_batch([vocab_en.encode(sentence)]))[0].tolist())


pairs_a = list(zip(english_sentences, urdu_sentences))
vocab_en_a, vocab_ur_a = Vocab(english_sentences), Vocab(urdu_sentences)
src_a, dec_in_a, dec_out_a, _ = make_tensors(pairs_a, vocab_en_a, vocab_ur_a)
print("decoder input :", [vocab_ur_a.itos[i] for i in dec_in_a[3].tolist()])
print("decoder target:", [vocab_ur_a.itos[i] for i in dec_out_a[3].tolist()], "\n")

seed_everything(0)
fixed = Seq2Seq(len(vocab_en_a), len(vocab_ur_a)).to(device)
opt = torch.optim.Adam(fixed.parameters(), lr=1e-3)
for epoch in range(1, EPOCHS_A + 1):
    fixed.train()
    loss = F.cross_entropy(fixed(src_a, dec_in_a).reshape(-1, len(vocab_ur_a)), dec_out_a.reshape(-1), ignore_index=PAD)
    opt.zero_grad()
    loss.backward()
    opt.step()
    if epoch % 20 == 0:
        print(f"Epoch {epoch}/{EPOCHS_A} - loss: {loss.item():.4f}")

print()
for s in english_sentences + [" I love Programming", "What is your name", "I am fine", "How is your programming?"]:
    unknown = [w for w in tokenize(s) if w not in vocab_en_a.stoi]
    print(f"{s.strip():26s} ->  {translate_fixed(fixed, vocab_en_a, vocab_ur_a, s)}" + (f"      (unknown words: {unknown})" if unknown else ""))

# %% [markdown]
# With the target shifted the right way the model reproduces its four training sentences, and the
# decoding loop produces real sentences that end by themselves. The remaining lines show the limit of
# four training sentences: every other input is answered with one of the four memorised translations.
# Even `I love Programming` without the full stop — all three words are known now — comes out as the
# translation of *Hello, how are you?*. The model has not learned what the words mean; it has learned
# to tell four inputs apart. Whether an encoder–decoder RNN can *translate* needs a data set with
# sentences it has not seen — Part B.

# %% [markdown]
# ## Part B — Task 1: make your own data set and test it with the model
#
# **The data set.** A small English–Urdu grammar written for this notebook: a subject, a verb in one of
# three tenses, an object, and optionally a place and a time.
#
# | | English | Urdu |
# |---|---|---|
# | Word order | subject – verb – object – place – time | subject – time – place – object – verb |
# | Example | *the girl is reading a book at school now* | لڑکی اب اسکول میں کتاب پڑھ رہی ہے |
#
# Two things make it a real translation problem rather than word-for-word replacement:
#
# * **The word order differs.** The Urdu verb comes last, and time and place come before the object.
# * **The Urdu verb agrees with the subject** in gender and number (*he eats* کھاتا ہے, *she eats*
#   کھاتی ہے, *they eat* کھاتے ہیں). English *he*, *she* and *they* are all وہ in Urdu, so the
#   information from the first English word ends up in the last Urdu words.
#
# The grammar produces 7 560 different sentences. 600 are used for training, 150 for validation and 300
# for testing; the rest are not used. No test sentence occurs in the training data, but every word does:
# the model has to combine known words in new ways.

# %%
SUBJECTS = [   # English, Urdu, agreement of the Urdu verb, English number
    ("he", "وہ", "ms", "sg"), ("she", "وہ", "fs", "sg"), ("they", "وہ", "mp", "pl"), ("we", "ہم", "mp", "pl"),
    ("you", "آپ", "mp", "pl"), ("ali", "علی", "ms", "sg"), ("sara", "سارہ", "fs", "sg"),
    ("ahmed", "احمد", "ms", "sg"), ("fatima", "فاطمہ", "fs", "sg"), ("the boy", "لڑکا", "ms", "sg"),
    ("the girl", "لڑکی", "fs", "sg"), ("my brother", "میرا بھائی", "ms", "sg"), ("my sister", "میری بہن", "fs", "sg"),
    ("the children", "بچے", "mp", "pl"),
]
OBJECTS = {
    "apple": ("an apple", "سیب"), "mango": ("a mango", "آم"), "bread": ("bread", "روٹی"), "rice": ("rice", "چاول"),
    "water": ("water", "پانی"), "milk": ("milk", "دودھ"), "tea": ("tea", "چائے"), "book": ("a book", "کتاب"),
    "newspaper": ("a newspaper", "اخبار"), "letter": ("a letter", "خط"), "story": ("a story", "کہانی"),
}
VERBS = {      # English (he …s, they …, …ing), Urdu stem, Urdu future (singular, plural), objects that make sense
    "eat": (("eats", "eat", "eating"), "کھا", ("کھائے", "کھائیں"), ["apple", "mango", "bread", "rice"]),
    "drink": (("drinks", "drink", "drinking"), "پی", ("پیے", "پئیں"), ["water", "milk", "tea"]),
    "read": (("reads", "read", "reading"), "پڑھ", ("پڑھے", "پڑھیں"), ["book", "newspaper", "letter"]),
    "write": (("writes", "write", "writing"), "لکھ", ("لکھے", "لکھیں"), ["letter", "story"]),
    "buy": (("buys", "buy", "buying"), "خرید", ("خریدے", "خریدیں"), ["apple", "mango", "bread", "milk", "book", "newspaper"]),
}
TIMES = {
    "habitual": [("every day", "ہر روز"), ("every morning", "ہر صبح")],
    "continuous": [("now", "اب"), ("today", "آج")],
    "future": [("tomorrow", "کل"), ("tonight", "آج رات")],
}
PLACES = [("at home", "گھر میں"), ("at school", "اسکول میں"), ("in the garden", "باغ میں")]
PLACES_BUY = [("in the market", "بازار میں")]
NONE = (None, None)


def build_sentence(subject, verb, obj, tense, place, when):
    s_en, s_ur, agreement, number = subject
    (en_s, en_base, en_ing), stem, (future_sg, future_pl), _ = VERBS[verb]
    o_en, o_ur = OBJECTS[obj]
    auxiliary = "ہیں" if agreement == "mp" else "ہے"
    if tense == "habitual":                                         # he eats / وہ کھاتا ہے
        v_en = en_s if number == "sg" else en_base
        v_ur = stem + {"ms": "تا", "fs": "تی", "mp": "تے"}[agreement] + " " + auxiliary
    elif tense == "continuous":                                     # he is eating / وہ کھا رہا ہے
        v_en = ("is " if number == "sg" else "are ") + en_ing
        v_ur = stem + " " + {"ms": "رہا", "fs": "رہی", "mp": "رہے"}[agreement] + " " + auxiliary
    else:                                                           # he will eat / وہ کھائے گا
        v_en = "will " + en_base
        v_ur = (future_pl if agreement == "mp" else future_sg) + " " + {"ms": "گا", "fs": "گی", "mp": "گے"}[agreement]
    english = " ".join(x for x in [s_en, v_en, o_en, place[0], when[0]] if x)
    urdu = " ".join(x for x in [s_ur, when[1], place[1], o_ur, v_ur] if x)
    return english, urdu


ALL_PAIRS = []
for subject, (verb, spec), tense in itertools.product(SUBJECTS, VERBS.items(), TIMES):
    for obj, place, when in itertools.product(spec[3], [NONE] + (PLACES_BUY if verb == "buy" else PLACES), [NONE] + TIMES[tense]):
        ALL_PAIRS.append(build_sentence(subject, verb, obj, tense, place, when))
assert len({e for e, _ in ALL_PAIRS}) == len(ALL_PAIRS)            # every English sentence is different

random.Random(0).shuffle(ALL_PAIRS)
N_TRAIN, N_VAL, N_TEST = (120, 60, 60) if QUICK else (600, 150, 300)
train_pairs = ALL_PAIRS[:N_TRAIN]
val_pairs = ALL_PAIRS[N_TRAIN:N_TRAIN + N_VAL]
test_pairs = ALL_PAIRS[N_TRAIN + N_VAL:N_TRAIN + N_VAL + N_TEST]

vocab_en, vocab_ur = Vocab([e for e, _ in train_pairs]), Vocab([u for _, u in train_pairs])
train_t, val_t, test_t = (make_tensors(p, vocab_en, vocab_ur) for p in (train_pairs, val_pairs, test_pairs))

print(f"sentences the grammar can make: {len(ALL_PAIRS):,} | train {len(train_pairs)} | validation {len(val_pairs)} | test {len(test_pairs)}")
print(f"vocabulary: {len(vocab_en)} English and {len(vocab_ur)} Urdu tokens (incl. <pad>, <sos>, <eos>, <unk>)")
print(f"longest sentence: {train_t[0].shape[1]} English words, {train_t[1].shape[1] - 1} Urdu words")
unknown_test = sum(UNK in vocab_en.encode(e) for e, _ in test_pairs)
print(f"test sentences that are also in the training data: {len(set(test_pairs) & set(train_pairs))} | with a word the model has never seen: {unknown_test}")
print("\nexamples:")
for e, u in train_pairs[:8]:
    print("   ", e)
    print("   ", u)

# %% [markdown]
# **How the results are measured.** The model translates each sentence with greedy decoding (its own
# predictions are fed back, no help from the reference), and the result is compared with the one
# correct Urdu sentence of the grammar:
#
# * **exact match** — the share of sentences that are entirely correct;
# * **word error rate (WER)** — the number of words that have to be replaced, inserted or deleted to
#   turn the output into the reference, divided by the number of reference words.
#
# A **nearest-neighbour baseline** shows what memorising gives: find the training sentence that shares
# the most words with the input and return its translation.

# %%
def edit_distance(a, b):
    row = list(range(len(b) + 1))
    for i, x in enumerate(a, start=1):
        previous, row[0] = row[0], i
        for j, y_ in enumerate(b, start=1):
            previous, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, previous + (x != y_))
    return row[-1]


def cut(ids):
    out = []
    for i in ids:
        if i == EOS:
            break
        if i != PAD:
            out.append(i)
    return out


def score(hypotheses, references):
    exact = sum(h == r for h, r in zip(hypotheses, references)) / len(references)
    wer = sum(edit_distance(h, r) for h, r in zip(hypotheses, references)) / sum(len(r) for r in references)
    return {"exact": exact, "wer": wer}


@torch.no_grad()
def evaluate(net, tensors):
    net.eval()
    return score([cut(h) for h in net.greedy(tensors[0]).tolist()], tensors[3])


def nearest_neighbour(english):
    words_in = set(tokenize(english))
    best = max(train_pairs, key=lambda p: len(words_in & set(tokenize(p[0]))) / len(words_in | set(tokenize(p[0]))))
    return vocab_ur.encode(best[1])


BASELINE = {"validation": score([nearest_neighbour(e) for e, _ in val_pairs], val_t[3]),
            "test": score([nearest_neighbour(e) for e, _ in test_pairs], test_t[3])}
print(f"nearest-neighbour baseline | test: exact match {BASELINE['test']['exact']:.3f}, WER {BASELINE['test']['wer']:.3f}")


def train_translator(units=256, lr=1e-3, epochs=100, seed=0, cell="rnn", batch_size=32, verbose=False):
    """Adam + cross-entropy with teacher forcing; validation by greedy decoding after every epoch."""
    seed_everything(seed)
    net = Seq2Seq(len(vocab_en), len(vocab_ur), units=units, cell=cell).to(device)
    optim = torch.optim.Adam(net.parameters(), lr=lr)
    src, dec_in, dec_out, _ = train_t
    hist = {"loss": [], "val_exact": [], "val_wer": []}
    start = time.time()
    for epoch in range(1, epochs + 1):
        net.train()
        order = torch.randperm(len(src), device=device)
        total = 0.0
        for i in range(0, len(order), batch_size):
            idx = order[i:i + batch_size]
            loss = F.cross_entropy(net(src[idx], dec_in[idx]).reshape(-1, len(vocab_ur)), dec_out[idx].reshape(-1), ignore_index=PAD)
            optim.zero_grad()
            loss.backward()
            optim.step()
            total += loss.item() * len(idx)
        v = evaluate(net, val_t)
        hist["loss"].append(total / len(src))
        hist["val_exact"].append(v["exact"])
        hist["val_wer"].append(v["wer"])
        if verbose and (epoch % 10 == 0 or epoch == 1):
            print(f"Epoch {epoch}/{epochs} - loss: {hist['loss'][-1]:.4f} - val_exact_match: {v['exact']:.3f} - val_WER: {v['wer']:.3f}")
    hist["seconds"] = time.time() - start
    return net, hist

# %% [markdown]
# ### The tutorial model on the new data
# Tutorial settings: embedding 128, SimpleRNN 256 units, Adam with its default learning rate 0.001,
# 100 epochs, batch size 32 (the Keras default).

# %%
EPOCHS = 4 if QUICK else 100
tutorial_net, tutorial_hist = train_translator(units=256, lr=1e-3, epochs=EPOCHS, seed=0, verbose=True)
TUTORIAL_TEST = evaluate(tutorial_net, test_t)
print(f"\nparameters: {count(tutorial_net):,} | training time {tutorial_hist['seconds']:.0f}s")
print(f"test set ({len(test_pairs)} sentences the model has never seen): exact match {TUTORIAL_TEST['exact']:.3f} | WER {TUTORIAL_TEST['wer']:.3f}")
print(f"nearest-neighbour baseline:                          exact match {BASELINE['test']['exact']:.3f} | WER {BASELINE['test']['wer']:.3f}")


def show_translations(net, pairs, limit=6, only_wrong=False):
    net.eval()
    shown = 0
    for english, urdu in pairs:
        output = translate_fixed(net, vocab_en, vocab_ur, english)
        correct = output == " ".join(tokenize(urdu))
        if only_wrong and correct:
            continue
        print(f"    English  : {english}")
        print(f"    model    : {output}")
        print(f"    reference: {urdu}   [{'correct' if correct else 'WRONG'}]\n")
        shown += 1
        if shown == limit:
            break
    return shown


print("\nfirst test sentences:")
show_translations(tutorial_net, test_pairs, limit=5)
print("test sentences the model gets wrong:")
if show_translations(tutorial_net, test_pairs, limit=5, only_wrong=True) == 0:
    print("    (none)")

# %% [markdown]
# ### Where do the errors come from?
# Every Urdu word of the grammar has a role (subject, time, place, object, verb, the ending that agrees
# with the subject). For the wrong test sentences that have the right length, the cell below counts
# which role the wrong words have. It also tests the model on sentences from outside the grammar.

# %%
ROLE = {}
for _, s_ur, _, _ in SUBJECTS:
    ROLE.update({w: "subject" for w in s_ur.split()})
for options in TIMES.values():
    for _, t_ur in options:
        ROLE.update({w: "time" for w in t_ur.split()})
for _, p_ur in PLACES + PLACES_BUY:
    ROLE.update({w: "place" for w in p_ur.split()})
ROLE.update({o_ur: "object" for _, o_ur in OBJECTS.values()})
for _, stem, futures, _ in VERBS.values():
    ROLE.update({stem: "verb", **{f: "verb" for f in futures}, **{stem + e: "verb" for e in ("تا", "تی", "تے")}})
ROLE.update({w: "agreement / tense ending" for w in ("رہا", "رہی", "رہے", "گا", "گی", "گے", "ہے", "ہیں")})


def error_roles(net, tensors):
    net.eval()
    hypotheses = [cut(h) for h in net.greedy(tensors[0]).tolist()]
    roles, wrong, different_length = Counter(), 0, 0
    for h, r in zip(hypotheses, tensors[3]):
        if h == r:
            continue
        wrong += 1
        if len(h) != len(r):
            different_length += 1
            continue
        roles.update(ROLE.get(vocab_ur.itos[b], "other") for a, b in zip(h, r) if a != b)
    return wrong, different_length, roles


wrong, different_length, roles = error_roles(tutorial_net, test_t)
print(f"{wrong} of {len(test_pairs)} test sentences are wrong; {different_length} of them have the wrong length")
print("wrong words in the remaining sentences, by the role of the reference word:")
for role, n in roles.most_common():
    print(f"    {role:26s} {n}")
ROLE_ERRORS = {"wrong": wrong, "different_length": different_length, "roles": dict(roles)}

print("\nother sentences (the first two are outside the grammar, the third is nonsense, the fourth follows the grammar):")
for s in ["I love programming", "Hello, how are you?", "sara eats a book", "the boy will drink tea at school tomorrow"]:
    unknown = [w for w in tokenize(s) if w not in vocab_en.stoi]
    print(f"    English: {s}" + (f"      (unknown words: {unknown})" if unknown else ""))
    print(f"    model  : {translate_fixed(tutorial_net, vocab_en, vocab_ur, s)}\n")

# %% [markdown]
# ## Part C — Task 2: change the number of units, the epochs and the learning rate
#
# One setting is changed at a time, starting from the tutorial values (256 units, learning rate 0.001).
# Every configuration is trained with **three random seeds**, and the validation exact match is
# recorded after every epoch, so the effect of the number of epochs can be read from the same curves.
# Lines are the mean of the three seeds; the shaded band is their range.
#
# The tutorial text suggests switching to a GRU "for better performance"; one GRU run with the tutorial
# settings is added for comparison.

# %%
SEEDS = [0] if QUICK else [0, 1, 2]
UNITS = [16, 64, 256, 512]
LRS = [1e-4, 1e-3, 1e-2]

SWEEP = {}
start = time.time()
for units in UNITS:
    SWEEP[("units", units)] = [train_translator(units=units, lr=1e-3, epochs=EPOCHS, seed=s)[1] for s in SEEDS]
for lr in LRS:
    SWEEP[("lr", lr)] = SWEEP[("units", 256)] if lr == 1e-3 else [train_translator(units=256, lr=lr, epochs=EPOCHS, seed=s)[1] for s in SEEDS]
SWEEP[("gru", 256)] = [train_translator(units=256, lr=1e-3, epochs=EPOCHS, seed=s, cell="gru")[1] for s in SEEDS]
print(f"{(len(UNITS) + len(LRS)) * len(SEEDS)} training runs in {time.time() - start:.0f}s\n")

checkpoints = [e for e in (5, 10, 25, 50, 100) if e <= EPOCHS] or [EPOCHS]


def sweep_table(kind, values, label):
    print(f"validation exact match, mean of {len(SEEDS)} seeds (min – max)")
    print(f"{label:28s}" + "".join(f"{'after ' + str(e) + ' epochs':>24s}" for e in checkpoints) + f"{'WER at the end':>18s}")
    for v in values:
        runs = np.array([h["val_exact"] for h in SWEEP[(kind, v)]])
        wer = np.mean([h["val_wer"][-1] for h in SWEEP[(kind, v)]])
        print(f"{str(v):28s}" + "".join(f"{runs[:, e - 1].mean():11.3f} ({runs[:, e - 1].min():.3f}–{runs[:, e - 1].max():.3f})" for e in checkpoints) + f"{wer:18.3f}")
    print()


sweep_table("units", UNITS, "units (learning rate 0.001)")
sweep_table("lr", LRS, "learning rate (256 units)")
sweep_table("gru", [256], "GRU units (lr 0.001)")

# %%
fig, axes = plt.subplots(1, 2, figsize=(12.5, 3.9), sharey=True)
epochs_axis = np.arange(1, EPOCHS + 1)
for ax, kind, values, title, fmt in [(axes[0], "units", UNITS, "Number of RNN units (learning rate 0.001)", "{} units"),
                                     (axes[1], "lr", LRS, "Learning rate (256 units)", "learning rate {}")]:
    for k, v in enumerate(values):
        runs = np.array([h["val_exact"] for h in SWEEP[(kind, v)]])
        ax.fill_between(epochs_axis, runs.min(0), runs.max(0), color=PALETTE[k], alpha=0.18, linewidth=0)
        ax.plot(epochs_axis, runs.mean(0), color=PALETTE[k], label=fmt.format(v))
    ax.set(xlabel="epoch", title=title, ylim=(0, 1.03))
    ax.xaxis.set_major_locator(plt.MaxNLocator(integer=True))
    ax.legend(frameon=False, fontsize=8.5, loc="upper left")
axes[0].set_ylabel("validation exact match")
fig.tight_layout()
fig.savefig(OUT / "units_epochs_learning_rate.png")
plt.show()

fig, axes = plt.subplots(1, 2, figsize=(12.5, 3.6))
for k, (key, name) in enumerate([(("units", 256), "SimpleRNN, 256 units"), (("gru", 256), "GRU, 256 units")]):
    for ax, metric in zip(axes, ("loss", "val_exact")):
        runs = np.array([h[metric] for h in SWEEP[key]])
        ax.fill_between(epochs_axis, runs.min(0), runs.max(0), color=PALETTE[k], alpha=0.18, linewidth=0)
        ax.plot(epochs_axis, runs.mean(0), color=PALETTE[k], label=name)
axes[0].set(xlabel="epoch", ylabel="training loss", title="Training loss (log scale)", yscale="log")
axes[1].set(xlabel="epoch", ylabel="validation exact match", title="Validation exact match", ylim=(0, 1.03))
for ax in axes:
    ax.xaxis.set_major_locator(plt.MaxNLocator(integer=True))
axes[1].legend(frameon=False, fontsize=8.5, loc="lower right")
fig.tight_layout()
fig.savefig(OUT / "simple_rnn_vs_gru.png")
plt.show()

# %% [markdown]
# ### Test-set results for the settings compared above
# The final models of the three seeds are not kept during the sweep; the two configurations of interest
# are trained once more (seed 0) and run on the test set.

# %%
FINAL = {"SimpleRNN 256 units, lr 0.001 (tutorial)": {"test": TUTORIAL_TEST, "params": count(tutorial_net), "seconds": tutorial_hist["seconds"]}}
for name, kwargs in [("SimpleRNN 64 units, lr 0.001", dict(units=64)), ("GRU 256 units, lr 0.001", dict(units=256, cell="gru"))]:
    net, hist = train_translator(epochs=EPOCHS, seed=0, **kwargs)
    FINAL[name] = {"test": evaluate(net, test_t), "params": count(net), "seconds": hist["seconds"]}
    if "GRU" in name:
        gru_net = net

print(f"{'model (100 epochs, seed 0)':44s}{'parameters':>12s}{'test exact match':>18s}{'test WER':>10s}{'train time':>12s}")
print(f"{'nearest-neighbour baseline':44s}{'—':>12s}{BASELINE['test']['exact']:18.3f}{BASELINE['test']['wer']:10.3f}{'—':>12s}")
for name, r in FINAL.items():
    print(f"{name:44s}{r['params']:12,}{r['test']['exact']:18.3f}{r['test']['wer']:10.3f}{r['seconds']:11.0f}s")

wrong_g, length_g, roles_g = error_roles(gru_net, test_t)
print(f"\nGRU: {wrong_g} of {len(test_pairs)} test sentences wrong ({length_g} with the wrong length); wrong words by role: {dict(roles_g)}")

# %% [markdown]
# ## Part D — Task 3: a one-to-many RNN for baby name generation
#
# In a **one-to-many** RNN a single input starts the sequence and the network produces many outputs.
# Here the one input is a start signal; the network outputs the first letter, that letter is fed back
# in as the next input, and so on until the network outputs the end signal:
#
# `start → s → a → r → a → end`
#
# The model works on characters. It is trained on a list of first names (the `names.txt` file of
# Karpathy's *makemore* project, which comes from US baby-name statistics) to predict the next letter
# of a name from the letters so far. Start and end are the same token, written `.` here. About 2 500
# names occur twice in the file; duplicates are removed first, so that a held-out name really is a name
# the model has never seen.
#
# `Embedding(27, 32)` → `SimpleRNN(128)` → `Dense(27)`; 5 % of the names are held out for validation and
# 5 % for testing.

# %%
entries = [n.strip().lower() for n in (DATA / "names" / "names.txt").read_text().split()]
names = sorted({n for n in entries if n and all(c in string.ascii_lowercase for c in n)})     # every name once
print(f"{len(entries):,} entries in the file, {len(names):,} different names")
random.Random(0).shuffle(names)
if QUICK:
    names = names[:4000]
n_held = len(names) // 20
names_val, names_test, names_train = names[:n_held], names[n_held:2 * n_held], names[2 * n_held:]

CHARS = "." + string.ascii_lowercase          # index 0 = start / end
STOI = {c: i for i, c in enumerate(CHARS)}
IGNORE = -100


def encode_names(name_list):
    longest = max(len(n) for n in name_list) + 1
    x = torch.zeros(len(name_list), longest, dtype=torch.long)
    y = torch.full((len(name_list), longest), IGNORE, dtype=torch.long)
    for i, n in enumerate(name_list):
        ids = [0] + [STOI[c] for c in n] + [0]
        x[i, :len(ids) - 1] = torch.tensor(ids[:-1])          # . s a r a
        y[i, :len(ids) - 1] = torch.tensor(ids[1:])           # s a r a .
    return x.to(device), y.to(device)


Xn_train, Yn_train = encode_names(names_train)
Xn_val, Yn_val = encode_names(names_val)
Xn_test, Yn_test = encode_names(names_test)
print(f"train {len(names_train):,} | validation {len(names_val):,} | test {len(names_test):,}")
print("examples:", ", ".join(names_train[:10]))
print(f"length: {min(map(len, names))}–{max(map(len, names))} letters, mean {np.mean([len(n) for n in names]):.1f}")
print("\ninput :", [CHARS[i] for i in Xn_train[0].tolist()][:len(names_train[0]) + 1])
print("target:", [CHARS[i] for i in Yn_train[0].tolist()[:len(names_train[0]) + 1]])

# Reference models without a network: letter frequencies, and "next letter given the current letter" (bigram)
unigram = np.ones(27)
bigram = np.ones((27, 27))                                       # add-one smoothing
for n in names_train:
    ids = [0] + [STOI[c] for c in n] + [0]
    for a, b in zip(ids[:-1], ids[1:]):
        unigram[b] += 1
        bigram[a, b] += 1
unigram /= unigram.sum()
bigram /= bigram.sum(1, keepdims=True)


def reference_loss(name_list):
    uni = bi = letters = 0
    for n in name_list:
        ids = [0] + [STOI[c] for c in n] + [0]
        for a, b in zip(ids[:-1], ids[1:]):
            uni -= np.log(unigram[b])
            bi -= np.log(bigram[a, b])
            letters += 1
    return uni / letters, bi / letters


REF_VAL, REF_TEST = reference_loss(names_val), reference_loss(names_test)
print(f"\ncross-entropy per letter on the test names: uniform guess {np.log(27):.3f} | letter frequencies {REF_TEST[0]:.3f} | bigram {REF_TEST[1]:.3f}")

# %%
class NameRNN(nn.Module):
    def __init__(self, vocab=27, embedding_dim=32, units=128):
        super().__init__()
        self.embedding = nn.Embedding(vocab, embedding_dim)
        self.rnn = nn.RNN(embedding_dim, units, batch_first=True)
        self.dense = nn.Linear(units, vocab)

    def forward(self, x, state=None):
        out, state = self.rnn(self.embedding(x), state)
        return self.dense(out), state


@torch.no_grad()
def name_loss(net, x, y):
    net.eval()
    return F.cross_entropy(net(x)[0].reshape(-1, 27), y.reshape(-1), ignore_index=IGNORE).item()


seed_everything(0)
name_rnn = NameRNN().to(device)
print(name_rnn)
print(f"parameters: {count(name_rnn):,}\n")

NAME_EPOCHS = 2 if QUICK else 20
name_opt = torch.optim.Adam(name_rnn.parameters(), lr=2e-3)
name_hist = {"loss": [], "val_loss": []}
start = time.time()
for epoch in range(1, NAME_EPOCHS + 1):
    name_rnn.train()
    order = torch.randperm(len(Xn_train), device=device)
    total = letters = 0
    for i in range(0, len(order), 128):
        idx = order[i:i + 128]
        loss = F.cross_entropy(name_rnn(Xn_train[idx])[0].reshape(-1, 27), Yn_train[idx].reshape(-1), ignore_index=IGNORE)
        name_opt.zero_grad()
        loss.backward()
        name_opt.step()
        n_letters = int((Yn_train[idx] != IGNORE).sum())
        total += loss.item() * n_letters
        letters += n_letters
    name_hist["loss"].append(total / letters)
    name_hist["val_loss"].append(name_loss(name_rnn, Xn_val, Yn_val))
    if epoch % 4 == 0 or epoch == 1:
        print(f"Epoch {epoch}/{NAME_EPOCHS} - loss: {name_hist['loss'][-1]:.4f} - val_loss: {name_hist['val_loss'][-1]:.4f}")
name_hist["seconds"] = time.time() - start
NAME_TEST = name_loss(name_rnn, Xn_test, Yn_test)
print(f"\ntest cross-entropy per letter: RNN {NAME_TEST:.3f} | bigram {REF_TEST[1]:.3f} | letter frequencies {REF_TEST[0]:.3f}   ({name_hist['seconds']:.0f}s)")

# %% [markdown]
# ### Generating names
# Generation is the one-to-many loop: feed the start token, **sample** a letter from the predicted
# distribution, feed it back, stop at the end token. The **temperature** divides the scores before the
# softmax: below 1 the model keeps to its most likely letters (safer, more repetitive names), above 1
# it takes more risks. A name can also be started with given letters.

# %%
@torch.no_grad()
def generate(net, n, temperature=1.0, prefix="", max_len=20, seed=0):
    net.eval()
    generator = torch.Generator(device=device).manual_seed(seed)
    token = torch.zeros(n, 1, dtype=torch.long, device=device)            # the one input: the start token
    state = None
    for c in prefix:                                                       # optional: letters the name must start with
        _, state = net(token, state)
        token = torch.full((n, 1), STOI[c], dtype=torch.long, device=device)
    result, alive = [prefix] * n, [True] * n
    for _ in range(max_len):
        logits, state = net(token, state)
        token = torch.multinomial(F.softmax(logits[:, -1] / temperature, dim=-1), 1, generator=generator)
        for i, t in enumerate(token[:, 0].tolist()):
            if alive[i]:
                if t == 0:
                    alive[i] = False
                else:
                    result[i] += CHARS[t]
        if not any(alive):
            break
    return result


def generate_bigram(n, seed=0):
    rng = np.random.default_rng(seed)
    result = []
    for _ in range(n):
        name, current = "", 0
        while len(name) < 20:
            current = rng.choice(27, p=bigram[current])
            if current == 0:
                break
            name += CHARS[current]
        result.append(name)
    return result


train_set, held_out = set(names_train), set(names_val) | set(names_test)
N_SAMPLES = 300 if QUICK else 5000


def describe(samples):
    return {"in_train": np.mean([s in train_set for s in samples]), "in_held_out": np.mean([s in held_out for s in samples]),
            "unique": len(set(samples)) / len(samples), "mean_length": float(np.mean([len(s) for s in samples]))}


GENERATED = {"bigram model": describe(generate_bigram(N_SAMPLES))}
SAMPLES = {}
for temperature in (0.5, 1.0, 1.5):
    SAMPLES[temperature] = generate(name_rnn, N_SAMPLES, temperature)
    GENERATED[f"RNN, temperature {temperature}"] = describe(SAMPLES[temperature])

for temperature in (0.5, 1.0, 1.5):
    print(f"temperature {temperature}: " + ", ".join(SAMPLES[temperature][:16]))
print()
for prefix in ("z", "sa", "mo", "kh"):
    print(f"names starting with '{prefix}': " + ", ".join(generate(name_rnn, 10, 0.8, prefix=prefix, seed=1)))

print(f"\n{N_SAMPLES} generated names each (the {len(held_out):,} held-out names are real names the model never saw)")
print(f"{'':24s}{'a training name':>17s}{'a held-out real name':>22s}{'different names':>17s}{'mean length':>13s}")
for name, d in GENERATED.items():
    print(f"{name:24s}{d['in_train']:17.1%}{d['in_held_out']:22.1%}{d['unique']:17.1%}{d['mean_length']:13.1f}")
print(f"{'real names (training)':24s}{'':17s}{'':22s}{'':17s}{np.mean([len(n) for n in names_train]):13.1f}")

fig, axes = plt.subplots(1, 2, figsize=(12.5, 3.6))
ep = np.arange(1, NAME_EPOCHS + 1)
axes[0].plot(ep, name_hist["loss"], label="RNN, training")
axes[0].plot(ep, name_hist["val_loss"], label="RNN, validation")
for value, label in [(REF_VAL[1], "bigram model"), (REF_VAL[0], "letter frequencies")]:
    axes[0].axhline(value, color="#888888", linestyle=":", linewidth=1.2)
    axes[0].text(NAME_EPOCHS, value + 0.012, label, ha="right", fontsize=8.5, color="#555555")
axes[0].set(xlabel="epoch", ylabel="cross-entropy per letter", title="Next-letter prediction")
axes[0].xaxis.set_major_locator(plt.MaxNLocator(integer=True))
axes[0].legend(frameon=False, fontsize=8.5, loc="center right")

lengths = np.arange(2, 13)
real = Counter(len(n) for n in names_train)
made = Counter(len(n) for n in SAMPLES[1.0])
axes[1].bar(lengths - 0.2, [real[l] / len(names_train) for l in lengths], 0.38, label="real names (training)")
axes[1].bar(lengths + 0.2, [made[l] / N_SAMPLES for l in lengths], 0.38, label="generated, temperature 1.0")
axes[1].set(xlabel="letters in the name", ylabel="share of names", title="Length of real and generated names")
axes[1].set_xticks(lengths)
axes[1].grid(axis="x", visible=False)
axes[1].legend(frameon=False, fontsize=8.5)
fig.tight_layout()
fig.savefig(OUT / "name_generation.png")
plt.show()

# %% [markdown]
# ## Part E — Summary

# %%
print("Translation (own data set, test sentences never seen in training)")
print(f"  {'nearest-neighbour baseline':44s} exact match {BASELINE['test']['exact']:.3f} | WER {BASELINE['test']['wer']:.3f}")
for name, r in FINAL.items():
    print(f"  {name:44s} exact match {r['test']['exact']:.3f} | WER {r['test']['wer']:.3f}")
print("\nName generation (cross-entropy per letter on held-out names; lower is better)")
print(f"  letter frequencies {REF_TEST[0]:.3f} | bigram {REF_TEST[1]:.3f} | one-to-many RNN {NAME_TEST:.3f}")

if not QUICK:
    summary = {
        "tutorial_port": {"final_loss": history["loss"][-1], "final_accuracy": history["accuracy"][-1], "translate_output": result},
        "baseline": BASELINE, "final": FINAL, "role_errors": ROLE_ERRORS,
        "sweep": {f"{k[0]}={k[1]}": {"val_exact": [h["val_exact"] for h in v], "val_wer": [h["val_wer"] for h in v],
                                     "loss": [h["loss"] for h in v]} for k, v in SWEEP.items()},
        "names": {"test_loss": NAME_TEST, "reference_test": {"unigram": REF_TEST[0], "bigram": REF_TEST[1]},
                  "history": name_hist, "generated": GENERATED},
    }
    (OUT / "results.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False), encoding="utf-8")

# %% [markdown]
# ## Conclusions
#
# **The tutorial (Part A).**
#
# * The code runs as given: after 100 epochs the loss is 0.003 and the training accuracy 100 %. But
#   `translate(" I love Programming")` returns ten empty words.
# * **The training target is shifted the wrong way.** The decoder is given the Urdu sentence and has to
#   output the same sentence one step later, i.e. the word it was given a step earlier. That can be
#   done without looking at the English sentence, and the trained model does exactly that: for all 16
#   combinations of an English sentence with an Urdu decoder input, 160 of 160 output words are the
#   previous decoder input. The 100 % accuracy says nothing about translation.
# * **`translate` feeds zeros to the decoder**, so the model repeats the padding it is given. The four
#   *training* sentences are "translated" to empty strings as well.
# * Punctuation is glued to the words (`programming.`), so `Programming` without the full stop is an
#   unknown word and is silently dropped.
# * With `<sos>`/`<eos>` tokens, the next word as target and a decoding loop, the same network
#   reproduces its four training sentences. Everything else is answered with one of the four memorised
#   translations — *I love Programming* without the full stop comes out as the Urdu for *Hello, how
#   are you?*.
#
# **Task 1 — own data set** (a small English–Urdu grammar: 7 560 possible sentences, 600 used for
# training, 150 for validation, 300 for testing; no test sentence occurs in the training data):
#
# | 300 unseen test sentences, 100 epochs | Parameters | Exact match | Word error rate |
# |---|---|---|---|
# | Nearest-neighbour baseline (translation of the most similar training sentence) | — | 0.000 | 0.310 |
# | SimpleRNN, 64 units | 48,271 | 0.043 | 0.403 |
# | SimpleRNN, 256 units — the tutorial model | 236,239 | 0.397 | 0.180 |
# | GRU, 256 units | 631,503 | **0.933** | **0.017** |
#
# * **The tutorial model does translate, but only partly.** It gets 40 % of the unseen sentences
#   entirely right and has a clearly lower word error rate than copying the most similar training
#   sentence (0.18 against 0.31). It has learned the Urdu word order: sentences such as *the children
#   will buy a newspaper in the market tomorrow* come out correctly.
# * **What it gets wrong is the middle of the sentence.** In the 139 wrong sentences that have the
#   right length, the wrong words are verbs (101) and objects (95), sometimes the agreement or tense
#   ending (32), almost never the place (3) and never the subject or the time. A typical output is
#   fluent Urdu about the right person at the right time and place, doing something else (*the girl is
#   writing a story in the garden today* → "the girl is eating rice in the garden today"). The whole
#   English sentence has to fit into one 256-number state, and its beginning and end survive better
#   than its middle.
# * **It memorises.** The training loss keeps falling to 0.001, but the validation result stops
#   improving after about 50 epochs.
# * **It cannot say "I don't know".** Sentences with unknown words get a fluent translation of some
#   other sentence, and the nonsense input *sara eats a book* becomes "Sara buys a book".
#
# **Task 2 — units, epochs, learning rate** (validation exact match, mean of 3 seeds):
#
# | Units (learning rate 0.001) | 10 epochs | 25 epochs | 50 epochs | 100 epochs | WER after 100 |
# |---|---|---|---|---|---|
# | 16 | 0.00 | 0.00 | 0.00 | 0.00 | 0.87 |
# | 64 | 0.00 | 0.00 | 0.02 | 0.05 | 0.41 |
# | 256 (tutorial) | 0.08 | 0.34 | 0.42 | 0.43 | 0.17 |
# | 512 | 0.18 | 0.48 | 0.55 | 0.56 | 0.12 |
#
# | Learning rate (256 units) | 10 epochs | 25 epochs | 50 epochs | 100 epochs | WER after 100 |
# |---|---|---|---|---|---|
# | 0.0001 | 0.00 | 0.00 | 0.02 | 0.19 | 0.26 |
# | 0.001 (default) | 0.08 | 0.34 | 0.42 | 0.43 | 0.17 |
# | 0.01 | 0.01 | 0.03 | 0.01 | 0.00 | 0.59 |
#
# * **Units.** Every increase helps, up to the largest size tried: 16 units cannot translate at all,
#   64 hardly, 256 reach 0.43 and 512 reach 0.56. This is different from the tagging task of Tutorial
#   14_A, where 8 units were enough: here the state has to carry the complete sentence from the
#   encoder to the decoder.
# * **Epochs.** With the tutorial settings: 0.08 after 10 epochs, 0.34 after 25, 0.42 after 50, 0.43
#   after 100. About 50 epochs are needed; the second 50 add nothing.
# * **Learning rate.** 0.0001 is too slow (0.19 after 100 epochs, still rising). 0.01 does not work at
#   all: the SimpleRNN never gets beyond 0.04 and ends at 0.00.
# * **The type of recurrent layer matters more than all three settings.** A GRU of the same size reaches
#   0.95 on validation and 0.93 on the test set. Its 20 remaining errors are again verbs and endings.
#   The tutorial text's remark that LSTM or GRU give "better performance" is confirmed here, and the
#   difference is large.
#
# **Task 3 — one-to-many RNN for baby names** (character level, 25,083 parameters, 26 546 training
# names, 20 epochs):
#
# | Cross-entropy per letter on 1 474 held-out names | |
# |---|---|
# | Uniform guess over 27 symbols | 3.296 |
# | Letter frequencies | 2.808 |
# | Bigram model (next letter given the current one) | 2.452 |
# | One-to-many RNN | **2.013** |
#
# * The RNN predicts the next letter clearly better than a model that only knows the current letter:
#   its state carries information about the whole name so far.
# * The generated names look like names (*makeda, adliana, keyah, jamier, bradyn, kiena*), can be
#   started with given letters (*zaire, zayde, sabir, salah, khalie*), and have the same length
#   distribution as real names (mean 6.2 letters for both).
# * **It generalises rather than copies.** Of 5 000 names sampled at temperature 1.0, 21 % are training
#   names, 1.6 % are real names from the held-out set that the model has never seen, and the rest are
#   new. The bigram model produces 10 % training names and 1.0 % held-out names.
# * **Temperature** trades safety against variety. At 0.5, 58 % of the samples are training names and
#   only 64 % of the samples are different from each other; at 1.5 nearly every sample is different,
#   but only 8 % are known names and many no longer look like names (*bladgmono*, *krygy*).
#
# **Limits of these numbers.** The translation data comes from a small grammar written for this
# notebook (14 subjects, 5 verbs, 11 objects, 3 tenses, 4 places, 6 time expressions); a model that
# translates it has learned this grammar, not English-to-Urdu translation. The Urdu side was written by
# hand and should be checked by an Urdu speaker before the data is used elsewhere; the future forms of
# پینا in particular (پیے گا, پئیں گے) have more than one accepted spelling. Exact match accepts only one
# translation per sentence. The settings in Task 2 were compared on the validation set with three seeds;
# the test-set numbers are single runs. The quality of the generated names is measured by statistics
# (cross-entropy, share of real names), not by asking people.
