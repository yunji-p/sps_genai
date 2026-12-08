"""Assignment 5: corpus, vocabulary and training windows from the Module 8 GPT practical."""
import json
import os
import re
import urllib.request
from collections import Counter

import torch
from torch.utils.data import Dataset

GUTENBERG_URL = "https://www.gutenberg.org/cache/epub/1184/pg1184.txt"
PAD, UNK = "<PAD>", "<UNK>"


def load_monte_cristo(cache_path="data/monte_cristo.txt"):
    """Download The Count of Monte Cristo once, then keep only the novel (as the practical does)."""
    if os.path.exists(cache_path):
        with open(cache_path, encoding="utf-8") as fh:
            raw_text = fh.read()
    else:
        with urllib.request.urlopen(GUTENBERG_URL, timeout=60) as resp:
            raw_text = resp.read().decode("utf-8")
        os.makedirs(os.path.dirname(cache_path) or ".", exist_ok=True)
        with open(cache_path, "w", encoding="utf-8") as fh:
            fh.write(raw_text)
    start_idx = raw_text.find("Chapter 1")
    end_idx = raw_text.rfind("Chapter 5")
    return raw_text[start_idx:end_idx]


def tokenize(text):
    """Strip punctuation, lowercase, split on whitespace (word-level tokens)."""
    return re.sub(r"[^a-zA-Z0-9\s]", "", text).lower().split()


def build_vocab(tokens, vocab_size=10_000):
    """<PAD>=0, <UNK>=1, then the most frequent words, most common first."""
    counter = Counter(tokens)
    vocab = {word: idx + 2 for idx, (word, _) in enumerate(counter.most_common(vocab_size - 2))}
    vocab[PAD] = 0
    vocab[UNK] = 1
    inv_vocab = {idx: word for word, idx in vocab.items()}
    return vocab, inv_vocab


def encode(words, vocab):
    return [vocab.get(w, vocab[UNK]) for w in words]


def save_vocab(vocab, path):
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(vocab, fh)


def load_vocab(path):
    with open(path, encoding="utf-8") as fh:
        vocab = json.load(fh)
    inv_vocab = {idx: word for word, idx in vocab.items()}
    return vocab, inv_vocab


class TextDataset(Dataset):
    """Item i is (tokens[i : i+seq_len], tokens[i+1 : i+seq_len+1]): the target is the input shifted by one."""

    def __init__(self, data, seq_len=30):
        self.data = data
        self.seq_len = seq_len

    def __len__(self):
        return len(self.data) - self.seq_len

    def __getitem__(self, idx):
        return (torch.tensor(self.data[idx: idx + self.seq_len], dtype=torch.long),
                torch.tensor(self.data[idx + 1: idx + self.seq_len + 1], dtype=torch.long))
