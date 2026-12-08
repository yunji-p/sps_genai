"""Assignment 5, step 1: train the Module 8 GPT on The Count of Monte Cristo.

    python -m training.train_gpt --steps 2000
"""
import argparse
import math

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from helper_lib.model import get_model
from helper_lib.text_data import TextDataset, build_vocab, encode, load_monte_cristo, save_vocab, tokenize
from helper_lib.trainer import train_gpt

WEIGHTS_PATH = "app/weights/gpt_monte_cristo.pth"
VOCAB_PATH = "app/weights/gpt_vocab.json"
SEQ_LEN, BATCH_SIZE, VOCAB_SIZE = 30, 64, 10_000


def pick_device():
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def main(steps=2000, seed=42):
    torch.manual_seed(seed)
    device = pick_device()
    print("training on:", device)

    tokens = tokenize(load_monte_cristo())
    vocab, _ = build_vocab(tokens, VOCAB_SIZE)
    encoded = encode(tokens, vocab)
    print(f"{len(tokens):,} tokens, vocabulary {len(vocab):,}")

    split = int(0.95 * len(encoded))                       # last 5% held out
    train_loader = DataLoader(TextDataset(encoded[:split], SEQ_LEN), batch_size=BATCH_SIZE,
                              shuffle=True, drop_last=True)
    val_loader = DataLoader(TextDataset(encoded[split:], SEQ_LEN), batch_size=BATCH_SIZE,
                            shuffle=False, drop_last=True)

    model = get_model("GPT")
    optimizer = torch.optim.Adam(model.parameters(), lr=3e-4)
    criterion = nn.CrossEntropyLoss(ignore_index=0)        # <PAD> never counts
    print(f"random-guess loss ln({VOCAB_SIZE}) = {math.log(VOCAB_SIZE):.2f}")

    train_gpt(model, train_loader, val_loader, optimizer, criterion, device, total_steps=steps)

    torch.save(model.state_dict(), WEIGHTS_PATH)
    save_vocab(vocab, VOCAB_PATH)
    print("saved", WEIGHTS_PATH, "and", VOCAB_PATH)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=2000)
    main(parser.parse_args().steps)
