import argparse
import os

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from helper_lib.model import get_model
from helper_lib.trainer import train_diffusion

WEIGHTS_PATH = "app/weights/diffusion_cifar10.pth"


def pick_device():
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def channel_stats(dataset):
    """Per-channel mean and std over every training pixel, as the practical does."""
    pixels = torch.tensor(dataset.data, dtype=torch.float32) / 255.0      # (50000, 32, 32, 3)
    return pixels.mean(dim=(0, 1, 2)), pixels.std(dim=(0, 1, 2))


def main(epochs=30, batch_size=64):
    device = pick_device()
    print("training on:", device)

    dataset = datasets.CIFAR10(root="./data", train=True, download=True,
                               transform=transforms.ToTensor())          # [0, 1]
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True,
                        num_workers=2, drop_last=True)

    mean, std = channel_stats(dataset)
    print("mean", [round(v, 4) for v in mean.tolist()], "std", [round(v, 4) for v in std.tolist()])

    model = get_model("Diffusion")
    model.set_normalizer(mean, std)
    optimizer = torch.optim.AdamW(model.network.parameters(), lr=1e-3, weight_decay=1e-4)
    loss_fn = nn.L1Loss()

    os.makedirs(os.path.dirname(WEIGHTS_PATH), exist_ok=True)
    train_diffusion(model, loader, optimizer, loss_fn, device=device, epochs=epochs,
                    save_path=WEIGHTS_PATH, sample_dir="samples")
    print("saved", WEIGHTS_PATH)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=30)
    main(epochs=parser.parse_args().epochs)
