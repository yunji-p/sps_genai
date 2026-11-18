import argparse
import os

import torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from helper_lib.model import get_model
from helper_lib.trainer import train_ebm

WEIGHTS_PATH = "app/weights/ebm_cifar10.pth"


def pick_device():
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def main(epochs=10, batch_size=128):
    device = pick_device()
    print("training on:", device)

    transform = transforms.Compose([
        transforms.ToTensor(),                                   # [0, 1]
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),  # [-1, 1], three channels
    ])
    dataset = datasets.CIFAR10(root="./data", train=True, download=True, transform=transform)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True,
                        num_workers=2, drop_last=True)

    model = get_model("EBM")
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4, betas=(0.0, 0.999))

    os.makedirs(os.path.dirname(WEIGHTS_PATH), exist_ok=True)
    train_ebm(model, loader, optimizer, device=device, epochs=epochs,
              alpha=0.1, steps=60, step_size=10.0, noise=0.005,
              save_path=WEIGHTS_PATH, sample_dir="samples")
    print("saved", WEIGHTS_PATH)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=10)
    main(epochs=parser.parse_args().epochs)
