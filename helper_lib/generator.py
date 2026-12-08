import math

import matplotlib.pyplot as plt
import torch

from helper_lib.text_data import tokenize


def generate_samples(model, device, num_samples=10):
    """Sample latent points, run the generator, and plot the images on a grid."""
    generator = model.generator
    generator.to(device)
    generator.eval()

    with torch.no_grad():
        noise = torch.randn(num_samples, model.z_dim, device=device)
        images = generator(noise)

    images = (images * 0.5 + 0.5).clamp(0, 1).cpu()

    cols = math.ceil(math.sqrt(num_samples))
    rows = math.ceil(num_samples / cols)
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 1.3, rows * 1.3), squeeze=False)
    for i, ax in enumerate(axes.flat):
        if i < num_samples:
            ax.imshow(images[i].squeeze(0), cmap="gray")
        ax.axis("off")
    plt.tight_layout()
    plt.show()

    return images


# ---------------------------------------------------------------------------
# Assignment 4
# ---------------------------------------------------------------------------

def langevin_sample(model, images, steps=60, step_size=10.0, noise_std=0.005):
    """Walk images downhill on the energy landscape. Images live in [-1, 1]."""
    model.eval()
    images = images.detach()
    for _ in range(steps):
        with torch.no_grad():
            images = (images + noise_std * torch.randn_like(images)).clamp(-1.0, 1.0)
        images.requires_grad_(True)
        energy = model(images)
        grads, = torch.autograd.grad(energy, images, grad_outputs=torch.ones_like(energy))
        with torch.no_grad():
            images = (images - step_size * grads.clamp(-0.03, 0.03)).clamp(-1.0, 1.0)
    return images.detach()


def _show_grid(images, nrow=8):
    from torchvision.utils import make_grid
    grid = make_grid(images.cpu(), nrow=nrow, padding=2, pad_value=1.0)
    plt.figure(figsize=(6, 6))
    plt.imshow(grid.permute(1, 2, 0))
    plt.axis("off")
    plt.show()


def generate_ebm_samples(model, device, num_samples=16, steps=1000, step_size=10.0, noise_std=0.005):
    """Start from uniform noise and run Langevin dynamics, then plot."""
    start = torch.rand(num_samples, 3, 32, 32, device=device) * 2 - 1
    images = langevin_sample(model.to(device), start, steps, step_size, noise_std)
    _show_grid((images + 1) / 2)
    return images


def generate_diffusion_samples(model, device, num_samples=16, diffusion_steps=20):
    """Start from Gaussian noise and denoise step by step, then plot."""
    model.to(device).eval()
    images = model.generate(num_samples, diffusion_steps)    # already in [0, 1]
    _show_grid(images)
    return images


# ---------------------------------------------------------------------------
# Assignment 5: text generation with the GPT (Module 8 practical, Section 11)
# ---------------------------------------------------------------------------


@torch.no_grad()
def generate_answer(model, vocab, inv_vocab, prompt, max_new_tokens=None, temperature=1.0,
                    stop_phrase=None, device="cpu"):
    """Sample one word at a time after `prompt`, never <PAD>/<UNK>.

    Stops at `max_new_tokens`, when prompt + answer fill the 30-word context, or right
    after `stop_phrase` (a list of words) is completed. Returns the answer words only.
    """
    model.to(device).eval()
    tokens = [vocab.get(w, vocab["<UNK>"]) for w in tokenize(prompt)]
    if not tokens:
        raise ValueError("Prompt produced no tokens.")
    room = model.max_len - len(tokens)
    if room <= 0:
        raise ValueError(f"Prompt must be shorter than {model.max_len} words.")
    max_new_tokens = room if max_new_tokens is None else min(max_new_tokens, room)

    answer = []
    for _ in range(max_new_tokens):
        x = torch.tensor([tokens], dtype=torch.long, device=device)
        logits, _ = model(x)
        logits = logits[0, -1].clone()
        logits[vocab["<PAD>"]] = float("-inf")
        logits[vocab["<UNK>"]] = float("-inf")
        probs = torch.softmax(logits / max(temperature, 1e-6), dim=-1)
        next_id = torch.multinomial(probs, 1).item()
        tokens.append(next_id)
        answer.append(inv_vocab[next_id])
        if stop_phrase and answer[-len(stop_phrase):] == list(stop_phrase):
            break
    return answer
