import os
import random
import time

import numpy as np
import torch
from torchvision.utils import save_image

from helper_lib.generator import langevin_sample

def train_gan(model, data_loader, criterion, optimizer, device="cpu", epochs=10):
    """Train a GAN. `optimizer` is a (generator_optimizer, discriminator_optimizer) pair."""
    opt_gen, opt_disc = optimizer
    model.to(device)
    model.train()
    generator, discriminator = model.generator, model.discriminator

    for epoch in range(1, epochs + 1):
        d_running = g_running = 0.0

        for real, _ in data_loader:
            real = real.to(device)
            batch = real.size(0)
            ones = torch.ones(batch, 1, device=device)
            zeros = torch.zeros(batch, 1, device=device)

            # 1. discriminator: score real high, score fake low
            noise = torch.randn(batch, model.z_dim, device=device)
            fake = generator(noise)
            loss_d = criterion(discriminator(real), ones) \
                   + criterion(discriminator(fake.detach()), zeros)
            opt_disc.zero_grad()
            loss_d.backward()
            opt_disc.step()

            # 2. generator: label its own fakes as real
            loss_g = criterion(discriminator(fake), ones)
            opt_gen.zero_grad()
            loss_g.backward()
            opt_gen.step()

            d_running += loss_d.item()
            g_running += loss_g.item()

        batches = len(data_loader)
        print(f"epoch {epoch:2d}/{epochs}  "
              f"D {d_running / batches:.4f}  G {g_running / batches:.4f}", flush=True)

    return model


# ---------------------------------------------------------------------------
# Assignment 4: Energy model
# ---------------------------------------------------------------------------

class Buffer:
    """Keeps recent Langevin samples so each walk can resume instead of restarting."""

    def __init__(self, img_shape=(3, 32, 32), max_size=8192, device="cpu"):
        self.img_shape = img_shape
        self.max_size = max_size
        self.device = device
        self.examples = [self._random_images(1) for _ in range(128)]

    def _random_images(self, n):
        return torch.rand((n, *self.img_shape), device=self.device) * 2 - 1

    def sample_new_exmps(self, model, batch_size, steps, step_size, noise):
        n_new = np.random.binomial(batch_size, 0.05)                    # about 5% fresh noise
        new_imgs = self._random_images(n_new)
        old_imgs = torch.cat(random.choices(self.examples, k=batch_size - n_new), dim=0)
        inp_imgs = torch.cat([new_imgs, old_imgs], dim=0)

        new_samples = langevin_sample(model, inp_imgs, steps, step_size, noise)

        self.examples = list(torch.split(new_samples, 1, dim=0)) + self.examples
        self.examples = self.examples[: self.max_size]
        return new_samples


def train_ebm(model, data_loader, optimizer, device="cpu", epochs=10, alpha=0.1,
              steps=60, step_size=10.0, noise=0.005, save_path=None, sample_dir=None):
    """Contrastive divergence: push energy down on real images, up on Langevin samples."""
    model.to(device)
    buffer = Buffer(device=device)

    for epoch in range(1, epochs + 1):
        start = time.time()
        totals = {"loss": 0.0, "cdiv": 0.0, "real": 0.0, "fake": 0.0}

        for real_imgs, _ in data_loader:
            real_imgs = real_imgs.to(device)
            real_imgs = (real_imgs + noise * torch.randn_like(real_imgs)).clamp(-1.0, 1.0)

            fake_imgs = buffer.sample_new_exmps(model, real_imgs.size(0), steps, step_size, noise)

            model.train()
            out = model(torch.cat([real_imgs, fake_imgs], dim=0))
            real_out, fake_out = torch.split(out, [real_imgs.size(0), fake_imgs.size(0)], dim=0)

            cdiv_loss = real_out.mean() - fake_out.mean()
            reg_loss = alpha * (real_out.pow(2).mean() + fake_out.pow(2).mean())
            loss = cdiv_loss + reg_loss

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=0.1)
            optimizer.step()

            totals["loss"] += loss.item()
            totals["cdiv"] += cdiv_loss.item()
            totals["real"] += real_out.mean().item()
            totals["fake"] += fake_out.mean().item()

        n = len(data_loader)
        print(f"epoch {epoch:2d}/{epochs}  " +
              "  ".join(f"{k} {v / n:+.4f}" for k, v in totals.items()) +
              f"  {time.time() - start:.0f}s", flush=True)

        if save_path:
            torch.save(model.state_dict(), save_path)
        if sample_dir:
            os.makedirs(sample_dir, exist_ok=True)
            newest = torch.cat(buffer.examples[:64], dim=0)
            save_image((newest + 1) / 2, f"{sample_dir}/ebm_epoch_{epoch:02d}.png", nrow=8)

    return model


# ---------------------------------------------------------------------------
# Assignment 4: Diffusion model
# ---------------------------------------------------------------------------

def train_diffusion(model, data_loader, optimizer, loss_fn, device="cpu", epochs=10,
                    save_path=None, sample_dir=None):
    """Noise a batch to random times, have the UNet predict that noise, update the EMA copy."""
    model.to(device)

    for epoch in range(1, epochs + 1):
        start = time.time()
        model.network.train()
        running = 0.0

        for images, _ in data_loader:
            images = model.normalize(images.to(device))
            noises = torch.randn_like(images)

            diffusion_times = torch.rand(images.size(0), 1, 1, 1, device=device)
            noise_rates, signal_rates = model.schedule(diffusion_times)
            noisy_images = signal_rates * images + noise_rates * noises

            pred_noises, _ = model.denoise(noisy_images, noise_rates, signal_rates, training=True)
            loss = loss_fn(pred_noises, noises)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            model.update_ema()

            running += loss.item()

        print(f"epoch {epoch:2d}/{epochs}  loss {running / len(data_loader):.4f}"
              f"  {time.time() - start:.0f}s", flush=True)

        if save_path:
            torch.save(model.state_dict(), save_path)
        if sample_dir:
            os.makedirs(sample_dir, exist_ok=True)
            samples = model.generate(64, diffusion_steps=20)
            save_image(samples, f"{sample_dir}/diffusion_epoch_{epoch:02d}.png", nrow=8)

    return model
