import copy
import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import resnet18

class Generator(nn.Module):
    """Noise (B, 100) to an MNIST-shaped image (B, 1, 28, 28) in [-1, 1]."""

    def __init__(self, z_dim=100):
        super().__init__()
        self.z_dim = z_dim
        self.fc = nn.Linear(z_dim, 7 * 7 * 128)
        self.deconv1 = nn.ConvTranspose2d(128, 64, kernel_size=4, stride=2, padding=1)
        self.bn1 = nn.BatchNorm2d(64)
        self.act1 = nn.ReLU(inplace=True)
        self.deconv2 = nn.ConvTranspose2d(64, 1, kernel_size=4, stride=2, padding=1)
        self.tanh = nn.Tanh()

    def forward(self, z):
        x = self.fc(z)                              # (B, 6272)
        x = x.view(x.size(0), 128, 7, 7)            # (B, 128, 7, 7)
        x = self.act1(self.bn1(self.deconv1(x)))    # (B, 64, 14, 14)
        return self.tanh(self.deconv2(x))           # (B, 1, 28, 28)

class Discriminator(nn.Module):
    """An image (B, 1, 28, 28) to a single real/fake score (B, 1)."""

    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 64, kernel_size=4, stride=2, padding=1)
        self.act1 = nn.LeakyReLU(0.2, inplace=True)
        self.conv2 = nn.Conv2d(64, 128, kernel_size=4, stride=2, padding=1)
        self.bn2 = nn.BatchNorm2d(128)
        self.act2 = nn.LeakyReLU(0.2, inplace=True)
        self.flatten = nn.Flatten()
        self.fc = nn.Linear(128 * 7 * 7, 1)

    def forward(self, x):
        x = self.act1(self.conv1(x))                # (B, 64, 14, 14)
        x = self.act2(self.bn2(self.conv2(x)))      # (B, 128, 7, 7)
        return self.fc(self.flatten(x))             # (B, 1)

class GAN(nn.Module):
    """Holds both networks so the trainer can take a single model object."""

    def __init__(self, z_dim=100):
        super().__init__()
        self.z_dim = z_dim
        self.generator = Generator(z_dim)
        self.discriminator = Discriminator()

    def forward(self, z):
        return self.generator(z)


# ---------------------------------------------------------------------------
# Assignment 4: Energy model (CIFAR-10, 3 x 32 x 32)
# ---------------------------------------------------------------------------

def swish(x):
    return x * torch.sigmoid(x)


class EnergyModel(nn.Module):
    """Image (B, 3, 32, 32) in [-1, 1] to one energy per image (B, 1). Low = realistic."""

    def __init__(self, in_channels=3):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, 16, kernel_size=5, stride=2, padding=2)
        self.conv2 = nn.Conv2d(16, 32, kernel_size=3, stride=2, padding=1)
        self.conv3 = nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1)
        self.conv4 = nn.Conv2d(64, 64, kernel_size=3, stride=2, padding=1)
        self.flatten = nn.Flatten()
        self.fc1 = nn.Linear(64 * 2 * 2, 64)
        self.fc2 = nn.Linear(64, 1)

    def forward(self, x):
        x = swish(self.conv1(x))    # (B, 16, 16, 16)
        x = swish(self.conv2(x))    # (B, 32, 8, 8)
        x = swish(self.conv3(x))    # (B, 64, 4, 4)
        x = swish(self.conv4(x))    # (B, 64, 2, 2)
        x = self.flatten(x)         # (B, 256)
        x = swish(self.fc1(x))      # (B, 64)
        return self.fc2(x)          # (B, 1)


# ---------------------------------------------------------------------------
# Assignment 4: Diffusion model (UNet that predicts noise)
# ---------------------------------------------------------------------------

def offset_cosine_diffusion_schedule(diffusion_times, min_signal_rate=0.02, max_signal_rate=0.95):
    """t in [0, 1] to (noise_rates, signal_rates), with signal^2 + noise^2 = 1."""
    start_angle = math.acos(max_signal_rate)
    end_angle = math.acos(min_signal_rate)
    diffusion_angles = start_angle + diffusion_times * (end_angle - start_angle)
    signal_rates = torch.cos(diffusion_angles)
    noise_rates = torch.sin(diffusion_angles)
    return noise_rates, signal_rates


class SinusoidalEmbedding(nn.Module):
    """Noise variance (B, 1, 1, 1) to (B, 1, 1, 2 * num_frequencies)."""

    def __init__(self, num_frequencies=16):
        super().__init__()
        self.num_frequencies = num_frequencies
        frequencies = torch.exp(torch.linspace(math.log(1.0), math.log(1000.0), num_frequencies))
        self.register_buffer("angular_speeds", 2.0 * math.pi * frequencies.view(1, 1, 1, -1))

    def forward(self, x):
        x = x.expand(-1, 1, 1, self.num_frequencies)
        sin_part = torch.sin(self.angular_speeds * x)
        cos_part = torch.cos(self.angular_speeds * x)
        return torch.cat([sin_part, cos_part], dim=-1)


class ResidualBlock(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        if in_channels != out_channels:
            self.proj = nn.Conv2d(in_channels, out_channels, kernel_size=1)
        else:
            self.proj = nn.Identity()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1)

    def forward(self, x):
        residual = self.proj(x)
        x = swish(self.conv1(x))
        x = self.conv2(x)
        return x + residual


class DownBlock(nn.Module):
    def __init__(self, width, block_depth, in_channels):
        super().__init__()
        self.blocks = nn.ModuleList()
        for _ in range(block_depth):
            self.blocks.append(ResidualBlock(in_channels, width))
            in_channels = width
        self.pool = nn.AvgPool2d(kernel_size=2)

    def forward(self, x, skips):
        for block in self.blocks:
            x = block(x)
            skips.append(x)
        return self.pool(x)


class UpBlock(nn.Module):
    def __init__(self, width, block_depth, in_channels):
        super().__init__()
        self.blocks = nn.ModuleList()
        for _ in range(block_depth):
            self.blocks.append(ResidualBlock(in_channels + width, width))
            in_channels = width

    def forward(self, x, skips):
        x = F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False)
        for block in self.blocks:
            x = torch.cat([x, skips.pop()], dim=1)
            x = block(x)
        return x


class UNet(nn.Module):
    """(noisy image, noise variance) to predicted noise, same shape as the image."""

    def __init__(self, image_size=32, num_channels=3):
        super().__init__()
        self.image_size = image_size
        self.num_channels = num_channels
        self.initial = nn.Conv2d(num_channels, 32, kernel_size=1)
        self.embedding = SinusoidalEmbedding(num_frequencies=16)

        self.down1 = DownBlock(32, block_depth=2, in_channels=64)
        self.down2 = DownBlock(64, block_depth=2, in_channels=32)
        self.down3 = DownBlock(96, block_depth=2, in_channels=64)

        self.mid1 = ResidualBlock(96, 128)
        self.mid2 = ResidualBlock(128, 128)

        self.up1 = UpBlock(96, block_depth=2, in_channels=128)
        self.up2 = UpBlock(64, block_depth=2, in_channels=96)
        self.up3 = UpBlock(32, block_depth=2, in_channels=64)

        self.final = nn.Conv2d(32, num_channels, kernel_size=1)
        nn.init.zeros_(self.final.weight)

    def forward(self, noisy_images, noise_variances):
        skips = []
        x = self.initial(noisy_images)                                    # (B, 32, 32, 32)
        emb = self.embedding(noise_variances).permute(0, 3, 1, 2)         # (B, 32, 1, 1)
        emb = F.interpolate(emb, size=(self.image_size, self.image_size), mode="nearest")
        x = torch.cat([x, emb], dim=1)                                    # (B, 64, 32, 32)

        x = self.down1(x, skips)    # (B, 32, 16, 16)
        x = self.down2(x, skips)    # (B, 64, 8, 8)
        x = self.down3(x, skips)    # (B, 96, 4, 4)
        x = self.mid1(x)            # (B, 128, 4, 4)
        x = self.mid2(x)            # (B, 128, 4, 4)
        x = self.up1(x, skips)      # (B, 96, 8, 8)
        x = self.up2(x, skips)      # (B, 64, 16, 16)
        x = self.up3(x, skips)      # (B, 32, 32, 32)
        return self.final(x)        # (B, 3, 32, 32)


class DiffusionModel(nn.Module):
    """Holds the UNet, its EMA copy, the schedule and the per-channel normalizer."""

    def __init__(self, image_size=32, num_channels=3, ema_decay=0.999):
        super().__init__()
        self.image_size = image_size
        self.num_channels = num_channels
        self.network = UNet(image_size, num_channels)
        self.ema_network = copy.deepcopy(self.network)
        self.ema_network.requires_grad_(False)
        self.ema_decay = ema_decay
        self.ema_updates = 0
        self.schedule = offset_cosine_diffusion_schedule
        # buffers move with .to(device) and are saved in state_dict()
        self.register_buffer("mean", torch.zeros(1, num_channels, 1, 1))
        self.register_buffer("std", torch.ones(1, num_channels, 1, 1))

    def set_normalizer(self, mean, std):
        self.mean.copy_(torch.as_tensor(mean, dtype=torch.float32).view(1, -1, 1, 1))
        self.std.copy_(torch.as_tensor(std, dtype=torch.float32).view(1, -1, 1, 1))

    def normalize(self, images):
        return (images - self.mean) / self.std

    def denormalize(self, images):
        return (images * self.std + self.mean).clamp(0.0, 1.0)

    def denoise(self, noisy_images, noise_rates, signal_rates, training):
        network = self.network if training else self.ema_network
        pred_noises = network(noisy_images, noise_rates ** 2)
        pred_images = (noisy_images - noise_rates * pred_noises) / signal_rates
        return pred_noises, pred_images

    @torch.no_grad()
    def update_ema(self):
        # warm-up: early on, average only the last few steps; approach ema_decay later
        self.ema_updates += 1
        decay = min(self.ema_decay, (1 + self.ema_updates) / (10 + self.ema_updates))
        for ema_p, p in zip(self.ema_network.parameters(), self.network.parameters()):
            ema_p.mul_(decay).add_(p, alpha=1.0 - decay)

    @torch.no_grad()
    def reverse_diffusion(self, initial_noise, diffusion_steps):
        step_size = 1.0 / diffusion_steps
        current_images = initial_noise
        for step in range(diffusion_steps):
            t = torch.full((initial_noise.size(0), 1, 1, 1), 1.0 - step * step_size,
                           device=initial_noise.device)
            noise_rates, signal_rates = self.schedule(t)
            pred_noises, pred_images = self.denoise(current_images, noise_rates, signal_rates,
                                                    training=False)
            next_noise_rates, next_signal_rates = self.schedule(t - step_size)
            current_images = next_signal_rates * pred_images + next_noise_rates * pred_noises
        return pred_images

    @torch.no_grad()
    def generate(self, num_images, diffusion_steps=20):
        device = self.mean.device
        noise = torch.randn(num_images, self.num_channels, self.image_size, self.image_size,
                            device=device)
        return self.denormalize(self.reverse_diffusion(noise, diffusion_steps))

    def forward(self, noisy_images, noise_variances):
        return self.network(noisy_images, noise_variances)


# ---------------------------------------------------------------------------
# Assignment 5: GPT from the Module 8 practical (Module_8_Practical_GPT.ipynb)
# ---------------------------------------------------------------------------

def causal_attention_mask(n_dest, n_src, device):
    """True where attention is ALLOWED (query i may look at key j iff j <= i)."""
    i = torch.arange(n_dest, device=device).unsqueeze(1)
    j = torch.arange(n_src, device=device).unsqueeze(0)
    return i >= j


class TokenAndPositionEmbedding(nn.Module):
    """Word vector (what) plus learned position vector (where), added together."""

    def __init__(self, max_len, vocab_size, embed_dim):
        super().__init__()
        self.token_emb = nn.Embedding(vocab_size, embed_dim)
        self.pos_emb = nn.Embedding(max_len, embed_dim)

    def forward(self, x):
        positions = torch.arange(x.size(1), device=x.device).unsqueeze(0)
        return self.token_emb(x) + self.pos_emb(positions)


class TransformerBlock(nn.Module):
    """Masked multi-head attention and a feed-forward net, each with residual + LayerNorm."""

    def __init__(self, num_heads, embed_dim, ff_dim, dropout_rate=0.1):
        super().__init__()
        self.attn = nn.MultiheadAttention(embed_dim, num_heads, dropout=dropout_rate,
                                          batch_first=True)
        self.ln_1 = nn.LayerNorm(embed_dim)
        self.dropout_1 = nn.Dropout(dropout_rate)
        self.ffn = nn.Sequential(
            nn.Linear(embed_dim, ff_dim),
            nn.ReLU(),
            nn.Linear(ff_dim, embed_dim),
            nn.Dropout(dropout_rate),
        )
        self.ln_2 = nn.LayerNorm(embed_dim)

    def forward(self, x):
        seq_len = x.size(1)
        allowed = causal_attention_mask(seq_len, seq_len, x.device)
        # nn.MultiheadAttention wants the opposite polarity: True means "block this"
        attn_output, attn_weights = self.attn(x, x, x, attn_mask=~allowed,
                                              need_weights=True, average_attn_weights=True)
        x = self.ln_1(x + self.dropout_1(attn_output))
        x = self.ln_2(x + self.ffn(x))
        return x, attn_weights


class GPT(nn.Module):
    """Decoder-only Transformer: (B, L) token ids to (B, L, vocab_size) next-word logits.

    Defaults match the practical: 30-word context, 10,000-word vocabulary,
    embed 256, 8 heads, feed-forward 512, one block (5,664,784 parameters).
    """

    def __init__(self, max_len=30, vocab_size=10_000, embed_dim=256, num_heads=8, ff_dim=512):
        super().__init__()
        self.max_len = max_len
        self.embed = TokenAndPositionEmbedding(max_len, vocab_size, embed_dim)
        self.transformer = TransformerBlock(num_heads, embed_dim, ff_dim)
        self.lm_head = nn.Linear(embed_dim, vocab_size)

    def forward(self, x):
        x = self.embed(x)                      # (B, L) -> (B, L, D)
        x, attn_weights = self.transformer(x)  # (B, L, D)
        logits = self.lm_head(x)               # (B, L, vocab_size)
        return logits, attn_weights


def get_model(model_name):
    """Return a model instance by name."""
    models = {
        "GAN": GAN,
        "EBM": EnergyModel,
        "Diffusion": DiffusionModel,
        "GPT": GPT,
    }
    if model_name not in models:
        raise ValueError(
            f"Unknown model '{model_name}'. Available: {sorted(models)}"
        )
    return models[model_name]()
