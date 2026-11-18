import io
from pathlib import Path

import torch
from PIL import Image
from torchvision.utils import make_grid

from helper_lib.generator import langevin_sample
from helper_lib.model import DiffusionModel, EnergyModel, Generator

DEFAULT_WEIGHTS = Path(__file__).parent / "weights" / "gan_mnist_generator.pth"


class DigitGenerator:
    """Loads the trained generator once and turns noise into PNG bytes."""

    def __init__(self, weights_path: Path = DEFAULT_WEIGHTS, device: str = "cpu"):
        if not Path(weights_path).exists():
            raise FileNotFoundError(f"No generator weights at {weights_path}")
        self.device = torch.device(device)
        self.model = Generator().to(self.device)
        self.model.load_state_dict(torch.load(weights_path, map_location=self.device))
        self.model.eval()

    @torch.no_grad()
    def generate(self, num_images: int = 16, seed: int | None = None) -> torch.Tensor:
        if seed is not None:
            torch.manual_seed(seed)
        noise = torch.randn(num_images, self.model.z_dim, device=self.device)
        images = self.model(noise)
        return (images * 0.5 + 0.5).clamp(0, 1).cpu()

    def generate_png(self, num_images: int = 16, seed: int | None = None,
                     scale: int = 4) -> io.BytesIO:
        images = self.generate(num_images, seed)
        nrow = max(1, int(num_images ** 0.5))
        grid = make_grid(images, nrow=nrow, padding=2, pad_value=1.0)
        array = (grid.permute(1, 2, 0).numpy() * 255).round().astype("uint8")
        pil = Image.fromarray(array)
        if scale > 1:                        # 28px tiles are tiny in a browser
            pil = pil.resize((pil.width * scale, pil.height * scale), Image.NEAREST)
        buffer = io.BytesIO()
        pil.save(buffer, format="PNG")
        buffer.seek(0)
        return buffer


# ---------------------------------------------------------------------------
# Assignment 4
# ---------------------------------------------------------------------------

WEIGHTS_DIR = Path(__file__).parent / "weights"


def images_to_png(images: torch.Tensor, scale: int = 4) -> io.BytesIO:
    """(N, 3, H, W) in [0, 1] to one PNG grid, enlarged so 32px tiles are visible."""
    nrow = max(1, int(images.size(0) ** 0.5))
    grid = make_grid(images, nrow=nrow, padding=2, pad_value=1.0)
    array = (grid.permute(1, 2, 0).numpy() * 255).round().astype("uint8")
    pil = Image.fromarray(array)
    if scale > 1:
        pil = pil.resize((pil.width * scale, pil.height * scale), Image.NEAREST)
    buffer = io.BytesIO()
    pil.save(buffer, format="PNG")
    buffer.seek(0)
    return buffer


class EBMGenerator:
    """Loads the trained energy model once; Langevin dynamics turns noise into PNG bytes."""

    def __init__(self, weights_path: Path = WEIGHTS_DIR / "ebm_cifar10.pth", device: str = "cpu"):
        if not Path(weights_path).exists():
            raise FileNotFoundError(f"No energy model weights at {weights_path}")
        self.device = torch.device(device)
        self.model = EnergyModel().to(self.device)
        self.model.load_state_dict(torch.load(weights_path, map_location=self.device))
        self.model.eval()

    def generate(self, num_images: int = 16, steps: int = 1000, seed: int | None = None) -> torch.Tensor:
        if seed is not None:
            torch.manual_seed(seed)
        start = torch.rand(num_images, 3, 32, 32, device=self.device) * 2 - 1
        images = langevin_sample(self.model, start, steps=steps, step_size=10.0, noise_std=0.005)
        return ((images + 1) / 2).clamp(0, 1).cpu()      # [-1, 1] to [0, 1]

    def generate_png(self, num_images: int = 16, steps: int = 1000, seed: int | None = None) -> io.BytesIO:
        return images_to_png(self.generate(num_images, steps, seed))


class DiffusionGenerator:
    """Loads the trained diffusion model once; reverse diffusion turns noise into PNG bytes."""

    def __init__(self, weights_path: Path = WEIGHTS_DIR / "diffusion_cifar10.pth", device: str = "cpu"):
        if not Path(weights_path).exists():
            raise FileNotFoundError(f"No diffusion model weights at {weights_path}")
        self.device = torch.device(device)
        self.model = DiffusionModel().to(self.device)
        self.model.load_state_dict(torch.load(weights_path, map_location=self.device))
        self.model.eval()

    def generate(self, num_images: int = 16, diffusion_steps: int = 20, seed: int | None = None) -> torch.Tensor:
        if seed is not None:
            torch.manual_seed(seed)
        return self.model.generate(num_images, diffusion_steps).cpu()   # already [0, 1]

    def generate_png(self, num_images: int = 16, diffusion_steps: int = 20, seed: int | None = None) -> io.BytesIO:
        return images_to_png(self.generate(num_images, diffusion_steps, seed))
