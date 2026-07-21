import argparse
import os

import numpy as np
import torch
from PIL import Image

from configs.default import CONFIG, Config
from diffusion.ddpm import GaussianDiffusion
from models.unet import ConditionalUNet
from utils.checkpoint import load_checkpoint
from data.mnist import denormalize


def save_image_grid(images: torch.Tensor, path: str, nrow: int = 8) -> None:
    """Save a batch of (B, 1, H, W) images as a single grid image."""
    images = denormalize(images).clamp(0, 1).cpu().numpy()
    b, _, h, w = images.shape
    ncol = (b + nrow - 1) // nrow
    pad = ncol * nrow - b
    if pad > 0:
        images = np.concatenate([images, np.zeros((pad, 1, h, w))], axis=0)
    grid = images.reshape(ncol, nrow, h, w)
    grid = grid.transpose(0, 2, 1, 3).reshape(ncol * h, nrow * w)
    grid = (grid * 255).astype(np.uint8)

    os.makedirs(os.path.dirname(path) if os.path.dirname(path) else ".", exist_ok=True)
    Image.fromarray(grid, mode="L").save(path)


def sample(config: Config, class_label: int, num: int, output_dir: str, checkpoint_path: str) -> None:
    if class_label < 0 or class_label >= config.num_classes:
        raise ValueError(f"class_label must be in [0, {config.num_classes - 1}], got {class_label}")

    device = config.get_device()
    model = ConditionalUNet(config).to(device)
    diffusion = GaussianDiffusion(config)

    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}. Please run train.py first.")

    load_checkpoint(model, None, checkpoint_path)
    print(f"Loaded checkpoint from {checkpoint_path}")

    classes = torch.full((num,), class_label, device=device, dtype=torch.long)
    images = diffusion.sample(model, (num, config.channels, config.image_size, config.image_size), classes)

    os.makedirs(output_dir, exist_ok=True)
    grid_path = os.path.join(output_dir, f"class_{class_label}.png")
    save_image_grid(images, grid_path)
    print(f"Saved {num} images of class {class_label} to {grid_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate MNIST images using trained DDPM")
    parser.add_argument("--class", type=int, dest="class_label", required=True, help="Digit class to generate (0-9)")
    parser.add_argument("--num", type=int, default=8, help="Number of images to generate")
    parser.add_argument("--out", type=str, default="samples", help="Output directory")
    parser.add_argument(
        "--checkpoint",
        type=str,
        default=CONFIG.best_checkpoint_path,
        help="Path to checkpoint file (default: best.pt)",
    )
    args = parser.parse_args()

    sample(CONFIG, args.class_label, args.num, args.out, args.checkpoint)
