import os
import torch

from configs.default import Config
from models.unet import ConditionalUNet


def save_checkpoint(
    model: ConditionalUNet,
    optimizer: torch.optim.Optimizer,
    epoch: int,
    path: str,
    best_loss: float | None = None,
) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    payload = {
        "epoch": epoch,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
    }
    if best_loss is not None:
        payload["best_loss"] = best_loss
    torch.save(payload, path)


def load_checkpoint(
    model: ConditionalUNet, optimizer: torch.optim.Optimizer | None, path: str
) -> tuple[int, float]:
    if not os.path.exists(path):
        raise FileNotFoundError(f"Checkpoint not found: {path}")
    checkpoint = torch.load(path, map_location="cpu")
    model.load_state_dict(checkpoint["model_state_dict"])
    if optimizer is not None and "optimizer_state_dict" in checkpoint:
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
    epoch = checkpoint.get("epoch", 0)
    best_loss = checkpoint.get("best_loss", float("inf"))
    return epoch, best_loss
