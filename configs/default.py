from dataclasses import dataclass
import torch


@dataclass
class Config:
    # Data
    image_size: int = 28
    channels: int = 1
    num_classes: int = 10

    # Diffusion
    timesteps: int = 1000
    beta_start: float = 1e-4
    beta_end: float = 0.02
    beta_schedule: str = "linear"

    # Model
    base_channels: int = 64
    channel_mults: tuple = (1, 2, 4)
    num_res_blocks: int = 2
    time_embed_dim: int = 128
    class_embed_dim: int = 64
    dropout: float = 0.1

    # Training
    batch_size: int = 128
    epochs: int = 30
    learning_rate: float = 2e-4
    num_workers: int = 4

    # Paths
    data_root: str = "./data/mnist_raw"
    checkpoint_dir: str = "./checkpoints"
    checkpoint_path: str = "./checkpoints/final.pt"
    best_checkpoint_path: str = "./checkpoints/best.pt"

    # Device
    device: str = "auto"

    def validate(self) -> None:
        assert self.num_classes == 10, "MNIST has 10 classes"
        assert self.beta_schedule in ("linear",), "only linear schedule supported"
        assert self.timesteps > 0
        assert self.channels == 1

    def get_device(self) -> torch.device:
        if self.device == "auto":
            if torch.cuda.is_available():
                return torch.device("cuda")
            elif torch.backends.mps.is_available():
                return torch.device("mps")
            else:
                return torch.device("cpu")
        return torch.device(self.device)


CONFIG = Config()
CONFIG.validate()
