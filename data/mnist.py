import torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from configs.default import Config


def get_mnist_dataloader(config: Config, train: bool = True) -> DataLoader:
    transform = transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize((0.5,), (0.5,)),  # scale to [-1, 1]
        ]
    )

    dataset = datasets.MNIST(
        root=config.data_root,
        train=train,
        download=True,
        transform=transform,
    )

    return DataLoader(
        dataset,
        batch_size=config.batch_size,
        shuffle=train,
        num_workers=config.num_workers,
        pin_memory=True,
        drop_last=train,
    )


def denormalize(images: torch.Tensor) -> torch.Tensor:
    """Convert images from [-1, 1] to [0, 1]."""
    return (images + 1.0) / 2.0
