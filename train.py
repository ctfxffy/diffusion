import os
import torch
from tqdm import tqdm

from configs.default import CONFIG, Config
from data.mnist import get_mnist_dataloader
from diffusion.ddpm import GaussianDiffusion
from models.unet import ConditionalUNet
from utils.checkpoint import load_checkpoint, save_checkpoint


def train(config: Config) -> None:
    device = config.get_device()
    print(f"Using device: {device}")

    dataloader = get_mnist_dataloader(config, train=True)
    model = ConditionalUNet(config).to(device)
    diffusion = GaussianDiffusion(config)
    optimizer = torch.optim.Adam(model.parameters(), lr=config.learning_rate)

    start_epoch = 0
    best_loss = float("inf")
    if os.path.exists(config.checkpoint_path):
        start_epoch, best_loss = load_checkpoint(model, optimizer, config.checkpoint_path)
        model = model.to(device)
        print(f"Resumed from checkpoint: {config.checkpoint_path}, epoch {start_epoch}, best loss {best_loss:.4f}")

    # Sanity shape test before training
    with torch.no_grad():
        x_test = torch.randn(2, config.channels, config.image_size, config.image_size, device=device)
        t_test = torch.randint(0, config.timesteps, (2,), device=device)
        c_test = torch.tensor([0, 1], device=device)
        out_test = model(x_test, t_test, c_test)
        assert out_test.shape == x_test.shape, f"Shape mismatch: {out_test.shape} vs {x_test.shape}"
        print("Shape sanity check passed")

    model.train()
    for epoch in range(start_epoch, config.epochs):
        losses = []
        pbar = tqdm(dataloader, desc=f"Epoch {epoch + 1}/{config.epochs}")
        for x0, labels in pbar:
            x0 = x0.to(device)
            labels = labels.to(device)
            t = torch.randint(0, config.timesteps, (x0.size(0),), device=device)

            loss = diffusion.p_losses(model, x0, t, labels)
            if torch.isnan(loss) or torch.isinf(loss):
                print(f"Warning: NaN/Inf loss at epoch {epoch + 1}, skipping batch")
                continue

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            losses.append(loss.item())
            pbar.set_postfix(loss=loss.item())

        avg_loss = sum(losses) / len(losses) if losses else float("nan")
        print(f"Epoch {epoch + 1}/{config.epochs}, avg loss: {avg_loss:.4f}")

        if avg_loss < best_loss:
            best_loss = avg_loss
            best_path = os.path.join(config.checkpoint_dir, "best.pt")
            save_checkpoint(model, optimizer, epoch + 1, best_path, best_loss=best_loss)
            print(f"New best checkpoint saved to {best_path}, avg loss: {best_loss:.4f}")

    os.makedirs(config.checkpoint_dir, exist_ok=True)
    save_checkpoint(model, optimizer, config.epochs, config.checkpoint_path, best_loss=best_loss)
    print(f"Final model saved to {config.checkpoint_path}")


if __name__ == "__main__":
    train(CONFIG)
