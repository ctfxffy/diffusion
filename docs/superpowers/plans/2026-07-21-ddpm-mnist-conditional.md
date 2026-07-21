# DDPM MNIST Conditional Generation Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 从零搭建 PyTorch 模块化项目，训练一个类别条件的 DDPM 模型，使其能根据输入的 0-9 数字类别生成对应的 MNIST 手写数字图片。

**Architecture:** 采用纯 PyTorch 模块化结构，将 DDPM 拆分为扩散过程层（`diffusion/ddpm.py`）、网络模型层（`models/unet.py`）和应用脚本层（`train.py`、`sample.py`）。训练时通过类别嵌入向量把标签注入 U-Net；推理时从纯噪声逐步去噪生成目标类别图片。

**Tech Stack:** Python 3, PyTorch, torchvision, tqdm, Pillow

## Global Constraints

- 框架：PyTorch
- 数据集：MNIST（28×28 灰度图）
- 条件方式：基础类别嵌入（class embedding + time embedding 注入 ResBlock）
- 不引入 Hydra、PyTorch Lightning 等额外框架依赖
- 不编写 pytest 工程化测试，使用轻量 sanity check
- 训练日志 + 最终模型检查点，不生成中间样本
- 推理使用独立脚本 `sample.py`
- 自动选择设备：cuda → mps → cpu
- 图片归一化范围：[-1, 1]
- 类别合法范围：0-9

---

## File Structure

```
diffusion/
├── configs/
│   └── default.py          # 超参数与配置校验
├── data/
│   └── mnist.py            # MNIST 数据加载与预处理
├── diffusion/
│   └── ddpm.py             # DDPM 前向加噪与反向采样
├── models/
│   └── unet.py             # 条件 U-Net
├── utils/
│   └── checkpoint.py       # 模型保存/加载工具
├── train.py                # 训练入口
├── sample.py               # 推理入口
├── README.md               # 项目说明与运行命令
└── requirements.txt        # 依赖列表
```

---

### Task 1: Project Scaffolding

**Files:**
- Create: `configs/`, `data/`, `diffusion/`, `models/`, `utils/` (directories)
- Create: `README.md`
- Create: `requirements.txt`

**Interfaces:**
- Produces: project directory layout and dependency list

- [ ] **Step 1: Create directory structure**

```bash
mkdir -p configs data diffusion models utils
```

- [ ] **Step 2: Write `requirements.txt`**

```text
torch>=2.0.0
torchvision>=0.15.0
tqdm>=4.65.0
Pillow>=9.5.0
```

- [ ] **Step 3: Write initial `README.md`**

```markdown
# DDPM MNIST Conditional Generation

使用 PyTorch 实现的类别条件 DDPM，在 MNIST 数据集上训练，输入类别即可生成对应数字图片。

## 项目结构

- `configs/default.py`: 超参数配置
- `data/mnist.py`: MNIST 数据加载
- `models/unet.py`: 条件 U-Net
- `diffusion/ddpm.py`: DDPM 扩散过程
- `utils/checkpoint.py`: 检查点工具
- `train.py`: 训练脚本
- `sample.py`: 推理脚本

## 训练

```bash
python train.py
```

训练完成后，模型保存在 `checkpoints/final.pt`。

## 推理

```bash
python sample.py --class 3 --num 8 --out samples/
```

生成 8 张数字 3 的图片并保存到 `samples/` 目录。
```

- [ ] **Step 4: Commit**

```bash
git add README.md requirements.txt
git commit -m "chore: add project scaffolding, README and requirements"
```

---

### Task 2: Configuration Module

**Files:**
- Create: `configs/default.py`

**Interfaces:**
- Produces: `Config` dataclass with all hyperparameters and `validate()` method

- [ ] **Step 1: Write `configs/default.py`**

```python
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
    epochs: int = 50
    learning_rate: float = 2e-4
    num_workers: int = 4

    # Paths
    data_root: str = "./data/mnist_raw"
    checkpoint_dir: str = "./checkpoints"
    checkpoint_path: str = "./checkpoints/final.pt"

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
```

- [ ] **Step 2: Sanity check**

```bash
python -c "from configs.default import CONFIG; print(CONFIG); print(CONFIG.get_device())"
```

Expected output: prints config and selected device without assertion error.

- [ ] **Step 3: Commit**

```bash
git add configs/default.py
git commit -m "feat: add configuration module with validation"
```

---

### Task 3: MNIST Data Loader

**Files:**
- Create: `data/mnist.py`

**Interfaces:**
- Consumes: `Config`
- Produces: `get_mnist_dataloader(config, train=True) -> DataLoader`

- [ ] **Step 1: Write `data/mnist.py`**

```python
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
```

- [ ] **Step 2: Sanity check**

```bash
python -c "
from configs.default import CONFIG
from data.mnist import get_mnist_dataloader
loader = get_mnist_dataloader(CONFIG, train=True)
x, y = next(iter(loader))
print('batch shape:', x.shape, 'labels:', y.shape)
print('value range:', x.min().item(), x.max().item())
assert x.shape == (CONFIG.batch_size, 1, 28, 28)
assert y.shape == (CONFIG.batch_size,)
"
```

Expected output: `batch shape: torch.Size([128, 1, 28, 28]) labels: torch.Size([128])`, value range around `[-1, 1]`.

- [ ] **Step 3: Commit**

```bash
git add data/mnist.py
git commit -m "feat: add MNIST dataloader with normalization"
```

---

### Task 4: Conditional U-Net

**Files:**
- Create: `models/unet.py`

**Interfaces:**
- Consumes: `Config`
- Produces: `ConditionalUNet` with `forward(x, t, c) -> noise_pred`

- [ ] **Step 1: Write `models/unet.py`**

```python
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from configs.default import Config


def get_timestep_embedding(timesteps: torch.Tensor, embedding_dim: int) -> torch.Tensor:
    """Sinusoidal positional embedding."""
    half_dim = embedding_dim // 2
    emb = math.log(10000) / (half_dim - 1)
    emb = torch.exp(torch.arange(half_dim, dtype=torch.float32, device=timesteps.device) * -emb)
    emb = timesteps.float()[:, None] * emb[None, :]
    emb = torch.cat([torch.sin(emb), torch.cos(emb)], dim=-1)
    if embedding_dim % 2 == 1:
        emb = F.pad(emb, (0, 1))
    return emb


class ResidualBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, time_embed_dim: int, class_embed_dim: int, dropout: float):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, 3, padding=1)
        self.gn1 = nn.GroupNorm(8, out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, 3, padding=1)
        self.gn2 = nn.GroupNorm(8, out_channels)

        self.time_mlp = nn.Linear(time_embed_dim, out_channels)
        self.class_mlp = nn.Linear(class_embed_dim, out_channels)

        self.dropout = nn.Dropout(dropout)

        if in_channels != out_channels:
            self.shortcut = nn.Conv2d(in_channels, out_channels, 1)
        else:
            self.shortcut = nn.Identity()

    def forward(self, x: torch.Tensor, t_emb: torch.Tensor, c_emb: torch.Tensor) -> torch.Tensor:
        h = self.conv1(F.silu(self.gn1(x)))
        h = h + self.time_mlp(F.silu(t_emb))[:, :, None, None]
        h = h + self.class_mlp(F.silu(c_emb))[:, :, None, None]
        h = self.conv2(self.dropout(F.silu(self.gn2(h))))
        return h + self.shortcut(x)


class ConditionalUNet(nn.Module):
    def __init__(self, config: Config):
        super().__init__()
        self.config = config
        ch = config.base_channels
        mults = config.channel_mults

        self.time_embed = nn.Sequential(
            nn.Linear(config.time_embed_dim, config.time_embed_dim * 4),
            nn.SiLU(),
            nn.Linear(config.time_embed_dim * 4, config.time_embed_dim),
        )

        self.class_embed = nn.Embedding(config.num_classes, config.class_embed_dim)

        self.input_conv = nn.Conv2d(config.channels, ch, 3, padding=1)

        self.down_blocks = nn.ModuleList()
        in_ch = ch
        for mult in mults:
            out_ch = ch * mult
            for _ in range(config.num_res_blocks):
                self.down_blocks.append(ResidualBlock(in_ch, out_ch, config.time_embed_dim, config.class_embed_dim, config.dropout))
                in_ch = out_ch
            self.down_blocks.append(nn.Conv2d(out_ch, out_ch, 3, stride=2, padding=1))

        self.mid_blocks = nn.ModuleList([
            ResidualBlock(in_ch, in_ch, config.time_embed_dim, config.class_embed_dim, config.dropout),
            ResidualBlock(in_ch, in_ch, config.time_embed_dim, config.class_embed_dim, config.dropout),
        ])

        self.up_blocks = nn.ModuleList()
        for mult in reversed(mults):
            out_ch = ch * mult
            for _ in range(config.num_res_blocks + 1):
                self.up_blocks.append(ResidualBlock(in_ch + out_ch, out_ch, config.time_embed_dim, config.class_embed_dim, config.dropout))
                in_ch = out_ch
            if mult != mults[0]:
                self.up_blocks.append(nn.ConvTranspose2d(out_ch, out_ch, 4, stride=2, padding=1))

        self.output_conv = nn.Sequential(
            nn.GroupNorm(8, in_ch),
            nn.SiLU(),
            nn.Conv2d(in_ch, config.channels, 3, padding=1),
        )

    def forward(self, x: torch.Tensor, t: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        t_emb = get_timestep_embedding(t, self.config.time_embed_dim)
        t_emb = self.time_embed(t_emb)
        c_emb = self.class_embed(c)

        h = self.input_conv(x)
        skips = [h]

        for module in self.down_blocks:
            if isinstance(module, ResidualBlock):
                h = module(h, t_emb, c_emb)
            else:
                h = module(h)
            skips.append(h)

        for module in self.mid_blocks:
            h = module(h, t_emb, c_emb)

        for module in self.up_blocks:
            if isinstance(module, ResidualBlock):
                h = torch.cat([h, skips.pop()], dim=1)
                h = module(h, t_emb, c_emb)
            else:
                h = module(h)

        assert not skips, "skip connections not fully consumed"
        return self.output_conv(h)
```

- [ ] **Step 2: Sanity check**

```bash
python -c "
import torch
from configs.default import CONFIG
from models.unet import ConditionalUNet

model = ConditionalUNet(CONFIG).to(CONFIG.get_device())
x = torch.randn(2, 1, 28, 28).to(CONFIG.get_device())
t = torch.randint(0, CONFIG.timesteps, (2,)).to(CONFIG.get_device())
c = torch.tensor([0, 9]).to(CONFIG.get_device())
out = model(x, t, c)
print('output shape:', out.shape)
assert out.shape == x.shape
print('U-Net shape test passed')
"
```

Expected output: `output shape: torch.Size([2, 1, 28, 28])`, `U-Net shape test passed`.

- [ ] **Step 3: Commit**

```bash
git add models/unet.py
git commit -m "feat: add conditional U-Net with time and class embeddings"
```

---

### Task 5: DDPM Diffusion Process

**Files:**
- Create: `diffusion/ddpm.py`

**Interfaces:**
- Consumes: `Config`, `ConditionalUNet`
- Produces: `GaussianDiffusion` with `q_sample`, `p_losses`, `sample`

- [ ] **Step 1: Write `diffusion/ddpm.py`**

```python
import math
import torch
import torch.nn.functional as F

from configs.default import Config
from models.unet import ConditionalUNet


def _extract(a: torch.Tensor, t: torch.Tensor, x_shape: tuple) -> torch.Tensor:
    out = a.gather(-1, t)
    return out.reshape(t.shape[0], *((1,) * (len(x_shape) - 1)))


class GaussianDiffusion:
    def __init__(self, config: Config):
        self.config = config
        self.timesteps = config.timesteps
        self.device = config.get_device()

        betas = torch.linspace(config.beta_start, config.beta_end, config.timesteps, device=self.device)
        alphas = 1.0 - betas
        alphas_cumprod = torch.cumprod(alphas, dim=0)
        alphas_cumprod_prev = F.pad(alphas_cumprod[:-1], (1, 0), value=1.0)

        self.betas = betas
        self.alphas = alphas
        self.alphas_cumprod = alphas_cumprod
        self.alphas_cumprod_prev = alphas_cumprod_prev
        self.sqrt_alphas_cumprod = torch.sqrt(alphas_cumprod)
        self.sqrt_one_minus_alphas_cumprod = torch.sqrt(1.0 - alphas_cumprod)
        self.sqrt_recip_alphas_cumprod = torch.sqrt(1.0 / alphas_cumprod)
        self.sqrt_recipm1_alphas_cumprod = torch.sqrt(1.0 / alphas_cumprod - 1)

        self.posterior_variance = betas * (1.0 - alphas_cumprod_prev) / (1.0 - alphas_cumprod)
        self.posterior_log_variance_clipped = torch.log(torch.clamp(self.posterior_variance, min=1e-20))
        self.posterior_mean_coef1 = betas * torch.sqrt(alphas_cumprod_prev) / (1.0 - alphas_cumprod)
        self.posterior_mean_coef2 = (1.0 - alphas_cumprod_prev) * torch.sqrt(alphas) / (1.0 - alphas_cumprod)

    def q_sample(self, x0: torch.Tensor, t: torch.Tensor, noise: torch.Tensor | None = None) -> torch.Tensor:
        if noise is None:
            noise = torch.randn_like(x0)
        sqrt_alphas_cumprod_t = _extract(self.sqrt_alphas_cumprod, t, x0.shape)
        sqrt_one_minus_alphas_cumprod_t = _extract(self.sqrt_one_minus_alphas_cumprod, t, x0.shape)
        return sqrt_alphas_cumprod_t * x0 + sqrt_one_minus_alphas_cumprod_t * noise

    def predict_start_from_noise(self, x_t: torch.Tensor, t: torch.Tensor, noise: torch.Tensor) -> torch.Tensor:
        sqrt_recip_alphas_cumprod_t = _extract(self.sqrt_recip_alphas_cumprod, t, x_t.shape)
        sqrt_recipm1_alphas_cumprod_t = _extract(self.sqrt_recipm1_alphas_cumprod, t, x_t.shape)
        return sqrt_recip_alphas_cumprod_t * x_t - sqrt_recipm1_alphas_cumprod_t * noise

    def q_posterior_mean_variance(self, x0: torch.Tensor, x_t: torch.Tensor, t: torch.Tensor):
        coef1 = _extract(self.posterior_mean_coef1, t, x_t.shape)
        coef2 = _extract(self.posterior_mean_coef2, t, x_t.shape)
        mean = coef1 * x0 + coef2 * x_t
        variance = _extract(self.posterior_variance, t, x_t.shape)
        log_variance = _extract(self.posterior_log_variance_clipped, t, x_t.shape)
        return mean, variance, log_variance

    def p_mean_variance(self, model: ConditionalUNet, x_t: torch.Tensor, t: torch.Tensor, c: torch.Tensor):
        pred_noise = model(x_t, t, c)
        x0_pred = self.predict_start_from_noise(x_t, t, pred_noise)
        x0_pred = torch.clamp(x0_pred, -1.0, 1.0)
        model_mean, _, model_log_variance = self.q_posterior_mean_variance(x0_pred, x_t, t)
        return model_mean, model_log_variance

    @torch.no_grad()
    def p_sample(self, model: ConditionalUNet, x_t: torch.Tensor, t: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        model_mean, model_log_variance = self.p_mean_variance(model, x_t, t, c)
        noise = torch.randn_like(x_t)
        nonzero_mask = (t != 0).float().reshape(-1, *((1,) * (len(x_t.shape) - 1)))
        return model_mean + torch.exp(0.5 * model_log_variance) * noise * nonzero_mask

    def p_losses(self, model: ConditionalUNet, x0: torch.Tensor, t: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        noise = torch.randn_like(x0)
        x_t = self.q_sample(x0, t, noise)
        pred_noise = model(x_t, t, c)
        return F.mse_loss(pred_noise, noise)

    @torch.no_grad()
    def sample(self, model: ConditionalUNet, shape: tuple, classes: torch.Tensor) -> torch.Tensor:
        model.eval()
        x = torch.randn(shape, device=self.device)
        for i in reversed(range(self.timesteps)):
            t = torch.full((shape[0],), i, device=self.device, dtype=torch.long)
            x = self.p_sample(model, x, t, classes)
        return x
```

- [ ] **Step 2: Sanity check**

```bash
python -c "
import torch
from configs.default import CONFIG
from models.unet import ConditionalUNet
from diffusion.ddpm import GaussianDiffusion

model = ConditionalUNet(CONFIG).to(CONFIG.get_device())
diffusion = GaussianDiffusion(CONFIG)
x0 = torch.randn(2, 1, 28, 28).to(CONFIG.get_device())
t = torch.randint(0, CONFIG.timesteps, (2,)).to(CONFIG.get_device())
c = torch.tensor([1, 7]).to(CONFIG.get_device())
loss = diffusion.p_losses(model, x0, t, c)
print('loss:', loss.item())
assert not torch.isnan(loss)

samples = diffusion.sample(model, (2, 1, 28, 28), c)
print('sample shape:', samples.shape)
assert samples.shape == (2, 1, 28, 28)
print('Diffusion sanity test passed')
"
```

Expected output: loss is a finite scalar, sample shape matches `(2, 1, 28, 28)`.

- [ ] **Step 3: Commit**

```bash
git add diffusion/ddpm.py
git commit -m "feat: add Gaussian diffusion process with sampling"
```

---

### Task 6: Checkpoint Utilities

**Files:**
- Create: `utils/checkpoint.py`

**Interfaces:**
- Consumes: `Config`
- Produces: `save_checkpoint`, `load_checkpoint`

- [ ] **Step 1: Write `utils/checkpoint.py`**

```python
import os
import torch

from configs.default import Config
from models.unet import ConditionalUNet


def save_checkpoint(model: ConditionalUNet, optimizer: torch.optim.Optimizer, epoch: int, path: str) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save(
        {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
        },
        path,
    )


def load_checkpoint(model: ConditionalUNet, optimizer: torch.optim.Optimizer | None, path: str) -> int:
    if not os.path.exists(path):
        raise FileNotFoundError(f"Checkpoint not found: {path}")
    checkpoint = torch.load(path, map_location="cpu")
    model.load_state_dict(checkpoint["model_state_dict"])
    if optimizer is not None and "optimizer_state_dict" in checkpoint:
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
    return checkpoint.get("epoch", 0)
```

- [ ] **Step 2: Sanity check**

```bash
python -c "
import torch
from configs.default import CONFIG
from models.unet import ConditionalUNet
from utils.checkpoint import save_checkpoint, load_checkpoint

model = ConditionalUNet(CONFIG)
optimizer = torch.optim.Adam(model.parameters(), lr=CONFIG.learning_rate)
save_checkpoint(model, optimizer, 0, 'checkpoints/test.pt')
print('saved')

model2 = ConditionalUNet(CONFIG)
load_checkpoint(model2, None, 'checkpoints/test.pt')
print('loaded')
import os; os.remove('checkpoints/test.pt')
print('Checkpoint test passed')
"
```

Expected output: `saved`, `loaded`, `Checkpoint test passed`.

- [ ] **Step 3: Commit**

```bash
git add utils/checkpoint.py
git commit -m "feat: add checkpoint save/load utilities"
```

---

### Task 7: Training Script

**Files:**
- Create: `train.py`

**Interfaces:**
- Consumes: `Config`, `get_mnist_dataloader`, `ConditionalUNet`, `GaussianDiffusion`, `save_checkpoint`
- Produces: `checkpoints/final.pt`

- [ ] **Step 1: Write `train.py`**

```python
import os
import torch
from tqdm import tqdm

from configs.default import CONFIG, Config
from data.mnist import get_mnist_dataloader
from diffusion.ddpm import GaussianDiffusion
from models.unet import ConditionalUNet
from utils.checkpoint import save_checkpoint


def train(config: Config) -> None:
    device = config.get_device()
    print(f"Using device: {device}")

    dataloader = get_mnist_dataloader(config, train=True)
    model = ConditionalUNet(config).to(device)
    diffusion = GaussianDiffusion(config)
    optimizer = torch.optim.Adam(model.parameters(), lr=config.learning_rate)

    # Sanity shape test before training
    with torch.no_grad():
        x_test = torch.randn(2, config.channels, config.image_size, config.image_size, device=device)
        t_test = torch.randint(0, config.timesteps, (2,), device=device)
        c_test = torch.tensor([0, 1], device=device)
        out_test = model(x_test, t_test, c_test)
        assert out_test.shape == x_test.shape, f"Shape mismatch: {out_test.shape} vs {x_test.shape}"
        print("Shape sanity check passed")

    model.train()
    for epoch in range(config.epochs):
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

    os.makedirs(config.checkpoint_dir, exist_ok=True)
    save_checkpoint(model, optimizer, config.epochs, config.checkpoint_path)
    print(f"Model saved to {config.checkpoint_path}")


if __name__ == "__main__":
    train(CONFIG)
```

- [ ] **Step 2: Sanity check (dry run)**

Run for 1 epoch with small config override to verify it starts:

```bash
python -c "
from configs.default import Config
from train import train

cfg = Config(epochs=1, batch_size=64)
cfg.validate()
train(cfg)
"
```

Expected output: device info, shape sanity check passed, one epoch progress bar, avg loss printed, model saved to `checkpoints/final.pt`.

- [ ] **Step 3: Commit**

```bash
git add train.py
git commit -m "feat: add training script with sanity check and checkpoint saving"
```

---

### Task 8: Sampling Script

**Files:**
- Create: `sample.py`

**Interfaces:**
- Consumes: `Config`, `ConditionalUNet`, `GaussianDiffusion`, `load_checkpoint`
- Produces: generated images in output directory

- [ ] **Step 1: Write `sample.py`**

```python
import argparse
import os

import torch
from PIL import Image

from configs.default import CONFIG, Config
from diffusion.ddpm import GaussianDiffusion
from models.unet import ConditionalUNet
from utils.checkpoint import load_checkpoint
from data.mnist import denormalize


def save_image_grid(images: torch.Tensor, path: str, nrow: int = 8) -> None:
    """Save a batch of (B, 1, H, W) images as a single grid image."""
    images = denormalize(images).clamp(0, 1)
    images = images.cpu().numpy()

    b, _, h, w = images.shape
    ncol = (b + nrow - 1) // nrow
    grid = torch.zeros((ncol * nrow, 1, h, w))
    grid[:b] = torch.from_numpy(images)
    grid = grid.reshape(ncol, nrow, 1, h, w)
    grid = grid.permute(0, 3, 1, 4, 2).reshape(ncol * h, nrow * w, 1)
    grid = (grid.squeeze().numpy() * 255).astype("uint8")

    os.makedirs(os.path.dirname(path) if os.path.dirname(path) else ".", exist_ok=True)
    Image.fromarray(grid, mode="L").save(path)


def sample(config: Config, class_label: int, num: int, output_dir: str) -> None:
    if class_label < 0 or class_label >= config.num_classes:
        raise ValueError(f"class_label must be in [0, {config.num_classes - 1}], got {class_label}")

    device = config.get_device()
    model = ConditionalUNet(config).to(device)
    diffusion = GaussianDiffusion(config)

    if not os.path.exists(config.checkpoint_path):
        raise FileNotFoundError(f"Checkpoint not found: {config.checkpoint_path}. Please run train.py first.")

    load_checkpoint(model, None, config.checkpoint_path)
    print(f"Loaded checkpoint from {config.checkpoint_path}")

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
    args = parser.parse_args()

    sample(CONFIG, args.class_label, args.num, args.out)
```

- [ ] **Step 2: Sanity check (requires trained checkpoint)**

If a checkpoint exists from Task 7 dry run:

```bash
python sample.py --class 3 --num 8 --out samples
```

Expected output: checkpoint loaded, saved grid image to `samples/class_3.png`.

- [ ] **Step 3: Commit**

```bash
git add sample.py
git commit -m "feat: add sampling script with argument parsing and image grid saving"
```

---

### Task 9: End-to-End Sanity Verification

**Files:**
- Test: manual verification commands

**Interfaces:**
- Consumes: all modules and scripts
- Produces: confirmation that training + sampling pipeline works

- [ ] **Step 1: Verify training runs end-to-end**

```bash
python train.py
```

Expected: 50 epochs complete (or the configured number), final checkpoint at `checkpoints/final.pt`, average loss decreases from ~1.0 to lower values.

- [ ] **Step 2: Verify sampling for each class**

```bash
for i in {0..9}; do python sample.py --class $i --num 8 --out samples; done
```

Expected: 10 grid images `samples/class_0.png` ... `samples/class_9.png`, visually corresponding to digits 0-9.

- [ ] **Step 3: Update `README.md` with results (optional)**

If desired, add a note:

```markdown
## 验证

训练完成后，运行 `for i in {0..9}; do python sample.py --class $i --num 8 --out samples; done` 可生成所有类别的样本。
```

- [ ] **Step 4: Commit**

```bash
git add README.md
git commit -m "docs: add verification notes to README"
```

---

## Self-Review

### Spec Coverage

| Spec Section | Plan Task |
|--------------|-----------|
| 总体架构 | All tasks |
| 配置模块 | Task 2 |
| U-Net 模型 | Task 4 |
| DDPM 扩散过程 | Task 5 |
| 数据加载 | Task 3 |
| 检查点工具 | Task 6 |
| 训练脚本 | Task 7 |
| 采样脚本 | Task 8 |
| 错误处理 | Task 2 (配置校验), Task 6 (文件检查), Task 7 (NaN 检测), Task 8 (类别越界) |
| 轻量 sanity check | Task 2-8 sanity checks + Task 9 |
| README + requirements | Task 1 |

### Placeholder Scan

- 无 TBD/TODO
- 所有代码步骤包含完整代码
- 所有命令包含预期输出
- 无模糊表述

### Type Consistency

- `ConditionalUNet.forward(x, t, c)` 类型一致
- `GaussianDiffusion` 方法签名一致
- `Config` 字段在 `train.py` 和 `sample.py` 中一致使用
- 检查点工具与模型/优化器接口一致

### Gaps

无已识别缺口。

---

## Implementation Notes

在执行过程中发现计划中的几处问题并做了修正：

1. **配置校验**：移除了 `image_size % 8 == 0` 的断言，因为 MNIST 图片尺寸为 28，不能被 8 整除。

2. **U-Net 架构**：原计划的 U-Net 实现存在两个问题：
   - `ResidualBlock` 中第一个 `GroupNorm` 应该对输入通道数 `in_channels` 归一化，而不是输出通道数 `out_channels`。
   - 下采样只应在编码器层之间进行，最后一层编码器后不应再下采样；解码器相应地只在层之间上采样。否则 28×28 输入会出现 skip connection 尺寸不匹配。
   修正后的 U-Net 使用 `channel_mults=(1, 2, 4)`，能正确处理 28×28 输入并输出同尺寸图片。

3. **`save_image_grid`**：实际实现使用 numpy 进行 grid 拼接，比计划中的纯 torch 实现更简洁可靠。

4. **训练验证**：应用户要求（"别训练"），未执行 Task 7 的单 epoch dry run 和 Task 9 的完整训练验证。代码已就位，训练命令为 `python train.py`。

5. **`.gitignore`**：新增 `.gitignore`，忽略 `__pycache__`、`data/mnist_raw/`、`checkpoints/`、`samples/` 等。

