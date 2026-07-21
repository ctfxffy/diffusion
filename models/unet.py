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
        self.gn1 = nn.GroupNorm(8, in_channels)
        self.conv1 = nn.Conv2d(in_channels, out_channels, 3, padding=1)
        self.gn2 = nn.GroupNorm(8, out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, 3, padding=1)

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

        # Encoder
        self.down_blocks = nn.ModuleList()
        self.down_samples = nn.ModuleList()
        in_ch = ch
        for i, mult in enumerate(mults):
            out_ch = ch * mult
            blocks = []
            for _ in range(config.num_res_blocks):
                blocks.append(ResidualBlock(in_ch, out_ch, config.time_embed_dim, config.class_embed_dim, config.dropout))
                in_ch = out_ch
            self.down_blocks.append(nn.ModuleList(blocks))
            # Downsample after each encoder level except the last
            if i < len(mults) - 1:
                self.down_samples.append(nn.Conv2d(out_ch, out_ch, 3, stride=2, padding=1))
            else:
                self.down_samples.append(nn.Identity())

        # Middle
        self.mid_blocks = nn.ModuleList([
            ResidualBlock(in_ch, in_ch, config.time_embed_dim, config.class_embed_dim, config.dropout),
            ResidualBlock(in_ch, in_ch, config.time_embed_dim, config.class_embed_dim, config.dropout),
        ])

        # Decoder
        self.up_samples = nn.ModuleList()
        self.up_blocks = nn.ModuleList()
        for i, mult in enumerate(reversed(mults)):
            out_ch = ch * mult
            # Upsample before each decoder level except the first
            if i > 0:
                self.up_samples.append(nn.ConvTranspose2d(in_ch, in_ch, 4, stride=2, padding=1))
            else:
                self.up_samples.append(nn.Identity())
            blocks = []
            for _ in range(config.num_res_blocks):
                blocks.append(ResidualBlock(in_ch + out_ch, out_ch, config.time_embed_dim, config.class_embed_dim, config.dropout))
                in_ch = out_ch
            self.up_blocks.append(nn.ModuleList(blocks))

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
        skips = []

        for blocks, down in zip(self.down_blocks, self.down_samples):
            for block in blocks:
                h = block(h, t_emb, c_emb)
            skips.append(h)
            h = down(h)

        for block in self.mid_blocks:
            h = block(h, t_emb, c_emb)

        for up, blocks in zip(self.up_samples, self.up_blocks):
            h = up(h)
            skip = skips.pop()
            for block in blocks:
                h = block(torch.cat([h, skip], dim=1), t_emb, c_emb)

        assert not skips, "skip connections not fully consumed"
        return self.output_conv(h)
