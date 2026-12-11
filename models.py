"""U-Net architectures for AH-Flow (MeanFlow prior) and RC-Flow baseline."""

import math
import torch
from torch import nn
import torch.nn.functional as F


class SinusoidalPosEmb(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        half_dim = self.dim // 2
        emb = math.log(10000.0) / (half_dim - 1)
        emb = torch.exp(torch.arange(half_dim, device=x.device) * -emb)
        emb = x[:, None] * emb[None, :]
        return torch.cat((emb.sin(), emb.cos()), dim=-1)


class Downsample(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.conv = nn.Conv2d(dim, dim, 3, 2, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(x)


class Upsample(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.conv = nn.ConvTranspose2d(dim, dim, 4, 2, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(x)


class Block(nn.Module):
    def __init__(self, dim: int, dim_out: int, groups: int = 8):
        super().__init__()
        self.proj = nn.Conv2d(dim, dim_out, 3, padding=1)
        self.norm = nn.GroupNorm(min(groups, dim_out), dim_out)
        self.act = nn.SiLU()

    def forward(self, x: torch.Tensor, scale_shift=None) -> torch.Tensor:
        x = self.norm(self.proj(x))
        if scale_shift is not None:
            scale, shift = scale_shift
            x = x * (scale + 1.0) + shift
        return self.act(x)


class ResnetBlock(nn.Module):
    def __init__(self, dim: int, dim_out: int, time_emb_dim: int = None, groups: int = 8):
        super().__init__()
        self.mlp = (
            nn.Sequential(nn.SiLU(), nn.Linear(time_emb_dim, dim_out * 2))
            if time_emb_dim is not None
            else None
        )
        self.block1 = Block(dim, dim_out, groups=groups)
        self.block2 = Block(dim_out, dim_out, groups=groups)
        self.res_conv = nn.Conv2d(dim, dim_out, 1) if dim != dim_out else nn.Identity()

    def forward(self, x: torch.Tensor, time_emb: torch.Tensor = None) -> torch.Tensor:
        scale_shift = None
        if self.mlp is not None and time_emb is not None:
            scale_shift = self.mlp(time_emb).unsqueeze(-1).unsqueeze(-1).chunk(2, dim=1)
        h = self.block1(x, scale_shift=scale_shift)
        h = self.block2(h)
        return h + self.res_conv(x)


class MeanFlowUNet(nn.Module):
    """2D time- and interval-conditioned U-Net for MeanFlow channel prior u_theta(H, t, r)."""

    def __init__(
        self,
        in_channels: int = 2,
        out_channels: int = 2,
        model_channels: int = 32,
        channel_mult=(1, 2, 4),
        num_res_blocks: int = 2,
    ):
        super().__init__()
        time_dim = model_channels * 4
        self.time_mlp = nn.Sequential(
            SinusoidalPosEmb(model_channels),
            nn.Linear(model_channels, time_dim),
            nn.GELU(),
            nn.Linear(time_dim, time_dim),
        )
        self.interval_mlp = nn.Sequential(
            SinusoidalPosEmb(model_channels),
            nn.Linear(model_channels, time_dim),
            nn.GELU(),
            nn.Linear(time_dim, time_dim),
        )

        self.init_conv = nn.Conv2d(in_channels, model_channels, 3, padding=1)
        self.downs = nn.ModuleList([])
        ch = model_channels
        ds_chs = [ch]
        for i, mult in enumerate(channel_mult):
            out_ch = model_channels * mult
            for _ in range(num_res_blocks):
                self.downs.append(ResnetBlock(ch, out_ch, time_emb_dim=time_dim))
                ch = out_ch
                ds_chs.append(ch)
            if i != len(channel_mult) - 1:
                self.downs.append(Downsample(ch))
                ds_chs.append(ch)

        self.mid_block1 = ResnetBlock(ch, ch, time_emb_dim=time_dim)
        self.mid_block2 = ResnetBlock(ch, ch, time_emb_dim=time_dim)

        self.ups = nn.ModuleList([])
        for i, mult in enumerate(reversed(channel_mult)):
            out_ch = model_channels * mult
            for _ in range(num_res_blocks + 1):
                self.ups.append(ResnetBlock(ch + ds_chs.pop(), out_ch, time_emb_dim=time_dim))
                ch = out_ch
            if i != len(channel_mult) - 1:
                self.ups.append(Upsample(ch))

        self.final_res_block = ResnetBlock(ch, ch, time_emb_dim=time_dim)
        self.final_conv = nn.Conv2d(ch, out_channels, 3, padding=1)

    def forward(self, x: torch.Tensor, t: torch.Tensor, r: torch.Tensor) -> torch.Tensor:
        if t.dim() > 1:
            t = t.flatten()
        if r.dim() > 1:
            r = r.flatten()
        t_emb = self.time_mlp(t * 1000.0) + self.interval_mlp((t - r) * 1000.0)

        x = self.init_conv(x)
        h_list = [x]
        for module in self.downs:
            x = module(x, t_emb) if isinstance(module, ResnetBlock) else module(x)
            h_list.append(x)

        x = self.mid_block1(x, t_emb)
        x = self.mid_block2(x, t_emb)

        for module in self.ups:
            if isinstance(module, ResnetBlock):
                skip = h_list.pop()
                if x.shape[2:] != skip.shape[2:]:
                    x = F.interpolate(x, size=skip.shape[2:], mode="nearest")
                x = module(torch.cat((x, skip), dim=1), t_emb)
            else:
                x = module(x)

        x = self.final_res_block(x, t_emb)
        return self.final_conv(x)


class RCFlowUNet(nn.Module):
    """2D time-conditioned U-Net for the RC-Flow baseline (single time input t)."""

    def __init__(
        self,
        in_channels: int = 2,
        out_channels: int = 2,
        model_channels: int = 32,
        channel_mult=(1, 2, 4),
        num_res_blocks: int = 2,
    ):
        super().__init__()
        time_dim = model_channels * 4
        self.time_mlp = nn.Sequential(
            SinusoidalPosEmb(model_channels),
            nn.Linear(model_channels, time_dim),
            nn.GELU(),
            nn.Linear(time_dim, time_dim),
        )
        self.init_conv = nn.Conv2d(in_channels, model_channels, 3, padding=1)
        self.downs = nn.ModuleList([])
        ch = model_channels
        ds_chs = [ch]
        for i, mult in enumerate(channel_mult):
            out_ch = model_channels * mult
            for _ in range(num_res_blocks):
                self.downs.append(ResnetBlock(ch, out_ch, time_emb_dim=time_dim))
                ch = out_ch
                ds_chs.append(ch)
            if i != len(channel_mult) - 1:
                self.downs.append(Downsample(ch))
                ds_chs.append(ch)

        self.mid_block1 = ResnetBlock(ch, ch, time_emb_dim=time_dim)
        self.mid_block2 = ResnetBlock(ch, ch, time_emb_dim=time_dim)

        self.ups = nn.ModuleList([])
        for i, mult in enumerate(reversed(channel_mult)):
            out_ch = model_channels * mult
            for _ in range(num_res_blocks + 1):
                self.ups.append(ResnetBlock(ch + ds_chs.pop(), out_ch, time_emb_dim=time_dim))
                ch = out_ch
            if i != len(channel_mult) - 1:
                self.ups.append(Upsample(ch))

        self.final_res_block = ResnetBlock(ch, ch, time_emb_dim=time_dim)
        self.final_conv = nn.Conv2d(ch, out_channels, 3, padding=1)

    def forward(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        if t.dim() > 1:
            t = t.flatten()
        t_emb = self.time_mlp(t * 1000.0)

        x = self.init_conv(x)
        h_list = [x]
        for module in self.downs:
            x = module(x, t_emb) if isinstance(module, ResnetBlock) else module(x)
            h_list.append(x)

        x = self.mid_block2(self.mid_block1(x, t_emb), t_emb)
        for module in self.ups:
            if isinstance(module, ResnetBlock):
                skip = h_list.pop()
                if x.shape[2:] != skip.shape[2:]:
                    x = F.interpolate(x, size=skip.shape[2:], mode="nearest")
                x = module(torch.cat((x, skip), dim=1), t_emb)
            else:
                x = module(x)

        return self.final_conv(self.final_res_block(x, t_emb))
