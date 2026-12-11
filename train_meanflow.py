"""Offline unconditional training of the MeanFlow spatial channel prior u_theta(H, t, r).

Implements Section II-B and Table I of the AH-Flow paper:
  - Linear path H_t = H_0 + t W, W ~ CN(0, sigma_tr^2 I)
  - 4-way balanced time-pair sampling (25% endpoint, 25% r=0 bridge, 25% diagonal, 25% random)
  - Single-JVP MeanFlow identity regression with stop-gradient and adaptive loss weighting
  - Exponential moving average (EMA, decay = 0.999)

Usage:
  python train_meanflow.py --data-path path/to/CDL-B_train.mat --epochs 1000
  python train_meanflow.py --data-path bin/cdlb_25hz_5ms_test.npy --epochs 2  # quick smoke test
"""

import argparse
from copy import deepcopy
import json
import math
from pathlib import Path
import random

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from models import MeanFlowUNet


class ChannelDataset(Dataset):
    """Loads static MIMO channel matrices from .npy or MATLAB .mat (v5/v7/v7.3)."""

    def __init__(self, file_path: Path, nr: int = 16, nt: int = 64, var_name: str = None):
        super().__init__()
        file_path = Path(file_path)
        if not file_path.is_file():
            raise FileNotFoundError(f"Channel data file not found: {file_path}")

        if file_path.suffix.lower() == ".npy":
            h = np.load(file_path)
        elif file_path.suffix.lower() == ".mat":
            h = self._load_mat(file_path, nr, nt, var_name)
        else:
            raise ValueError(f"Unsupported file type: {file_path.suffix}")

        if np.isrealobj(h) and h.shape[-1] == 2:
            h = h[..., 0] + 1j * h[..., 1]
        h = np.squeeze(h)
        if h.ndim == 2:
            h = h[np.newaxis, ...]

        axes_nr = [i for i, d in enumerate(h.shape) if d == nr]
        axes_nt = [i for i, d in enumerate(h.shape) if d == nt]
        if not axes_nr or not axes_nt:
            raise ValueError(f"Cannot match antenna dims (Nr={nr}, Nt={nt}) in shape {h.shape}")
        ax_nr = axes_nr[-1]
        ax_nt = [i for i in axes_nt if i != ax_nr][-1]
        other_axes = [i for i in range(h.ndim) if i not in (ax_nr, ax_nt)]
        h = np.transpose(h, other_axes + [ax_nr, ax_nt]).reshape(-1, nr, nt).astype(np.complex64)

        self.scale_factor = float(np.sqrt(np.mean(np.abs(h) ** 2)))
        self.channels = torch.from_numpy(h / np.float32(self.scale_factor))
        print(f"Loaded {len(self.channels)} channel samples from {file_path} (RMS={self.scale_factor:.6f})")

    @staticmethod
    def _load_mat(file_path: Path, nr: int, nt: int, var_name: str = None) -> np.ndarray:
        try:
            import scipy.io as sio

            mat = sio.loadmat(file_path)
            keys = [k for k in mat.keys() if not k.startswith("__")]
            if var_name and var_name in mat:
                return mat[var_name]
            for k in keys:
                if isinstance(mat[k], np.ndarray) and any(d in mat[k].shape for d in (nr, nt)):
                    return mat[k]
            return mat[keys[0]]
        except Exception:
            import h5py

            with h5py.File(file_path, "r") as f:
                keys = [k for k in f.keys() if not k.startswith("#")]
                target = var_name if (var_name and var_name in f) else None
                if target is None:
                    for k in keys:
                        if isinstance(f[k], h5py.Dataset) and any(d in f[k].shape for d in (nr, nt)):
                            target = k
                            break
                if target is None:
                    target = next(k for k in keys if isinstance(f[k], h5py.Dataset))
                raw = f[target]
                if raw.dtype.names and "real" in raw.dtype.names:
                    return np.array(raw["real"]) + 1j * np.array(raw["imag"])
                if raw.dtype.names and "r" in raw.dtype.names:
                    return np.array(raw["r"]) + 1j * np.array(raw["i"])
                return np.array(raw)

    def __len__(self) -> int:
        return len(self.channels)

    def __getitem__(self, idx: int) -> torch.Tensor:
        return self.channels[idx]


class MeanFlowLoss:
    """MeanFlow self-consistency JVP loss (Section II-B, Eqs. (5)-(7))."""

    def __init__(
        self,
        snr_min_db: float = -10.0,
        snr_max_db: float = 30.0,
        snr_step_db: float = 5.0,
        adaptive_p: float = 0.5,
    ):
        self.snr_grid_db = np.arange(snr_min_db, snr_max_db + 1e-8, snr_step_db)
        self.adaptive_p = float(adaptive_p)

    def __call__(self, model: MeanFlowUNet, clean: torch.Tensor):
        device = clean.device
        batch_size = clean.shape[0]

        snr_db = float(np.random.choice(self.snr_grid_db))
        noise_std = 10.0 ** (-snr_db / 20.0)
        noise = noise_std * torch.randn_like(clean)  # complex unit variance * sigma_tr

        # 4-way balanced (t, r) sampling: 25% endpoint, 25% r=0 bridge, 25% diagonal, 25% random
        q = torch.rand(batch_size, device=device)
        t = torch.empty(batch_size, device=device)
        r = torch.empty(batch_size, device=device)

        endpoint = q < 0.25
        bridge = (q >= 0.25) & (q < 0.50)
        diagonal = (q >= 0.50) & (q < 0.75)
        interval = ~(endpoint | bridge | diagonal)

        t[endpoint], r[endpoint] = 1.0, 0.0
        t[bridge], r[bridge] = torch.rand(int(bridge.sum()), device=device), 0.0
        t[diagonal] = torch.rand(int(diagonal.sum()), device=device)
        r[diagonal] = t[diagonal]
        if interval.any():
            pairs = torch.rand(int(interval.sum()), 2, device=device)
            t[interval] = pairs.max(dim=1).values
            r[interval] = pairs.min(dim=1).values

        state = clean + t[:, None, None] * noise
        x = torch.view_as_real(state).permute(0, 3, 1, 2).contiguous()
        v = torch.view_as_real(noise).permute(0, 3, 1, 2).contiguous()

        # Single JVP along tangent (v, 1, 0) for total time derivative du/dt
        _, dudt = torch.autograd.functional.jvp(
            lambda xx, tt, rr: model(xx, tt, rr),
            (x, t, r),
            (v, torch.ones_like(t), torch.zeros_like(r)),
            create_graph=False,
            strict=False,
        )
        u_tgt = (v - (t - r)[:, None, None, None] * dudt).detach()
        u_pred = model(x, t, r)

        err_sq = (u_pred - u_tgt).square()
        sample_mse = err_sq.flatten(1).mean(dim=1)
        if self.adaptive_p > 0.0:
            weights = (sample_mse.detach() + 1e-3).pow(-self.adaptive_p)
            loss = (weights * sample_mse).mean()
        else:
            loss = sample_mse.mean()
        return loss, sample_mse.mean().detach()


@torch.no_grad()
def update_ema(ema_model: MeanFlowUNet, model: MeanFlowUNet, decay: float = 0.999):
    for p_ema, p in zip(ema_model.parameters(), model.parameters()):
        p_ema.mul_(decay).add_(p, alpha=1.0 - decay)


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def parse_args():
    root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description="Offline MeanFlow spatial prior training")
    parser.add_argument("--data-path", type=Path, required=True, help="Static training .mat or .npy file")
    parser.add_argument("--output-dir", type=Path, default=root / "results" / "meanflow_run")
    parser.add_argument("--nr", type=int, default=16)
    parser.add_argument("--nt", type=int, default=64)
    parser.add_argument("--epochs", type=int, default=1000)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--ema-decay", type=float, default=0.999)
    parser.add_argument("--adaptive-p", type=float, default=0.5)
    parser.add_argument("--save-every", type=int, default=50)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    return parser.parse_args()


def main():
    args = parse_args()
    set_seed(args.seed)
    device = torch.device(args.device)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    dataset = ChannelDataset(args.data_path, nr=args.nr, nt=args.nt)
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        drop_last=len(dataset) >= args.batch_size,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
    )

    model = MeanFlowUNet(in_channels=2, out_channels=2, model_channels=32, channel_mult=(1, 2, 4), num_res_blocks=2).to(device)
    ema_model = deepcopy(model).eval()
    for p in ema_model.parameters():
        p.requires_grad_(False)

    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    loss_fn = MeanFlowLoss(adaptive_p=args.adaptive_p)

    config = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    config["train_rms"] = dataset.scale_factor
    config["num_samples"] = len(dataset)
    (args.output_dir / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")

    print(f"Training MeanFlowUNet ({sum(p.numel() for p in model.parameters())/1e6:.2f} M params) on {device}")
    for epoch in range(1, args.epochs + 1):
        model.train()
        running_loss, running_mse, n_steps = 0.0, 0.0, 0
        pbar = tqdm(loader, desc=f"Epoch {epoch}/{args.epochs}", leave=False)
        for clean in pbar:
            clean = clean.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            loss, mse = loss_fn(model, clean)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            update_ema(ema_model, model, decay=args.ema_decay)

            running_loss += float(loss.item())
            running_mse += float(mse.item())
            n_steps += 1
            pbar.set_postfix(loss=f"{running_loss/n_steps:.4f}", mse=f"{running_mse/n_steps:.4f}")

        if epoch % args.save_every == 0 or epoch == args.epochs:
            ckpt = args.output_dir / f"ema_unet_epoch_{epoch}.pt"
            torch.save(ema_model.state_dict(), ckpt)
            print(
                f"Epoch {epoch:4d}/{args.epochs} | loss={running_loss/max(n_steps,1):.4f} "
                f"| mse={running_mse/max(n_steps,1):.4f} | saved {ckpt.name}"
            )


if __name__ == "__main__":
    main()
