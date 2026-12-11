"""RC-Flow 10 dB baseline evaluation on the exact same paired CDL-B trajectories.

Uses the official RC-Flow architecture and three-operator update from:
  Z. Jiang et al., "Recursive Flow: A Generative Framework for MIMO Channel
  Estimation," IEEE Trans. Wireless Commun., vol. 25, pp. 22653-22668, 2026.
  Official repository: https://github.com/jzzh123/RC-Flow

To run, place the official CDL-B checkpoint (ema_unet_epoch_1600.pt) under
`results/rcflow_epoch_1600.pt` or pass `--checkpoint /path/to/checkpoint.pt`.
"""

import argparse
import math
from pathlib import Path
import time

import numpy as np
import torch
from tqdm import tqdm

from models import RCFlowUNet
from test_ahflow import load_trajectories, make_paired_observations


def dynamic_inner_steps(snr_db: float) -> int:
    """Native RC-Flow inner-loop budget as a function of pilot SNR."""
    variance = 64.0 * 10.0 ** (-float(snr_db) / 10.0)
    sigma_min = math.sqrt(64.0 / 1000.0)
    sigma_max = math.sqrt(64.0 * 10.0)
    ratio = (math.log10(sigma_max / math.sqrt(variance)) / math.log10(sigma_max / sigma_min)) ** 2
    return max(int(3 + ratio * 47), 2)


@torch.inference_mode()
def rcflow_estimate_batch(
    model: RCFlowUNet,
    y: torch.Tensor,
    pilot: torch.Tensor,
    noise_var: float,
    outer: int = 16,
    inner: int = 14,
    seed: int = 2026,
) -> torch.Tensor:
    """Run native frame-by-frame RC-Flow on a batch of observations y [B, Nr, Np]."""
    device = y.device
    nt = pilot.shape[0]
    gram = pilot @ pilot.mH
    eye = torch.eye(nt, device=device, dtype=pilot.dtype)

    schedule = []
    for i in range(inner):
        t = (1.0 - i / inner) ** 2
        tn = (1.0 - (i + 1) / inner) ** 2
        w = (t * t) / (t * t + (1.0 - t) ** 2 + 1e-6)
        inv = torch.linalg.solve(gram / noise_var + eye / (w + 1e-6), eye)
        schedule.append((t, tn, w, inv))

    torch.manual_seed(seed)
    yp = y @ pilot.mH
    x = (torch.randn_like(yp) + 1j * torch.randn_like(yp)) / math.sqrt(2.0)

    for j in range(outer):
        anchor = x
        for t, tn, w, inv in schedule:
            xx = torch.view_as_real(x.contiguous()).permute(0, 3, 1, 2).contiguous()
            t_vec = xx.new_full((xx.shape[0],), t)
            vel = model(xx, t_vec)
            prior = torch.view_as_complex((xx - t * vel).permute(0, 2, 3, 1).contiguous())
            projected = (yp / noise_var + prior / (w + 1e-6)) @ inv
            if j == 0:
                anchor = (torch.randn_like(x) + 1j * torch.randn_like(x)) / math.sqrt(2.0)
            x = tn * anchor + (1.0 - tn) * projected
    return x


def parse_args():
    root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description="RC-Flow 10 dB baseline evaluation (paired with AH-Flow)")
    parser.add_argument("--data", type=Path, default=root / "bin" / "cdlb_25hz_5ms_test.npy")
    parser.add_argument("--pilot-bank", type=Path, default=root / "bin" / "pilot_bank.npy")
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=root / "results" / "rcflow_epoch_1600.pt",
        help="Official RC-Flow CDL-B checkpoint from https://github.com/jzzh123/RC-Flow",
    )
    parser.add_argument("--snr", type=float, default=10.0)
    parser.add_argument("--pilots", type=int, default=25)
    parser.add_argument("--outer", type=int, default=16, help="Outer loops N1 (16x14 = 224 NFE at 10 dB)")
    parser.add_argument("--inner", type=int, default=None, help="Inner loops N2 (default: native SNR schedule)")
    parser.add_argument("--trajectories", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=100)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    return parser.parse_args()


def main():
    args = parse_args()
    if not args.checkpoint.is_file():
        raise FileNotFoundError(
            f"RC-Flow checkpoint not found at {args.checkpoint}.\n"
            "Please download the official CDL-B checkpoint (ema_unet_epoch_1600.pt) from:\n"
            "  https://github.com/jzzh123/RC-Flow\n"
            "and place it at results/rcflow_epoch_1600.pt (or pass --checkpoint PATH)."
        )

    device = torch.device(args.device)
    inner = dynamic_inner_steps(args.snr) if args.inner is None else int(args.inner)
    total_nfe = args.outer * inner

    model = RCFlowUNet(in_channels=2, out_channels=2, model_channels=32, channel_mult=(1, 2, 4), num_res_blocks=2)
    model.load_state_dict(torch.load(args.checkpoint, map_location="cpu", weights_only=True), strict=True)
    model.to(device).eval()

    raw_channels = load_trajectories(args.data, max_trajectories=args.trajectories)
    h_true, y_obs, pilot, noise_var = make_paired_observations(
        raw_channels, args.snr, args.pilots, device, pilot_bank_path=args.pilot_bank
    )
    n_traj, n_frames = h_true.shape[0], h_true.shape[1]

    print("=" * 68)
    print("RC-Flow Baseline Evaluation (Paired Observations)")
    print(f"Setting : SNR = {args.snr:g} dB | N_p = {args.pilots} | N1={args.outer}, N2={inner} ({total_nfe} NFE)")
    print("-" * 68)

    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()

    total_err = 0.0
    pbar = tqdm(total=n_traj * n_frames, desc="RC-Flow (224 NFE)", unit="ch")
    for start in range(0, n_traj, args.batch_size):
        end = min(start + args.batch_size, n_traj)
        for m in range(n_frames):
            h_hat = rcflow_estimate_batch(
                model, y_obs[start:end, m], pilot, noise_var, outer=args.outer, inner=inner, seed=2026 + m
            )
            h_ref = h_true[start:end, m]
            rel_err = (
                (h_hat - h_ref).abs().square().sum(dim=(-2, -1))
                / h_ref.abs().square().sum(dim=(-2, -1))
            )
            total_err += float(rel_err.sum().item())
            pbar.update(end - start)
    pbar.close()

    if device.type == "cuda":
        torch.cuda.synchronize()
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    avg_nmse_db = 10.0 * math.log10(total_err / (n_traj * n_frames))
    ms_per_ch = elapsed_ms / (n_traj * n_frames)
    print(f"RC-Flow ({total_nfe:3d} NFE) : Avg NMSE = {avg_nmse_db:7.3f} dB  ({ms_per_ch:.2f} ms/ch)")
    print("=" * 68)


if __name__ == "__main__":
    main()
