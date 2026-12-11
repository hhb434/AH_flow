"""AH-Flow evaluation script for time-varying massive MIMO channel estimation.

Default center-case configuration (matches Table II / Section IV of the paper):
  - Channel: 3GPP CDL-B (16x64 ULA, 40 GHz, f_D = 25 Hz, Delta_t = 5 ms)
  - Pilot SNR = 10 dB, N_p = 25 QPSK pilots, K = 8 NFE
  - Compares AH-Flow against Single-frame MF+DRS on identical paired observations.

Directly runnable in PyCharm (press Run) or from the command line:
  python test_ahflow.py
  python test_ahflow.py --snr 10 --pilots 25 --nfe 8
"""

import argparse
from collections import deque
import math
from pathlib import Path
import time

import numpy as np
import torch

from models import MeanFlowUNet


# Training-set RMS normalization constant for 3GPP CDL-B (16x64 ULA, 40 GHz).
TRAIN_RMS = 0.3315206468105316
PILOT_SEED = 20261120
NOISE_SEED = 620050


def load_trajectories(data_path: Path, interval_ms: int = 5, max_trajectories: int = None) -> np.ndarray:
    """Load raw complex64 trajectories of shape [N_traj, M, Nr, Nt]."""
    data_path = Path(data_path)
    if data_path.suffix.lower() == ".npy":
        channels = np.load(data_path).astype(np.complex64, copy=False)
        if channels.ndim != 4:
            raise ValueError(f"Expected 4D array [N_traj, M, Nr, Nt], got {channels.shape}")
    elif data_path.suffix.lower() == ".mat":
        from scipy.io import loadmat

        mat = loadmat(data_path)
        raw = np.asarray(mat["H"], dtype=np.complex64)  # [Nr, Nt, T, N_traj]
        times = np.asarray(mat["time_ms"]).reshape(-1).astype(np.int64)
        req_times = np.arange(21, dtype=np.int64) * int(interval_ms)
        indices = np.searchsorted(times, req_times)
        if np.any(indices == len(times)) or not np.array_equal(times[indices], req_times):
            raise ValueError(f"Requested {interval_ms} ms timestamps not found in {data_path}")
        channels = np.ascontiguousarray(raw[:, :, indices, :].transpose(3, 2, 0, 1))
    else:
        raise ValueError(f"Unsupported data format: {data_path.suffix}")

    if max_trajectories is not None:
        channels = channels[: int(max_trajectories)]
    return channels


def make_paired_observations(
    raw_channels: np.ndarray,
    snr_db: float,
    num_pilots: int,
    device: torch.device,
    pilot_bank_path: Path = None,
    pilot_seed: int = PILOT_SEED,
    noise_seed: int = NOISE_SEED,
):
    """Build normalized channels H, unit-power QPSK pilot P, and AWGN observations Y."""
    n_traj, n_frames, nr, nt = raw_channels.shape
    if not 1 <= num_pilots <= nt:
        raise ValueError(f"num_pilots must be in [1, {nt}], got {num_pilots}")

    # Normalize channels so E[|h_ij|^2] ~= 1 using training-set RMS.
    h_np = raw_channels / np.float32(TRAIN_RMS)

    # Load fixed paper QPSK pilot bank if provided, else draw deterministic unit-magnitude QPSK.
    if pilot_bank_path is not None and Path(pilot_bank_path).is_file():
        p_full = np.load(pilot_bank_path).astype(np.complex64, copy=False)
    else:
        pilot_rng = np.random.default_rng(pilot_seed)
        qpsk_alphabet = np.array([1 + 1j, 1 - 1j, -1 + 1j, -1 - 1j], dtype=np.complex64) / np.float32(
            math.sqrt(2.0)
        )
        p_full = pilot_rng.choice(qpsk_alphabet, size=(nt, nt))
    p_np = np.ascontiguousarray(p_full[:, :num_pilots])

    # Paired complex Gaussian noise N ~ CN(0, sigma_y^2 I), with SNR = Nt / sigma_y^2.
    noise_var = float(nt * 10.0 ** (-float(snr_db) / 10.0))
    noise_rng = np.random.default_rng(noise_seed)
    xy = noise_rng.standard_normal((n_traj, n_frames, nr, nt, 2), dtype=np.float32)
    std_noise = (xy[:, :, :, :num_pilots, 0] + 1j * xy[:, :, :, :num_pilots, 1]) * np.float32(
        1.0 / math.sqrt(2.0)
    )

    h = torch.from_numpy(h_np).to(device=device, dtype=torch.complex64)
    p = torch.from_numpy(p_np).to(device=device, dtype=torch.complex64)
    y = h @ p + torch.from_numpy(std_noise).to(device=device) * math.sqrt(noise_var)
    return h, y, p, noise_var


class AHFlowEstimator:
    """AH-Flow: Adaptive History-Aided Few-Step Flow Estimator (Algorithm 1).

    Set ``use_history=False`` to recover the Single-frame MF+DRS ablation.
    """

    def __init__(
        self,
        model: MeanFlowUNet,
        pilot: torch.Tensor,
        noise_var: float,
        nfe: int = 8,
        use_history: bool = True,
        d0: float = 0.2,
        p_exp: float = 2.0,
        kappa: float = 2.0,
        eps: float = 1e-12,
    ):
        self.model = model
        self.device = pilot.device
        self.p64 = pilot.to(dtype=torch.complex128)
        self.nt, self.np = pilot.shape
        self.noise_var = float(noise_var)
        self.nfe = int(nfe)
        self.use_history = bool(use_history)
        self.d0 = float(d0)
        self.p_exp = float(p_exp)
        self.kappa = float(kappa)
        self.eps = float(eps)

        # Eq. (17): Adaptive proximal and relaxation parameters (rho, alpha).
        self.e_ant = float((self.p64.abs().square().sum() / self.nt).item())
        self.rho = self.noise_var / (math.sqrt(self.e_ant) * (1.0 + math.sqrt(self.noise_var)))
        self.alpha = min(1.0, 2.0 / self.rho)

        # Precompute closed-form linear gains for Eq. (24) RLS init & Eq. (11) pilot proximal.
        gram = self.p64.mH @ self.p64
        eye = torch.eye(self.np, dtype=torch.complex128, device=self.device)
        self.rls_gain = torch.linalg.solve(gram + self.noise_var * eye, self.p64.mH)
        self.prox_gain = torch.linalg.solve(gram + (self.noise_var / self.rho) * eye, self.p64.mH)
        self.reset()

    def reset(self):
        """Reset causal history queue H_{m-1} (latest 3 estimates)."""
        self.history = deque(maxlen=3)

    def _pilot_prox(self, z: torch.Tensor, y64: torch.Tensor) -> torch.Tensor:
        """Closed-form pilot proximal step F_{rho,m}(Z), Eq. (11)."""
        z64 = z.to(torch.complex128)
        return (z64 + (y64 - z64 @ self.p64) @ self.prox_gain).to(torch.complex64)

    def _build_history(self, y64: torch.Tensor, h_rls: torch.Tensor):
        """Sec. III-B: Trend extrapolation, dual-cue gate, and cold-start rules."""
        batch, nr, _ = h_rls.shape
        zeros = h_rls.real.new_zeros(batch)

        if not self.use_history or len(self.history) == 0:
            # Frame 1 (or single-frame mode): RLS initialization, gamma_m = 0.
            return h_rls, h_rls, zeros, zeros, zeros

        h_prev = self.history[-1]
        if len(self.history) == 1:
            # Frame 2 cold start: warm start with H_hat_1, gamma_2 = 0.
            return h_prev, h_prev, torch.ones_like(zeros), zeros, zeros

        # Frame >= 3: Eq. (19)-(20) clipped trend extrapolation.
        v_m = h_prev - self.history[-2]
        if len(self.history) >= 3:
            v_prev = self.history[-2] - self.history[-3]
            num = (v_prev.conj() * v_m).real.sum(dim=(-2, -1))
            den = v_prev.abs().square().sum(dim=(-2, -1)).clamp_min(self.eps)
            c_m = (num / den).clamp(0.0, 1.0)
        else:
            c_m = zeros  # Frame 3: c_3 = 0, dual-cue gate active.
        h_bar = h_prev + c_m[:, None, None] * v_m

        # Eq. (21): Past relative variation d_m.
        prev_energy = h_prev.abs().square().sum(dim=(-2, -1))
        d_m = v_m.abs().square().sum(dim=(-2, -1)) / prev_energy.clamp_min(self.eps)

        # Eq. (22): Current pilot conflict metric e_m.
        resid_sq = (y64 - h_bar.to(torch.complex128) @ self.p64).abs().square().sum(dim=(-2, -1)).float()
        noise_guard = (nr * self.np + self.kappa * math.sqrt(nr * self.np)) * self.noise_var
        e_m = (resid_sq - noise_guard).clamp_min(0.0) / (self.e_ant * prev_energy).clamp_min(self.eps)

        # Eq. (23): Dual-cue reliability weight w_m.
        cue = torch.maximum(d_m, e_m)
        w_m = 1.0 / (1.0 + (cue / self.d0).pow(self.p_exp))

        # Eq. (25): Adaptive initial state Z^(0) and history penalty gamma_m.
        z0 = (1.0 - w_m[:, None, None]) * h_rls + w_m[:, None, None] * h_bar
        gamma_m = w_m / (1.0 + self.rho)
        return z0, h_bar, w_m, c_m, gamma_m

    @torch.inference_mode()
    def estimate_frame(self, y: torch.Tensor):
        """Estimate one frame for a batch of trajectories: y shape [B, Nr, Np]."""
        y64 = y.to(torch.complex128)
        h_rls = (y64 @ self.rls_gain).to(torch.complex64)
        z, h_bar, w_m, c_m, gamma_m = self._build_history(y64, h_rls)
        s = (self.rho * gamma_m)[:, None, None]

        # Algorithm 1 lines 4-10: K-step Davis-Yin three-operator splitting.
        for k in range(self.nfe):
            tau = math.sqrt(1.0 - k / self.nfe)
            a = self._pilot_prox(z, y64)
            q = 2.0 * a - z + s * (h_bar - a)

            q_real = torch.view_as_real(q.contiguous()).permute(0, 3, 1, 2).contiguous()
            t_vec = q_real.new_full((q_real.shape[0],), tau)
            r_vec = torch.zeros_like(t_vec)
            vel_real = self.model(q_real, t_vec, r_vec)
            vel = torch.view_as_complex(vel_real.permute(0, 2, 3, 1).contiguous())

            d = q - tau * vel
            z = z + self.alpha * (d - a)

        # Line 11: Final pilot proximal projection.
        h_hat = self._pilot_prox(z, y64)
        if self.use_history:
            self.history.append(h_hat)
        return h_hat, float(w_m.mean().item())


def evaluate_method(
    model: MeanFlowUNet,
    h_true: torch.Tensor,
    y_obs: torch.Tensor,
    pilot: torch.Tensor,
    noise_var: float,
    nfe: int,
    use_history: bool,
    batch_size: int,
):
    """Run causal frame-by-frame evaluation across all trajectories."""
    n_traj, n_frames = h_true.shape[0], h_true.shape[1]
    nmse_per_frame = np.zeros(n_frames, dtype=np.float64)
    w_per_frame = np.zeros(n_frames, dtype=np.float64)

    if h_true.device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()

    for start in range(0, n_traj, batch_size):
        end = min(start + batch_size, n_traj)
        weight_count = end - start
        solver = AHFlowEstimator(model, pilot, noise_var, nfe=nfe, use_history=use_history)
        for m in range(n_frames):
            h_hat, mean_w = solver.estimate_frame(y_obs[start:end, m])
            h_ref = h_true[start:end, m]
            rel_err = (
                (h_hat - h_ref).abs().square().sum(dim=(-2, -1))
                / h_ref.abs().square().sum(dim=(-2, -1))
            )
            nmse_per_frame[m] += float(rel_err.sum().item())
            w_per_frame[m] += mean_w * weight_count

    if h_true.device.type == "cuda":
        torch.cuda.synchronize()
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    nmse_per_frame /= n_traj
    w_per_frame /= n_traj
    avg_nmse_db = 10.0 * math.log10(float(nmse_per_frame.mean()))
    frame_nmse_db = 10.0 * np.log10(nmse_per_frame)
    ms_per_channel = elapsed_ms / (n_traj * n_frames)
    return avg_nmse_db, frame_nmse_db, w_per_frame, ms_per_channel


def parse_args():
    root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description="AH-Flow time-varying MIMO channel estimation demo")
    parser.add_argument("--data", type=Path, default=root / "bin" / "cdlb_25hz_5ms_test.npy")
    parser.add_argument("--pilot-bank", type=Path, default=root / "bin" / "pilot_bank.npy")
    parser.add_argument("--checkpoint", type=Path, default=root / "results" / "ema_unet_epoch_400.pt")
    parser.add_argument("--snr", type=float, default=10.0, help="Pilot SNR in dB (default: 10)")
    parser.add_argument("--pilots", type=int, default=25, help="Number of QPSK pilots N_p (default: 25)")
    parser.add_argument("--nfe", type=int, default=8, help="Network evaluations per frame K (default: 8)")
    parser.add_argument("--interval-ms", type=int, default=5, help="Frame interval in ms if loading .mat")
    parser.add_argument("--trajectories", type=int, default=100, help="Number of trajectories to evaluate")
    parser.add_argument("--batch-size", type=int, default=100, help="Batch size over trajectories")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    return parser.parse_args()


def main():
    args = parse_args()
    device = torch.device(args.device)
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False

    print("=" * 68)
    print("AH-Flow: Adaptive History-Aided Few-Step Flow Channel Estimation")
    print("=" * 68)
    print(f"Device     : {device}" + (f" ({torch.cuda.get_device_name(device)})" if device.type == "cuda" else ""))
    print(f"Data       : {args.data}")
    print(f"Checkpoint : {args.checkpoint}")
    print(f"Setting    : SNR = {args.snr:g} dB | N_p = {args.pilots} | K = {args.nfe} NFE")

    # 1. Load frozen MeanFlow prior
    model = MeanFlowUNet(in_channels=2, out_channels=2, model_channels=32, channel_mult=(1, 2, 4), num_res_blocks=2)
    state_dict = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    model.load_state_dict(state_dict, strict=True)
    model.to(device).eval()
    n_params = sum(p.numel() for p in model.parameters()) / 1e6
    print(f"Model      : MeanFlowUNet ({n_params:.2f} M params)")

    # 2. Load test trajectories and build paired observations
    raw_channels = load_trajectories(args.data, interval_ms=args.interval_ms, max_trajectories=args.trajectories)
    h_true, y_obs, pilot, noise_var = make_paired_observations(
        raw_channels, args.snr, args.pilots, device, pilot_bank_path=args.pilot_bank
    )
    print(f"Test scale : {h_true.shape[0]} trajectories x {h_true.shape[1]} frames ({h_true.shape[2]}x{h_true.shape[3]} MIMO)")
    print("-" * 68)

    # 3. Evaluate Single-frame MF+DRS and AH-Flow on identical observations
    sf_db, sf_frames, _, sf_ms = evaluate_method(
        model, h_true, y_obs, pilot, noise_var, args.nfe, use_history=False, batch_size=args.batch_size
    )
    ah_db, ah_frames, ah_w, ah_ms = evaluate_method(
        model, h_true, y_obs, pilot, noise_var, args.nfe, use_history=True, batch_size=args.batch_size
    )

    gain_db = sf_db - ah_db
    print(f"Single-frame MF+DRS ({args.nfe:2d} NFE) : Avg NMSE = {sf_db:7.3f} dB  ({sf_ms:.2f} ms/ch)")
    print(f"AH-Flow             ({args.nfe:2d} NFE) : Avg NMSE = {ah_db:7.3f} dB  ({ah_ms:.2f} ms/ch)")
    print(f"Adaptive History Gain        : {gain_db:+.3f} dB  (steady-state mean w_m = {ah_w[3:].mean():.3f})")
    print("-" * 68)
    print("Per-frame NMSE (dB) [Frame 1, 2, 3, 5, 10, 21]:")
    sample_idx = [i for i in (0, 1, 2, 4, 9, h_true.shape[1] - 1) if i < h_true.shape[1]]
    sf_str = ", ".join(f"F{i+1}:{sf_frames[i]:.2f}" for i in sample_idx)
    ah_str = ", ".join(f"F{i+1}:{ah_frames[i]:.2f}" for i in sample_idx)
    print(f"  Single-frame : {sf_str}")
    print(f"  AH-Flow      : {ah_str}")
    print("=" * 68)


if __name__ == "__main__":
    main()
