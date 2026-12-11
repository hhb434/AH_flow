# AH-Flow: Adaptive History-Aided Few-Step Flow Estimation for Time-Varying Massive MIMO Channels

Official PyTorch implementation of **AH-Flow**, a few-step three-operator splitting framework with training-free adaptive history fusion for pilot-limited time-varying massive MIMO channel estimation.

<p align="center">
  <img src="assets/framework.png" alt="AH-Flow Framework" width="100%"/>
</p>

## Highlights

- **Few-step three-operator splitting**: Integrates closed-form pilot proximal updates, a frozen offline static MeanFlow U-Net prior, and a causal history regularizer via Davis–Yin splitting in a single loop (**only 8 NFE**).
- **Training-free dual-cue adaptive history fusion**: Combines clipped trend extrapolation with a dual-cue reliability gate (past channel variation $d_m$ + current pilot residual check $e_m$). Exploits temporal correlation in slow channels without Doppler knowledge and falls back to single-frame estimation immediately upon fast fading or abrupt jumps.
- **Zero retraining across pilot configurations**: The MeanFlow prior is trained once unconditionally on static single-frame CDL-B channels and reused directly across arbitrary pilot counts and SNR regimes.

## Repository Structure

```text
AH-Flow/
├── README.md
├── requirements.txt
├── models.py                      # MeanFlowUNet (AH-Flow) and RCFlowUNet (baseline)
├── train_meanflow.py              # Offline unconditional MeanFlow prior training
├── test_ahflow.py                 # AH-Flow & Single-frame MF+DRS evaluation (default: 10 dB, 25 pilots, 8 NFE)
├── test_rcflow_10db.py            # Paired 10 dB RC-Flow baseline evaluation script
├── generate_tracking_data.m       # MATLAB 5G Toolbox 3GPP CDL-B time-varying trajectory generator
├── results/
│   └── ema_unet_epoch_400.pt      # Frozen Epoch-400 EMA MeanFlow weights (3.91M params, 15 MB)
├── bin/
│   ├── cdlb_25hz_5ms_test.npy     # 100 time-varying CDL-B test trajectories x 21 frames (25 Hz, 5 ms)
│   └── pilot_bank.npy             # Unit-power QPSK pilot bank (64 x 64)
└── assets/
    └── framework.png              # Architecture diagram
```

## Quick Start (PyCharm or CLI)

### 1. Environment Setup

```bash
pip install -r requirements.txt
```

### 2. Run AH-Flow Center-Case Evaluation (10 dB, 25 Pilots, 8 NFE)

You can open this folder directly in **PyCharm** and run `test_ahflow.py`, or execute from the terminal:

```bash
python test_ahflow.py
```

Custom SNR / pilot count / NFE budgets are supported via CLI arguments:

```bash
python test_ahflow.py --snr 10 --pilots 25 --nfe 8
python test_ahflow.py --snr 20 --pilots 38 --nfe 8
```

### 3. Paired 10 dB Comparison with RC-Flow

We do not redistribute third-party pretrained weights. To run the paired 10 dB comparison against **RC-Flow**, download the official CDL-B checkpoint (`ema_unet_epoch_1600.pt`) from the [RC-Flow official repository](https://github.com/jzzh123/RC-Flow), place it at `results/rcflow_epoch_1600.pt`, and run:

```bash
python test_rcflow_10db.py
```

For the **Score-based** baseline, please refer to the [score-based-channels official repository](https://github.com/utcsilab/score-based-channels).

### 4. Offline Training & MATLAB Channel Generation

- **Generate time-varying 3GPP CDL-B trajectories (MATLAB 5G Toolbox)**:
  ```matlab
  generate_tracking_data('data', 100, 'main')
  ```
- **Train MeanFlow prior from static single-frame channels (`.mat` or `.npy`)**:
  ```bash
  python train_meanflow.py --data-path path/to/CDL-B_train.mat --epochs 1000 --batch-size 64
  ```

## Center-Case Benchmark Results (CDL-B, $f_D = 25\text{ Hz}$, $\Delta t = 5\text{ ms}$, $\text{SNR} = 10\text{ dB}$, $N_p = 25$)

| Method | NFE | Params (M) | Net FLOPs (G) | Batch-100 Latency (ms/ch, RTX 4090) | NMSE (dB) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| LMMSE | 0 | — | — | 0.002 | -11.43 |
| Jakes-KF | 0 | — | — | 0.008 | -11.72 |
| Score-based | 6933 | 5.89 | 5698.2 | 1312.19 | -12.96 |
| RC-Flow | 224 | 3.89 | 202.7 | 14.72 | -13.19 |
| Single-frame MF+DRS | 8 | 3.91 | 7.24 | 1.84 | -13.39 |
| **AH-Flow (Ours)** | **8** | **3.91** | **7.24** | **1.85** | **-13.92** |

## Citation

If you find this code useful in your research, please consider citing our paper:

```bibtex
@article{ahflow2026,
  title   = {Adaptive History-Aided Few-Step Flow Estimation for Time-Varying Massive {MIMO} Channels},
  author  = {Author Name et al.},
  journal = {IEEE Transactions on Wireless Communications},
  year    = {2026},
  note    = {under review}
}
```
