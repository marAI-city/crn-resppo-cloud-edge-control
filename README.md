# Error-Gated Control-Guided Residual RL for Dynamic Combat Balancing

Official reproducible simulation, controller, experiment, and figure-generation package for:

> **Error-Gated Control-Guided Residual Reinforcement Learning for Closed-Loop Asymmetric Combat Balancing and Exploit Mitigation in Archetype-Inspired Fighting Game Plants**  
> Sooyoung Jang<sup>1</sup>, Sungpil Woo<sup>1,*</sup>, and Ahyun Lee<sup>2,*</sup>  
> <sup>1</sup>Department of Computer Engineering, Hanbat National University, Republic of Korea  
> <sup>2</sup>Department of Intelligent Media Engineering, Hanbat National University, Republic of Korea  
> <sup>*</sup>Corresponding authors (`woosungpil@hanbat.ac.kr`, `ahyun@hanbat.ac.kr`)

---

## Overview

Maintaining fair win rates ($w^* = 0.50$), high close-match tension ($\tau_k$), and strategic diversity ($H_k$) under asymmetric matchups and non-stationary skill/exploit shifts is a core challenge in fighting-game Dynamic Difficulty Adjustment (DDA). This repository implements an **Error-Gated Control-Guided Residual PPO** framework combining:

1. **Online Offset-Free RLS-MPC** solved via exact Hessian Lipschitz-normalized projected gradient descent ($\eta = 1/L$), providing a domain-invariant control backbone.
2. **Exponentially Error-Gated Bounded Residual PPO** that attenuates learned residual corrections under large tracking errors while optimizing nonlinear match tension and diversity near equilibrium.
3. **Hard Slew-Rate Input Filter** ($\Delta u_{\max} = 0.25$) preventing abrupt parameter spikes and reducing actuator saturation from 23.7% to 0.10%.

Everything runs deterministically on **CPU-only Python 3.12 (NumPy / SciPy / Pandas / Matplotlib)** with zero external deep-learning framework dependencies.

### Key Highlights

- **30 Hz Archetype-Inspired 1D Plant (`src/combat_balance/simulator.py`)**: 6 normalized profiles across All-Rounder, Rushdown, and Grappler archetypes (`A1–A3`, `B1–B3`), 7 actions, nonlinear guard-break dynamics, and 5 automated player bots including an adversarial UCB1 exploit bot (`agents.py`).
- **Independent 60 Hz 2D Cross-Simulator (`src/combat_balance/plant_2d_cross.py`)**: 2D `(x, y)` jump arcs, gravity, corner pushback, 11 actions, High/Mid/Low guards, moving fireball projectiles, unblockable command throws, and Super Meter 2-hit EX combos.
- **Sample Efficiency & Seed Reliability**: With **4,860 training steps** ($1\times$ budget), our nominal single-seed checkpoint outperforms 2D Smooth MPC ($-2.73$ vs. $-4.10$, $p_{\text{Holm}}=5.59\times 10^{-3}$) and 4D Multi-Objective RLS-MPC ($-4.19$) on the 30-seed benchmark. Across five training seeds under an identical disjoint 6-episode validation checkpoint selection protocol for all RL methods, our zero-initialized 4.86k controller achieves $2.8\times$ tighter seed stability ($-4.00 \pm 1.22$) than $10.3\times$-budget Frame-Stacked PPO (50.1k steps, $-9.24 \pm 3.39$, $p=1.91\times 10^{-6}$).
- **Zero-Shot 60 Hz 2D Transfer & Rapid Adaptation**: 1D-trained Frame-Stacked PPO collapses zero-shot on 60 Hz 2D ($-21.87$, worse than static play at $-19.05$), whereas the proposed controller transfers zero-shot at $-12.10$ ($p=9.4\times 10^{-3}$ vs. 4D MPC) and achieves the highest numerical return after 2,160 adaptation steps ($-11.89$, $p=4.2\times 10^{-3}$ vs. 4D MPC; tension $p\le 8.5\times 10^{-4}$ vs. both Smooth and 4D MPC).
- **Real-Time Latency & Per-Match Responsiveness**: $1.70\ \text{ms/step}$ single-thread CPU latency; $W=5$ per-match sliding-window updates reduce settling time $6.5\times$ (12.6 matches) without lag-1 rubber-banding.

---

## Repository Structure

```text
.
├── pyproject.toml                  # Python 3.12 dependencies (uv / pip)
├── uv.lock                         # Exact locked dependency versions
├── LICENSE                         # MIT License
├── src/combat_balance/
│   ├── simulator.py                # 30 Hz 1D archetype-inspired fighting plant
│   ├── plant_2d_cross.py           # Independent 60 Hz 2D cross-simulator
│   ├── agents.py                   # 5 player bots (including UCB1 exploit bot) & opponent AI
│   ├── scenarios.py                # Non-stationary evaluation scenarios (S1–S5)
│   └── controllers.py              # All 18 controllers, RLS-MPC, Residual/FS PPO, ablations
├── scripts/
│   ├── verify_plant.py             # Plant calibration sanity check
│   ├── run_benchmark.py            # Base 30-seed dual-franchise benchmark
│   ├── run_review_improvements.py  # Smooth MPC, PurePPO-Long, Tactical-Only, saturation audit
│   ├── run_ec_review_v4.py         # Full 17/18-method suite, 4D MPC, decoupled ablations, sliding window
│   ├── run_ec_v4_final_parity.py   # Final Lipschitz-PGD parity, 1x vs 10.3x FS-PPO, sensitivity grids
│   ├── run_round1_multiseed_ood.py # 5-training-seed audit, 3 OOD stress tests, TacticalOnly retrained
│   ├── run_round2_cross_engine_2d.py # 60 Hz 2D zero-shot cross-simulator benchmark
│   ├── run_round2_2d_adapt.py      # 60 Hz 2D rapid fine-tuning (+2.16k steps)
│   ├── run_v5_multiseed_fix.py     # Zero-initialized 5-seed training & full in-dist/OOD/2D re-eval
│   ├── run_v6_fair_fsppo_val.py    # Shared 6-ep disjoint validation parity for FS-PPO (4.86k/50.1k)
│   ├── benchmark_latency_single_thread.py # Single-thread CPU latency & SciPy QP cross-check
│   ├── extract_deep_stats.py       # Per-franchise, per-character, and S3 exploit action-shift stats
│   ├── extract_v4_diagnostics.py   # Multi-lag ACF, sliding-window Wilcoxon, reward decomposition
│   └── generate_figures.py         # Reproduces all 8 publication figures (PNG 600 DPI + PDF)
├── data/                           # Trained policies (.npz) and raw multi-seed simulation logs (.csv)
└── results/                        # Aggregated tables (.csv/.json) and publication figures (fig1–fig8)
```

---

## Quick Start

### 1. Environment Setup (Python 3.12)

Using [`uv`](https://github.com/astral-sh/uv) (recommended for exact lockfile reproducibility):

```bash
uv sync
```

Or using standard `pip`:

```bash
python -m venv .venv
# Linux / macOS: source .venv/bin/activate
# Windows (PowerShell): .venv\Scripts\Activate.ps1
pip install numpy scipy matplotlib pandas
```

### 2. Verify Simulator & Regenerate All Paper Figures

All raw experimental logs (`data/`) and summary tables (`results/`) are included so you can verify the simulator and regenerate all 8 figures (`results/figures/fig1`–`fig8`, 600 DPI PNG + vector PDF) in seconds:

```bash
uv run python scripts/verify_plant.py
uv run python scripts/generate_figures.py
```

### 3. Re-Run Full Experiments from Scratch

All scripts use fixed deterministic random seeds and CPU multiprocessing:

```bash
# Core 30-seed benchmark, 4D MPC, decoupled ablations, sensitivity grids, & sliding windows
uv run python scripts/run_ec_review_v4.py
uv run python scripts/run_ec_v4_final_parity.py

# 5-training-seed rigor, OOD stress tests, zero-initialized residual training, & shared validation parity
uv run python scripts/run_round1_multiseed_ood.py
uv run python scripts/run_v5_multiseed_fix.py
uv run python scripts/run_v6_fair_fsppo_val.py

# Independent 60 Hz 2D zero-shot transfer & +2.16k adaptation
uv run python scripts/run_round2_cross_engine_2d.py
uv run python scripts/run_round2_2d_adapt.py

# Single-thread CPU latency & SciPy QP equivalence audit + diagnostics
uv run python scripts/benchmark_latency_single_thread.py
uv run python scripts/extract_v4_diagnostics.py

# Regenerate all 8 figures
uv run python scripts/generate_figures.py
```

---

## Summary of Main Results

| Benchmark | `B1_Static` | `B4_MPC_Smooth` (2D) | `B4_MPC_MultiObj` (4D) | `FS-PPO` (50.1k, 10.3x) | **Proposed (4.86k, 1x)** |
| --- | ---: | ---: | ---: | ---: | ---: |
| 30-Seed Main Return (30 Hz 1D, single seed) | $-19.06$ | $-4.10$ | $-4.19$ | $-3.28$ | **$-2.73$** |
| 5-Train-Seed In-Dist Return ($\pm \text{SD}_{\text{tr}}$) | — | $-4.09$ | **$-3.98$** | $-9.24 \pm 3.39$ | $-4.00 \pm 1.22$ |
| OOD1: Extreme Boss vs. Glass | $-79.48$ | **$-48.08$** | $-52.11$ | $-60.64$ | $-48.46$ |
| OOD2: Live-Patch Actuator Shift | $-8.96$ | $+4.21$ | $+3.02$ | $-0.11$ | **$+4.98$** |
| 60 Hz 2D Zero-Shot Transfer | $-19.05$ | $-12.25$ | $-12.68$ | $-21.87$ | **$-12.10$** |
| 60 Hz 2D Adapted (+2.16k steps) | — | — | — | — | **$-11.89$** |

---

## Citation

If you use this codebase, simulators, or benchmark datasets in your research, please cite:

```bibtex
@article{jang2026errorgated,
  title   = {Error-Gated Control-Guided Residual Reinforcement Learning for Closed-Loop Asymmetric Combat Balancing and Exploit Mitigation in Archetype-Inspired Fighting Game Plants},
  author  = {Jang, Sooyoung and Woo, Sungpil and Lee, Ahyun},
  journal = {Entertainment Computing},
  year    = {2026},
  note    = {Code and data available at \url{https://github.com/marAI-city/error-gated-residual-rl-combat-balancing}}
}
```

## License

This project is released under the [MIT License](LICENSE).
