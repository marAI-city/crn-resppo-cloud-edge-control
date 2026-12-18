# Safe Residual Reinforcement Learning with Common Random Numbers for Cloud–Edge Simulation Control

Official reproducible codebase, authentic Wikimedia traffic traces, multi-seed checkpoints, V&V audit scripts, and Elsevier *Simulation Modelling Practice and Theory (SIMPAT)* manuscript package for:

> **Safe Residual Reinforcement Learning with Common Random Numbers for Cloud–Edge Simulation Control**  
> Sooyoung Jang, Sungpil Woo\*, Ahyun Lee\* (Hanbat National University)

---

## Key Highlights

- **Request-Level Cloud–Edge DES Plant (`src/cloud_edge_des/simulator.py`):** Priority-queue (`heapq`) event-driven simulator modeling non-homogeneous Poisson arrivals, heavy-tailed Pareto compute demands, multi-server FIFO $G/G/c$ edge and cloud queues with cross-epoch backlog persistence, cubic edge CMOS DVFS power ($P_{\text{edge}} = 0.20 + 0.55 f^3$), integer cloud container replicas with $1.0\text{ s}$ cold-start boot events, discrete 5-state hardware quantization, monitoring pipeline lag, and a physically grounded one-sided SLA-versus-cost objective.
- **Authentic Wikimedia Foundation Traces (`data/`):** November 2024 hourly pageview traces with strict chronological separation (`en.wikipedia.org` Days 1–14 train/val vs. Days 15–30 held-out test) plus zero-shot cross-workload transfer onto unseen `ja.wikipedia.org` ($9.48\times$ single-timezone diurnal swing).
- **Safe Hybrid Control Architecture (`src/cloud_edge_des/controllers.py`):**
  1. **3D Delay-Aligned Offset-Free RLS-MPC Backbone** regulating SLA compliance, P95 latency, and cross-tier utilization balance ($\rho_{\text{edge}} - \rho_{\text{cloud}}$) with timestamp lag auto-detection, time-aligned RLS, non-persistent one-sided predictive lead, and 50-iteration exact-Lipschitz PGD-QP.
  2. **Innovation-Gated Residual PPO + Asymmetric Control Barrier Projection** providing single-epoch exponential OOD fallback and physical cold-start warm-pool protection.
  3. **Per-Epoch Substream-Synchronized CRN Twin Training** audited under strictly equal simulator-call budgets ($20,000$ total DES calls).

---

## Summary of Main Results (8 Training Seeds × 20 Held-Out Evaluation Seeds)

| Method | Total Sim Calls | Overall S1–S5 | $\text{SD}_{\text{tr}}$ | Worst Seed | S3 Outage | SLA (%) | Power | P95 (ms) | $p_{\text{Holm}}$ vs. CRN |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Static | 0 | $-676.9$ | — | $-676.9$ | $-1362.3$ | 76.9 | 1.677 | 157.4 | $1.7\times 10^{-5}$ |
| Threshold HPA | 0 | $-362.2$ | — | $-362.2$ | $-485.8$ | 92.2 | 2.394 | 141.6 | $1.7\times 10^{-5}$ |
| PID | 0 | $-354.2$ | — | $-354.2$ | $-445.8$ | 91.7 | 2.443 | 141.7 | $1.7\times 10^{-5}$ |
| Smooth MPC (3D) | 0 | $-350.8$ | — | $-350.8$ | $-616.3$ | 92.8 | 2.524 | 134.4 | $1.7\times 10^{-5}$ |
| 4D RLS-MPC | 0 | $-319.6$ | — | $-319.6$ | $-553.5$ | 91.6 | 2.008 | 142.0 | $1.2\times 10^{-3}$ |
| FS-PPO (20k, 1×) | 20,000 | $-336.5$ | 29.3 | $-389.1$ | $-640.3$ | 91.4 | 2.307 | 135.8 | $1.7\times 10^{-5}$ |
| FS-PPO (100k, 5×) | 100,000 | $-307.0$ | 14.2 | $-324.1$ | $-581.2$ | 91.8 | 2.112 | 140.4 | $1.4\times 10^{-2}$ |
| Std-ResPPO (10k, 0.5×) | 10,000 | $-327.8$ | 8.5 | $-337.4$ | $-582.5$ | 92.0 | 2.168 | 139.7 | $1.7\times 10^{-5}$ |
| Std-ResPPO (20k, 1×) | 20,000 | $-317.3$ | 14.5 | $-334.1$ | $-550.4$ | 92.3 | 2.126 | 139.5 | $1.7\times 10^{-5}$ |
| **CRN-ResPPO (20k, 1×)** | **20,000** | **$-301.1$** | **3.5** | **$-306.6$** | **$-524.2$** | **92.7** | **2.067** | **139.4** | — |

- **3-Way CRN Audit ($N=100$):** Substream-Sync CRN achieves $\mathrm{VRF} = 4.96\times$ ($\rho = 0.941$, $\mathrm{Var} = 238.3$), cutting differential variance **$13.3\times$ vs. IRN** and an additional **$29.2\%$ vs. Scenario-Only CRN**.
- **Per-Actuator Container Churn:** CRN-ResPPO changes integer cloud replicas on $27.2\%$ of steps ($0.30$/step), **$26.5\%$ lower** than 5×-budget FS-PPO (100k) ($37.0\%$, $0.43$/step).
- **Single-Thread CPU Latency:** $1.684\text{ ms/step}$ median ($1.743\text{ ms}$ P95) under `OMP/OPENBLAS/MKL_NUM_THREADS=1`, remaining flat ($1.694\text{ ms}$) up to $m=32$ actuators.
- **CRN-Controlled Sobol GSA ($N=2,048$, 49,152 DES episodes):** All 6 parameters satisfy $0 < S_1 < S_T$ with tight bootstrap SEs ($0.004$–$0.030$); primary tuning lever $\beta_0$ ($S_1=0.433, S_T=0.845$).

---

## Repository Layout

```text
├── src/cloud_edge_des/
│   ├── simulator.py              # Request-level heapq Cloud-Edge DES + Wikimedia trace loaders
│   └── controllers.py            # 3D Delay-Aligned RLS-MPC, Innovation-Gated CBF Residual PPO, baselines
├── data/
│   ├── real_trace_enwiki_202411.csv  # Authentic Nov 2024 en.wikipedia.org hourly trace (720 hrs)
│   ├── real_trace_jawiki_202411.csv  # Authentic Nov 2024 ja.wikipedia.org hourly trace (720 hrs)
│   ├── des_benchmark_8seed.csv       # Full 8-seed x 20-eval benchmark evaluation table
│   └── des_policies_8seed.npz        # Saved trained weights for all 8 seeds x 5 RL families
├── scripts/
│   ├── run_des_benchmark.py          # Full 8-seed equal-budget training + 20-eval benchmark + Go/No-Go gates
│   ├── run_des_vv_audits.py          # CRN-Sobol GSA (N=2,048), 3-way CRN audit, single-thread CPU profiling
│   ├── run_eval_diagnostics.py       # Eval-only Holm-Bonferroni & per-actuator container churn audit
│   ├── generate_figures_des.py       # Generates all 6 publication vector PDFs (fonttype=42)
│   ├── verify_references_100pct.py   # Dual-source bibliography verification (CrossRef/DataCite + OpenAlex)
│   └── audit_manuscript.py           # Automated SIMPAT compliance & LaTeX log verifier
├── results/
│   ├── des_benchmark_summary.json    # Aggregated 8-seed benchmark + Wilcoxon + Gate status
│   ├── des_vv_audits.json            # Sobol GSA, 3-way CRN audit, and CPU scalability JSON
│   ├── eval_diagnostics.json         # Holm-Bonferroni + per-actuator churn JSON
│   ├── reference_verification_audit.json # 24/24 verified references log
│   └── figures/                      # Vector PDFs (fig1..fig6)
└── manuscript/                       # Elsevier cas-dc LaTeX source, PDF, highlights, cover letter, references.bib
```

---

## Reproducing All Experiments and Figures

Requires Python 3.10+ with `numpy`, `scipy`, `pandas`, `matplotlib`.

```bash
# 1. Run full 8-seed x 20-eval benchmark (resume-safe)
python scripts/run_des_benchmark.py

# 2. Run CRN-Sobol GSA (N=2,048), 3-way CRN audit, and single-thread CPU profiling
python scripts/run_des_vv_audits.py

# 3. Run eval-only Holm-Bonferroni and per-actuator churn diagnostics
python scripts/run_eval_diagnostics.py

# 4. Regenerate all 6 publication vector figures
python scripts/generate_figures_des.py

# 5. Verify 100% dual-source bibliography integrity
python scripts/verify_references_100pct.py
```

---

## License & Funding

This research was supported by the research fund of Hanbat National University in 2026. The funder had no role in study design, data collection and analysis, decision to publish, or preparation of the manuscript.
