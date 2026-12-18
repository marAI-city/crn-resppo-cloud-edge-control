# Safe Residual Reinforcement Learning with Common Random Numbers for Cloud--Edge Simulation Control

Official reproducible codebase, real-trace preprocessing pipeline, analytical queueing verification suite, independent `SimPy 4.1.2` cross-engine validator, multi-seed checkpoints, and Elsevier *Simulation Modelling Practice and Theory (SIMPAT)* submission package (`paper_en_5.tex`) for:

> **Safe Residual Reinforcement Learning with Common Random Numbers for Cloud--Edge Simulation Control**  
> Sooyoung Jang, Sungpil Woo\*, Ahyun Lee\* (Hanbat National University)

---

## Highlights & Verified Results

- **Analytically Verified Real-Trace DES (`scripts/verify_des.py`):**
  - Matches exact **$M/M/4$ Erlang-C** ($<0.91\%$ max $W$ error) and heavy-tailed **$M/G/1$ Pollaczek--Khinchine** ($CV^2=2.0$, $<1.66\%$ max $W$ error) formulas across $\rho \in \{0.30, 0.50, 0.70, 0.85\}$, plus 4 structural invariants (conservation over $76,756$ requests, cold-start timing, bitwise CRN reproducibility `0.0`, and outage edge-power proportionality `0.2500x`).
  - Driven exclusively by three real public production HTTP traces:
    1. **Microsoft Azure Functions Dataset 2019 (HTTP triggers)** — 14 days at 1-minute resolution (20,160 min, 2.81B invocations; chronological Days 1--7 train / Days 8--14 test + authentic `5.60x` Day 9 flash crowd) + empirical count-weighted HTTP execution-duration CDFs linearly calibrated to `36.0 ms` mean edge compute work.
    2. **NASA KSC HTTP Log (July 1995)** — 10-second bins (`8.65x` dynamic swing) + log-compressed byte-to-work CDF (`36.0 ms` mean) for external cross-domain transfer (`S5`).
    3. **ClarkNet ISP HTTP Log (August 1995)** — 2-second (1:1 real-time) & 10-second bins for independent `SimPy 4.1.2` cross-engine validation.
- **Simplified Safe Hybrid Control atop Convex Economic RLS-MPC (`src/cloud_edge_des/controllers.py`):**
  - Consolidates 34 preliminary auxiliary guardrail/adaptation heuristics into **7 physically anchored constants** under three core principles: (1) Delay-Aligned Convex Economic RLS-MPC (embedding exact cubic edge DVFS + linear cloud replica power cost in 50-iter PGD-QP), (2) Innovation-Aware Fault Gate, and (3) Three-Rule Asymmetric Safety Guardrail ($\Pi_{\text{guard}}$).
- **All-6 Multi-Seed Equal-Budget Benchmark (`8 train seeds x 20 eval seeds`, 14 controllers, `results/des_benchmark_summary.json`):**
  - **Highest aggregate All-6 return (S1--S5 + S4b Lag-2):** `CRN-ResPPO (20k)` = **`-244.0`** (`SD_ev=4.1, SD_tr=5.5`, `SLA=95.2%`, `P95=129.7 ms`, `Power=1.705`, `RepCh=28.7%`).
  - Significantly outperforms guardrail-matched `Safe 4D RLS-MPC` (`-255.7`, $+11.70$, $p_{\text{Holm}}=2.48\times 10^{-5}$, 8/8 seeds), `4D RLS-MPC` (`-256.8`, $+12.81$), `Economic MPC` (`-268.8`, $+24.82$), `Smooth MPC` (`-272.5`, $+28.46$), and 5x-budget `FS-PPO (100k)` (`-275.2`, $+31.21$, 8-seed $p_{\text{MWU}}=1.55\times 10^{-4}$), while beating `Safe Economic MPC` (`-248.2`, $+4.20$, $p_{\text{Holm}}=4.65\times 10^{-3}$, 7/8 seeds $p_{\text{tr}}=0.078$).
  - Inter-seed training variance is reduced **`7.87x`** relative to `FS-PPO (100k)` ($p_{\text{BF}}=0.026$), primarily driven by the residual Economic MPC backbone, while CRN accelerates early convergence (`u1-20` mean-of-ratios VRF `9.39x-10.69x`, ratio-of-means `6.52x-9.05x`).
- **Independent `SimPy 4.1.2` Zero-Shot Cross-Engine Validation (`results/simpy_cross_validation.json`):**
  - Processor Sharing + 2-stage serial microservice pipeline + stochastic log-normal cold starts + 1:1 real-time 2s ClarkNet HTTP traffic: `CRN-ResPPO (20k)` (`-205.3`, `SD_tr=14.3`) transfers at statistical parity with guardrail-matched `Safe 4D RLS-MPC (-203.6, p=0.934)` and `Std-ResPPO 20k (-203.6, p=0.330)` while significantly beating `PID (-292.5)`, `FS-PPO 100k (-346.2, SD_tr=104.7, 53.5x higher variance)`, `Economic MPC (-405.6)`, and `HPA (-1383.3)` (all $p=6.1\times 10^{-5}$).
- **Real-Time CPU Scalability & Post-Hoc CRN-Controlled Sobol GSA (`results/des_vv_audits.json`):**
  - Single-thread CPU latency: **`1.987 ms/step`** median (`2.049 ms` P95) — $>1,000\times$ faster than the $2.0\text{ s}$ epoch.
  - Post-hoc diagnostic CRN-Sobol GSA ($N=2,048$, 1,000-resample bootstrap): $\sum S_1 = 0.624$, $\sum S_T = 1.804$, $\max\text{SE} = 0.0276 < 0.035$.

---

## Repository Structure

```text
├── src/cloud_edge_des/
│   ├── simulator.py                   # Request-level heapq DES plant (Azure 2019 + NASA 1995)
│   ├── controllers.py                 # Delay-Aligned Convex Economic RLS-MPC, CRN-ResPPO, Pi_guard, baselines
│   └── simpy_cross_engine.py          # Independent SimPy 4.1.2 PS + 2-stage microservice engine
├── scripts/
│   ├── prepare_real_traces.py         # Builds Azure 2019, NASA 1995, and ClarkNet 1995 processed traces
│   ├── verify_des.py                  # Exact Erlang-C, Pollaczek-Khinchine & 4-invariant DES audit
│   ├── run_des_benchmark.py           # 8-seed x 20-eval-seed equal-budget benchmark + 5 separated ablations
│   ├── run_simpy_cross_validation.py  # Independent SimPy 4.1.2 zero-shot + cold-start ratio sensitivity
│   ├── run_des_vv_audits.py           # CRN-Sobol GSA (N=2,048), 3-way CRN audit (N=200), CPU scalability
│   ├── run_step1_additions.py         # Safe 4D RLS-MPC additions, 10-update VRF bins & 38-DOI live audit
│   ├── generate_figures_des.py        # Generates all 6 publication vector PDFs (fonttype=42)
│   ├── build_submission_bundle.py     # Builds double-anonymized PDF, editable highlights .docx & syncs overleaf_simpat/
│   └── audit_manuscript.py            # Automated Elsevier SIMPAT LaTeX compliance auditor
├── data/                              # Processed public traces (.npz/.csv) & 8-seed checkpoints
├── results/                           # Verified JSON logs, review reports & vector PDF figures
├── manuscript/                        # Final SIMPAT cas-dc.cls LaTeX (paper_en_5.tex, 15p), anonymous copy, cover letter, highlights
└── overleaf_simpat/                   # Self-contained Elsevier Editorial Manager & Overleaf submission bundle
```

---

## Reproducing All Experiments

```bash
pip install numpy scipy pandas matplotlib simpy==4.1.2
python scripts/verify_des.py
python scripts/run_des_benchmark.py --resume
python scripts/run_simpy_cross_validation.py
python scripts/run_des_vv_audits.py
python scripts/run_step1_additions.py
python scripts/generate_figures_des.py
python scripts/build_submission_bundle.py
python scripts/audit_manuscript.py
```

## License & Citation

Released for academic reproducibility under the MIT License. See `manuscript/references.bib` and `overleaf_simpat/paper_en.tex` for full methodological and citation details.
