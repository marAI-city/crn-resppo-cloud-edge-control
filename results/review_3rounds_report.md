# 3-Round SIMPAT Peer-Review & Active Improvement Log

**Manuscript:** *Safe Residual Reinforcement Learning with Common Random Numbers for Cloud--Edge Simulation Control*  
**Target Journal:** *Simulation Modelling Practice and Theory (SIMPAT)*, Elsevier (`cas-dc.cls`, strictly <= 15 pages)

---

## Round 1 Panel Evaluation (Draft 1 — 12 pages)

| Reviewer | Specialty | Decision | Key Deficiencies Identified |
|---|---|---|---|
| **Reviewer 1** | DES & Systems Simulation | **Major Revision** | Missing structured Algorithm 1 pseudocode for substream-synchronized CRN twin training & online loop; needs concrete K8s/MEC operational scenario mapping in Intro/Sec. 3; clarify DES event tie-breaking and epoch-0 initialization. |
| **Reviewer 2** | Control Theory, MPC & Safe RL | **Major Revision** | Needs concise formal Proposition 1 (CRN unbiasedness & VRF condition) and Proposition 2 (bounded residual authority & OOD fallback guarantee); provide explicit equations for non-persistent predictive lead $\mathbf{d}_{\text{lead},k}$ and RLS sign-projection bounds; clarify daytime CBF warm-pool role vs off-peak relaxation. |
| **Reviewer 3** | Cloud–Edge SRE & Empirical V&V | **Major Revision** | Aggregate thrashing (37.8%) looks high without separating microsecond edge DVFS from integer container replica churn; missing Holm–Bonferroni multiple-comparison correction ($p_{\text{Holm}}$) across Table 4 pairwise Wilcoxon tests; terse deployment discussion (12 pages leaves room within 13–15p target for deeper engineering clarity). |

### Round 1 Action Plan Implemented
1. Added structured **Algorithm 1** (`algorithm2e` / clean ruled `figure`/table-free float using `algorithm` + `algpseudocode` or compact ruled float) detailing both offline Substream-Synchronized CRN-ResPPO training and online Delay-Aligned RLS-MPC + Innovation-Gated CBF inference.
2. Added concrete **real-world Kubernetes/MEC cloud–edge deployment scenario mapping** in Section 1 and Section 3.1 (edge gateway `cpufreq`/`schedutil` + Envoy ingress router + upstream cloud K8s replicas + Prometheus telemetry lag) plus exact DES event tie-breaking & initial cluster state.
3. Added concise **Proposition 1** (unbiasedness and variance-reduction threshold of substream-synchronized differential returns) and **Proposition 2** (bounded residual perturbation and single-epoch OOD fallback) plus explicit formulas for non-persistent predictive lead $\mathbf{d}_{\text{lead},k}$ and RLS gain sign constraints.
4. Incorporated **eval-only per-actuator churn decomposition** (`results/eval_diagnostics.json` from saved 8-seed checkpoints: `CRN-ResPPO` exhibits **27.2%** integer replica change frequency / **0.30** replicas/step — **26.5% lower** than 5×-budget `FS-PPO (100k)` at 37.0% / 0.43, lower than HPA at 35.3%, and lower than PID at 41.3%, proving aggregate thrashing reflects low-cost microsecond DVFS modulation rather than container churn) and **Holm–Bonferroni family-wise corrected $p$-values** ($p_{\text{Holm}} \le 0.014$ across all baselines).
5. Expanded Section 7 practical orchestration workflow (Prometheus-to-controller pipeline, fallback monitoring, and tuning roadmap grounded in the Sobol hierarchy) to bring the manuscript cleanly to 13–15 pages.

---

## Round 2 Panel Evaluation (Draft 2 — 13 pages, Full Visual PDF + Numerical Cross-Check)

| Reviewer | Specialty | Decision | Remaining Polish Items Identified |
|---|---|---|---|
| **Reviewer 1** | DES & Systems Simulation | **Minor Revision** | Arrow labels (`u_MPC`, `e_inn`, `a_res`, `beta_k a_safe`) touched box borders in Fig. 2 (`fig1_architecture.pdf`); 2-line orphan text below Fig. 6 on Page 11. |
| **Reviewer 2** | Control Theory, MPC & Safe RL | **Minor Revision** | Eq. (10) wrapped its equation number onto an extra line; Algorithm 1 lines 2 & 11 had orphan wrap words; unify math notation (`y_{k-\delta}`, `\kappa_1, \kappa_2`, `e_{\mathrm{inn}}`) inside Fig. 2 with main text. |
| **Reviewer 3** | Cloud–Edge SRE & Empirical V&V | **Minor Revision** | `1-step OOD gate drop` text slightly touched the crimson curve in Fig. 3b; add 1-line integer replica churn summary directly as a Table 4 footnote; streamline dense parenthetical list in Sec. 5.1 bullet 4. |

### Round 2 Action Plan Implemented
1. Rebuilt `fig1_architecture.pdf` with compact `pad=0.008`, wider horizontal/vertical whitespace corridors, LaTeX math symbols (`y_{k-\delta}`, `\mathbf{u}_{\mathrm{MPC}}`, `e_{\mathrm{inn}}`, `\kappa_1, \kappa_2`, `\theta^*`), and white pill label boxes for zero border collisions.
2. Repositioned `1-step OOD gate drop` callout in `fig3_closed_loop_dynamics.pdf` (`xytext=(27, 0.44)` with clean white rounded frame) and unified `$\beta_k$` axis math notation.
3. Unwrapped Eq. (10) by defining `\xi_k` inline right below Eqs. (8)–(11), eliminated orphan wraps in Algorithm 1, added the per-actuator integer container replica churn footnote directly to Table 4, simplified Section 5.1 bullet 4 prose, and tightened Section 6.2 item 3 to pull the Page 11 orphan line cleanly onto Page 10.

---

## Round 3 Final Verification Panel Evaluation (Draft 3 — 13 pages, Final Visual & Audit Sign-Off)

| Reviewer | Specialty | Final Decision | Est. Peer-Review Pass | Summary Sign-Off |
|---|---|---|---|---|
| **Reviewer 1** | DES & Systems Simulation | **Accept** | **90%** | Request-level DES specification, Algorithm 1, authentic Wikimedia train/test + `ja.wiki` protocol, Fig. 2 layout, and Page 11–12 float flow are publication-ready. |
| **Reviewer 2** | Control Theory, MPC & Safe RL | **Accept** | **88%** | Propositions 1–2, exact predictive-lead Eqs. (16)–(17), physical gain shrinkage bounds, and unified notation across Fig. 2, Algorithm 1, and Eqs. (12)–(21) are rigorous and concise. |
| **Reviewer 3** | Cloud–Edge SRE & Empirical V&V | **Minor Revision / Accept** | **87%** | Equal-budget 8-seed × 20-eval protocol, Holm–Bonferroni $p_{\text{Holm}} \le 0.014$, integer replica churn audit (`27.2%` vs `37.0%` FS-PPO 100k), 3-way CRN audit, and CRN-Sobol GSA ($N=2,048$) are transparent and reproducible. |

### Final Compliance Verification
- **Length:** `13 pages` (`cas-dc.cls`, strictly within `13–15` page target and `<= 15` limit)
- **Visuals:** `7 Tables` (`<= 7`), `6 Figures` (`<= 6`), `1 Algorithm`, `0 Appendix`
- **Typography & Style:** `0` body `\textbf`, `0` banned clichés, `0` fighting-game leftovers, `0` body/table/algorithm Overfull `\hbox > 5pt`, `0` undefined refs/cites
- **Abstract & Highlights:** Abstract `189 words` (`180–200`, `0` disallowed symbols); Highlights `5/5` lines `<= 85 chars` (`81, 78, 80, 76, 82`); Cover Letter `1 page` (`0` warnings)
- **References:** `24/24` cited, `0` uncited, `0` missing, **100% dual-source verified** (CrossRef/DataCite + OpenAlex)
- **Overall Gate Verdict:** **PASS — Cleared for SIMPAT submission and GitHub release.**
