# Two-Round Three-Reviewer Evaluation & Improvement Report (`paper_en_4.tex`)

- **Target Venue:** Elsevier *Simulation Modelling Practice and Theory (SIMPAT)*
- **Manuscript:** *Safe Residual Reinforcement Learning with Common Random Numbers for Cloud--Edge Simulation Control* (`paper_en_4.tex` / `paper_en.tex`, `cas-dc.cls`)
- **Date:** 2026-12-18

---

## Round 1 Evaluation (3 Independent Reviewers + Full 15-Page Visual PDF Audit)

| Reviewer | Domain Expertise | Round 1 Verdict | Key Actionable Critiques |
|---|---|---|---|
| **Reviewer 1** | Control Theory & Economic MPC | **Minor Revision** | (R1-1) Explicitly note the continuous linear relaxation $0.14(6+4u_{k,1})$ inside Eq. (17) prior to integer replica rounding; (R1-2) add PPO epochs (`4`/`6`) and initial $\log\sigma=-1.10$ to Table 2 footnote; (R1-3) prevent Proposition 2 from splitting across Pages 6--7 around Algorithm 1. |
| **Reviewer 2** | DES Methodology, V&V & Cross-Engine Validation | **Minor Revision** | (R2-1) Shift the NASA 10s inset in Fig. 1a rightward so the Azure Day 9 $5.60\times$ spike is unobstructed; (R2-2) eliminate the 2-line reference orphan on Page 15; (R2-3) report warmup discard (100 epochs) and analytical vs. simulated $W$ ranges in Section 3.2. |
| **Reviewer 3** | Statistical Rigor & Systems Evaluation | **Minor Revision** | (R3-1) Report ClarkNet C1 (`96.4%`) and C2 (`90.3%` vs. `88.4%` Safe Econ. MPC / `80.4%` FS-PPO 100k) SLA values explicitly in Section 5.4; (R3-2) add "bold denotes column best" to Table 3 caption; (R3-3) replace "Four empirical findings" with neutral transitional prose. |

### Round 1 Revisions Applied
- Shifted Fig. 1a inset to `[0.65, 0.34, 0.32, 0.28]` and regenerated all 6 vector PDFs (`fonttype=42`).
- Repositioned Algorithm 1 cleanly so Proposition 2 renders intact on Page 7.
- Added exact continuous-relaxation clarification, Table 2 PPO epoch/$\log\sigma$ details, Section 3.2 analytical vs. DES response-time ranges, Section 5.4 ClarkNet C1/C2 SLA figures, Table 3 column-best note, and tightened `\bibsep` so Page 15 holds balanced citations `[32]–[38]`.

---

## Round 2 Evaluation (3 Independent Reviewers + Full Re-Rendered Visual PDF Audit)

| Reviewer | Domain Expertise | Round 2 Verdict | Remaining Micro-Polishes |
|---|---|---|---|
| **Reviewer 1** | Control Theory & Economic MPC | **Accept** | (R1-R2) Clarify in Section 6.1 that the generic scalability kernel (`1.629 -> 1.694 ms` for `m=4..32`) isolates linear PGD-QP scaling without the production cubic-power gradient / guardrail wrapper (`1.987 ms`). |
| **Reviewer 2** | DES Methodology, V&V & Cross-Engine Validation | **Accept** | (R2-R2) Fix Table 5 column-best bolding on S2 Flash (`-239.1`), S4 Lag-1 (`-266.7`), and SLA tie (`95.2%`), and add "(bold denotes column best)" to Table 5 caption. |
| **Reviewer 3** | Statistical Rigor & Systems Evaluation | **Accept** | None — dual-unit statistics (`p_Holm`, `d_z`, `p_MWU`, `p_BF`), transparent CRN break-even and Glasserman--Yao monotonicity discussion, and zero-shot SimPy cross-validation fully meet SIMPAT standards. |

### Round 2 Revisions Applied & Final Compliance Verification
- Applied both micro-polishes (`R1-R2`, `R2-R2`), recompiled `paper_en_4.pdf` and `cover_letter_simpat.pdf`, and confirmed 100% compliance:
  - **Pages:** `15` pages (`cas-dc.cls`, strictly `<= 15`), Cover Letter `1` page.
  - **Visuals:** `7` Tables (`<= 7`), `6` Figures (`<= 6`), `0` Appendices.
  - **Abstract:** `189` words (`180–200`), `0` disallowed symbols.
  - **Highlights:** `5` items, all `<= 85` chars (`80, 79, 82, 84, 77`).
  - **Formatting:** `0` body `\textbf`, `0` banned clichés, `0` fighting-game leaks, `0` body Overfull `> 5pt`, `0` undefined references/citations.
  - **References:** `38 / 38` cited and dual-source verified (CrossRef/DataCite + OpenAlex).
  - **Final Panel Consensus:** **3 / 3 Accept** (all reviewers exceeded the Minor Revision threshold).
