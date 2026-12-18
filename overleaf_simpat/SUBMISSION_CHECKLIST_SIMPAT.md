# Elsevier SIMPAT Submission Checklist & Editorial Manager Upload Guide

**Target Journal:** *Simulation Modelling Practice and Theory (SIMPAT)*, Elsevier  
**Review Policy:** Double-anonymized peer review  
**Manuscript Title:** *Safe Residual Reinforcement Learning with Common Random Numbers for Cloud--Edge Simulation Control*  
**Submission Folder:** `overleaf_simpat/`

---

## 1. Editorial Manager File-by-File Upload Mapping

| EM Submission Item | File in `overleaf_simpat/` | Verification Status |
| :--- | :--- | :--- |
| **Cover Letter** | `cover_letter_simpat.pdf` (source: `cover_letter_simpat.tex`) | 1 page, addressed to Editor-in-Chief, updated to `paper_en_5` |
| **Title Page (with Author Details)** | `title_page_simpat.pdf` (source: `title_page_simpat.tex`) | 1 page, includes authors, affiliations, corresponding authors (`Sungpil Woo*`, `Ahyun Lee*`), CRediT, COI, 2026 Hanbat Funding, GitHub URL |
| **Manuscript (Double-Anonymized, for Review)** | `paper_en_anonymous.pdf` (LaTeX source: `paper_en_anonymous.tex` + `references.bib` + `cas-dc.cls` + `cas-common.sty` + `figures/fig1..fig6.pdf`) | 15 pages, 7 tables, 6 figures, 0 undefined refs, 0 author/institution/repo leaks |
| **Master Non-Anonymized Copy (Camera-Ready / Preprint)** | `paper_en.pdf` (source: `paper_en.tex`) | 15 pages, 7 tables, 6 figures, 38/38 verified DOIs, 0 body Overfull > 5pt |
| **Highlights (Editable Word File)** | `highlights_simpat.docx` (plain text backup: `highlights_simpat.txt`) | 5 bullets, strictly $\le 85$ chars each (`80, 79, 78, 76, 77` chars) |
| **Figures (Separate High-Res Vector PDFs)** | `figures/fig1_architecture.pdf` through `figures/fig6_scalability_and_sobol.pdf` | 6 vector PDFs (`pdf.fonttype=42`, clean typography, zero overlap) |
| **Declaration of Competing Interest** | Complete directly in Elsevier Editorial Manager interactive form (or attach signed COI form) | Matches manuscript declaration ("no known competing financial interests...") |

---

## 2. Pre-Submission Compliance Checks (All Passed)

- **Page & Visual Limits:** 15 pages (`cas-dc.cls`), 7 Tables ($\le 7$), 6 Figures ($\le 6$), 0 Appendix.
- **Abstract:** 199 words (target 180--200), zero disallowed symbols (`±, ≤, ×, /`).
- **References:** 38 references cited in order (`elsarticle-num`), 38/38 DOIs live-verified HTTP 200 OK.
- **Double-Anonymization:** Zero occurrences of author names, emails, affiliations, Hanbat National University, Daejeon, or GitHub handle in `paper_en_anonymous.tex` / `paper_en_anonymous.pdf`.
- **Funding Statement:** Includes the mandatory Elsevier non-involvement clause (*"The funder had no role in study design, data collection and analysis, decision to publish, or preparation of the manuscript."*).
- **Reproducibility Package:** Openly archived at `https://github.com/marAI-city/crn-resppo-cloud-edge-control` (withheld in anonymous review PDF; listed on Title Page and Cover Letter).

---

## 3. Elsevier Mandatory Portal Declarations (Copy-Paste Ready)

### A. Declaration of Generative AI and AI-Assisted Technologies in the Manuscript Preparation Process
*(Elsevier Editorial Manager asks a mandatory yes/no question during submission. If AI writing/coding assistance was used during drafting or code structuring, insert the following standard Elsevier statement before the References in the final camera-ready manuscript and in the portal box if required:)*

> During the preparation of this work, the authors used AI-assisted coding and language-editing tools to help structure simulation verification scripts and improve English readability and clarity. After using these tools, the authors reviewed, verified, and edited all simulation code, numerical results, statistical analyses, and manuscript text as needed and take full responsibility for the content of the published article.

*(Note: Review and adjust this wording to match the exact author team policy before clicking Submit in Editorial Manager.)*

### B. Suggested Reviewers (Optional in Editorial Manager)
Consider nominating 3--5 independent researchers without conflicts of interest from:
- Recent *Simulation Modelling Practice and Theory* authors working on cloud--edge DES orchestration, CloudSim 7G, and V&V (e.g., authors of cited SIMPAT 2024--2026 articles in `references.bib`).
- Control-theoretic / Economic MPC and discrete-event simulation V&V researchers outside Hanbat National University.

### C. Overleaf Compilation Notes
- Upload the contents of `overleaf_simpat/` directly into an Overleaf project (Compiler: **pdfLaTeX** or **XeLaTeX**, Main document: `paper_en_anonymous.tex` for anonymized submission PDF, or `paper_en.tex` for non-anonymized camera-ready PDF).
- All required Elsevier CAS class files (`cas-dc.cls`, `cas-common.sty`, `cas-sc.cls`, `cas-model2-names.bst`), `references.bib`, and `figures/` are bundled inside `overleaf_simpat/`.
