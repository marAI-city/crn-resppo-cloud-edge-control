import pathlib
import re
import sys


def audit():
    root = pathlib.Path(__file__).resolve().parents[1]
    ms = root / "manuscript"
    tex = (ms / "paper_en.tex").read_text(encoding="utf-8")
    log = (ms / "paper_en.log").read_text(encoding="utf-8", errors="ignore")
    bib = (ms / "references.bib").read_text(encoding="utf-8")

    # Exact PDF page counts from Tectonic log
    m_p = re.findall(r"Output written on .*?\((\d+) pages?", log)
    pdf_pages = int(m_p[-1]) if m_p else -1
    cl_log = ms / "cover_letter_simpat.log"
    if cl_log.exists():
        m_cl = re.findall(r"Output written on .*?\((\d+) pages?", cl_log.read_text(encoding="utf-8", errors="ignore"))
        cl_pages = int(m_cl[-1]) if m_cl else -1
    else:
        cl_pages = 0

    # Abstract
    m_abs = re.search(r"\\begin\{abstract\}(.*?)\\end\{abstract\}", tex, re.S)
    abs_txt = m_abs.group(1).strip() if m_abs else ""
    abs_words = len(abs_txt.split())
    bad_syms = [s for s in ["±", "≤", "×", "/", "\\pm", "\\le", "\\times"] if s in abs_txt]

    # Overfull > 5pt
    overfulls = []
    for m in re.finditer(r"Overfull \\hbox \(([0-9.]+)pt too wide\).*?(?:lines? (\d+(?:--\d+)?))?", log):
        pt = float(m.group(1))
        if pt > 5.0:
            overfulls.append((pt, m.group(2)))

    # Body textbf (outside table/algorithm/caption/backmatter)
    clean_tex = re.sub(r"\\begin\{table\*?\}.*?\\end\{table\*?\}", "", tex, flags=re.S)
    clean_tex = re.sub(r"\\begin\{algorithm\*?\}.*?\\end\{algorithm\*?\}", "", clean_tex, flags=re.S)
    body = clean_tex.split("\\section{Introduction}")[1].split("\\printcredits")[0]
    body_textbf = re.findall(r"\\textbf\{[^}]*\}", body)

    # Banned cliches
    banned = [
        "decisive",
        "overwhelmingly",
        "crisp",
        "honest trade-off",
        "100% reproducible",
        "rigorously verified",
        "Four core findings emerge",
        "Four core empirical patterns emerge",
    ]
    cliches = [b for b in banned if re.search(re.escape(b), tex, re.I)]

    # Fighting-game leakage check
    game_terms = ["FightingICE", "fighting game", "Game Refinement", "guard-break", "UCB1", "archetype"]
    game_leaks = [g for g in game_terms if re.search(re.escape(g), tex, re.I)]

    # Tables, Figures, Appendix
    n_tables = len(re.findall(r"\\begin\{table\*?\}", tex))
    n_figs = len(re.findall(r"\\begin\{figure\*?\}", tex))
    has_app = "\\appendix" in tex

    # Bib check
    bib_keys = set(re.findall(r"@\w+\{([^,]+),", bib))
    cited_keys = set()
    for grp in re.findall(r"\\cite\w*\{([^}]+)\}", tex):
        for k in grp.split(","):
            cited_keys.add(k.strip())

    # Undefined refs/cites
    undef = re.findall(r"Warning: (?:Reference|Citation).*?undefined", log)

    # Funding exact check
    fund_ok = (
        "This research was supported by the research fund of Hanbat National University in 2026. "
        "The funder had no role in study design, data collection and analysis, decision to publish, "
        "or preparation of the manuscript."
    ) in tex

    # Highlights check
    hl_path = ms / "highlights_simpat.txt"
    hl_lines = [ln.strip() for ln in hl_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    hl_clean = [re.sub(r"^-\s*", "", ln) for ln in hl_lines]
    hl_all_ok = len(hl_clean) == 5 and all(len(h) <= 85 for h in hl_clean)

    print("=== MANUSCRIPT COMPLIANCE AUDIT ===")
    print(f"paper_en.pdf pages      : {pdf_pages} (target 13-15, hard <=15)")
    print(f"cover_letter_simpat.pdf : {cl_pages} page(s)")
    print(f"Abstract words          : {abs_words} (target 180-200) | bad_syms={bad_syms}")
    print(f"Tables / Figures        : {n_tables} (<=7) / {n_figs} (<=6) | Appendix={has_app}")
    print(f"Body \\textbf count      : {len(body_textbf)} {body_textbf}")
    print(f"Banned cliches          : {cliches}")
    print(f"Fighting-game leaks     : {game_leaks}")
    print(f"Overfull > 5pt          : {len(overfulls)} {overfulls}")
    print(f"Undefined refs/cites    : {len(undef)} {undef}")
    print(f"Bib keys / Cited        : {len(bib_keys)} / {len(cited_keys)} | Uncited={bib_keys - cited_keys} | Missing={cited_keys - bib_keys}")
    print(f"Funding exact sentence  : {fund_ok}")
    print(f"Highlights (5x <=85)    : {hl_all_ok}")
    for i, h in enumerate(hl_clean, 1):
        print(f"  H{i} ({len(h):2d}/85): {h}")


if __name__ == "__main__":
    audit()
