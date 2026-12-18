"""Build double-anonymized manuscript, editable highlights .docx, compile PDFs, and sync overleaf_simpat/."""
from __future__ import annotations

import html
import pathlib
import re
import shutil
import subprocess
import sys
import zipfile


ROOT = pathlib.Path(__file__).resolve().parents[1]
MS = ROOT / "manuscript"
OV = ROOT / "overleaf_simpat"
TECTONIC = pathlib.Path(r"C:\AgentWork\tools\tectonic\tectonic.exe")


def build_anonymous() -> None:
    tex = (MS / "paper_en_5.tex").read_text(encoding="utf-8")
    tex = tex.replace(
        "Authors: Sooyoung Jang, Sungpil Woo*, Ahyun Lee* (Hanbat National University)",
        "Double-Anonymized Submission Version (Author details provided separately on Title Page)",
    )
    tex = tex.replace(r"\shortauthors{S. Jang et al.}", r"\shortauthors{Anonymous authors}")
    tex = re.sub(
        r"\\author\[1\]\{Sooyoung Jang\}.*?\\cortext\[1\]\{Corresponding authors\.\}",
        lambda _m: (
            "\\author[1]{Anonymous Authors}\n"
            "\\affiliation[1]{organization={Anonymized for Double-Anonymized Peer Review}}"
        ),
        tex,
        flags=re.S,
    )
    tex = tex.replace("\\printcredits\n\n", "")
    tex = tex.replace(
        "This research was supported by the research fund of Hanbat National University in 2026.",
        "This research was supported by an institutional research grant in 2026 "
        "(details withheld for double-anonymized peer review).",
    )
    tex = tex.replace(
        r"\url{https://github.com/marAI-city/crn-resppo-cloud-edge-control}",
        "an anonymized replication repository (URL withheld for double-anonymized peer review; "
        "complete source code, trace-processing pipelines, and checkpoints will be publicly released upon acceptance)",
    )
    out = MS / "paper_en_5_anonymous.tex"
    out.write_text(tex, encoding="utf-8")

    # Strict double-anonymization leak check
    forbidden = [
        "Sooyoung", "Jang", "Sungpil", "Woo", "Ahyun",
        "Hanbat", "Daejeon", "hanbat.ac.kr", "marAI-city",
        "syjang", "woosungpil", "ahyun",
    ]
    leaks = [tok for tok in forbidden if re.search(r"\b" + re.escape(tok) + r"\b", tex, re.I)]
    if leaks:
        raise RuntimeError(f"Anonymization leaks found in {out}: {leaks}")
    print(f"[OK] Built {out.name} with 0 anonymization leaks.")


def build_highlights_docx() -> None:
    hl_lines = [
        re.sub(r"^-\s*", "", ln.strip())
        for ln in (MS / "highlights_simpat.txt").read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    assert len(hl_lines) == 5, f"Expected 5 highlights, got {len(hl_lines)}"
    for i, h in enumerate(hl_lines, 1):
        assert len(h) <= 85, f"Highlight {i} exceeds 85 chars ({len(h)}): {h}"

    paras = [
        '<w:p><w:pPr><w:spacing w:after="160"/></w:pPr>'
        '<w:r><w:rPr><w:b/><w:sz w:val="28"/></w:rPr>'
        '<w:t>Highlights</w:t></w:r></w:p>'
    ]
    for h in hl_lines:
        esc = html.escape(h)
        paras.append(
            '<w:p><w:pPr><w:ind w:left="360" w:hanging="240"/><w:spacing w:after="100"/></w:pPr>'
            '<w:r><w:rPr><w:sz w:val="22"/></w:rPr>'
            f'<w:t xml:space="preserve">&#8226;  {esc}</w:t></w:r></w:p>'
        )

    doc_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
        "<w:body>" + "".join(paras) + "<w:sectPr/></w:body></w:document>"
    )
    ct_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
        '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
        '<Default Extension="xml" ContentType="application/xml"/>'
        '<Override PartName="/word/document.xml" '
        'ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"/>'
        "</Types>"
    )
    rels_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        '<Relationship Id="rId1" '
        'Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" '
        'Target="word/document.xml"/>'
        "</Relationships>"
    )
    for target in [MS / "highlights_simpat.docx", OV / "highlights_simpat.docx"]:
        with zipfile.ZipFile(target, "w", zipfile.ZIP_DEFLATED) as zf:
            zf.writestr("[Content_Types].xml", ct_xml)
            zf.writestr("_rels/.rels", rels_xml)
            zf.writestr("word/document.xml", doc_xml)
    print(f"[OK] Built editable highlights_simpat.docx ({[len(h) for h in hl_lines]} chars).")


def compile_tex(filename: str) -> int:
    cmd = [str(TECTONIC), "-X", "compile", filename, "--keep-logs", "--keep-intermediates"]
    res = subprocess.run(cmd, cwd=MS, capture_output=True, text=True)
    if res.returncode != 0:
        print(res.stdout)
        print(res.stderr)
        raise RuntimeError(f"Tectonic failed on {filename}")
    log_path = MS / (pathlib.Path(filename).stem + ".log")
    log_txt = log_path.read_text(encoding="utf-8", errors="ignore")
    m = re.findall(r"Output written on .*?\((\d+) pages?", log_txt)
    pages = int(m[-1]) if m else -1
    undef = re.findall(r"Warning: (?:Reference|Citation).*?undefined", log_txt)
    print(f"[OK] Compiled {filename} -> {pages} page(s), undefined={len(undef)}")
    assert len(undef) == 0, f"Undefined refs in {filename}: {undef}"
    return pages


def sync_overleaf() -> None:
    OV.mkdir(parents=True, exist_ok=True)
    (OV / "figures").mkdir(parents=True, exist_ok=True)

    pairs = [
        (MS / "paper_en_5.tex", OV / "paper_en.tex"),
        (MS / "paper_en_5.pdf", OV / "paper_en.pdf"),
        (MS / "paper_en_5_anonymous.tex", OV / "paper_en_anonymous.tex"),
        (MS / "paper_en_5_anonymous.pdf", OV / "paper_en_anonymous.pdf"),
        (MS / "title_page_simpat.tex", OV / "title_page_simpat.tex"),
        (MS / "title_page_simpat.pdf", OV / "title_page_simpat.pdf"),
        (MS / "cover_letter_simpat.tex", OV / "cover_letter_simpat.tex"),
        (MS / "cover_letter_simpat.pdf", OV / "cover_letter_simpat.pdf"),
        (MS / "highlights_simpat.txt", OV / "highlights_simpat.txt"),
        (MS / "highlights_simpat.docx", OV / "highlights_simpat.docx"),
        (MS / "references.bib", OV / "references.bib"),
    ]
    for src, dst in pairs:
        shutil.copy2(src, dst)
    for fig in (MS / "figures").glob("*.pdf"):
        shutil.copy2(fig, OV / "figures" / fig.name)
    print(f"[OK] Synced {len(pairs)} submission files + {len(list((OV / 'figures').glob('*.pdf')))} figures into overleaf_simpat/.")


if __name__ == "__main__":
    build_anonymous()
    build_highlights_docx()
    p_anon = compile_tex("paper_en_5_anonymous.tex")
    p_cl = compile_tex("cover_letter_simpat.tex")
    p_tp = compile_tex("title_page_simpat.tex")
    assert p_anon <= 15, f"Anonymous PDF exceeded 15 pages: {p_anon}"
    assert p_cl == 1, f"Cover letter should be 1 page, got {p_cl}"
    assert p_tp == 1, f"Title page should be 1 page, got {p_tp}"
    sync_overleaf()
