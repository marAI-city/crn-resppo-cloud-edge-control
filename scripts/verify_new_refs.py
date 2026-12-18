"""Dual-source verification (CrossRef + OpenAlex) of 14 new candidate references
to expand references.bib from 24 -> 38 strictly verified real publications.
"""

import json
import pathlib
import urllib.request
import urllib.parse

CANDIDATES = [
    ("peng2027identifying", "10.1016/j.simpat.2026.103362"),
    ("shahrad2020serverless", "10.48550/arXiv.2003.03423"),
    ("arlitt1997internet", "10.1109/90.649565"),
    ("harcholbalter2013performance", "10.1017/CBO9781139226424"),
    ("rawlings2012economic", "10.1109/CDC.2012.6425822"),
    ("ellis2014tutorial", "10.1016/j.jprocont.2014.03.010"),
    ("qu2018autoscaling", "10.1145/3148149"),
    ("brunke2022safe", "10.1146/annurev-control-042920-020211"),
    ("hollmann2014family", "10.1016/j.simpat.2014.07.003"),
    ("foures2016specification", "10.1016/j.simpat.2016.03.002"),
    ("fachada2017model", "10.1016/j.simpat.2016.12.013"),
    ("durst2022novel", "10.1016/j.simpat.2022.102515"),
    ("xie2025modular", "10.1016/j.simpat.2025.103136"),
    ("olsen2019increasing", "10.1109/TR.2018.2850315"),
]


def fetch_json(url: str) -> dict | None:
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "SIMPAT-RefVerify/1.0 (mailto:ahyun@hanbat.ac.kr)"})
        with urllib.request.urlopen(req, timeout=15) as r:
            return json.loads(r.read().decode("utf-8"))
    except Exception:
        return None


def main():
    results = []
    for key, doi in CANDIDATES:
        cr = fetch_json(f"https://api.crossref.org/works/{urllib.parse.quote(doi)}")
        dc = None if cr else fetch_json(f"https://api.datacite.org/dois/{urllib.parse.quote(doi)}")
        oa = fetch_json(f"https://api.openalex.org/works/https://doi.org/{urllib.parse.quote(doi)}")

        cr_ok = cr is not None and "message" in cr
        dc_ok = dc is not None and "data" in dc
        oa_ok = oa is not None and "id" in oa

        title = ""
        year = ""
        venue = ""
        vol = ""
        issue = ""
        page = ""
        authors = []
        if cr_ok:
            m = cr["message"]
            title = (m.get("title") or [""])[0]
            dp = (m.get("published-print") or m.get("published-online") or m.get("issued") or {}).get("date-parts", [[""]])
            year = str(dp[0][0])
            venue = (m.get("container-title") or [""])[0]
            vol = str(m.get("volume", ""))
            issue = str(m.get("issue", ""))
            page = str(m.get("page", "") or m.get("article-number", ""))
            for a in m.get("author", []):
                authors.append(f"{a.get('family', '')}, {a.get('given', '')}")
        elif dc_ok:
            attr = dc["data"]["attributes"]
            title = (attr.get("titles") or [{}])[0].get("title", "")
            year = str(attr.get("publicationYear", ""))
            venue = str(attr.get("publisher", ""))
            for a in attr.get("creators", []):
                authors.append(a.get("name", ""))

        status = "VERIFIED" if ((cr_ok or dc_ok) and oa_ok) else f"PARTIAL(cr={cr_ok},dc={dc_ok},oa={oa_ok})"
        print(f"{status:10s} | {key:28s} | {year} | {venue[:32]:32s} | v={vol}({issue}) p={page} | {title[:55]}")
        results.append({
            "key": key, "doi": doi, "status": status, "title": title, "year": year,
            "venue": venue, "volume": vol, "issue": issue, "page": page, "authors": authors,
        })

    out = pathlib.Path(__file__).resolve().parents[1] / "results" / "new_refs_verification.json"
    out.write_text(json.dumps(results, indent=2), encoding="utf-8")
    n_ok = sum(1 for r in results if r["status"] == "VERIFIED")
    print(f"\nVerified {n_ok}/{len(results)} new candidate references across CrossRef/DataCite + OpenAlex!")


if __name__ == "__main__":
    main()
