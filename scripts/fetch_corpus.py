"""Download a focused corpus of public RBI Master Directions and SEBI circulars.

Sources (official, public):
  - SEBI master circulars:  https://www.sebi.gov.in/sebiweb/home/HomeAction.do?doListing=yes&sid=1&ssid=6&smid=0
  - SEBI circulars:         https://www.sebi.gov.in/sebiweb/home/HomeAction.do?doListing=yes&sid=1&ssid=7&smid=0
  - RBI Master Directions:  https://www.rbi.org.in/Scripts/BS_ViewMasterDirections.aspx
    NOTE: rbidocs.rbi.org.in serves a JavaScript bot-check page to automated clients, so --rbi
    defaults to 0. Download RBI PDFs manually in a browser into data/raw/rbi/ instead; the
    ingestion pipeline indexes any PDF found under data/raw/.

Writes PDFs to data/raw/{rbi,sebi}/ and one JSON line per document to data/manifest.jsonl
(title, source, url, date, local path). Re-running skips files that already exist.

Usage:  uv run python scripts/fetch_corpus.py --master 18 --sebi 20
"""
from __future__ import annotations

import argparse
import hashlib
import html
import json
import re
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
MANIFEST = ROOT / "data" / "manifest.jsonl"
UA = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) finrag-corpus-fetcher"}
ALLOWED_HOSTS = ("rbi.org.in", "rbidocs.rbi.org.in", "www.rbi.org.in", "www.sebi.gov.in")
MAX_BYTES = 20 * 1024 * 1024

RBI_INDEX = "https://www.rbi.org.in/Scripts/BS_ViewMasterDirections.aspx"
SEBI_LISTING = "https://www.sebi.gov.in/sebiweb/home/HomeAction.do?doListing=yes&sid=1&ssid={ssid}&smid=0"

# Compliance themes that make for good, realistic questions.
RBI_TOPICS = [
    r"know your customer|\bkyc\b", r"digital lending", r"credit card|debit card", r"fraud",
    r"non-banking financial|\bnbfc", r"internal ombudsman", r"interest rate on (advances|deposits)",
    r"priority sector", r"information technology|cyber", r"outsourcing", r"prepaid payment",
    r"liberalised remittance|\blrs\b", r"microfinance", r"loans and advances", r"customer service",
    r"housing finance", r"gold", r"co-lending", r"payment aggregator", r"credit information",
]


def fetch(url: str) -> bytes:
    host = re.sub(r"^https?://([^/]+).*$", r"\1", url).lower()
    if not host.endswith(ALLOWED_HOSTS):
        raise ValueError(f"refusing non-allowlisted host: {host}")
    with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=60) as r:
        data = r.read(MAX_BYTES + 1)
    if len(data) > MAX_BYTES:
        raise ValueError("file too large")
    return data


def clean(s: str) -> str:
    return re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", " ", s))).replace("�", "-").strip()


def rbi_docs(limit: int) -> list[dict]:
    page = fetch(RBI_INDEX).decode("utf-8", "ignore")
    docs, seen = [], set()
    date = None
    for row in re.findall(r"<tr>(.*?)</tr>", page, re.S):
        d = re.search(r"<b>([A-Z][a-z]{2} \d{2}, \d{4})</b>", row)
        if d:
            date = d.group(1)
        m = re.search(r"id=(\d+)>\s*(.*?)</a>.*?(https?://rbidocs[^\"' >]+\.pdf)", row, re.S | re.I)
        if not m:
            continue
        title, url = clean(m.group(2)), m.group(3)
        if url in seen or not any(re.search(t, title, re.I) for t in RBI_TOPICS):
            continue
        seen.add(url)
        docs.append({"source": "RBI", "doc_type": "Master Direction", "title": title, "url": url,
                     "date": date, "page_url": f"https://www.rbi.org.in/Scripts/BS_ViewMasDirections.aspx?id={m.group(1)}"})
    # Prefer the newest directions (2025-2026 consolidated directions first).
    docs.sort(key=lambda x: time.strptime(x["date"], "%b %d, %Y") if x["date"] else time.gmtime(0), reverse=True)
    return docs[:limit]


def sebi_docs(limit: int, ssid: int, kind: str, doc_type: str) -> list[dict]:
    """Newest-first SEBI listing; keeps only the latest version of each title (older ones are superseded)."""
    page = fetch(SEBI_LISTING.format(ssid=ssid)).decode("utf-8", "ignore")
    links, titles = [], set()
    pat = rf"href=['\"](https://www\.sebi\.gov\.in/legal/{kind}/[^'\"]+\.html)['\"][^>]*>(.*?)</a>"
    for m in re.finditer(pat, page, re.S):
        title = clean(m.group(2))
        key = re.sub(r"\W+", " ", re.sub(r"\([^)]*\)", "", title.lower())).strip()
        if key in titles:
            continue
        titles.add(key)
        links.append((m.group(1), title))
    docs = []
    for url, title in links[:limit]:
        try:
            p = fetch(url).decode("utf-8", "ignore")
        except Exception as e:  # noqa: BLE001
            print("  skip", url, e)
            continue
        pdf = re.search(r"(https://www\.sebi\.gov\.in/sebi_data/attachdocs/[^'\"&]+\.pdf)", p)
        date = re.search(r"<h5>\s*([A-Z][a-z]{2} \d{2}, \d{4})", p)
        if pdf:
            docs.append({"source": "SEBI", "doc_type": doc_type, "title": title, "url": pdf.group(1),
                         "date": date.group(1) if date else None, "page_url": url})
        time.sleep(0.5)
    return docs


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--master", type=int, default=18, help="SEBI master circulars (latest version of each)")
    ap.add_argument("--sebi", type=int, default=20, help="most recent SEBI circulars")
    ap.add_argument("--rbi", type=int, default=0, help="RBI master directions (usually blocked by bot-check)")
    a = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    existing = {}
    if MANIFEST.exists():
        for line in MANIFEST.read_text(encoding="utf-8").splitlines():
            rec = json.loads(line)
            existing[rec["url"]] = rec

    targets = (sebi_docs(a.master, 6, "master-circulars", "Master Circular")
               + sebi_docs(a.sebi, 7, "circulars", "Circular")
               + (rbi_docs(a.rbi) if a.rbi else []))
    total = 0
    for d in targets:
        sub = RAW / d["source"].lower()
        sub.mkdir(parents=True, exist_ok=True)
        slug = re.sub(r"[^a-z0-9]+", "-", d["title"].lower())[:70].strip("-")
        path = sub / f"{slug}-{hashlib.md5(d['url'].encode()).hexdigest()[:6]}.pdf"
        if not path.exists():
            try:
                data = fetch(d["url"])
                if not data.startswith(b"%PDF"):
                    raise ValueError("not a PDF")
                path.write_bytes(data)
                time.sleep(0.5)
            except Exception as e:  # noqa: BLE001
                print("  FAILED", d["title"][:60], e)
                continue
        d["path"] = path.relative_to(ROOT).as_posix()
        d["bytes"] = path.stat().st_size
        total += d["bytes"]
        existing[d["url"]] = d
        print(f"  {d['source']:4s} {d['bytes']/1e6:6.2f} MB  {d['title'][:80]}")

    MANIFEST.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in existing.values()), encoding="utf-8")
    print(f"{len(existing)} documents in manifest, {total/1e6:.1f} MB this run")


if __name__ == "__main__":
    main()
