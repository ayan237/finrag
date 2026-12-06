"""PDF -> clean per-page text + markdown tables.

- Native text via PyMuPDF, read in block order.
- Tables detected with PyMuPDF's table finder and emitted as markdown (text inside tables is
  removed from the running text so it is not indexed twice).
- Pages with (almost) no extractable text are OCR'd with Tesseract.
- Running headers/footers (lines repeated on many pages, page numbers) are stripped.
"""
from __future__ import annotations

import collections
import hashlib
import io
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path

import pymupdf as fitz

HEADING_MARK = "## "   # prefix put on bold lines; the chunker uses it to track sections


def _body_font_size(page) -> float | None:
    sizes: collections.Counter[float] = collections.Counter()
    for b in page.get_text("dict")["blocks"]:
        for ln in b.get("lines", []):
            for s in ln["spans"]:
                sizes[round(s["size"], 1)] += len(s["text"].strip())
    return sizes.most_common(1)[0][0] if sizes else None


PAGE_NUM_RE = re.compile(r"^\s*(page\s*)?\d+\s*(of\s*\d+)?\s*$", re.I)


@dataclass
class Page:
    number: int                 # 1-based
    text: str
    tables: list[str] = field(default_factory=list)
    ocr: bool = False


@dataclass
class ParsedDoc:
    doc_id: str
    path: str
    sha1: str
    pages: list[Page]

    def to_dict(self) -> dict:
        return asdict(self)


def file_sha1(path: Path) -> str:
    return hashlib.sha1(path.read_bytes()).hexdigest()


def _in_any(rect: fitz.Rect, boxes: list[fitz.Rect]) -> bool:
    return any(rect.intersects(b) and (rect & b).get_area() > 0.5 * rect.get_area() for b in boxes)


def _table_md(tab) -> str | None:
    try:
        rows = tab.extract()
    except Exception:  # noqa: BLE001
        return None
    rows = [[re.sub(r"\s+", " ", c or "").strip() for c in r] for r in rows if r and any(c for c in r)]
    if len(rows) < 2 or max(len(r) for r in rows) < 2:
        return None
    width = max(len(r) for r in rows)
    rows = [r + [""] * (width - len(r)) for r in rows]
    keep = [j for j in range(width) if any(r[j] for r in rows)]  # drop empty columns
    rows = [[r[j].replace("|", "/") for j in keep] for r in rows]
    width = len(keep)
    if width < 2:
        return None
    out = ["| " + " | ".join(rows[0]) + " |", "|" + "---|" * width]
    out += ["| " + " | ".join(r) + " |" for r in rows[1:]]
    return "\n".join(out)


def _ocr(page: fitz.Page) -> str:
    try:
        import pytesseract
        from PIL import Image
    except ImportError:
        return ""
    pix = page.get_pixmap(dpi=200)
    img = Image.open(io.BytesIO(pix.tobytes("png")))
    try:
        return pytesseract.image_to_string(img, lang="eng")
    except Exception:  # noqa: BLE001  (tesseract not installed / not on PATH)
        return ""


def parse_pdf(path: Path, doc_id: str) -> ParsedDoc:
    doc = fitz.open(path)
    pages: list[Page] = []
    for i, page in enumerate(doc):
        tables_md, boxes = [], []
        try:
            # find_tables() costs ~2 s/page; tables in these PDFs are ruled, so only run it on pages
            # that have enough line/rect drawings (get_drawings is ~0.01 s/page).
            ruled = sum(1 for d in page.get_drawings() for it in d["items"] if it[0] in ("l", "re"))
            for tab in (page.find_tables().tables if ruled >= 6 else []):
                md = _table_md(tab)
                if md:
                    tables_md.append(md)
                    boxes.append(fitz.Rect(tab.bbox))
        except Exception:  # noqa: BLE001
            pass
        lines = []
        body_size = _body_font_size(page)
        for b in page.get_text("dict", sort=True)["blocks"]:
            if b.get("type") != 0:  # image block
                continue
            if boxes and _in_any(fitz.Rect(b["bbox"]), boxes):
                continue
            for ln in b["lines"]:
                spans = [s for s in ln["spans"] if s["text"].strip()]
                if not spans:
                    continue
                t = "".join(s["text"] for s in ln["spans"]).strip()
                # footnotes are set in a smaller font than body text
                if body_size and max(s["size"] for s in spans) < body_size - 1.2:
                    continue
                bold = all((s["flags"] & 16) or "bold" in s["font"].lower() for s in spans)
                if bold and 2 < len(t) < 120 and not t.endswith((",", ";")):
                    t = HEADING_MARK + t
                lines.append(t)
        text = "\n".join(lines)
        ocr = False
        if len(text.strip()) < 40 and not tables_md:
            text, ocr = _ocr(page), True
        pages.append(Page(number=i + 1, text=text, tables=tables_md, ocr=ocr))
    _strip_running_lines(pages)
    return ParsedDoc(doc_id=doc_id, path=str(path), sha1=file_sha1(path), pages=pages)


def _norm(line: str) -> str:
    return re.sub(r"\d+", "#", line.strip().lower())


def _strip_running_lines(pages: list[Page]) -> None:
    """Remove lines that appear at the top/bottom of many pages (headers, footers, page numbers)."""
    if len(pages) < 4:
        return
    counts: collections.Counter[str] = collections.Counter()
    for p in pages:
        ls = [l for l in p.text.splitlines() if l.strip()]
        for l in set(ls[:3] + ls[-3:]):
            counts[_norm(l)] += 1
    threshold = max(3, int(0.4 * len(pages)))
    running = {k for k, v in counts.items() if v >= threshold and len(k) < 150}
    for p in pages:
        kept = []
        for l in p.text.splitlines():
            if PAGE_NUM_RE.match(l) or _norm(l) in running:
                continue
            kept.append(l)
        p.text = "\n".join(kept)
