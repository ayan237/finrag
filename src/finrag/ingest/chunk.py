"""Structure-aware chunking.

Regulatory documents are organised as Chapter > numbered paragraph > sub-paragraph. We:
  1. split page text into paragraphs, tracking the page each starts on,
  2. detect headings (CHAPTER / Part / Annexure / numbered titles) and keep a heading path,
  3. pack paragraphs into ~chunk_tokens windows that never cross a top-level heading,
     with a small paragraph overlap,
  4. emit every table as its own chunk (split by rows, header repeated, if very large).

Each chunk stores a `context` header (document title + heading path) that is prepended to the
text at embedding time ("contextual chunk headers"), which helps retrieval for short chunks.
"""
from __future__ import annotations

import hashlib
import re
from dataclasses import asdict, dataclass

import tiktoken

from .parse import HEADING_MARK, ParsedDoc

_enc = tiktoken.get_encoding("cl100k_base")


def ntok(s: str) -> int:
    return len(_enc.encode(s, disallowed_special=()))


TOP_HEADING = re.compile(r"^\s*(chapter|part|annex(ure)?|appendix|schedule|section)\s*[-–:]?\s*[\dIVXLA-Z]+\b", re.I)


@dataclass
class Chunk:
    chunk_id: str
    doc_id: str
    title: str
    source: str
    doc_type: str
    date: str | None
    url: str | None
    page_start: int
    page_end: int
    section: str
    kind: str          # "text" | "table"
    text: str

    @property
    def context(self) -> str:
        return f"{self.source} {self.doc_type}: {self.title}" + (f" > {self.section}" if self.section else "")

    def embed_text(self) -> str:
        return f"{self.context}\n\n{self.text}"

    def to_payload(self) -> dict:
        d = asdict(self)
        d["context"] = self.context
        return d


CLAUSE_START = re.compile(r"^(\d{1,2}(\.\d{1,2}){0,3}\.?|\([a-z0-9ivx]{1,5}\)|[a-z]\)|[ivx]{1,4}\.)\s")


def _is_top(h: str) -> bool:
    """Chapter-level heading: 'CHAPTER IV', 'Part A', 'Annexure 2', 'I. GUIDELINES ...' or ALL CAPS."""
    return bool(TOP_HEADING.match(h) or re.match(r"^[IVXL]{1,5}\.\s", h)
                or (h.isupper() and len(h) >= 6))


def _paragraphs(doc: ParsedDoc):
    """Yield ((start_page, end_page), text, is_heading). PDF lines are re-joined; bold lines (marked '## '
    by the parser) become headings; a new paragraph starts at a numbered clause, or at a sentence end
    once the paragraph is already long."""
    buf: list[str] = []
    head: list[str] = []
    start_page = end_page = head_page = 1
    for p in doc.pages:
        for line in p.text.splitlines():
            s = line.strip()
            if not s:
                continue
            if s.startswith(HEADING_MARK.strip()):
                if buf:
                    yield (start_page, end_page), _join(buf), False
                    buf = []
                h = s[len(HEADING_MARK.strip()):].strip()
                if head and (CLAUSE_START.match(h) or _is_top(h)):  # a new heading, not a continuation
                    yield (head_page, head_page), _join(head), True
                    head = []
                if not head:
                    head_page = p.number
                head.append(h)
                continue
            if head:
                yield (head_page, head_page), _join(head), True
                head = []
            boundary = CLAUSE_START.match(s) or (
                buf and buf[-1].endswith((".", ":")) and ntok(" ".join(buf)) > 150)
            if buf and boundary:
                yield (start_page, end_page), _join(buf), False
                buf = []
            if not buf:
                start_page = p.number
            end_page = p.number  # paragraphs often continue across a page break
            buf.append(s)
    if head:
        yield (head_page, head_page), _join(head), True
    if buf:
        yield (start_page, end_page), _join(buf), False


def _join(lines: list[str]) -> str:
    out = lines[0]
    for l in lines[1:]:
        out = out[:-1] + l if out.endswith("-") and l[:1].islower() else f"{out} {l}"
    return out


def _cid(doc_id: str, kind: str, i: int, text: str) -> str:
    return hashlib.md5(f"{doc_id}|{kind}|{i}|{text[:200]}".encode()).hexdigest()


def chunk_doc(doc: ParsedDoc, meta: dict, chunk_tokens: int = 450, overlap_tokens: int = 60) -> list[Chunk]:
    base = dict(doc_id=doc.doc_id, title=meta.get("title", doc.doc_id), source=meta.get("source", ""),
                doc_type=meta.get("doc_type", ""), date=meta.get("date"), url=meta.get("url"))
    chunks: list[Chunk] = []
    top, sub = "", ""
    cur: list[tuple[int, str]] = []

    def flush(keep_overlap: bool) -> None:
        nonlocal cur
        if not cur:
            return
        text = "\n".join(t for _, t in cur).strip()
        if ntok(text) >= 15:
            section = " > ".join(x for x in (top, sub) if x)
            chunks.append(Chunk(chunk_id=_cid(doc.doc_id, "text", len(chunks), text), page_start=cur[0][0][0],
                                page_end=max(pg[1] for pg, _ in cur), section=section, kind="text", text=text, **base))
        if keep_overlap:
            tail, n = [], 0
            for item in reversed(cur):
                n += ntok(item[1])
                if n > overlap_tokens:
                    break
                tail.insert(0, item)
            cur = tail
        else:
            cur = []

    page_section: dict[int, str] = {}  # page -> last section heading seen on it, used to label tables
    for page_no, para, is_heading in _paragraphs(doc):
        if is_heading:
            para = re.sub(r"(?<=[a-zA-Z)])\d{1,3}(?=[:\s]|$)", "", para)  # footnote markers
            flush(keep_overlap=False)
            if _is_top(para):
                top, sub = para[:120], ""
            else:
                sub = para[:120]
            page_section[page_no[1]] = " > ".join(x for x in (top, sub) if x)
            cur.append((page_no, para))  # keep the heading text in the chunk too
            continue
        cur_tokens = sum(ntok(t) for _, t in cur)
        p_tokens = ntok(para)
        if cur and cur_tokens + p_tokens > chunk_tokens:
            flush(keep_overlap=True)
        if p_tokens > chunk_tokens * 1.5:  # very long paragraph: split on sentences
            sents = re.split(r"(?<=[.;])\s+", para)
            piece = ""
            for s in sents:
                if piece and ntok(piece) + ntok(s) > chunk_tokens:
                    cur.append((page_no, piece))
                    flush(keep_overlap=False)
                    piece = ""
                piece = f"{piece} {s}".strip()
            if piece:
                cur.append((page_no, piece))
            continue
        cur.append((page_no, para))
    flush(keep_overlap=False)

    # Tables. A bare table ("| Up to 150 clients | Rs 1 lakh |") doesn't say what it is about, so each
    # table chunk gets the section it sits under and the sentence that introduces it (usually ends in
    # "as under:"). Found by evals: "deposit for an IA with >1,000 clients" missed the deposit table.
    last_section = ""
    for p in doc.pages:
        for n in range(p.number, 0, -1):
            if n in page_section:
                last_section = page_section[n]
                break
        flat = re.sub(r"\s+", " ", p.text.replace(HEADING_MARK, ""))
        intros = re.findall(r"([^.:;]{15,300}:)(?=\s|$)", flat)
        lead = intros[-1].strip() if intros else ""
        for t_i, md in enumerate(p.tables):
            rows = md.splitlines()
            header, body = rows[:2], rows[2:]
            part: list[str] = []
            label = f"{last_section} > Table on page {p.number}" if last_section else f"Table on page {p.number}"
            for r in body + [None]:
                if r is None or (part and ntok("\n".join(header + part + [r])) > chunk_tokens):
                    if part:
                        text = "\n".join(([lead] if lead else []) + header + part)
                        chunks.append(Chunk(chunk_id=_cid(doc.doc_id, "table", len(chunks), text),
                                            page_start=p.number, page_end=p.number, section=label,
                                            kind="table", text=text, **base))
                    part = []
                if r is not None:
                    part.append(r)
    return chunks
