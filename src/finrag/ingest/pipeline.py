"""Ingest: discover PDFs -> parse (parallel, cached) -> chunk -> embed -> upsert into Qdrant.

Incremental: a document is re-indexed only when its file hash changes. Documents whose files
were removed are deleted from the index.
"""
from __future__ import annotations

import hashlib
import json
import time
import uuid
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

from qdrant_client import models

from ..config import ROOT, settings
from ..store import DENSE, SPARSE, client, dense_model, ensure_collection, sparse_model
from .chunk import Chunk, chunk_doc
from .parse import Page, ParsedDoc, file_sha1, parse_pdf


def discover() -> dict[str, dict]:
    """doc_id -> metadata, for every PDF under data/raw (manifest metadata when available)."""
    s = settings()
    meta_by_path = {}
    if s.manifest.exists():
        for line in s.manifest.read_text(encoding="utf-8").splitlines():
            rec = json.loads(line)
            if rec.get("path"):
                meta_by_path[Path(rec["path"]).as_posix()] = rec
    docs = {}
    for pdf in sorted(s.raw_dir.rglob("*")):
        if pdf.suffix.lower() != ".pdf":
            continue
        rel = pdf.relative_to(ROOT).as_posix()
        meta = meta_by_path.get(rel) or {
            "title": pdf.stem.replace("-", " ").title(), "source": pdf.parent.name.upper(),
            "doc_type": "Document", "date": None, "url": None}
        doc_id = hashlib.md5(rel.encode()).hexdigest()[:12]
        docs[doc_id] = {**meta, "path": rel}
    return docs


def _parse_job(doc_id: str, path: str, out: str) -> str:
    doc = parse_pdf(ROOT / path, doc_id)
    Path(out).write_text(json.dumps(doc.to_dict(), ensure_ascii=False), encoding="utf-8")
    return doc_id


def _load_parsed(p: Path) -> ParsedDoc:
    d = json.loads(p.read_text(encoding="utf-8"))
    return ParsedDoc(doc_id=d["doc_id"], path=d["path"], sha1=d["sha1"], pages=[Page(**pg) for pg in d["pages"]])


def prune_orphans(valid: dict[str, set[str]]) -> int:
    """Delete points of the given documents whose ids are not in `valid[doc_id]` (chunks that changed or
    disappeared on re-indexing). One scroll over the collection instead of a delete-by-filter scan per
    document, which is slow in embedded Qdrant."""
    s, c = settings(), client()
    stale, offset = [], None
    while True:
        pts, offset = c.scroll(s.collection, limit=2000, offset=offset, with_payload=["doc_id"])
        stale += [p.id for p in pts if p.payload.get("doc_id") in valid and str(p.id) not in valid[p.payload["doc_id"]]]
        if offset is None:
            break
    for i in range(0, len(stale), 1000):
        c.delete(s.collection, points_selector=models.PointIdsList(points=stale[i:i + 1000]))
    return len(stale)


def run(recreate: bool = False, workers: int = 4, log=print) -> dict:
    s = settings()
    s.processed_dir.mkdir(parents=True, exist_ok=True)
    state_path = s.processed_dir / "index_state.json"
    state = {} if recreate or not state_path.exists() else json.loads(state_path.read_text())
    ensure_collection(recreate=recreate)
    c = client()

    docs = discover()
    hashes = {d: file_sha1(ROOT / m["path"]) for d, m in docs.items()}
    todo = [d for d in docs if state.get(d) != hashes[d]]
    removed = [d for d in state if d not in docs]
    log(f"{len(docs)} documents found, {len(todo)} new/changed, {len(removed)} removed")

    for d in removed:
        c.delete(s.collection, points_selector=models.FilterSelector(filter=models.Filter(
            must=[models.FieldCondition(key="doc_id", match=models.MatchValue(value=d))])))
        state.pop(d, None)

    # 1) parse (CPU-heavy, parallel). Parsed output is cached by file hash.
    t0 = time.time()
    need_parse = []
    for d in todo:
        cache = s.processed_dir / f"{d}.json"
        if not (cache.exists() and json.loads(cache.read_text(encoding="utf-8"))["sha1"] == hashes[d]):
            need_parse.append(d)
    if need_parse:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            futs = {ex.submit(_parse_job, d, docs[d]["path"], str(s.processed_dir / f"{d}.json")): d for d in need_parse}
            for i, f in enumerate(as_completed(futs), 1):
                f.result()
                log(f"  parsed {i}/{len(need_parse)}: {docs[futs[f]]['title'][:70]}")
    log(f"parse: {time.time() - t0:.0f}s")

    # 2) chunk + embed + upsert, one document at a time
    t0 = time.time()
    n_chunks = 0
    written: dict[str, set[str]] = {}
    for d in todo:
        parsed = _load_parsed(s.processed_dir / f"{d}.json")
        chunks: list[Chunk] = chunk_doc(parsed, docs[d], s.chunk_tokens, s.chunk_overlap)
        written[d] = {str(uuid.UUID(ch.chunk_id)) for ch in chunks}
        texts = [ch.embed_text() for ch in chunks]
        te = time.time()
        dense = list(dense_model().embed(texts, batch_size=32))
        sparse = list(sparse_model().embed(texts, batch_size=64))
        te = time.time() - te
        points = [
            models.PointStruct(
                id=str(uuid.UUID(ch.chunk_id)),
                vector={DENSE: dv.tolist(), SPARSE: models.SparseVector(indices=sv.indices.tolist(), values=sv.values.tolist())},
                payload=ch.to_payload(),
            )
            for ch, dv, sv in zip(chunks, dense, sparse)
        ]
        for i in range(0, len(points), 256):
            c.upsert(s.collection, points=points[i:i + 256])
        state[d] = hashes[d]
        state_path.write_text(json.dumps(state, indent=1))
        n_chunks += len(chunks)
        log(f"  indexed {len(chunks):4d} chunks (embed {te:.0f}s): {docs[d]['title'][:70]}")
    log(f"embed+index: {time.time() - t0:.0f}s, {n_chunks} chunks")
    pruned = prune_orphans(written)
    if pruned:
        log(f"pruned {pruned} stale chunks from re-indexed documents")
    total = c.count(s.collection).count
    log(f"collection '{s.collection}' now has {total} chunks")
    c.close()
    client.cache_clear()
    return {"documents": len(docs), "indexed": len(todo), "chunks": total}
