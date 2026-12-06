"""Hybrid retrieval: dense (bge-small) + sparse (BM25) -> Reciprocal Rank Fusion -> cross-encoder rerank."""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from functools import lru_cache

from fastembed.rerank.cross_encoder import TextCrossEncoder
from qdrant_client import models

from .config import settings
from .store import DENSE, SPARSE, client, dense_model, sparse_model


@dataclass
class Hit:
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
    kind: str
    text: str
    context: str
    score: float           # rerank score if reranked, else fusion/similarity score
    first_stage_rank: int  # rank before reranking (1-based)


@dataclass
class Retrieval:
    query: str
    hits: list[Hit]
    candidates: int
    timings: dict = field(default_factory=dict)

    @property
    def best_score(self) -> float | None:
        return self.hits[0].score if self.hits else None


@lru_cache
def reranker() -> TextCrossEncoder:
    return TextCrossEncoder(settings().rerank_model)


def _filter(source: str | None, doc_ids: list[str] | None) -> models.Filter | None:
    must = []
    if source:
        must.append(models.FieldCondition(key="source", match=models.MatchValue(value=source)))
    if doc_ids:
        must.append(models.FieldCondition(key="doc_id", match=models.MatchAny(any=doc_ids)))
    return models.Filter(must=must) if must else None


def warmup() -> None:
    """Load models up front so the first request isn't slow."""
    retrieve("warmup query", top_k=1)


def retrieve(query: str, mode: str = "hybrid", rerank: bool = True, top_k: int | None = None,
             source: str | None = None, doc_ids: list[str] | None = None) -> Retrieval:
    s = settings()
    top_k = top_k or s.top_k
    flt = _filter(source, doc_ids)
    t = {}

    t0 = time.perf_counter()
    dq = next(iter(dense_model().query_embed(query))).tolist() if mode in ("hybrid", "dense") else None
    sq = next(iter(sparse_model().query_embed(query))) if mode in ("hybrid", "sparse") else None
    sparse_vec = models.SparseVector(indices=sq.indices.tolist(), values=sq.values.tolist()) if sq is not None else None
    t["embed_ms"] = round((time.perf_counter() - t0) * 1000)

    t0 = time.perf_counter()
    limit = s.rerank_k if rerank else top_k
    if mode == "hybrid":
        res = client().query_points(
            s.collection,
            prefetch=[models.Prefetch(query=dq, using=DENSE, limit=s.prefetch_k, filter=flt),
                      models.Prefetch(query=sparse_vec, using=SPARSE, limit=s.prefetch_k, filter=flt)],
            query=models.FusionQuery(fusion=models.Fusion.RRF), limit=limit, with_payload=True)
    elif mode == "dense":
        res = client().query_points(s.collection, query=dq, using=DENSE, limit=limit, query_filter=flt, with_payload=True)
    else:
        res = client().query_points(s.collection, query=sparse_vec, using=SPARSE, limit=limit, query_filter=flt,
                                    with_payload=True)
    points = res.points
    t["search_ms"] = round((time.perf_counter() - t0) * 1000)

    hits = [Hit(**{k: p.payload.get(k) for k in Hit.__dataclass_fields__ if k not in ("score", "first_stage_rank")},
                score=float(p.score), first_stage_rank=i + 1) for i, p in enumerate(points)]

    if rerank and hits:
        t0 = time.perf_counter()
        scores = list(reranker().rerank(query, [f"{h.context}\n{h.text}" for h in hits], batch_size=16))
        for h, sc in zip(hits, scores):
            h.score = float(sc)
        hits.sort(key=lambda h: h.score, reverse=True)
        t["rerank_ms"] = round((time.perf_counter() - t0) * 1000)

    return Retrieval(query=query, hits=hits[:top_k], candidates=len(points), timings=t)
