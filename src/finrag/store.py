"""Qdrant collection with two named vectors per chunk: dense (bge-small) and sparse (BM25)."""
from __future__ import annotations

from functools import lru_cache

from fastembed import SparseTextEmbedding, TextEmbedding
from qdrant_client import QdrantClient, models

from .config import settings

DENSE, SPARSE = "dense", "bm25"


@lru_cache
def client() -> QdrantClient:
    s = settings()
    if s.qdrant_url:
        return QdrantClient(url=s.qdrant_url)
    s.qdrant_path.mkdir(parents=True, exist_ok=True)
    return QdrantClient(path=str(s.qdrant_path))


@lru_cache
def dense_model() -> TextEmbedding:
    return TextEmbedding(settings().dense_model)


@lru_cache
def sparse_model() -> SparseTextEmbedding:
    return SparseTextEmbedding(settings().sparse_model)


def ensure_collection(recreate: bool = False) -> None:
    c, name = client(), settings().collection
    if recreate and c.collection_exists(name):
        c.delete_collection(name)
        # On Windows, embedded Qdrant can fail to remove the open SQLite file and silently reopen the old
        # data. Make sure the collection is really empty.
        if c.collection_exists(name) and c.count(name).count:
            c.delete(name, points_selector=models.FilterSelector(filter=models.Filter()))
    if not c.collection_exists(name):
        dim = len(next(iter(dense_model().embed(["probe"]))))
        c.create_collection(
            name,
            vectors_config={DENSE: models.VectorParams(size=dim, distance=models.Distance.COSINE)},
            sparse_vectors_config={SPARSE: models.SparseVectorParams(modifier=models.Modifier.IDF)},
        )
        for field in ("doc_id", "source", "doc_type", "kind"):
            try:
                c.create_payload_index(name, field, models.PayloadSchemaType.KEYWORD)
            except Exception:  # noqa: BLE001  (embedded mode ignores payload indexes)
                pass
