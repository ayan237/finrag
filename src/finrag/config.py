from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=ROOT / ".env", extra="ignore")

    # LLM
    llm_provider: str = "groq"
    groq_api_key: str = ""
    gemini_api_key: str = ""
    groq_model: str = "openai/gpt-oss-120b"
    gemini_model: str = "gemini-2.5-flash"
    judge_model: str = "qwen/qwen3.8-27b"   # a different model family than the answer model, to avoid self-grading bias
    temperature: float = 0.0
    reasoning_effort: str = "low"   # gpt-oss only: low = ~2x faster than medium, same answers on our evals
    llm_max_retries: int = 2        # SDK retries on 429/5xx; evals set 0 so latency isn't inflated by hidden backoff

    # Retrieval
    dense_model: str = "BAAI/bge-small-en-v1.5"
    sparse_model: str = "Qdrant/bm25"
    rerank_model: str = "Xenova/ms-marco-MiniLM-L-6-v2"
    collection: str = "sebi"
    qdrant_url: str = ""
    prefetch_k: int = 40      # candidates from each of dense + sparse
    rerank_k: int = 15        # fused candidates sent to the reranker (15 = same recall as 30, ~40% faster; see evals)
    top_k: int = 6            # chunks given to the LLM
    min_rerank_score: float = 0.0   # best chunk below this -> "not found" (eval: answerable min 1.25, unanswerable max -0.70)

    # Chunking
    chunk_tokens: int = 450
    chunk_overlap: int = 60

    # Paths
    raw_dir: Path = ROOT / "data" / "raw"
    processed_dir: Path = ROOT / "data" / "processed"
    qdrant_path: Path = ROOT / "data" / "qdrant"
    traces_dir: Path = ROOT / "data" / "traces"
    manifest: Path = ROOT / "data" / "manifest.jsonl"

    @property
    def llm_base_url(self) -> str:
        return {
            "groq": "https://api.groq.com/openai/v1",
            "gemini": "https://generativelanguage.googleapis.com/v1beta/openai/",
        }[self.llm_provider]

    @property
    def llm_api_key(self) -> str:
        return {"groq": self.groq_api_key, "gemini": self.gemini_api_key}[self.llm_provider]

    @property
    def llm_model(self) -> str:
        return {"groq": self.groq_model, "gemini": self.gemini_model}[self.llm_provider]


@lru_cache
def settings() -> Settings:
    return Settings()
