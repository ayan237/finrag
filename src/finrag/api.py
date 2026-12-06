"""FastAPI service.

  GET  /health                 liveness + index size
  GET  /api/documents          indexed documents
  POST /api/search             retrieval only (debugging / evals)
  POST /api/ask                answer as JSON
  POST /api/ask/stream         answer as Server-Sent Events (retrieval -> token* -> done)
  POST /api/feedback           thumbs up/down on a trace
  GET  /api/stats              latency / abstention / feedback stats from traces
  GET  /                       chat UI (web/index.html)

Run:  uv run uvicorn finrag.api:app --port 8000
"""
from __future__ import annotations

import json
import statistics
import time
from collections import defaultdict, deque
from contextlib import asynccontextmanager
from datetime import datetime, timezone

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from starlette.concurrency import iterate_in_threadpool, run_in_threadpool

from .config import ROOT, settings
from .ingest.pipeline import discover
from .store import client


@asynccontextmanager
async def lifespan(_: FastAPI):
    from .retrieve import warmup
    await run_in_threadpool(warmup)  # load embedding + reranker models before the first request
    yield


app = FastAPI(title="FinRAG: SEBI regulations assistant", version="0.1.0", lifespan=lifespan)
WEB = ROOT / "web"

# --- simple in-memory rate limit: N requests / minute / client IP -------------------------
RATE_LIMIT = 20
_hits: dict[str, deque] = defaultdict(deque)


def rate_limit(request: Request) -> None:
    ip = request.client.host if request.client else "?"
    now, q = time.time(), _hits[ip]
    while q and now - q[0] > 60:
        q.popleft()
    if len(q) >= RATE_LIMIT:
        raise HTTPException(429, "Too many requests, try again in a minute.")
    q.append(now)


class AskIn(BaseModel):
    question: str = Field(min_length=3, max_length=1000)
    mode: str = Field("hybrid", pattern="^(hybrid|dense|sparse)$")
    rerank: bool = True
    source: str | None = None


class SearchIn(BaseModel):
    query: str = Field(min_length=2, max_length=1000)
    mode: str = Field("hybrid", pattern="^(hybrid|dense|sparse)$")
    rerank: bool = True
    k: int = Field(6, ge=1, le=30)


class FeedbackIn(BaseModel):
    trace_id: str
    rating: int = Field(ge=-1, le=1)
    comment: str | None = Field(None, max_length=2000)


@app.get("/health")
def health():
    return {"status": "ok", "chunks": client().count(settings().collection).count}


@app.get("/api/documents")
def documents():
    return sorted(({"doc_id": d, "title": m["title"], "source": m["source"], "doc_type": m["doc_type"],
                    "date": m.get("date"), "url": m.get("url")} for d, m in discover().items()),
                  key=lambda x: x["title"])


@app.post("/api/search")
def search(body: SearchIn, request: Request):
    rate_limit(request)
    from .retrieve import retrieve
    r = retrieve(body.query, mode=body.mode, rerank=body.rerank, top_k=body.k)
    return {"timings": r.timings, "hits": [h.__dict__ for h in r.hits]}


@app.post("/api/ask")
def ask(body: AskIn, request: Request):
    rate_limit(request)
    from .generate import answer
    try:
        return answer(body.question, mode=body.mode, rerank=body.rerank, source=body.source)
    except RuntimeError as e:
        raise HTTPException(503, str(e)) from e


@app.post("/api/ask/stream")
async def ask_stream(body: AskIn, request: Request):
    rate_limit(request)
    from .generate import answer_stream

    def events():
        try:
            for ev in answer_stream(body.question, mode=body.mode, rerank=body.rerank, source=body.source):
                yield f"data: {json.dumps(ev, ensure_ascii=False)}\n\n"
        except Exception as e:  # noqa: BLE001
            yield f"data: {json.dumps({'type': 'error', 'message': str(e)})}\n\n"

    return StreamingResponse(iterate_in_threadpool(events()), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


@app.post("/api/feedback")
def feedback(body: FeedbackIn):
    s = settings()
    s.traces_dir.mkdir(parents=True, exist_ok=True)
    with (s.traces_dir / "feedback.jsonl").open("a", encoding="utf-8") as f:
        f.write(json.dumps({**body.model_dump(), "ts": datetime.now(timezone.utc).isoformat()}) + "\n")
    return {"ok": True}


@app.get("/api/stats")
def stats():
    s = settings()
    traces, fb = [], []
    if s.traces_dir.exists():
        for p in sorted(s.traces_dir.glob("20*.jsonl")):
            traces += [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]
        fp = s.traces_dir / "feedback.jsonl"
        if fp.exists():
            fb = [json.loads(l) for l in fp.read_text(encoding="utf-8").splitlines() if l.strip()]
    lat = sorted(t["metrics"]["total_ms"] for t in traces if t["metrics"].get("total_ms"))
    p = lambda q: lat[min(len(lat) - 1, int(q * (len(lat) - 1)))] if lat else None  # noqa: E731
    by_id = {t["trace_id"]: t for t in traces}
    down = [{"question": by_id[f["trace_id"]]["question"], "comment": f.get("comment")}
            for f in fb if f["rating"] < 0 and f["trace_id"] in by_id]
    return {
        "queries": len(traces),
        "abstain_rate": (sum(t["abstained"] for t in traces) / len(traces)) if traces else None,
        "latency_ms": {"p50": statistics.median(lat) if lat else None, "p95": p(0.95)},
        "avg_prompt_tokens": statistics.mean([t["metrics"]["prompt_tokens"] for t in traces
                                              if t["metrics"].get("prompt_tokens")] or [0]),
        "feedback": {"up": sum(f["rating"] > 0 for f in fb), "down": sum(f["rating"] < 0 for f in fb)},
        "recent_thumbs_down": down[-10:],
    }


if WEB.exists():
    app.mount("/static", StaticFiles(directory=WEB), name="static")

    @app.get("/")
    def index():
        return FileResponse(WEB / "index.html")
