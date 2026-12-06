"""Evaluation suite.

  finrag eval retrieval                 compare retrieval configs (no LLM needed)
  finrag eval generation [--limit N]    answer every golden question + LLM-as-judge scoring

Golden set: evals/golden.jsonl, one JSON per line:
  {"id": "...", "question": "...", "reference": "short correct answer",
   "doc_title": "substring of the source document title", "pages": [12, 13],
   "type": "fact|numeric|table|procedure|multi|unanswerable"}

A retrieved chunk counts as relevant when it comes from the gold document AND its page range
overlaps a gold page. Matching on pages (not chunk ids) keeps the golden set valid when the
chunking strategy changes, which is exactly what we want to experiment with.
"""
from __future__ import annotations

import argparse
import json
import statistics
import time
from datetime import datetime
from pathlib import Path

from ..config import ROOT, settings

EVAL_DIR = ROOT / "evals"
GOLDEN = EVAL_DIR / "golden.jsonl"
REPORTS = EVAL_DIR / "reports"

RETRIEVAL_CONFIGS = [
    ("dense only", dict(mode="dense", rerank=False)),
    ("BM25 only", dict(mode="sparse", rerank=False)),
    ("hybrid (RRF)", dict(mode="hybrid", rerank=False)),
    ("hybrid + rerank", dict(mode="hybrid", rerank=True)),
]


def load_golden(path: Path = GOLDEN) -> list[dict]:
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def is_relevant(hit, g: dict) -> bool:
    if g["doc_title"].lower() not in (hit.title or "").lower():
        return False
    pages = set(g.get("pages") or [])
    return not pages or any(hit.page_start <= p <= hit.page_end for p in pages)


def pct(xs: list[float], q: float) -> float:
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(round(q * (len(xs) - 1))))] if xs else 0.0


def eval_retrieval(golden: list[dict], k_values=(1, 3, 5, 10)) -> dict:
    from ..retrieve import retrieve, warmup

    warmup()
    answerable = [g for g in golden if g["type"] != "unanswerable"]
    results = {}
    for name, cfg in RETRIEVAL_CONFIGS:
        hits_at = {k: 0 for k in k_values}
        rr, lat, misses = [], [], []
        by_type: dict[str, list[int]] = {}
        for g in answerable:
            t0 = time.perf_counter()
            r = retrieve(g["question"], top_k=max(k_values), **cfg)
            lat.append((time.perf_counter() - t0) * 1000)
            rank = next((i for i, h in enumerate(r.hits, 1) if is_relevant(h, g)), None)
            for k in k_values:
                hits_at[k] += bool(rank and rank <= k)
            rr.append(1 / rank if rank else 0.0)
            by_type.setdefault(g["type"], []).append(int(bool(rank and rank <= 5)))
            if not rank or rank > 5:
                misses.append(g["id"])
        n = len(answerable)
        results[name] = {
            **{f"recall@{k}": hits_at[k] / n for k in k_values},
            "mrr@10": sum(rr) / n,
            "p50_ms": statistics.median(lat), "p95_ms": pct(lat, 0.95),
            "recall@5_by_type": {t: sum(v) / len(v) for t, v in by_type.items()},
            "misses@5": misses,
        }
    # abstention signal: best rerank score on answerable vs unanswerable questions
    unans = [g for g in golden if g["type"] == "unanswerable"]
    if unans:
        best = lambda gs: [retrieve(g["question"], top_k=1).best_score for g in gs]  # noqa: E731
        results["_rerank_score_calibration"] = {"answerable": best(answerable), "unanswerable": best(unans)}
    return {"n_questions": len(answerable), "configs": results}


def retrieval_report(res: dict) -> str:
    rows = ["| Config | Recall@1 | Recall@3 | Recall@5 | Recall@10 | MRR@10 | p50 ms | p95 ms |",
            "|---|---|---|---|---|---|---|---|"]
    for name, m in res["configs"].items():
        if name.startswith("_"):
            continue
        rows.append(f"| {name} | {m['recall@1']:.0%} | {m['recall@3']:.0%} | {m['recall@5']:.0%} | "
                    f"{m['recall@10']:.0%} | {m['mrr@10']:.3f} | {m['p50_ms']:.0f} | {m['p95_ms']:.0f} |")
    s = settings()
    out = [f"# Retrieval eval: {datetime.now():%Y-%m-%d %H:%M}",
           f"{res['n_questions']} answerable golden questions. Embeddings `{s.dense_model}`, reranker "
           f"`{s.rerank_model}`, chunk size {s.chunk_tokens} tokens.", "", *rows, ""]
    best = res["configs"]["hybrid + rerank"]
    out += ["Recall@5 by question type (hybrid + rerank): " +
            ", ".join(f"{t} {v:.0%}" for t, v in best["recall@5_by_type"].items()),
            "", f"Misses at k=5 (hybrid + rerank): {', '.join(best['misses@5']) or 'none'}"]
    cal = res["configs"].get("_rerank_score_calibration")
    if cal:
        a, u = [x for x in cal["answerable"] if x is not None], [x for x in cal["unanswerable"] if x is not None]
        out += ["", "Best rerank score (abstention calibration): answerable "
                f"min {min(a):.2f} / median {statistics.median(a):.2f}; unanswerable max {max(u):.2f} / "
                f"median {statistics.median(u):.2f}. Current threshold: {s.min_rerank_score}."]
    return "\n".join(out) + "\n"


JUDGE_PROMPT = """You are grading a RAG system that answers questions about SEBI regulations.

Question: {question}
Reference answer (ground truth): {reference}
System answer: {answer}
Sources the system cited:
{sources}

Score each from 0 to 1 and reply with JSON only:
{{"correctness": <does the system answer agree with the reference on the key facts? 1 = fully, 0.5 = partly, 0 = wrong or missing>,
 "faithfulness": <is every claim in the system answer supported by the cited sources? 1 = all, 0.5 = mostly, 0 = unsupported claims>,
 "reason": "<one short sentence>"}}"""


def _judge(client, model: str, g: dict, out: dict) -> dict:
    src = "\n\n".join(f"[{c['n']}] {c['title']} p.{c['page_start']}: {c.get('text') or c['snippet']}"
                     for c in out["citations"]) or "(none)"
    for attempt in range(4):
        try:
            r = client.chat.completions.create(
                model=model, temperature=0, response_format={"type": "json_object"},
                messages=[{"role": "user", "content": JUDGE_PROMPT.format(
                    question=g["question"], reference=g["reference"], answer=out["answer"], sources=src)}])
            return json.loads(r.choices[0].message.content)
        except Exception as e:  # noqa: BLE001  (rate limits on free tiers)
            if attempt == 3:
                return {"correctness": None, "faithfulness": None, "reason": f"judge error: {e}"}
            time.sleep(10 * (attempt + 1))
    return {}


CHECKPOINT = REPORTS / "generation-progress.jsonl"


class DailyQuotaExhausted(RuntimeError):
    pass


def eval_generation(golden: list[dict], limit: int | None = None, pause: float = 2.0, resume: bool = False) -> dict:
    """Each finished question is appended to a checkpoint file, so a run stopped by a free-tier daily
    token cap can continue later with --resume instead of starting over."""
    from ..generate import answer, llm

    s = settings()
    done: dict[str, dict] = {}
    if resume and CHECKPOINT.exists():
        for line in CHECKPOINT.read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            done[r["id"]] = r
    elif CHECKPOINT.exists():
        CHECKPOINT.unlink()
    REPORTS.mkdir(parents=True, exist_ok=True)
    judge_model = s.judge_model or s.llm_model
    # Free tiers rate-limit hard. Turn off the SDK's hidden retry/backoff so a 429 raises immediately and
    # is retried below, outside the latency timer; otherwise p50 latency measures throttling, not the system.
    s.llm_max_retries = 0
    llm.cache_clear()
    rows = []
    for g in golden[:limit] if limit else golden:
        prev = done.get(g["id"])
        if prev and prev["question"] == g["question"]:  # unchanged question already answered
            rows.append(prev)
            continue
        for attempt in range(6):
            try:
                out = answer(g["question"])
                break
            except Exception as e:  # noqa: BLE001
                if "per day" in str(e):
                    raise DailyQuotaExhausted(
                        f"Daily token quota reached after {len(rows)} questions. Progress is saved; "
                        "run `finrag eval generation --resume` after the quota resets.") from e
                if attempt == 5:
                    raise
                print(f"  retry after error: {e}")
                time.sleep(20 * (attempt + 1))
        row = {"id": g["id"], "type": g["type"], "question": g["question"], "answer": out["answer"],
               "abstained": out["abstained"], "metrics": out["metrics"]}
        if g["type"] == "unanswerable":
            row["abstention_correct"] = out["abstained"]
        else:
            row["citation_hit"] = any(
                g["doc_title"].lower() in c["title"].lower() and
                (not g.get("pages") or any(c["page_start"] <= p <= c["page_end"] for p in g["pages"]))
                for c in out["citations"])
            row["false_abstain"] = out["abstained"]
            row.update(_judge(llm(), judge_model, g, out))
        rows.append(row)
        with CHECKPOINT.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False, default=str) + "\n")
        print(f"  {g['id']:>8}  {'ABSTAIN' if out['abstained'] else 'answer '}  "
              f"corr={row.get('correctness')} faith={row.get('faithfulness')} cite={row.get('citation_hit')}")
        time.sleep(pause)

    ans = [r for r in rows if r["type"] != "unanswerable"]
    un = [r for r in rows if r["type"] == "unanswerable"]
    mean = lambda xs: sum(xs) / len(xs) if xs else None  # noqa: E731
    lat = [r["metrics"].get("total_ms") for r in rows if r["metrics"].get("total_ms")]
    summary = {
        "n": len(rows), "model": s.llm_model, "judge_model": judge_model,
        "correctness": mean([r["correctness"] for r in ans if r.get("correctness") is not None]),
        "faithfulness": mean([r["faithfulness"] for r in ans if r.get("faithfulness") is not None]),
        "citation_accuracy": mean([float(r["citation_hit"]) for r in ans]),
        "false_abstention_rate": mean([float(r["false_abstain"]) for r in ans]),
        "abstention_accuracy": mean([float(r["abstention_correct"]) for r in un]),
        "p50_total_ms": statistics.median(lat) if lat else None, "p95_total_ms": pct(lat, 0.95) if lat else None,
        "avg_prompt_tokens": mean([r["metrics"]["prompt_tokens"] for r in rows if r["metrics"].get("prompt_tokens")]),
    }
    return {"summary": summary, "rows": rows}


def generation_report(res: dict) -> str:
    s = res["summary"]
    f = lambda v: "n/a" if v is None else f"{v:.0%}"  # noqa: E731
    lines = [f"# Generation eval: {datetime.now():%Y-%m-%d %H:%M}",
             f"{s['n']} questions. Answer model `{s['model']}`, judge `{s['judge_model']}`.", "",
             "| Metric | Value |", "|---|---|",
             f"| Answer correctness (LLM judge vs reference) | {f(s['correctness'])} |",
             f"| Faithfulness (claims supported by cited sources) | {f(s['faithfulness'])} |",
             f"| Citation accuracy (cites the gold page) | {f(s['citation_accuracy'])} |",
             f"| Correct abstention on unanswerable questions | {f(s['abstention_accuracy'])} |",
             f"| False abstention on answerable questions | {f(s['false_abstention_rate'])} |",
             f"| Latency p50 / p95 | {s['p50_total_ms']:.0f} ms / {s['p95_total_ms']:.0f} ms |" if s["p50_total_ms"] else "",
             f"| Avg prompt tokens | {s['avg_prompt_tokens']:.0f} |" if s["avg_prompt_tokens"] else "", "",
             "## Lowest-scoring answers", ""]
    worst = sorted([r for r in res["rows"] if r.get("correctness") is not None], key=lambda r: r["correctness"])[:8]
    for r in worst:
        lines.append(f"- **{r['id']}** (correctness {r['correctness']}): {r['question']}  \n  _{r.get('reason', '')}_")
    return "\n".join(lines) + "\n"


RERANK_EXPERIMENTS = [
    ("no rerank (hybrid RRF)", None, 0),
    ("MiniLM-L6, top-30", "Xenova/ms-marco-MiniLM-L-6-v2", 30),
    ("MiniLM-L6, top-15", "Xenova/ms-marco-MiniLM-L-6-v2", 15),
    ("jina-v1-turbo, top-15", "jinaai/jina-reranker-v1-turbo-en", 15),
    ("bge-reranker-base, top-15", "BAAI/bge-reranker-base", 15),
]


def eval_rerankers(golden: list[dict]) -> dict:
    """Compare reranker models and candidate-pool sizes on top of hybrid retrieval."""
    from .. import retrieve as R

    s = settings()
    answerable = [g for g in golden if g["type"] != "unanswerable"]
    unans = [g for g in golden if g["type"] == "unanswerable"]
    out = {}
    orig_model, orig_k = s.rerank_model, s.rerank_k
    try:
        for name, model, k in RERANK_EXPERIMENTS:
            if model:
                s.rerank_model, s.rerank_k = model, k
                R.reranker.cache_clear()
                R.retrieve("warmup", top_k=1)
            ranks, lat = [], []
            for g in answerable:
                t0 = time.perf_counter()
                r = R.retrieve(g["question"], mode="hybrid", rerank=bool(model), top_k=10)
                lat.append((time.perf_counter() - t0) * 1000)
                ranks.append(next((i for i, h in enumerate(r.hits, 1) if is_relevant(h, g)), None))
            n = len(answerable)
            row = {f"recall@{k_}": sum(1 for x in ranks if x and x <= k_) / n for k_ in (1, 3, 5)}
            row.update({"mrr@10": sum(1 / x for x in ranks if x) / n, "p50_ms": statistics.median(lat),
                        "p95_ms": pct(lat, 0.95)})
            if model:
                a = [R.retrieve(g["question"], top_k=1).best_score for g in answerable]
                u = [R.retrieve(g["question"], top_k=1).best_score for g in unans]
                row["score_answerable_min"], row["score_unanswerable_max"] = min(a), max(u)
                row["separable"] = min(a) > max(u)
            out[name] = row
            print(f"  {name:28s} R@1 {row['recall@1']:.0%}  R@5 {row['recall@5']:.0%}  MRR {row['mrr@10']:.3f}  "
                  f"p50 {row['p50_ms']:.0f} ms")
    finally:
        s.rerank_model, s.rerank_k = orig_model, orig_k
        R.reranker.cache_clear()
    return out


def rerankers_report(res: dict) -> str:
    rows = ["| Reranker | Recall@1 | Recall@3 | Recall@5 | MRR@10 | p50 ms | p95 ms | answerable min score | unanswerable max score |",
            "|---|---|---|---|---|---|---|---|---|"]
    for name, m in res.items():
        rows.append(f"| {name} | {m['recall@1']:.0%} | {m['recall@3']:.0%} | {m['recall@5']:.0%} | {m['mrr@10']:.3f} | "
                    f"{m['p50_ms']:.0f} | {m['p95_ms']:.0f} | {m.get('score_answerable_min', float('nan')):.2f} | "
                    f"{m.get('score_unanswerable_max', float('nan')):.2f} |")
    return f"# Reranker experiment: {datetime.now():%Y-%m-%d %H:%M}\n\nHybrid (dense + BM25, RRF) first stage, CPU only.\n\n" + "\n".join(rows) + "\n"


def main(argv: list[str]) -> None:
    ap = argparse.ArgumentParser(prog="finrag eval")
    ap.add_argument("suite", choices=["retrieval", "rerankers", "generation"])
    ap.add_argument("--limit", type=int)
    ap.add_argument("--resume", action="store_true", help="generation: continue from the saved checkpoint")
    ap.add_argument("--pause", type=float, default=15.0,
                    help="generation: seconds between questions (Groq free tier allows ~8k tokens/min)")
    ap.add_argument("--golden", type=Path, default=GOLDEN)
    a = ap.parse_args(argv)
    golden = load_golden(a.golden)
    REPORTS.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d-%H%M")
    if a.suite == "retrieval":
        res = eval_retrieval(golden)
        md = retrieval_report(res)
    elif a.suite == "rerankers":
        res = eval_rerankers(golden)
        md = rerankers_report(res)
    else:
        try:
            res = eval_generation(golden, a.limit, pause=a.pause, resume=a.resume)
        except DailyQuotaExhausted as e:
            print(f"\n{e}")
            raise SystemExit(2) from None
        md = generation_report(res)
    (REPORTS / f"{a.suite}-{stamp}.json").write_text(json.dumps(res, indent=1, default=str), encoding="utf-8")
    (REPORTS / f"{a.suite}-{stamp}.md").write_text(md, encoding="utf-8")
    print(md)
    print(f"saved evals/reports/{a.suite}-{stamp}.md")
