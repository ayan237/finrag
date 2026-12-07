# FinRAG: production RAG over SEBI regulations

Ask questions about Indian securities regulation and get answers in which every claim links to the page of the official SEBI PDF it came from. The corpus is 18 SEBI Master Circulars (the consolidated rulebooks for mutual funds, AIFs, REITs/InvITs, investment advisers, research analysts, listing obligations, stock brokers and more) plus the latest SEBI circulars: **36 PDFs, about 3,400 pages, full of tables and cross-references.**

The project is built around the problems that matter once RAG leaves the notebook: measured retrieval quality, documents with tables and deep section hierarchies, answers that can be traced to a source, saying "I don't know", latency/cost visibility and safe handling of user input.

## Architecture

```
            ┌──────────── ingestion (offline, incremental) ─────────────┐
 SEBI PDFs ─► PyMuPDF parse ─► tables → markdown ─► structure-aware chunker ─► bge-small (dense)  ─┐
            │  bold = heading   OCR fallback        (Chapter > Section,        BM25 (sparse)     ─┼─► Qdrant
            │  header/footer &  (Tesseract)          ~450 tok, page-tracked)                        │
            │  footnote removal                                                                     │
            └───────────────────────────────────────────────────────────────────────────────────────┘

 question ─► guardrails ─► dense top-40 ┐
            (PII mask,     BM25  top-40 ┴─► RRF fusion ─► cross-encoder rerank ─► top-6 ─┬─► abstain if best score < τ
             injection                       (top-15)      (MiniLM, ONNX/CPU)            └─► LLM (Groq/Gemini) ─► answer + [n] citations
             flag, limits)                                                                         │
                                                                                     trace log (latency, tokens, chunks) ─► /api/stats
```

| Layer | Choice | Why |
|---|---|---|
| Parsing | PyMuPDF, with table detection only on pages that have ruled lines | Native text with font info (bold → headings, small font → footnotes). Running table detection on every page was 2 s/page; the ruled-line check makes ingestion about 2x faster with no missed tables in sampling. |
| Chunking | Structure-aware, about 450 tokens, a heading path on every chunk, tables as their own chunks | Regulatory text is Chapter > Paragraph > Clause. Chunks never cross a heading, and the document title plus section is prepended before embedding ("contextual chunk headers"). |
| Retrieval | Hybrid dense + BM25 with Reciprocal Rank Fusion, then a cross-encoder reranker | Legal queries mix meaning ("can an adviser also distribute products?") with exact terms ("Regulation 91F", "ZCZP"). Dense search handles the first, BM25 the second. |
| Models | fastembed (ONNX) for `bge-small-en-v1.5`, BM25 and `ms-marco-MiniLM-L-6` | Runs on a laptop CPU, with no PyTorch or GPU; the Docker image stays small. |
| Vector DB | Qdrant (embedded for development, a server via docker-compose) | Native sparse + dense vectors and server-side fusion. |
| LLM | Any OpenAI-compatible endpoint (Groq `gpt-oss-120b` or Gemini Flash by default) | Free tiers for development; switching provider is one `.env` change. |
| Serving | FastAPI with SSE streaming, a single-file web UI | Streams tokens and shows clickable citations that open the official PDF at the cited page. |

## Evaluation

`evals/golden.jsonl` is a hand-written set of questions with reference answers, each tied to the **document and page** that contains the evidence, plus unanswerable questions to test abstention. Relevance is judged by page overlap rather than chunk ID, so the golden set stays valid when the chunking strategy changes.

```bash
uv run finrag eval retrieval        # dense vs BM25 vs hybrid vs hybrid+rerank: Recall@k, MRR, latency
uv run finrag eval generation       # correctness + faithfulness (LLM judge), citation accuracy, abstention
```

Reports are written to `evals/reports/`.

### Results: retrieval (55 answerable questions across 12 documents, CPU only)

| Config | Recall@1 | Recall@3 | Recall@5 | Recall@10 | MRR@10 | p50 latency |
|---|---|---|---|---|---|---|
| Dense only (bge-small) | 80% | 85% | 93% | 95% | 0.848 | 24 ms |
| BM25 only | 78% | **98%** | 98% | 98% | 0.867 | 219 ms |
| **Hybrid (RRF)** | 85% | 96% | **98%** | **100%** | 0.909 | 268 ms |
| Hybrid + MiniLM rerank (top-15) | **87%** | 95% | 98% | 98% | **0.912** | 1.76 s |

Recall@5 by question type (hybrid + rerank): tables 100%, procedures 100%, multi-part 100%, facts 100%, numeric 96%.

How the main config improved across fixes (hybrid + rerank): Recall@1 84% → 85% (page-range fix) → 87% (table context); MRR 0.884 → 0.900 → 0.912.

### Reranker experiment (`finrag eval rerankers`)

| Reranker on top of hybrid | Recall@1 | Recall@5 | MRR@10 | p50 latency |
|---|---|---|---|---|
| none | 82% | 98% | 0.889 | 256 ms |
| MiniLM-L6, 30 candidates | 84% | 96% | 0.884 | 2.96 s |
| MiniLM-L6, 15 candidates | 84% | 98% | 0.885 | 1.81 s |
| jina-reranker-v1-turbo, 15 | 76% | 95% | 0.832 | 2.13 s |
| bge-reranker-base, 15 | 82% | 98% | 0.888 | 9.11 s |

_(Run before the page-range fix below, so absolute numbers are a little lower than the main table; the comparison between rerankers holds.)_

### What the experiments showed
1. **Keyword search beats embeddings on regulatory text** (BM25 98% vs dense 93% Recall@5). Questions depend on exact terms like "ZCZP", "Regulation 91F" or "IAASB". Hybrid search gets the best of both and has the best MRR.
2. **Cross-encoder rerankers barely help here and are expensive on CPU.** Web-search rerankers (MS MARCO) aren't tuned for legal text; the larger `bge-reranker-base` costs 9 s per query for no gain. MiniLM is kept with 15 candidates (half the latency of 30, same recall) because its score drives abstention.
3. **Bug found by evals: page attribution.** Paragraphs that cross a page break were tagged only with their start page, so citations pointed to the wrong page. Tracking end pages raised dense Recall@5 from 89% to 93% and hybrid MRR from 0.889 to 0.906, and fixed one of the two misses. A regression test now covers it.
4. **Bare tables don't retrieve well.** A table like "| 1,001 and above clients | ₹ 10 lakhs |" says nothing about *what* it is, so "deposit for an IA with more than 1,000 clients" missed it (found by the generation eval, ia-04). Each table chunk now carries its section heading and the sentence that introduces it ("The deposit requirements shall be based on … as under:").
5. **Abstention has two layers.** A reranker-score gate skips the LLM call when nothing relevant was retrieved; the prompt's "not found" rule catches the rest. Before the golden-set fixes the score ranges overlapped (an unanswerable-looking question was really a golden-set error, see below). Now they separate cleanly (answerable min 1.25, unanswerable max -0.70), and the threshold sits at 0.0. With only 5 unanswerable questions this is calibrated on very little data, so the LLM layer stays.
6. **Remaining miss (mf-07):** in the 748-page Mutual Funds circular, dozens of SAI *templates* mention "SAI" and outrank the single sentence with the update deadline. Possible fixes include down-weighting format/annexure pages and query rewriting.

**Caveats:** 55 questions is a small set (one question is about 1.8 points), and the questions were written from the documents, which favours lexical matches. A larger set of paraphrased and multi-document questions is the next step.

### Results: generation (60 questions; answers `openai/gpt-oss-120b` via Groq, judge `qwen/qwen3.8-27b`)

| Metric | First run | After fixes |
|---|---|---|
| Answer correctness (LLM judge vs reference) | 93% | **97%** |
| Faithfulness (every claim supported by its cited source) | 100% | **100%** |
| Citation accuracy (cites the gold page) | 93% | **98%** |
| Correct "not found" on unanswerable questions | 100% (5/5) | **100%** (5/5) |
| False "not found" on answerable questions | 4% (2/55) | **2%** (1/55) |
| End-to-end latency p50 / p95 | 16 s (throttled, see below) | **2.6 s / 4.2 s** |
| Avg prompt tokens | 2,522 | 2,541 |

The judge is a different model family from the answer model, to avoid a model grading its own output. It sees the full text of every cited chunk.

**Every failure was reviewed by hand** ([evals/CHANGELOG.md](evals/CHANGELOG.md)).

First run:
- **3 were errors in my golden set, not the system.** For example, I expanded "SGC" as "Standards Governance Council"; the circular defines it as the Social Stock Exchange Governing Council, so the system was *right* to answer "not found". Another question was ambiguous between two different REIT allotment rules. These were fixed and logged.
- **1 was a real retrieval weakness** (the bare deposit table, see finding 4), now fixed.
- **1 is the known mf-07 retrieval miss.**

After fixes, two answers lost points:
- **mf-07:** the known retrieval miss. The system answers "not found" instead of guessing, so faithfulness stays at 100%.
- **ia-01 (half credit):** the answer (Rs 1,51,000 per annum per family) is correct. The judge marked it down for leaving out background the question didn't ask for (the earlier limit and the revision rule). This is judge strictness, not an error.

**Latency lesson:** the first run reported p50 16 s, but the model alone answers in about 1.3 s. The OpenAI SDK silently retries rate-limited (429) requests with backoff, and the eval loop was hitting the free tier's 8k tokens/minute cap, so the number measured throttling, not the system. The eval now disables SDK retries and retries outside the timer, and `reasoning_effort=low` halves gpt-oss latency. The honest end-to-end p50 is now 2.6 s, of which about 1.4 s is CPU reranking, the next thing to optimise.

Evals are checkpointed: if Groq's free-tier daily cap (200k tokens) stops a run, `uv run finrag eval generation --resume` continues where it stopped.

## Production features
- **Incremental ingestion:** only new or changed files (by hash) are re-parsed and re-indexed. Chunks that changed or disappeared are pruned in one pass, and deleted files are removed from the index. Parsed output is cached. (Evals caught 584 stale table chunks once: on Windows, embedded Qdrant can fail to delete its open SQLite file, so `--recreate` now verifies the collection is empty.)
- **Citations:** each `[n]` maps to document, section, page range and source URL. The UI opens `pdf#page=N`.
- **Abstention:** if the best reranker score is below a threshold calibrated on the eval set, the system answers "not found" without calling the LLM, which saves cost and prevents made-up answers.
- **Guardrails:** masks Indian PII (PAN, Aadhaar, phone, email, account numbers) before anything is logged or sent to the LLM; flags prompt injection; limits query length; rate-limits per IP. Retrieved text is marked as untrusted in the system prompt.
- **Observability:** every request is written to `data/traces/*.jsonl` (retrieval/rerank/first-token/total latency, prompt and completion tokens, retrieved and cited chunks). `/api/stats` aggregates p50/p95 latency, abstention rate and thumbs up/down feedback.
- **Deployment:** Dockerfile with the ONNX models baked in; docker-compose with a Qdrant server; health check.

## Quick start

```bash
uv sync
cp .env.example .env                          # add a free GROQ_API_KEY or GEMINI_API_KEY
uv run python scripts/fetch_corpus.py         # download the SEBI PDFs (about 50 MB)
uv run finrag ingest                          # parse + index: about 20 min the first time on an 8-core CPU
                                              # (dense embedding runs at about 8 chunks/s); later runs only touch changed files
uv run finrag search "deposit requirement for research analysts"
uv run finrag ask "What is the deposit requirement for a research analyst?"
uv run uvicorn finrag.api:app --port 8000     # UI at http://localhost:8000
```

Docker: `docker compose up -d qdrant && docker compose run --rm api uv run finrag ingest && docker compose up -d`

To add more documents, drop any PDF into `data/raw/<source>/` and run `finrag ingest` again. RBI Master Directions can be added this way; RBI's document server blocks automated downloads, so download those in a browser.

## Layout
```
scripts/fetch_corpus.py   corpus downloader (SEBI listing pages → PDFs + manifest)
src/finrag/ingest/        parse.py (PDF → text/tables), chunk.py, pipeline.py (incremental indexing)
src/finrag/retrieve.py    hybrid search + RRF + reranking
src/finrag/generate.py    prompt, citations, abstention, streaming, tracing
src/finrag/guardrails.py  PII masking, injection heuristics
src/finrag/api.py         FastAPI service       web/index.html   chat UI
src/finrag/evals/run.py   retrieval + generation evals          evals/golden.jsonl
```

_Not legal advice. Source documents are public SEBI publications._
