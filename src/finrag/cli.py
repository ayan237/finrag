"""finrag command line.

  finrag ingest [--recreate]          parse + index everything under data/raw
  finrag search "question" [--mode hybrid|dense|sparse] [--no-rerank]
  finrag ask "question"               retrieve + generate a cited answer (needs an LLM key in .env)
  finrag eval [...]                   run the evaluation suite (see finrag.evals)
"""
from __future__ import annotations

import argparse
import sys


def main(argv: list[str] | None = None) -> None:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser(prog="finrag")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("ingest")
    p.add_argument("--recreate", action="store_true")
    p.add_argument("--workers", type=int, default=4)

    p = sub.add_parser("search")
    p.add_argument("query")
    p.add_argument("--mode", default="hybrid", choices=["hybrid", "dense", "sparse"])
    p.add_argument("--no-rerank", action="store_true")
    p.add_argument("-k", type=int, default=None)

    p = sub.add_parser("ask")
    p.add_argument("query")

    p = sub.add_parser("eval")
    p.add_argument("args", nargs=argparse.REMAINDER)

    a = ap.parse_args(argv)
    if a.cmd == "ingest":
        from .ingest.pipeline import run
        run(recreate=a.recreate, workers=a.workers)
    elif a.cmd == "search":
        from .retrieve import retrieve
        res = retrieve(a.query, mode=a.mode, rerank=not a.no_rerank, top_k=a.k)
        for i, h in enumerate(res.hits, 1):
            print(f"[{i}] score={h.score:.3f}  {h.title[:60]}  p.{h.page_start}  | {h.section[:60]}")
            print("    " + h.text[:240].replace("\n", " "))
        print(f"\n{res.timings}")
    elif a.cmd == "ask":
        from .generate import answer_stream
        for event in answer_stream(a.query):
            if event["type"] == "token":
                print(event["text"], end="", flush=True)
            elif event["type"] == "done":
                print("\n\nSources:")
                for c in event["citations"]:
                    pages = f"{c['page_start']}" + (f"-{c['page_end']}" if c["page_end"] != c["page_start"] else "")
                    print(f"  [{c['n']}] {c['title']} (p.{pages}) {c['url'] or ''}")
                print(event["metrics"])
    elif a.cmd == "eval":
        from .evals.run import main as eval_main
        eval_main(a.args)


if __name__ == "__main__":
    main()
