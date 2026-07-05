"""Retrieval eval: recall@k and MRR over a labeled question set.

Question file format (JSON list):
[
  {
    "query": "how does elo rating update after a match",
    "expected": ["src/elo.py::update_elo"]     # file_path::symbol_name
  },
  ...
]

A result matches if its file_path::name equals any expected entry
(symbol may be omitted: "src/elo.py::" matches any chunk in that file).

Run:
    PYTHONPATH=src python3 eval/run_eval.py questions.json --db index.db [--no-embed] [--no-graph]

Run it after every retrieval change — the whole point is comparing numbers
across configs (naive vs AST chunking, bm25-only vs hybrid, graph on/off).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from repograg.store import ChunkStore
from repograg.retrieval import retrieve


def matches(chunk: dict, expected: list[str]) -> bool:
    for exp in expected:
        file_part, _, sym = exp.partition("::")
        if chunk["file_path"] == file_part and (not sym or chunk["name"] == sym):
            return True
    return False


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("questions")
    p.add_argument("--db", default="index.db")
    p.add_argument("-k", type=int, default=5)
    p.add_argument("--no-embed", action="store_true")
    p.add_argument("--no-graph", action="store_true")
    p.add_argument("--rerank", action="store_true", help="cross-encoder rerank top candidates")
    args = p.parse_args()

    questions = json.loads(Path(args.questions).read_text())
    store = ChunkStore(args.db)

    embedder = None
    if not args.no_embed:
        try:
            from repograg.embedder import SentenceTransformerEmbedder, CachedEmbedder
            embedder = CachedEmbedder(
                SentenceTransformerEmbedder(),
                Path(args.db).with_suffix(".embcache.db"),
            )
        except Exception as e:
            print(f"[warn] no embedding model ({e}); BM25-only", file=sys.stderr)

    reranker = None
    if args.rerank:
        try:
            from repograg.reranker import CrossEncoderReranker
            reranker = CrossEncoderReranker()
        except Exception as e:
            print(f"[warn] no reranker model ({e}); skipping rerank", file=sys.stderr)

    hits, rr_sum = 0, 0.0
    misses: list[str] = []
    for q in questions:
        results = retrieve(
            store, embedder, q["query"], k=args.k,
            expand_graph=not args.no_graph,
            reranker=reranker,
        )
        rank = next(
            (i + 1 for i, r in enumerate(results) if matches(r.chunk, q["expected"])),
            None,
        )
        if rank is not None:
            hits += 1
            rr_sum += 1.0 / rank
        else:
            misses.append(q["query"])

    n = len(questions)
    print(f"questions: {n}")
    print(f"recall@{args.k}: {hits/n:.3f}")
    print(f"MRR:       {rr_sum/n:.3f}")
    if misses:
        print("\nmissed queries:")
        for m in misses:
            print(f"  - {m}")


if __name__ == "__main__":
    main()
