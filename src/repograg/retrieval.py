"""Retrieval: query routing → hybrid search (RRF fusion) → graph expansion.

Routing (cheap, no LLM call):
  - Query contains backticked/CamelCase/snake_case identifiers → symbol-heavy
    → weight BM25 higher.
  - Otherwise conceptual → weight dense higher.

Fusion: Reciprocal Rank Fusion (RRF) — robust, no score normalization needed.
Expansion: for top results, pull chunks for symbols they call (1 hop, capped).
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass

from .embedder import Embedder
from .store import ChunkStore

IDENTIFIER_RE = re.compile(
    r"`[^`]+`"                 # backticked
    r"|\b[a-z]+_[a-z0-9_]+\b"  # snake_case
    r"|\b[a-z]+[A-Z][A-Za-z0-9]*\b"  # camelCase
    r"|\b[A-Z][a-z0-9]+[A-Z][A-Za-z0-9]*\b"  # PascalCase
)

RRF_K = 60  # standard RRF constant


@dataclass
class RetrievalResult:
    chunk: dict
    score: float
    sources: list[str]      # which retrievers surfaced it: bm25 / dense / graph


def classify_query(query: str) -> str:
    """'symbol' if the query names concrete identifiers, else 'conceptual'."""
    return "symbol" if IDENTIFIER_RE.search(query) else "conceptual"


def _rrf_fuse(
    ranked_lists: dict[str, list[dict]], weights: dict[str, float]
) -> list[RetrievalResult]:
    scores: dict[int, float] = {}
    chunk_by_id: dict[int, dict] = {}
    sources: dict[int, list[str]] = {}
    for source, results in ranked_lists.items():
        w = weights.get(source, 1.0)
        for rank, chunk in enumerate(results):
            cid = chunk["id"]
            scores[cid] = scores.get(cid, 0.0) + w / (RRF_K + rank + 1)
            chunk_by_id[cid] = chunk
            sources.setdefault(cid, []).append(source)
    fused = [
        RetrievalResult(chunk=chunk_by_id[cid], score=s, sources=sources[cid])
        for cid, s in scores.items()
    ]
    fused.sort(key=lambda r: r.score, reverse=True)
    return fused


def retrieve(
    store: ChunkStore,
    embedder: Embedder | None,
    query: str,
    k: int = 5,
    candidates: int = 20,
    expand_graph: bool = True,
    max_expansion: int = 3,
    reranker=None,
) -> list[RetrievalResult]:
    """Hybrid retrieval with query-aware weighting and 1-hop expansion.

    If embedder is None, falls back to BM25-only (useful before embeddings
    are built, and for symbol lookups). If a reranker is given, the fused
    top-`candidates` are re-scored with it before cutting to top-k.
    """
    mode = classify_query(query)

    ranked: dict[str, list[dict]] = {"bm25": store.bm25_search(query, k=candidates)}
    if embedder is not None:
        qvec = embedder.embed([query])[0]
        ranked["dense"] = store.vector_search(qvec, k=candidates)

    weights = (
        {"bm25": 1.5, "dense": 0.8}
        if mode == "symbol"
        else {"bm25": 0.7, "dense": 1.5}
    )
    fused = _rrf_fuse(ranked, weights)[:candidates]

    if reranker is not None and fused:
        texts = [
            f"{r.chunk['header']}\n{r.chunk['text']}" if r.chunk.get("header")
            else r.chunk["text"]
            for r in fused
        ]
        rerank_scores = reranker.score(query, texts)
        for r, s in zip(fused, rerank_scores):
            r.score = s
            r.sources.append("rerank")
        fused.sort(key=lambda r: r.score, reverse=True)

    fused = fused[:k]

    if expand_graph and fused:
        seen_ids = {r.chunk["id"] for r in fused}
        called: list[str] = []
        for r in fused[:2]:  # expand only from the top hits
            called.extend(json.loads(r.chunk.get("calls") or "[]"))
        expansion = [
            c for c in store.lookup_symbols(called, limit=max_expansion * 2)
            if c["id"] not in seen_ids
        ][:max_expansion]
        tail_score = fused[-1].score * 0.5 if fused else 0.0
        fused.extend(
            RetrievalResult(chunk=c, score=tail_score, sources=["graph"])
            for c in expansion
        )

    return fused


def format_context(results: list[RetrievalResult]) -> str:
    """Render retrieved chunks into an LLM-ready context block with citations."""
    blocks = []
    for r in results:
        c = r.chunk
        loc = f"{c['file_path']}:{c['start_line']}-{c['end_line']}"
        blocks.append(f"<chunk loc=\"{loc}\" via=\"{'+'.join(r.sources)}\">\n{c['text']}\n</chunk>")
    return "\n\n".join(blocks)
