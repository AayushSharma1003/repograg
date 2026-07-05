"""Cross-encoder re-ranking of retrieval candidates.

A cross-encoder scores (query, chunk) pairs jointly — far more accurate than
bi-encoder similarity, but too slow to run over the whole index. So we run it
only on the top candidates coming out of hybrid retrieval, then return the
re-ordered top-k.

Default model: BAAI/bge-reranker-base (~280M params, runs locally).
"""

from __future__ import annotations

from typing import Protocol


class Reranker(Protocol):
    def score(self, query: str, texts: list[str]) -> list[float]:
        """Relevance score for each (query, text) pair. Higher = more relevant."""
        ...


class CrossEncoderReranker:
    def __init__(self, model_name: str = "BAAI/bge-reranker-base"):
        from sentence_transformers import CrossEncoder  # lazy import

        self.model = CrossEncoder(model_name)

    def score(self, query: str, texts: list[str]) -> list[float]:
        if not texts:
            return []
        preds = self.model.predict(
            [(query, t) for t in texts], show_progress_bar=False
        )
        return [float(p) for p in preds]
