"""Pluggable embedding backends.

Default is a local sentence-transformers model (runs fine on M2 Pro).
A deterministic HashEmbedder exists so tests / CI never need model downloads.
An SQLite-backed cache keyed on chunk hash means identical code is never
re-embedded across runs.
"""

from __future__ import annotations

import hashlib
import sqlite3
import struct
from pathlib import Path
from typing import Protocol


class Embedder(Protocol):
    dim: int

    def embed(self, texts: list[str]) -> list[list[float]]: ...


class HashEmbedder:
    """Deterministic pseudo-embeddings for tests. NOT semantically meaningful."""

    def __init__(self, dim: int = 64):
        self.dim = dim

    def embed(self, texts: list[str]) -> list[list[float]]:
        out = []
        for t in texts:
            h = hashlib.sha256(t.encode()).digest()
            # stretch hash bytes into dim floats in [-1, 1]
            vals = []
            seed = h
            while len(vals) < self.dim:
                seed = hashlib.sha256(seed).digest()
                vals.extend(b / 127.5 - 1.0 for b in seed)
            out.append(vals[: self.dim])
        return out


class SentenceTransformerEmbedder:
    """Local model. Good default: 'jinaai/jina-embeddings-v2-base-code' (dim 768).

    Lighter fallback: 'sentence-transformers/all-MiniLM-L6-v2' (dim 384).
    """

    def __init__(self, model_name: str = "jinaai/jina-embeddings-v2-base-code"):
        import os

        from sentence_transformers import SentenceTransformer  # lazy import

        # REPOGRAG_EMBED_DEVICE=cpu avoids MPS out-of-memory flakes on Macs
        # under memory pressure; unset → sentence-transformers auto-picks.
        device = os.environ.get("REPOGRAG_EMBED_DEVICE") or None
        self.model = SentenceTransformer(
            model_name, trust_remote_code=True, device=device
        )
        self.dim = self.model.get_embedding_dimension()

    def embed(self, texts: list[str]) -> list[list[float]]:
        vecs = self.model.encode(
            texts, batch_size=16, show_progress_bar=False, normalize_embeddings=True
        )
        return [v.tolist() for v in vecs]


class CachedEmbedder:
    """Wraps any embedder with an SQLite cache keyed on text hash."""

    def __init__(self, inner: Embedder, cache_path: str | Path):
        self.inner = inner
        self.dim = inner.dim
        self.conn = sqlite3.connect(str(cache_path))
        self.conn.execute(
            "CREATE TABLE IF NOT EXISTS embed_cache "
            "(text_hash TEXT PRIMARY KEY, dim INTEGER, vec BLOB)"
        )
        self.conn.commit()

    @staticmethod
    def _key(text: str) -> str:
        return hashlib.sha256(text.encode()).hexdigest()

    def embed(self, texts: list[str]) -> list[list[float]]:
        keys = [self._key(t) for t in texts]
        cached: dict[str, list[float]] = {}
        for k in set(keys):
            row = self.conn.execute(
                "SELECT dim, vec FROM embed_cache WHERE text_hash=?", (k,)
            ).fetchone()
            if row and row[0] == self.dim:
                cached[k] = list(struct.unpack(f"{row[0]}f", row[1]))

        missing_idx = [i for i, k in enumerate(keys) if k not in cached]
        if missing_idx:
            new_vecs = self.inner.embed([texts[i] for i in missing_idx])
            for i, vec in zip(missing_idx, new_vecs):
                k = keys[i]
                cached[k] = vec
                self.conn.execute(
                    "INSERT OR REPLACE INTO embed_cache(text_hash,dim,vec) VALUES(?,?,?)",
                    (k, self.dim, struct.pack(f"{len(vec)}f", *vec)),
                )
            self.conn.commit()

        return [cached[k] for k in keys]
