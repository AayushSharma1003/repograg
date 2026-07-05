"""Single-file index: SQLite with FTS5 (BM25) + sqlite-vec (dense vectors).

The whole index is one portable .db file — no separate vector DB process.
Incremental indexing works via chunk content hashes: unchanged chunks are
never re-embedded.
"""

from __future__ import annotations

import json
import sqlite3
import struct
from pathlib import Path

import sqlite_vec

from .chunker import Chunk

SCHEMA = """
CREATE TABLE IF NOT EXISTS chunks (
    id INTEGER PRIMARY KEY,
    chunk_hash TEXT UNIQUE NOT NULL,
    file_path TEXT NOT NULL,
    language TEXT NOT NULL,
    kind TEXT NOT NULL,
    name TEXT NOT NULL,
    parent TEXT NOT NULL,
    start_line INTEGER NOT NULL,
    end_line INTEGER NOT NULL,
    text TEXT NOT NULL,
    header TEXT NOT NULL,
    calls TEXT NOT NULL DEFAULT '[]'
);

CREATE INDEX IF NOT EXISTS idx_chunks_file ON chunks(file_path);
CREATE INDEX IF NOT EXISTS idx_chunks_name ON chunks(name);

CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(
    name, header, text,
    content='chunks', content_rowid='id',
    tokenize="unicode61 tokenchars '_'"
);

CREATE TABLE IF NOT EXISTS meta (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
);
"""

VEC_TABLE_TMPL = """
CREATE VIRTUAL TABLE IF NOT EXISTS chunks_vec USING vec0(
    chunk_id INTEGER PRIMARY KEY,
    embedding float[{dim}]
);
"""


def _serialize_f32(vec: list[float]) -> bytes:
    return struct.pack(f"{len(vec)}f", *vec)


class ChunkStore:
    def __init__(self, db_path: str | Path, embedding_dim: int = 768):
        self.db_path = str(db_path)
        self.dim = embedding_dim
        self.conn = sqlite3.connect(self.db_path)
        self.conn.row_factory = sqlite3.Row
        self.conn.enable_load_extension(True)
        sqlite_vec.load(self.conn)
        self.conn.enable_load_extension(False)
        self.conn.executescript(SCHEMA)
        self.conn.execute(VEC_TABLE_TMPL.format(dim=self.dim))
        self.conn.commit()

    # ------------------------------------------------------------------ meta
    def get_meta(self, key: str) -> str | None:
        row = self.conn.execute("SELECT value FROM meta WHERE key=?", (key,)).fetchone()
        return row["value"] if row else None

    def set_meta(self, key: str, value: str) -> None:
        self.conn.execute(
            "INSERT INTO meta(key,value) VALUES(?,?) "
            "ON CONFLICT(key) DO UPDATE SET value=excluded.value",
            (key, value),
        )
        self.conn.commit()

    # ---------------------------------------------------------------- chunks
    def existing_hashes(self) -> set[str]:
        return {r["chunk_hash"] for r in self.conn.execute("SELECT chunk_hash FROM chunks")}

    def delete_file_chunks(self, file_path: str) -> None:
        ids = [
            r["id"]
            for r in self.conn.execute(
                "SELECT id FROM chunks WHERE file_path=?", (file_path,)
            )
        ]
        for cid in ids:
            self.conn.execute("DELETE FROM chunks_vec WHERE chunk_id=?", (cid,))
            self.conn.execute(
                "INSERT INTO chunks_fts(chunks_fts, rowid, name, header, text) "
                "SELECT 'delete', id, name, header, text FROM chunks WHERE id=?",
                (cid,),
            )
            self.conn.execute("DELETE FROM chunks WHERE id=?", (cid,))
        self.conn.commit()

    def add_chunks(
        self, chunks: list[Chunk], embeddings: list[list[float]] | None = None
    ) -> int:
        """Insert chunks (skipping ones whose hash already exists).

        embeddings must align 1:1 with chunks if provided. Returns number inserted.
        Chunks that already exist but have no row in chunks_vec (e.g. from a
        prior --no-embed run) get their embeddings backfilled.
        """
        if embeddings is not None and len(embeddings) != len(chunks):
            raise ValueError("embeddings must align 1:1 with chunks")
        known = {
            r["chunk_hash"]: r["id"]
            for r in self.conn.execute("SELECT chunk_hash, id FROM chunks")
        }
        embedded_ids = {
            r["chunk_id"]
            for r in self.conn.execute("SELECT chunk_id FROM chunks_vec")
        }
        inserted = 0
        for i, c in enumerate(chunks):
            if c.chunk_hash in known:
                existing_id = known[c.chunk_hash]
                if embeddings is not None and existing_id not in embedded_ids:
                    self.conn.execute(
                        "INSERT INTO chunks_vec(chunk_id, embedding) VALUES(?,?)",
                        (existing_id, _serialize_f32(embeddings[i])),
                    )
                    embedded_ids.add(existing_id)
                continue
            cur = self.conn.execute(
                "INSERT INTO chunks(chunk_hash,file_path,language,kind,name,parent,"
                "start_line,end_line,text,header,calls) VALUES(?,?,?,?,?,?,?,?,?,?,?)",
                (
                    c.chunk_hash, c.file_path, c.language, c.kind, c.name, c.parent,
                    c.start_line, c.end_line, c.text, c.header, json.dumps(c.calls),
                ),
            )
            rowid = cur.lastrowid
            known[c.chunk_hash] = rowid  # dedup within the incoming batch too
            self.conn.execute(
                "INSERT INTO chunks_fts(rowid,name,header,text) VALUES(?,?,?,?)",
                (rowid, c.name, c.header, c.text),
            )
            if embeddings is not None:
                self.conn.execute(
                    "INSERT INTO chunks_vec(chunk_id, embedding) VALUES(?,?)",
                    (rowid, _serialize_f32(embeddings[i])),
                )
                embedded_ids.add(rowid)
            inserted += 1
        self.conn.commit()
        return inserted

    def count(self) -> int:
        return self.conn.execute("SELECT COUNT(*) c FROM chunks").fetchone()["c"]

    # ---------------------------------------------------------------- search
    def bm25_search(self, query: str, k: int = 20) -> list[dict]:
        """FTS5 BM25 search. Query is sanitized into OR'd terms."""
        terms = [t for t in "".join(
            ch if ch.isalnum() or ch == "_" else " " for ch in query
        ).split() if len(t) > 1]
        if not terms:
            return []
        fts_query = " OR ".join(f'"{t}"' for t in terms)
        rows = self.conn.execute(
            "SELECT c.*, bm25(chunks_fts) AS score "
            "FROM chunks_fts JOIN chunks c ON c.id = chunks_fts.rowid "
            "WHERE chunks_fts MATCH ? ORDER BY score LIMIT ?",
            (fts_query, k),
        ).fetchall()
        return [dict(r) for r in rows]

    def vector_search(self, embedding: list[float], k: int = 20) -> list[dict]:
        rows = self.conn.execute(
            "SELECT c.*, v.distance AS score "
            "FROM chunks_vec v JOIN chunks c ON c.id = v.chunk_id "
            "WHERE v.embedding MATCH ? AND v.k = ? ORDER BY v.distance",
            (_serialize_f32(embedding), k),
        ).fetchall()
        return [dict(r) for r in rows]

    def lookup_symbols(self, names: list[str], limit: int = 5) -> list[dict]:
        """Exact symbol-name lookup (for 1-hop call-graph expansion)."""
        results: list[dict] = []
        seen: set[int] = set()
        for n in names:
            for r in self.conn.execute(
                "SELECT * FROM chunks WHERE name=? LIMIT 2", (n,)
            ):
                if r["id"] not in seen:
                    seen.add(r["id"])
                    results.append(dict(r))
                if len(results) >= limit:
                    return results
        return results

    def close(self) -> None:
        self.conn.close()
