import textwrap
from pathlib import Path

import pytest

from repograg.chunker import chunk_file
from repograg.embedder import HashEmbedder, CachedEmbedder
from repograg.store import ChunkStore
from repograg.retrieval import retrieve, classify_query

SAMPLE = textwrap.dedent('''
    def expected_score(ra, rb):
        """Elo expected score for player A given both ratings."""
        return 1 / (1 + 10 ** ((rb - ra) / 400))

    def update_elo(ratings, a, b, result, k=32):
        """Update ratings dict in place after a match result."""
        ea = expected_score(ratings.get(a, 1500), ratings.get(b, 1500))
        ratings[a] = ratings.get(a, 1500) + k * (result - ea)

    def render_leaderboard(ratings):
        """Sort and pretty-print the ratings table."""
        return sorted(ratings.items(), key=lambda kv: -kv[1])
''')


@pytest.fixture
def indexed(tmp_path: Path):
    f = tmp_path / "elo.py"
    f.write_text(SAMPLE)
    chunks = chunk_file(f, repo_root=tmp_path)
    emb = HashEmbedder(dim=64)
    store = ChunkStore(tmp_path / "idx.db", embedding_dim=64)
    store.add_chunks(chunks, emb.embed([c.embed_text for c in chunks]))
    return store, emb, chunks


def test_dedup_on_rehash(indexed):
    store, emb, chunks = indexed
    n = store.add_chunks(chunks, emb.embed([c.embed_text for c in chunks]))
    assert n == 0  # nothing re-inserted


def test_embedding_backfill_for_existing_chunks(tmp_path: Path):
    f = tmp_path / "elo.py"
    f.write_text(SAMPLE)
    chunks = chunk_file(f, repo_root=tmp_path)
    emb = HashEmbedder(dim=64)
    store = ChunkStore(tmp_path / "idx.db", embedding_dim=64)

    # First pass: no embeddings (simulates --no-embed indexing)
    assert store.add_chunks(chunks) == len(chunks)
    vec_count = store.conn.execute("SELECT COUNT(*) c FROM chunks_vec").fetchone()["c"]
    assert vec_count == 0

    # Second pass with embeddings: chunks are deduped, vectors backfilled
    vectors = emb.embed([c.embed_text for c in chunks])
    assert store.add_chunks(chunks, vectors) == 0
    vec_count = store.conn.execute("SELECT COUNT(*) c FROM chunks_vec").fetchone()["c"]
    assert vec_count == len(chunks)
    results = store.vector_search(vectors[0], k=3)
    assert results

    # Third pass: chunks and vectors both exist — nothing changes
    assert store.add_chunks(chunks, vectors) == 0
    vec_count = store.conn.execute("SELECT COUNT(*) c FROM chunks_vec").fetchone()["c"]
    assert vec_count == len(chunks)


def test_duplicate_chunks_in_one_batch(tmp_path: Path):
    f = tmp_path / "elo.py"
    f.write_text(SAMPLE)
    chunks = chunk_file(f, repo_root=tmp_path)
    emb = HashEmbedder(dim=64)
    store = ChunkStore(tmp_path / "idx.db", embedding_dim=64)

    doubled = chunks + chunks  # same batch contains duplicates
    vectors = emb.embed([c.embed_text for c in doubled])
    assert store.add_chunks(doubled, vectors) == len(chunks)
    assert store.count() == len(chunks)


def test_bm25_finds_symbol(indexed):
    store, _, _ = indexed
    results = store.bm25_search("update_elo")
    assert results
    assert results[0]["name"] == "update_elo"


def test_query_routing():
    assert classify_query("where is `update_elo` defined") == "symbol"
    assert classify_query("where is updateElo defined") == "symbol"
    assert classify_query("how does the rating system work") == "conceptual"


def test_hybrid_retrieve_symbol(indexed):
    store, emb, _ = indexed
    results = retrieve(store, emb, "update_elo function", k=3)
    names = [r.chunk["name"] for r in results]
    assert "update_elo" in names


def test_graph_expansion_pulls_callee(indexed):
    store, emb, _ = indexed
    results = retrieve(store, emb, "update_elo", k=1, expand_graph=True)
    names = {r.chunk["name"] for r in results}
    # update_elo calls expected_score → expansion should surface it
    assert "expected_score" in names
    graph_hits = [r for r in results if r.sources == ["graph"]]
    assert graph_hits


def test_bm25_only_mode(indexed):
    store, _, _ = indexed
    results = retrieve(store, None, "render_leaderboard", k=3)
    assert any(r.chunk["name"] == "render_leaderboard" for r in results)


def test_delete_file_chunks(indexed):
    store, _, _ = indexed
    before = store.count()
    store.delete_file_chunks("elo.py")
    assert store.count() == 0 < before
    # FTS index also cleared
    assert store.bm25_search("update_elo") == []


def test_reranker_reorders_candidates(indexed):
    store, emb, _ = indexed

    class FavorLeaderboard:
        """Fake cross-encoder: scores chunks mentioning 'leaderboard' highest."""

        def score(self, query, texts):
            return [1.0 if "render_leaderboard" in t else 0.0 for t in texts]

    results = retrieve(
        store, emb, "elo rating", k=3, expand_graph=False,
        reranker=FavorLeaderboard(),
    )
    assert results
    assert results[0].chunk["name"] == "render_leaderboard"
    assert "rerank" in results[0].sources


def test_embed_cache(tmp_path):
    calls = {"n": 0}

    class Counting(HashEmbedder):
        def embed(self, texts):
            calls["n"] += len(texts)
            return super().embed(texts)

    cached = CachedEmbedder(Counting(dim=32), tmp_path / "cache.db")
    cached.embed(["hello", "world"])
    cached.embed(["hello", "world", "new"])
    assert calls["n"] == 3  # only "new" hit the model the second time
