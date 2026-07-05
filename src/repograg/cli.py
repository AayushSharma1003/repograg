"""CLI: index a repo, then query it.

Usage:
    python -m repograg.cli index /path/to/repo --db index.db [--no-embed]
    python -m repograg.cli query "how does elo update work" --db index.db
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

from .ingest import chunk_repo, chunk_file, changed_files_since, current_commit, iter_source_files
from .store import ChunkStore
from .retrieval import retrieve, classify_query, format_context


def _get_embedder(no_embed: bool, cache_path: Path):
    if no_embed:
        return None
    try:
        from .embedder import SentenceTransformerEmbedder, CachedEmbedder
        return CachedEmbedder(SentenceTransformerEmbedder(), cache_path)
    except Exception as e:  # model not available → degrade gracefully
        print(f"[warn] embedding model unavailable ({e}); BM25-only mode", file=sys.stderr)
        return None


def cmd_index(args: argparse.Namespace) -> None:
    repo = Path(args.repo).resolve()
    t0 = time.time()
    embedder = _get_embedder(args.no_embed, Path(args.db).with_suffix(".embcache.db"))
    dim = embedder.dim if embedder else 768
    store = ChunkStore(args.db, embedding_dim=dim)

    last_commit = store.get_meta("last_commit")
    head = current_commit(repo)

    if last_commit and head and last_commit != head:
        changed = changed_files_since(repo, last_commit)
    else:
        changed = None

    if changed is not None and store.count() > 0:
        # incremental path
        print(f"Incremental index: {len(changed)} changed files since {last_commit[:8]}")
        chunks = []
        allowed = set(iter_source_files(repo))
        for f in changed:
            rel = str(f.relative_to(repo))
            store.delete_file_chunks(rel)
            if f in allowed and f.exists():
                chunks.extend(chunk_file(f, repo_root=repo))
    else:
        print(f"Full index of {repo}")
        chunks = chunk_repo(repo)

    embeddings = None
    if embedder and chunks:
        print(f"Embedding {len(chunks)} chunks...")
        embeddings = embedder.embed([c.embed_text for c in chunks])

    n = store.add_chunks(chunks, embeddings)
    if head:
        store.set_meta("last_commit", head)
    print(f"Indexed {n} new chunks ({store.count()} total) in {time.time()-t0:.1f}s → {args.db}")


def cmd_query(args: argparse.Namespace) -> None:
    store = ChunkStore(args.db)
    embedder = _get_embedder(args.no_embed, Path(args.db).with_suffix(".embcache.db"))
    reranker = None
    if args.rerank:
        try:
            from .reranker import CrossEncoderReranker
            reranker = CrossEncoderReranker()
        except Exception as e:
            print(f"[warn] reranker unavailable ({e})", file=sys.stderr)
    mode = classify_query(args.query)
    results = retrieve(store, embedder, args.query, k=args.k, reranker=reranker)
    print(f"[route: {mode}] top {len(results)} results:\n")
    for r in results:
        c = r.chunk
        sym = f"{c['parent']}.{c['name']}" if c["parent"] else c["name"]
        print(f"  {c['file_path']}:{c['start_line']}-{c['end_line']}"
              f"  {c['kind']} {sym or '(module)'}  "
              f"[{'+'.join(r.sources)}] score={r.score:.4f}")
    if args.show_context:
        print("\n--- context block ---\n")
        print(format_context(results))


def main() -> None:
    p = argparse.ArgumentParser(prog="repograg")
    sub = p.add_subparsers(dest="cmd", required=True)

    pi = sub.add_parser("index")
    pi.add_argument("repo")
    pi.add_argument("--db", default="index.db")
    pi.add_argument("--no-embed", action="store_true", help="BM25-only (no model)")
    pi.set_defaults(func=cmd_index)

    pq = sub.add_parser("query")
    pq.add_argument("query")
    pq.add_argument("--db", default="index.db")
    pq.add_argument("-k", type=int, default=5)
    pq.add_argument("--no-embed", action="store_true")
    pq.add_argument("--rerank", action="store_true", help="cross-encoder rerank")
    pq.add_argument("--show-context", action="store_true")
    pq.set_defaults(func=cmd_query)

    args = p.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
