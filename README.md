# repograg

Codebase RAG: point it at a repo, ask questions, get answers with exact `file:line` citations — in a web UI with a Monaco code viewer that jumps straight to the cited lines.

Not a "chat with your PDF" clone — this is retrieval built for code:

- **AST-aware chunking** (tree-sitter): chunks are functions/classes/methods, never mid-function splits. Leading comments/docstrings travel with their code. Python, JavaScript, TypeScript/TSX supported; more languages are one registry entry away.
- **Single-file index**: SQLite with FTS5 (BM25) + sqlite-vec (dense vectors). No vector DB service — the whole index is one portable `.db`.
- **Query routing**: symbol-shaped queries (`update_elo`, `camelCase`) weight BM25 higher; conceptual queries ("how does matchmaking work") weight dense higher. RRF fusion, no score normalization headaches.
- **Cross-encoder re-ranking** (optional): bge-reranker-base re-scores the fused top-20 before returning top-k.
- **1-hop call-graph expansion**: retrieved chunks pull in the definitions of functions they call (capped), because a function alone rarely answers "how does X work".
- **Incremental indexing**: `git diff` since last indexed commit → only changed files re-chunked; content-hash dedup means unchanged chunks are never re-embedded. Embedding cache persists across runs.
- **LLM answers with enforced citations**: every claim carries `[file:start-end]`; citations are validated against the retrieved chunks (fabricated ones are rejected, uncited answers get one corrective retry).
- **Eval harness from day one**: recall@k + MRR over a labeled question set, so every retrieval change gets a number.

## Setup

```bash
python3 -m venv venv && source venv/bin/activate
pip install -r requirements.txt        # includes sentence-transformers, fastapi, anthropic
cd frontend && npm install && npm run build && cd ..
```

Dense retrieval uses `jinaai/jina-embeddings-v2-base-code` (768-dim, local). BM25-only works with no model download (`--no-embed`).

## CLI

```bash
# index a repo (full first time, incremental after)
PYTHONPATH=src python3 -m repograg.cli index /path/to/repo --db myrepo.db

# query it
PYTHONPATH=src python3 -m repograg.cli query "how does the websocket reconnect" --db myrepo.db
PYTHONPATH=src python3 -m repograg.cli query "where is \`update_elo\` defined" --db myrepo.db --rerank

# --no-embed = BM25-only mode (no model download needed)
```

## Web app

```bash
# 1. build indexes for the repos you want to serve (manifest: indexes/showcase.json)
PYTHONPATH=src python3 -m repograg.cli index . --db indexes/repograg.db

# 2. run the server (serves the built frontend at http://localhost:8000)
PYTHONPATH=src venv/bin/uvicorn repograg.server:app --port 8000

# optional: export ANTHROPIC_API_KEY=... to enable LLM answers (claude-opus-4-8);
# without it the UI shows retrieval results only.
```

Endpoints: `GET /api/repos`, `POST /api/query` (LRU query cache), `GET /api/files`, `GET /api/file`. The frontend (Vite + React + Monaco) has a chat panel, a file tree, and a code viewer — clicking any citation or result card opens the file and highlights the cited lines.

## Evaluation

```bash
PYTHONPATH=src python3 eval/run_eval.py eval/questions.self.json --db /tmp/self.db [--no-embed] [--no-graph] [--rerank]
```

Ablation on this repo's own source (8-question set, k=5):

| Config | recall@5 | MRR |
|---|---|---|
| BM25 only | 0.875 | 0.348 |
| Hybrid (BM25 + dense, RRF) | **1.000** | **0.844** |
| Hybrid + cross-encoder rerank | 1.000 | 0.719 |

Hybrid rescues the conceptual query BM25 misses ("how are query types classified before retrieval"). The reranker keeps perfect recall but doesn't beat plain hybrid's MRR on this small set — worth re-testing on a bigger question set.

## Architecture

```
repo ──▶ ingest.py ──▶ chunker.py ──▶ store.py (SQLite: FTS5 + vec0)
         (walk+filter)  (tree-sitter)        ▲
                                             │
query ──▶ retrieval.py ──────────────────────┘
          route → BM25 + dense → RRF fuse → [rerank] → graph expand
                                             │
                                             ▼
                    answer.py (Claude, validated file:line citations)
                                             │
                                             ▼
        server.py (FastAPI + query cache) ──▶ frontend/ (React + Monaco)
```

## Tests

```bash
PYTHONPATH=src python3 -m pytest tests/ -q     # 30 tests
```

## Roadmap

- [x] Local embedding model wired in (`jinaai/jina-embeddings-v2-base-code`)
- [x] Cross-encoder re-ranking (bge-reranker-base) on top-20 candidates
- [x] LLM answer generation (Claude API) with enforced `file:line` citations
- [x] FastAPI backend + query cache
- [x] React frontend: chat + file tree + Monaco viewer with citation jump
- [x] TypeScript/TSX chunking (tree-sitter-typescript)
- [x] Pre-indexed showcase repos for instant demo (repograg + express)
- [ ] "Index your own repo" flow with progress bar
- [ ] Deploy (Render/Fly): single service, indexes shipped as artifacts
