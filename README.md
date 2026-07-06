---
title: RepogRAG
emoji: 🔍
colorFrom: blue
colorTo: purple
sdk: docker
app_port: 7860
pinned: false
---

# repograg

Codebase RAG: point it at a repo, ask questions, get answers with exact `file:line` citations — in a web UI with a Monaco code viewer that jumps straight to the cited lines.

The demo above comes pre-loaded with this repo and express.js, so you can query either without setting anything up. First request after idle may take 30-60 seconds while the container warms.

## What makes this different from generic RAG

- **AST-aware chunking** (tree-sitter): chunks are functions, classes, and methods — never mid-function splits. Leading comments and docstrings travel with their code. Python, JavaScript, and TypeScript/TSX supported; adding a language is one registry entry.
- **Single-file index**: SQLite with FTS5 for BM25 and sqlite-vec for dense vectors, both in one portable `.db` file. No separate vector database service to run.
- **Query routing**: symbol-shaped queries (backticked names, camelCase, snake_case) lean on BM25; conceptual queries lean on dense retrieval. Reciprocal Rank Fusion merges the two, so there's no score normalization to tune.
- **Cross-encoder re-ranking**: `bge-reranker-base` re-scores the fused top-20 before returning the final top-k.
- **1-hop call-graph expansion**: when a chunk is retrieved, the definitions of functions it calls come along too, since a single function rarely answers "how does X work" on its own.
- **Incremental indexing**: `git diff` since the last indexed commit means only changed files get re-chunked. Content-hash dedup keeps unchanged chunks from being re-embedded, and the embedding cache persists across runs.
- **LLM answers with validated citations**: every claim carries a `[file:start-end]` marker. Citations get checked against the actual retrieved chunks — fabricated ones are rejected, and uncited answers get one corrective retry.
- **Eval harness from day one**: recall@k and MRR over a labeled question set, so every retrieval change gets a number, not a vibe.

## Evaluation

Ablation on this repo's own source, 8-question set, k=5:

| Config | recall@5 | MRR |
|---|---|---|
| BM25 only | 0.875 | 0.348 |
| Hybrid (BM25 + dense, RRF) | **1.000** | **0.844** |
| Hybrid + cross-encoder rerank | 1.000 | 0.719 |

Hybrid retrieval rescues the one conceptual query BM25 misses ("how are query types classified before retrieval"). Reranking keeps perfect recall but doesn't beat plain hybrid's MRR on a set this small — worth re-testing on a larger question set.

## Architecture

Two phases share the same store:

**Indexing** — a repo is walked, filtered, and chunked semantically by tree-sitter; each chunk is embedded and written to a single SQLite file that holds both the FTS5 keyword index and the sqlite-vec vector index.

**Query** — each question is routed by shape (symbol vs. conceptual), sent through BM25 and dense retrieval in parallel, merged with Reciprocal Rank Fusion, optionally re-ranked by a cross-encoder, and expanded one hop along the call graph. Retrieved chunks are handed to Gemini, which writes an answer where every claim is tagged with the file and lines it came from — invalid citations get one retry. FastAPI serves this through a React frontend where clicking any citation opens the file in an embedded Monaco editor and highlights the cited lines. Panels are drag-resizable, and a separate Graph tab renders the call relationships between files (click to drill into a single file's function graph).

## Beyond the showcase repos

- **Paste a GitHub URL** in the top bar to index any public repo on demand. Backend shallow-clones it, runs the same chunk → embed → store pipeline, and it appears in the dropdown when it's ready. Enforced budgets — pre-clone size check, clone timeout, tree-size cap, chunk cap, overall job deadline — each with a specific error message. These repos live on ephemeral storage and disappear when the container restarts (that's by design; the baked-in showcase repos are the persistent ones).
- **Jupyter notebooks** (`.ipynb`) are chunked cell-by-cell: each code cell is one chunk, markdown cells are prepended to the following code cell as context, and cell outputs (stdout, base64 image blobs) are excluded from the index.

## Run it locally

```bash
python3 -m venv venv && source venv/bin/activate
pip install -r requirements.txt
cd frontend && npm install && npm run build && cd ..

# CLI
PYTHONPATH=src python3 -m repograg.cli index /path/to/repo --db myrepo.db
PYTHONPATH=src python3 -m repograg.cli query "how does the websocket reconnect" --db myrepo.db --rerank

# Web app
PYTHONPATH=src python3 -m repograg.cli index . --db indexes/repograg.db
PYTHONPATH=src venv/bin/uvicorn repograg.server:app --port 8000
```

`--no-embed` runs BM25-only with no embedding model download. Set `GEMINI_API_KEY` (free tier from [Google AI Studio](https://aistudio.google.com/apikey)) to enable LLM-generated answers with `gemini-2.5-flash-lite`; without it the UI still shows retrieval results with clickable citations. Override the model with `REPOGRAG_ANSWER_MODEL`.

## Tests

```bash
PYTHONPATH=src python3 -m pytest tests/ -q
```
