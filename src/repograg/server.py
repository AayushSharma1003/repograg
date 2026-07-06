"""FastAPI backend: query pre-indexed repos, browse files, get cited answers.

Repos are declared in a manifest (indexes/showcase.json):
[
  {"id": "repograg", "name": "RepogRAG", "description": "...",
   "db": "repograg.db", "root": "/abs/path/to/repo"}
]
`db` is resolved relative to the manifest's directory. `root` points at the
source tree used for the file viewer; repos indexed elsewhere can omit it
(file browsing is then disabled for that repo).

Run:  PYTHONPATH=src uvicorn repograg.server:app --port 8000
Env:  REPOGRAG_INDEX_DIR (default ./indexes), GEMINI_API_KEY (optional,
      enables LLM answers).
"""

from __future__ import annotations

import json
import os
import sys
import threading
from collections import OrderedDict
from pathlib import Path

from fastapi import BackgroundTasks, FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from . import dynamic_index as dyn
from .graph import build_file_detail_graph, build_file_graph
from .retrieval import classify_query, retrieve
from .store import ChunkStore

INDEX_DIR = Path(os.environ.get("REPOGRAG_INDEX_DIR", "indexes")).resolve()
# Dynamic repos live on ephemeral storage: on HF Spaces they vanish on
# container restart by design. See dynamic_index.py.
DYNAMIC_DIR = Path(os.environ.get("REPOGRAG_DYNAMIC_DIR", "dynamic_repos")).resolve()
MAX_CONCURRENT_INDEX_JOBS = 2
FRONTEND_DIST = Path(__file__).resolve().parents[2] / "frontend" / "dist"
QUERY_CACHE_SIZE = 256

app = FastAPI(title="RepogRAG", version="1.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"], allow_methods=["*"], allow_headers=["*"],
)


# --------------------------------------------------------------------- state
class RepoHandle:
    def __init__(self, meta: dict, db_path: Path):
        self.meta = meta
        self.db_path = db_path
        self.root = Path(meta["root"]).resolve() if meta.get("root") else None
        self._local = threading.local()

    @property
    def store(self) -> ChunkStore:
        # sqlite connections aren't thread-safe → one per worker thread
        if not hasattr(self._local, "store"):
            self._local.store = ChunkStore(self.db_path)
        return self._local.store


class AppState:
    def __init__(self):
        self.repos: dict[str, RepoHandle] = {}
        self.embedder = None
        self.embedder_failed = False
        self.answerer = None
        self.answerer_checked = False
        self.query_cache: OrderedDict[tuple, dict] = OrderedDict()
        self.lock = threading.Lock()
        self.jobs = dyn.JobRegistry()

    def load_manifest(self, index_dir: Path) -> None:
        manifest = index_dir / "showcase.json"
        if not manifest.exists():
            return
        for meta in json.loads(manifest.read_text()):
            db_path = (index_dir / meta["db"]).resolve()
            if db_path.exists():
                self.repos[meta["id"]] = RepoHandle(meta, db_path)

    def get_embedder(self):
        """Load the embedding model once; degrade to BM25-only on failure."""
        with self.lock:
            if self.embedder is None and not self.embedder_failed:
                try:
                    from .embedder import CachedEmbedder, SentenceTransformerEmbedder
                    self.embedder = CachedEmbedder(
                        SentenceTransformerEmbedder(),
                        INDEX_DIR / "embcache.db",
                    )
                except Exception as e:
                    print(f"[warn] embedder unavailable ({e}); BM25-only", file=sys.stderr)
                    self.embedder_failed = True
            return self.embedder

    def get_answerer(self):
        with self.lock:
            if not self.answerer_checked:
                self.answerer_checked = True
                if os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY"):
                    from .answer import build_generator
                    self.answerer = build_generator()
            return self.answerer


state = AppState()
state.load_manifest(INDEX_DIR)


def _get_repo(repo_id: str) -> RepoHandle:
    repo = state.repos.get(repo_id)
    if repo is None:
        raise HTTPException(404, f"unknown repo '{repo_id}'")
    return repo


def _cache_get(key: tuple) -> dict | None:
    with state.lock:
        if key in state.query_cache:
            state.query_cache.move_to_end(key)
            return state.query_cache[key]
    return None


def _cache_put(key: tuple, value: dict) -> None:
    with state.lock:
        state.query_cache[key] = value
        state.query_cache.move_to_end(key)
        while len(state.query_cache) > QUERY_CACHE_SIZE:
            state.query_cache.popitem(last=False)


# ----------------------------------------------------------------------- api
class QueryRequest(BaseModel):
    repo: str
    query: str = Field(min_length=1, max_length=2000)
    k: int = Field(default=5, ge=1, le=20)
    answer: bool = True


@app.get("/api/health")
def health():
    return {"status": "ok", "repos": len(state.repos)}


@app.get("/api/repos")
def list_repos():
    return [
        {
            "id": rid,
            "name": r.meta.get("name", rid),
            "description": r.meta.get("description", ""),
            "chunks": r.store.count(),
            "browsable": r.root is not None,
        }
        for rid, r in state.repos.items()
    ]


@app.post("/api/query")
def query(req: QueryRequest):
    repo = _get_repo(req.repo)
    answerer = state.get_answerer() if req.answer else None
    cache_key = (req.repo, req.query.strip().lower(), req.k, answerer is not None)
    if (cached := _cache_get(cache_key)) is not None:
        return {**cached, "cached": True}

    embedder = state.get_embedder()
    results = retrieve(repo.store, embedder, req.query, k=req.k)

    payload_results = []
    for r in results:
        c = r.chunk
        payload_results.append({
            "file_path": c["file_path"],
            "start_line": c["start_line"],
            "end_line": c["end_line"],
            "name": c["name"],
            "parent": c["parent"],
            "kind": c["kind"],
            "language": c["language"],
            "snippet": c["text"][:600],
            "sources": r.sources,
            "score": r.score,
        })

    answer_payload = None
    if answerer is not None and results:
        try:
            answer_payload = answerer.answer(req.query, results).as_dict()
        except Exception as e:
            print(f"[warn] answer generation failed: {e}", file=sys.stderr)

    payload = {
        "route": classify_query(req.query),
        "results": payload_results,
        "answer": answer_payload,
        "answer_available": answerer is not None,
        "dense_available": embedder is not None,
        "cached": False,
    }
    _cache_put(cache_key, payload)
    return payload


class FromUrlRequest(BaseModel):
    url: str = Field(min_length=1, max_length=500)


def _job_embedder():
    """Embedder for a background index job, built inside the job thread.

    Reuses the (expensive) shared model but wraps it in a job-local cache
    connection, since sqlite connections can't cross threads.
    """
    shared = state.get_embedder()
    if shared is None:
        return None
    inner = getattr(shared, "inner", shared)
    from .embedder import CachedEmbedder
    return CachedEmbedder(inner, DYNAMIC_DIR / "embcache.db")


def _run_dynamic_job(job: dyn.Job, owner: str, repo_name: str) -> None:
    try:
        DYNAMIC_DIR.mkdir(parents=True, exist_ok=True)
        meta, db_path = dyn.run_job(
            job, owner, repo_name, DYNAMIC_DIR, _job_embedder()
        )
        with state.lock:
            state.repos[meta["id"]] = RepoHandle(meta, db_path)
        job.repo_id = meta["id"]
        job.status = "done"
    except dyn.DynamicIndexError as e:
        job.status = "error"
        job.error = str(e)
    except Exception as e:
        print(f"[warn] dynamic index job failed: {e!r}", file=sys.stderr)
        job.status = "error"
        job.error = "internal error while indexing — see server logs"


@app.post("/api/repos/from-url")
def repos_from_url(req: FromUrlRequest, background: BackgroundTasks):
    try:
        owner, repo_name = dyn.parse_github_url(req.url)
    except ValueError as e:
        raise HTTPException(400, str(e))
    if state.jobs.running_count() >= MAX_CONCURRENT_INDEX_JOBS:
        raise HTTPException(429, "too many repos being indexed right now — try again in a minute")
    job = state.jobs.create(req.url)
    background.add_task(_run_dynamic_job, job, owner, repo_name)
    return {"job_id": job.id}


@app.get("/api/repos/from-url/{job_id}")
def repos_from_url_status(job_id: str):
    job = state.jobs.get(job_id)
    if job is None:
        raise HTTPException(404, f"unknown job '{job_id}'")
    return job.as_dict()


@app.get("/api/graph")
def get_graph(repo: str, file: str | None = None):
    handle = _get_repo(repo)
    rows = [
        dict(r)
        for r in handle.store.conn.execute(
            "SELECT file_path, name, parent, kind, start_line, end_line, calls "
            "FROM chunks"
        ).fetchall()
    ]
    if file is not None:
        if not any(r["file_path"] == file for r in rows):
            raise HTTPException(404, f"no such file in index: {file}")
        return {"level": "file", "file": file, **build_file_detail_graph(rows, file)}
    return {"level": "repo", **build_file_graph(rows)}


@app.get("/api/files")
def list_files(repo: str):
    handle = _get_repo(repo)
    rows = handle.store.conn.execute(
        "SELECT DISTINCT file_path FROM chunks ORDER BY file_path"
    ).fetchall()
    return {"files": [r["file_path"] for r in rows]}


@app.get("/api/file")
def get_file(repo: str, path: str):
    handle = _get_repo(repo)
    if handle.root is None:
        raise HTTPException(404, "file browsing not available for this repo")
    target = (handle.root / path).resolve()
    try:
        target.relative_to(handle.root)
    except ValueError:
        raise HTTPException(400, "path escapes repo root")
    if not target.is_file():
        raise HTTPException(404, f"no such file: {path}")
    try:
        content = target.read_text(errors="replace")
    except OSError:
        raise HTTPException(500, "could not read file")
    return {"path": path, "content": content}


# ------------------------------------------------------------------ frontend
if FRONTEND_DIST.is_dir():
    app.mount("/", StaticFiles(directory=FRONTEND_DIST, html=True), name="frontend")
