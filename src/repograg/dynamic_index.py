"""On-demand indexing of public GitHub repos.

Flow: POST /api/repos/from-url validates the URL and queues a background job
that shallow-clones the repo, chunks + embeds it with the existing pipeline,
and registers the result in the live manifest. The frontend polls
GET /api/repos/from-url/{job_id} for progress.

Budgets (all overridable via env, values chosen for HF Spaces' free CPU):
- pre-clone size check against the GitHub API (best-effort; skipped if the
  API is unreachable or rate-limited)
- hard timeout on `git clone`
- post-clone working-tree size cap
- chunk-count cap and an overall job deadline checked between embed batches

Everything lands under the dynamic dir, which on HF Spaces is EPHEMERAL
storage: dynamically indexed repos intentionally disappear on container
restart. That's a documented property, not a bug.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import threading
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path

from .ingest import chunk_repo
from .store import ChunkStore

# owner: GitHub usernames are 1-39 chars, alnum + hyphen, no leading hyphen.
# repo: alnum + . _ - (GitHub's own rule). Anchored so nothing rides along.
GITHUB_URL_RE = re.compile(
    r"^https?://(?:www\.)?github\.com/"
    r"(?P<owner>[A-Za-z0-9](?:[A-Za-z0-9-]{0,38}))/"
    r"(?P<repo>[A-Za-z0-9._-]{1,100}?)(?:\.git)?/?$"
)

MAX_REPO_API_KB = int(os.environ.get("REPOGRAG_MAX_REPO_KB", 150_000))  # ~150 MB
MAX_TREE_BYTES = int(os.environ.get("REPOGRAG_MAX_TREE_BYTES", 200 * 1024**2))
MAX_CHUNKS = int(os.environ.get("REPOGRAG_MAX_CHUNKS", 5000))
CLONE_TIMEOUT = int(os.environ.get("REPOGRAG_CLONE_TIMEOUT", 120))
JOB_TIMEOUT = int(os.environ.get("REPOGRAG_JOB_TIMEOUT", 600))
EMBED_BATCH = 64


class DynamicIndexError(Exception):
    """User-facing failure; str(exc) is safe to return to the client."""


def parse_github_url(url: str) -> tuple[str, str]:
    """(owner, repo) from a github.com repo URL, or raise ValueError.

    Security boundary: callers must build the clone URL from the returned
    parts, never from the raw input.
    """
    m = GITHUB_URL_RE.match(url.strip())
    if not m:
        raise ValueError(
            "not a GitHub repository URL — expected "
            "https://github.com/<owner>/<repo>"
        )
    repo = m.group("repo")
    if repo in {".", ".."}:
        raise ValueError("invalid repository name")
    return m.group("owner"), repo


def check_repo_size(owner: str, repo: str) -> None:
    """Pre-clone size gate via the GitHub API. Best-effort:

    - 404 → clear error (repo doesn't exist or is private)
    - size over budget → clear error
    - API unreachable / rate-limited → proceed; clone timeout still protects
    """
    import httpx  # runtime dependency of the server already

    try:
        resp = httpx.get(
            f"https://api.github.com/repos/{owner}/{repo}",
            headers={"Accept": "application/vnd.github+json"},
            timeout=10,
            follow_redirects=True,
        )
    except Exception:
        return
    if resp.status_code == 404:
        raise DynamicIndexError(
            f"github.com/{owner}/{repo} not found — is it public?"
        )
    if resp.status_code != 200:
        return  # rate-limited or flaky; let the clone budget decide
    size_kb = resp.json().get("size", 0)
    if size_kb > MAX_REPO_API_KB:
        raise DynamicIndexError(
            f"repository is ~{size_kb // 1024} MB — over the "
            f"{MAX_REPO_API_KB // 1024} MB limit for on-demand indexing"
        )


def clone_repo(owner: str, repo: str, dest: Path) -> None:
    """Shallow-clone into dest. URL is rebuilt from validated parts."""
    clone_url = f"https://github.com/{owner}/{repo}.git"
    env = {**os.environ, "GIT_TERMINAL_PROMPT": "0"}  # fail, don't prompt
    try:
        proc = subprocess.run(
            ["git", "clone", "--depth", "1", "--single-branch", "--no-tags",
             clone_url, str(dest)],
            capture_output=True, text=True, timeout=CLONE_TIMEOUT, env=env,
        )
    except subprocess.TimeoutExpired:
        raise DynamicIndexError(f"clone timed out after {CLONE_TIMEOUT}s")
    if proc.returncode != 0:
        detail = (proc.stderr or "").strip().splitlines()
        raise DynamicIndexError(
            "git clone failed: " + (detail[-1] if detail else "unknown error")
        )


def tree_size_bytes(root: Path) -> int:
    return sum(
        p.stat().st_size for p in root.rglob("*")
        if p.is_file() and ".git" not in p.parts
    )


@dataclass
class Job:
    id: str
    url: str
    status: str = "queued"  # queued | cloning | indexing | done | error
    error: str | None = None
    repo_id: str | None = None
    created: float = field(default_factory=time.time)

    def as_dict(self) -> dict:
        return {
            "job_id": self.id,
            "status": self.status,
            "error": self.error,
            "repo_id": self.repo_id,
        }


class JobRegistry:
    def __init__(self):
        self._jobs: dict[str, Job] = {}
        self._lock = threading.Lock()

    def create(self, url: str) -> Job:
        job = Job(id=uuid.uuid4().hex, url=url)
        with self._lock:
            self._jobs[job.id] = job
        return job

    def get(self, job_id: str) -> Job | None:
        with self._lock:
            return self._jobs.get(job_id)

    def running_count(self) -> int:
        with self._lock:
            return sum(
                1 for j in self._jobs.values()
                if j.status in ("queued", "cloning", "indexing")
            )


def run_job(
    job: Job, owner: str, repo: str, dest_root: Path, embedder
) -> tuple[dict, Path]:
    """Clone + index. Returns (repo meta, db path); raises DynamicIndexError.

    Mutates job.status through the phases; the caller owns the terminal
    done/error transition (it also has to register the repo handle).
    """
    deadline = time.monotonic() + JOB_TIMEOUT
    work_dir = dest_root / job.id
    repo_dir = work_dir / "repo"
    try:
        work_dir.mkdir(parents=True, exist_ok=True)

        job.status = "cloning"
        check_repo_size(owner, repo)
        clone_repo(owner, repo, repo_dir)
        if tree_size_bytes(repo_dir) > MAX_TREE_BYTES:
            raise DynamicIndexError(
                f"checkout exceeds {MAX_TREE_BYTES // 1024**2} MB — too large "
                "for on-demand indexing"
            )

        job.status = "indexing"
        chunks = chunk_repo(repo_dir)
        if not chunks:
            raise DynamicIndexError(
                "no indexable source files found (supported: py/js/ts/tsx/md…)"
            )
        if len(chunks) > MAX_CHUNKS:
            raise DynamicIndexError(
                f"repository produced {len(chunks)} chunks — over the "
                f"{MAX_CHUNKS} chunk limit for on-demand indexing"
            )

        embeddings = None
        if embedder is not None:
            embeddings = []
            texts = [c.embed_text for c in chunks]
            for i in range(0, len(texts), EMBED_BATCH):
                if time.monotonic() > deadline:
                    raise DynamicIndexError(
                        f"indexing timed out after {JOB_TIMEOUT}s"
                    )
                embeddings.extend(embedder.embed(texts[i:i + EMBED_BATCH]))

        db_path = work_dir / "index.db"
        store = ChunkStore(db_path, embedding_dim=embedder.dim if embedder else 768)
        store.add_chunks(chunks, embeddings)
        store.close()

        repo_id = re.sub(r"[^a-z0-9-]+", "-", f"{owner}-{repo}".lower())
        repo_id = f"{repo_id}-{job.id[:6]}"
        meta = {
            "id": repo_id,
            "name": f"{owner}/{repo}",
            "description": "indexed on demand — gone after a server restart",
            "root": str(repo_dir),
            "dynamic": True,
        }
        return meta, db_path
    except Exception:
        shutil.rmtree(work_dir, ignore_errors=True)
        raise
