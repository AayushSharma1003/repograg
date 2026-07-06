"""Repo ingestion: walk a repo directory, filter noise, yield chunkable files."""

from __future__ import annotations

import fnmatch
import subprocess
from pathlib import Path
from typing import Iterator

from .chunker import Chunk, chunk_file

SKIP_DIRS = {
    ".git", "node_modules", "dist", "build", "__pycache__", ".venv", "venv",
    ".next", ".cache", "coverage", ".pytest_cache", "vendor", "target",
    ".idea", ".vscode", "site-packages", "egg-info",
}

SKIP_FILES = {
    "package-lock.json", "yarn.lock", "pnpm-lock.yaml", "poetry.lock",
    "Cargo.lock", "uv.lock",
}

SKIP_PATTERNS = ["*.min.js", "*.min.css", "*.map", "*.pyc", "*.lock"]

# Only files with these extensions are considered at all
CANDIDATE_EXTS = {
    ".py", ".js", ".jsx", ".mjs", ".cjs", ".ts", ".tsx",
    ".md", ".txt", ".rst", ".yaml", ".yml", ".toml", ".json",
    ".ipynb",
}

MAX_FILE_BYTES = 1_000_000  # skip anything > 1 MB (generated/data files)
# Notebooks carry cell outputs (base64 plots, etc.) that we discard at chunk
# time, so their on-disk size wildly overstates the source we actually index.
# Give them a bigger budget or output-heavy notebooks get silently skipped.
MAX_NOTEBOOK_BYTES = 20_000_000


def _load_gitignore(repo_root: Path) -> list[str]:
    gi = repo_root / ".gitignore"
    if not gi.exists():
        return []
    patterns = []
    for line in gi.read_text(errors="replace").splitlines():
        line = line.strip()
        if line and not line.startswith("#"):
            patterns.append(line.rstrip("/"))
    return patterns


def _matches_gitignore(rel_path: str, patterns: list[str]) -> bool:
    parts = rel_path.split("/")
    for pat in patterns:
        if fnmatch.fnmatch(rel_path, pat) or fnmatch.fnmatch(parts[-1], pat):
            return True
        if any(fnmatch.fnmatch(part, pat) for part in parts[:-1]):
            return True
    return False


def iter_source_files(repo_root: str | Path) -> Iterator[Path]:
    repo_root = Path(repo_root)
    gitignore = _load_gitignore(repo_root)
    for path in sorted(repo_root.rglob("*")):
        if not path.is_file():
            continue
        rel = path.relative_to(repo_root)
        if any(part in SKIP_DIRS for part in rel.parts):
            continue
        if path.name in SKIP_FILES:
            continue
        if any(fnmatch.fnmatch(path.name, p) for p in SKIP_PATTERNS):
            continue
        suffix = path.suffix.lower()
        if suffix not in CANDIDATE_EXTS:
            continue
        size_limit = MAX_NOTEBOOK_BYTES if suffix == ".ipynb" else MAX_FILE_BYTES
        if path.stat().st_size > size_limit:
            continue
        if gitignore and _matches_gitignore(str(rel), gitignore):
            continue
        yield path


def chunk_repo(repo_root: str | Path) -> list[Chunk]:
    """Chunk every source file in a repo."""
    repo_root = Path(repo_root)
    chunks: list[Chunk] = []
    for f in iter_source_files(repo_root):
        chunks.extend(chunk_file(f, repo_root=repo_root))
    return chunks


def changed_files_since(repo_root: str | Path, commit: str) -> list[Path] | None:
    """Files changed since `commit` (for incremental indexing).

    Returns None if repo_root isn't a git repo or git fails — caller should
    fall back to a full re-index.
    """
    repo_root = Path(repo_root)
    try:
        out = subprocess.run(
            ["git", "diff", "--name-only", commit, "HEAD"],
            cwd=repo_root, capture_output=True, text=True, timeout=30,
        )
        if out.returncode != 0:
            return None
        return [repo_root / line for line in out.stdout.splitlines() if line.strip()]
    except (OSError, subprocess.TimeoutExpired):
        return None


def current_commit(repo_root: str | Path) -> str | None:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=repo_root, capture_output=True, text=True, timeout=10,
        )
        return out.stdout.strip() if out.returncode == 0 else None
    except (OSError, subprocess.TimeoutExpired):
        return None
