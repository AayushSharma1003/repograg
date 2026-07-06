"""Dependency graphs derived from the chunker's 1-hop call data.

Each chunk row carries `calls`: the symbol names it invokes. A call edge only
counts when the callee name is *defined* by some chunk in the same repo —
that resolution step is what filters out builtins (`len`, `then`, `map`)
without any hardcoded stoplist.

Two views:
- file-level (default): node per file, edge A→B when a chunk in A calls a
  symbol defined in B. A function-level graph over a real repo (express ≈ 700
  chunks) is unreadable, so file granularity is the entry point.
- file detail: node per named chunk inside one file, edges for calls resolved
  within that same file. Used when the UI drills into a node.

Pure data transformation over chunk rows — no store or HTTP dependencies.
"""

from __future__ import annotations

import json
from collections import Counter, defaultdict

# a callee name defined in more than this many files is treated as too
# generic to draw meaningful cross-file edges for (e.g. `main`, `init`)
MAX_DEFINING_FILES = 5


def _calls(row: dict) -> list[str]:
    try:
        return json.loads(row.get("calls") or "[]")
    except (TypeError, ValueError):
        return []


def _definitions(rows: list[dict]) -> dict[str, set[str]]:
    """symbol name → set of files defining a chunk with that name."""
    defs: dict[str, set[str]] = defaultdict(set)
    for r in rows:
        if r.get("name"):
            defs[r["name"]].add(r["file_path"])
    return defs


def build_file_graph(rows: list[dict]) -> dict:
    """{"nodes": [{id,label,chunks}], "edges": [{source,target,weight}]}"""
    defs = _definitions(rows)
    chunk_count = Counter(r["file_path"] for r in rows)
    weights: Counter[tuple[str, str]] = Counter()

    for r in rows:
        src = r["file_path"]
        for callee in _calls(r):
            targets = defs.get(callee, set())
            if not targets or len(targets) > MAX_DEFINING_FILES:
                continue
            if src in targets:
                continue  # resolves locally → not a cross-file dependency
            for dst in targets:
                weights[(src, dst)] += 1

    nodes = [
        {"id": f, "label": f, "chunks": chunk_count[f]}
        for f in sorted(chunk_count)
    ]
    edges = [
        {"source": a, "target": b, "weight": w}
        for (a, b), w in sorted(weights.items())
    ]
    return {"nodes": nodes, "edges": edges}


def build_file_detail_graph(rows: list[dict], file_path: str) -> dict:
    """Function/class-level graph inside a single file.

    Node ids are `parent.name` for methods, `name` otherwise. Edges connect
    chunks to same-file chunks whose name matches a called symbol.
    """
    in_file = [r for r in rows if r["file_path"] == file_path and r.get("name")]
    by_name: dict[str, list[dict]] = defaultdict(list)
    for r in in_file:
        by_name[r["name"]].append(r)

    def node_id(r: dict) -> str:
        return f"{r['parent']}.{r['name']}" if r.get("parent") else r["name"]

    nodes = [
        {
            "id": node_id(r),
            "label": node_id(r),
            "kind": r.get("kind", ""),
            "start_line": r["start_line"],
            "end_line": r["end_line"],
        }
        for r in in_file
    ]

    weights: Counter[tuple[str, str]] = Counter()
    for r in in_file:
        src = node_id(r)
        for callee in _calls(r):
            for target in by_name.get(callee, ()):
                dst = node_id(target)
                if dst != src:
                    weights[(src, dst)] += 1

    edges = [
        {"source": a, "target": b, "weight": w}
        for (a, b), w in sorted(weights.items())
    ]
    return {"nodes": nodes, "edges": edges}
