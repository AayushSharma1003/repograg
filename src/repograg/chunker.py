"""AST-aware code chunking using tree-sitter.

Chunks code by semantic units (functions, classes, methods) instead of
character counts. Each chunk carries a context header + metadata so
retrieval results map back to exact file:line locations.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field, asdict
from pathlib import Path

from tree_sitter import Language, Parser, Node

import tree_sitter_python
import tree_sitter_javascript
import tree_sitter_typescript

# ---------------------------------------------------------------------------
# Language registry — add more languages by installing tree-sitter-<lang>
# and registering the node types that count as "chunkable units".
# ---------------------------------------------------------------------------

LANGUAGES = {
    "python": {
        "language": Language(tree_sitter_python.language()),
        "extensions": {".py"},
        "chunk_nodes": {"function_definition", "class_definition"},
        "doc_node": "expression_statement",  # docstrings live here
    },
    "javascript": {
        "language": Language(tree_sitter_javascript.language()),
        "extensions": {".js", ".jsx", ".mjs", ".cjs"},
        "chunk_nodes": {
            "function_declaration",
            "class_declaration",
            "method_definition",
            "arrow_function",  # only kept when bound at top level, see below
        },
        "doc_node": "comment",
    },
    "typescript": {
        "language": Language(tree_sitter_typescript.language_typescript()),
        "extensions": {".ts", ".mts", ".cts"},
        "chunk_nodes": {
            "function_declaration",
            "class_declaration",
            "method_definition",
            "arrow_function",
            "interface_declaration",
            "enum_declaration",
        },
        "doc_node": "comment",
    },
    "tsx": {
        "language": Language(tree_sitter_typescript.language_tsx()),
        "extensions": {".tsx"},
        "chunk_nodes": {
            "function_declaration",
            "class_declaration",
            "method_definition",
            "arrow_function",
            "interface_declaration",
            "enum_declaration",
        },
        "doc_node": "comment",
    },
}

# Node types that aren't functions/classes but still form standalone chunks
KIND_BY_NODE = {
    "interface_declaration": "interface",
    "enum_declaration": "enum",
}

EXT_TO_LANG = {
    ext: lang for lang, cfg in LANGUAGES.items() for ext in cfg["extensions"]
}

# Fallback sliding-window settings for non-supported files / oversized chunks
MAX_CHUNK_CHARS = 4000
WINDOW_CHARS = 1500
WINDOW_OVERLAP = 250


@dataclass
class Chunk:
    """A single retrievable unit of code."""

    file_path: str
    language: str
    kind: str            # function | class | method | window | cell | markdown
    name: str            # symbol name, or "" for window/notebook chunks
    parent: str          # enclosing class name, or ""
    # 1-indexed, inclusive line range. Notebooks (.ipynb) have no meaningful
    # line numbers, so for cell/markdown chunks these hold the cell's 1-based
    # position in the notebook instead (start_line == end_line == cell index).
    start_line: int
    end_line: int
    text: str            # the code itself (with docstring/comments included)
    header: str = ""     # context header prepended at embed time
    calls: list[str] = field(default_factory=list)  # called symbol names (1-hop graph)

    @property
    def chunk_hash(self) -> str:
        """Stable content hash → enables incremental indexing + embed cache."""
        payload = f"{self.file_path}::{self.text}".encode()
        return hashlib.sha256(payload).hexdigest()[:16]

    @property
    def embed_text(self) -> str:
        """What actually gets embedded: header + code as one unit."""
        return f"{self.header}\n{self.text}" if self.header else self.text

    def to_dict(self) -> dict:
        d = asdict(self)
        d["chunk_hash"] = self.chunk_hash
        return d


def _node_text(node: Node, source: bytes) -> str:
    return source[node.start_byte : node.end_byte].decode("utf-8", errors="replace")


def _find_name(node: Node, source: bytes) -> str:
    """Extract the identifier name from a function/class node."""
    for child in node.children:
        if child.type in ("identifier", "property_identifier", "type_identifier"):
            return _node_text(child, source)
    # JS: const foo = () => {} — name lives on the parent variable_declarator
    if node.type == "arrow_function" and node.parent is not None:
        if node.parent.type == "variable_declarator":
            for child in node.parent.children:
                if child.type == "identifier":
                    return _node_text(child, source)
    return ""


def _collect_calls(node: Node, source: bytes) -> list[str]:
    """1-hop call graph: names of functions invoked inside this node."""
    calls: set[str] = set()
    stack = [node]
    while stack:
        cur = stack.pop()
        if cur.type in ("call", "call_expression"):
            fn = cur.child_by_field_name("function")
            if fn is not None:
                if fn.type in ("identifier",):
                    calls.add(_node_text(fn, source))
                elif fn.type in ("attribute", "member_expression"):
                    # foo.bar(...) → record "bar"
                    attr = fn.children[-1] if fn.children else None
                    if attr is not None and attr.type in (
                        "identifier",
                        "property_identifier",
                    ):
                        calls.add(_node_text(attr, source))
        stack.extend(cur.children)
    return sorted(calls)


def _leading_comment(node: Node, source: bytes) -> str:
    """Grab a comment block immediately preceding the node (JSDoc style)."""
    # `export function foo()` — the comment is a sibling of the export wrapper
    if node.parent is not None and node.parent.type in (
        "export_statement", "lexical_declaration", "variable_declarator",
    ):
        return _leading_comment(node.parent, source)
    prev = node.prev_named_sibling
    parts: list[str] = []
    while prev is not None and prev.type == "comment":
        # only take comments that end on the line right above
        if node.start_point[0] - prev.end_point[0] <= len(parts) + 1:
            parts.append(_node_text(prev, source))
            prev = prev.prev_named_sibling
        else:
            break
    return "\n".join(reversed(parts))


def _sliding_window(
    text: str, file_path: str, language: str, base_line: int = 1
) -> list[Chunk]:
    """Fallback chunker for unsupported languages or oversized units."""
    chunks: list[Chunk] = []
    lines = text.splitlines(keepends=True)
    buf: list[str] = []
    size = 0
    start_line = base_line
    i = 0
    while i < len(lines):
        buf.append(lines[i])
        size += len(lines[i])
        if size >= WINDOW_CHARS:
            chunk_text = "".join(buf)
            end_line = start_line + len(buf) - 1
            chunks.append(
                Chunk(
                    file_path=file_path,
                    language=language,
                    kind="window",
                    name="",
                    parent="",
                    start_line=start_line,
                    end_line=end_line,
                    text=chunk_text,
                )
            )
            # rewind for overlap
            overlap_lines = 0
            overlap_size = 0
            for line in reversed(buf):
                overlap_size += len(line)
                overlap_lines += 1
                if overlap_size >= WINDOW_OVERLAP:
                    break
            start_line = end_line - overlap_lines + 1
            i -= overlap_lines - 1
            buf, size = [], 0
        i += 1
    if buf and "".join(buf).strip():
        chunks.append(
            Chunk(
                file_path=file_path,
                language=language,
                kind="window",
                name="",
                parent="",
                start_line=start_line,
                end_line=start_line + len(buf) - 1,
                text="".join(buf),
            )
        )
    return chunks


def _attach_headers(chunks: list[Chunk]) -> None:
    """Prepend each chunk's context header (# file:loc | kind symbol)."""
    for c in chunks:
        loc = f"{c.file_path}:{c.start_line}-{c.end_line}"
        symbol = f"{c.parent}.{c.name}" if c.parent else c.name
        c.header = f"# {loc}" + (f" | {c.kind} {symbol}" if symbol else "")


def _cell_source(cell: dict) -> str:
    """A notebook cell's `source` is a str or a list of line-strings."""
    src = cell.get("source", "")
    if isinstance(src, list):
        src = "".join(s for s in src if isinstance(s, str))
    return src if isinstance(src, str) else ""


def chunk_notebook(text: str, rel_path: str) -> list[Chunk]:
    """Chunk a Jupyter notebook (.ipynb).

    Notebooks are JSON, not something tree-sitter parses, so each code cell
    becomes one chunk. Consecutive markdown cells are accumulated and
    prepended to the next code cell as context — the same way leading
    comments/docstrings travel with their code elsewhere in this module.
    Markdown with no following code cell (trailing or notebook-is-all-prose)
    is emitted as its own chunk so nothing is dropped.

    Cell OUTPUTS (execution results, stdout, base64 images) are ignored
    entirely — only `source` is indexed. Outputs are noise for retrieval and
    can carry huge encoded blobs that would pollute the index.

    Line-number convention: notebooks have no real line numbers, so
    start_line == end_line == the cell's 1-based position in the notebook.
    """
    try:
        nb = json.loads(text)
    except (ValueError, TypeError):
        return []  # malformed JSON → skip, never crash indexing
    if not isinstance(nb, dict):
        return []
    cells = nb.get("cells")
    if not isinstance(cells, list):
        return []

    # Kernel language for code cells; default to python (the common case).
    meta = nb.get("metadata") if isinstance(nb.get("metadata"), dict) else {}
    lang_info = meta.get("language_info") if isinstance(meta.get("language_info"), dict) else {}
    kernelspec = meta.get("kernelspec") if isinstance(meta.get("kernelspec"), dict) else {}
    code_lang = lang_info.get("name") or kernelspec.get("language") or "python"
    if not isinstance(code_lang, str):
        code_lang = "python"

    chunks: list[Chunk] = []
    pending_md: list[str] = []
    pending_start = 0

    for i, cell in enumerate(cells):
        if not isinstance(cell, dict):
            continue
        pos = i + 1  # 1-based cell index
        ctype = cell.get("cell_type")
        src = _cell_source(cell).strip("\n")

        if ctype == "markdown":
            if src.strip():
                if not pending_md:
                    pending_start = pos
                pending_md.append(src)
        elif ctype == "code":
            if not src.strip():
                continue  # empty cell; keep pending markdown for the next one
            md_context = "\n\n".join(pending_md).strip()
            pending_md = []
            body = f"{md_context}\n\n{src}" if md_context else src
            chunks.append(
                Chunk(
                    file_path=rel_path,
                    language=code_lang,
                    kind="cell",
                    name="",
                    parent="",
                    start_line=pos,
                    end_line=pos,
                    text=body,
                )
            )
        # raw / unknown cell types are ignored

    # Leftover markdown with no code cell to attach to → its own chunk.
    trailing = "\n\n".join(pending_md).strip()
    if trailing:
        chunks.append(
            Chunk(
                file_path=rel_path,
                language="markdown",
                kind="markdown",
                name="",
                parent="",
                start_line=pending_start,
                end_line=len(cells),
                text=trailing,
            )
        )

    _attach_headers(chunks)
    return chunks


def chunk_file(path: str | Path, repo_root: str | Path | None = None) -> list[Chunk]:
    """Chunk a single source file into semantic units."""
    path = Path(path)
    rel_path = str(path.relative_to(repo_root)) if repo_root else str(path)
    try:
        source = path.read_bytes()
        text = source.decode("utf-8")
    except (UnicodeDecodeError, OSError):
        return []  # binary or unreadable → skip

    if path.suffix.lower() == ".ipynb":
        return chunk_notebook(text, rel_path)

    lang = EXT_TO_LANG.get(path.suffix.lower())
    if lang is None:
        # Plain-text-ish files (md, txt, yaml...) get windowed; others skipped
        if path.suffix.lower() in {".md", ".txt", ".rst", ".yaml", ".yml", ".toml", ".json"}:
            return _sliding_window(text, rel_path, "text")
        return []

    cfg = LANGUAGES[lang]
    parser = Parser(cfg["language"])
    tree = parser.parse(source)

    chunks: list[Chunk] = []
    covered: list[tuple[int, int]] = []  # byte ranges captured by semantic chunks

    def walk(node: Node, parent_name: str = "") -> None:
        for child in node.children:
            if child.type in cfg["chunk_nodes"]:
                name = _find_name(child, source)
                # skip anonymous arrow functions not bound to a name
                if child.type == "arrow_function" and not name:
                    walk(child, parent_name)
                    continue
                is_class = "class" in child.type
                kind = KIND_BY_NODE.get(child.type) or (
                    "class" if is_class else ("method" if parent_name else "function")
                )
                comment = _leading_comment(child, source)
                body = _node_text(child, source)
                chunk_text = f"{comment}\n{body}" if comment else body

                if is_class:
                    # class chunk = signature + docstring only; methods chunked separately
                    first_stmt_end = child.end_byte
                    for sub in child.children:
                        if sub.type in ("block", "class_body"):
                            first_stmt_end = sub.start_byte
                            break
                    sig = source[child.start_byte:first_stmt_end].decode(
                        "utf-8", errors="replace"
                    ).rstrip()
                    chunks.append(
                        Chunk(
                            file_path=rel_path,
                            language=lang,
                            kind="class",
                            name=name,
                            parent=parent_name,
                            start_line=child.start_point[0] + 1,
                            end_line=child.end_point[0] + 1,
                            text=sig,
                        )
                    )
                    walk(child, parent_name=name)  # recurse for methods
                else:
                    if len(chunk_text) > MAX_CHUNK_CHARS:
                        sub = _sliding_window(
                            chunk_text, rel_path, lang,
                            base_line=child.start_point[0] + 1,
                        )
                        for s in sub:
                            s.kind, s.name, s.parent = kind, name, parent_name
                            s.calls = _collect_calls(child, source)
                        chunks.extend(sub)
                    else:
                        chunks.append(
                            Chunk(
                                file_path=rel_path,
                                language=lang,
                                kind=kind,
                                name=name,
                                parent=parent_name,
                                start_line=child.start_point[0] + 1,
                                end_line=child.end_point[0] + 1,
                                text=chunk_text,
                                calls=_collect_calls(child, source),
                            )
                        )
                covered.append((child.start_byte, child.end_byte))
            else:
                walk(child, parent_name)

    walk(tree.root_node)

    # Module-level leftovers (imports, constants, top-level statements)
    leftover_parts: list[str] = []
    cursor = 0
    for start, end in sorted(covered):
        if cursor < start:
            seg = source[cursor:start].decode("utf-8", errors="replace")
            if seg.strip():
                leftover_parts.append(seg)
        cursor = max(cursor, end)
    if cursor < len(source):
        seg = source[cursor:].decode("utf-8", errors="replace")
        if seg.strip():
            leftover_parts.append(seg)
    leftover = "\n".join(leftover_parts).strip()
    if leftover:
        chunks.extend(_sliding_window(leftover, rel_path, lang))

    _attach_headers(chunks)
    return chunks
