import json

from repograg.graph import (
    MAX_DEFINING_FILES,
    build_file_detail_graph,
    build_file_graph,
)


def row(file_path, name, calls=(), parent="", kind="function", start=1, end=10):
    return {
        "file_path": file_path,
        "name": name,
        "parent": parent,
        "kind": kind,
        "start_line": start,
        "end_line": end,
        "calls": json.dumps(list(calls)),
    }


def edge_set(graph):
    return {(e["source"], e["target"]) for e in graph["edges"]}


def test_cross_file_edge_from_resolved_call():
    rows = [
        row("a.py", "caller", calls=["helper", "len", "print"]),
        row("b.py", "helper"),
    ]
    g = build_file_graph(rows)
    assert [n["id"] for n in g["nodes"]] == ["a.py", "b.py"]
    # only the in-repo definition produces an edge; builtins resolve nowhere
    assert edge_set(g) == {("a.py", "b.py")}
    assert g["edges"][0]["weight"] == 1


def test_same_file_call_is_not_a_cross_file_edge():
    rows = [
        row("a.py", "caller", calls=["local_helper"]),
        row("a.py", "local_helper"),
    ]
    g = build_file_graph(rows)
    assert edge_set(g) == set()


def test_edge_weights_accumulate():
    rows = [
        row("a.py", "f1", calls=["helper"]),
        row("a.py", "f2", calls=["helper", "other"]),
        row("b.py", "helper"),
        row("b.py", "other"),
    ]
    g = build_file_graph(rows)
    assert g["edges"] == [{"source": "a.py", "target": "b.py", "weight": 3}]


def test_overly_generic_names_are_skipped():
    files = [f"m{i}.py" for i in range(MAX_DEFINING_FILES + 1)]
    rows = [row(f, "main") for f in files]
    rows.append(row("caller.py", "go", calls=["main"]))
    g = build_file_graph(rows)
    assert edge_set(g) == set()


def test_module_chunks_without_name_are_counted_not_linked():
    rows = [
        row("a.py", "", calls=["helper"]),  # module-level chunk, no name
        row("b.py", "helper"),
    ]
    g = build_file_graph(rows)
    a = next(n for n in g["nodes"] if n["id"] == "a.py")
    assert a["chunks"] == 1
    # unnamed chunks still produce outgoing edges
    assert edge_set(g) == {("a.py", "b.py")}


def test_malformed_calls_json_is_ignored():
    rows = [
        {**row("a.py", "f"), "calls": "not json"},
        row("b.py", "helper"),
    ]
    g = build_file_graph(rows)
    assert edge_set(g) == set()


def test_file_detail_graph_nodes_and_edges():
    rows = [
        row("a.py", "top", calls=["helper", "method"], start=1, end=5),
        row("a.py", "helper", calls=[], start=7, end=12),
        row("a.py", "method", parent="Klass", kind="method", start=20, end=30),
        row("b.py", "unrelated", calls=["top"]),
    ]
    g = build_file_detail_graph(rows, "a.py")
    ids = {n["id"] for n in g["nodes"]}
    assert ids == {"top", "helper", "Klass.method"}
    assert edge_set(g) == {("top", "helper"), ("top", "Klass.method")}
    helper = next(n for n in g["nodes"] if n["id"] == "helper")
    assert (helper["start_line"], helper["end_line"]) == (7, 12)


def test_file_detail_graph_no_self_edges():
    rows = [row("a.py", "recurse", calls=["recurse"])]
    g = build_file_detail_graph(rows, "a.py")
    assert edge_set(g) == set()
