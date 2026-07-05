import textwrap
from pathlib import Path

import pytest

from repograg.chunker import chunk_file

PY_SAMPLE = textwrap.dedent('''
    import math

    RATING_SCALE = 400

    def expected_score(ra, rb):
        """Elo expected score for player A."""
        return 1 / (1 + 10 ** ((rb - ra) / RATING_SCALE))

    class EloTracker:
        """Tracks Elo ratings across matches."""

        def __init__(self, k=32):
            self.k = k
            self.ratings = {}

        def update(self, a, b, result):
            ea = expected_score(self.ratings.get(a, 1500), self.ratings.get(b, 1500))
            self.ratings[a] = self.ratings.get(a, 1500) + self.k * (result - ea)
''')

JS_SAMPLE = textwrap.dedent('''
    // Reconnect with exponential backoff.
    function reconnect(socket, attempt) {
        const delay = Math.min(1000 * 2 ** attempt, 30000);
        setTimeout(() => socket.connect(), delay);
    }

    const heartbeat = (ws) => {
        ws.send("ping");
    };

    class GameServer {
        start() {
            this.tick();
        }
        tick() {
            reconnect(this.socket, 0);
        }
    }
''')


@pytest.fixture
def py_file(tmp_path: Path) -> Path:
    f = tmp_path / "elo.py"
    f.write_text(PY_SAMPLE)
    return f


@pytest.fixture
def js_file(tmp_path: Path) -> Path:
    f = tmp_path / "server.js"
    f.write_text(JS_SAMPLE)
    return f


def test_python_functions_and_classes(py_file, tmp_path):
    chunks = chunk_file(py_file, repo_root=tmp_path)
    by_name = {c.name: c for c in chunks if c.name}

    assert "expected_score" in by_name
    assert by_name["expected_score"].kind == "function"
    assert '"""Elo expected score' in by_name["expected_score"].text

    assert "EloTracker" in by_name
    assert by_name["EloTracker"].kind == "class"

    assert "update" in by_name
    assert by_name["update"].kind == "method"
    assert by_name["update"].parent == "EloTracker"


def test_python_line_numbers(py_file, tmp_path):
    chunks = chunk_file(py_file, repo_root=tmp_path)
    fn = next(c for c in chunks if c.name == "expected_score")
    lines = PY_SAMPLE.splitlines()
    assert "def expected_score" in lines[fn.start_line - 1]


def test_module_level_leftovers_captured(py_file, tmp_path):
    chunks = chunk_file(py_file, repo_root=tmp_path)
    window_text = " ".join(c.text for c in chunks if c.kind == "window")
    assert "RATING_SCALE" in window_text
    assert "import math" in window_text


def test_call_graph_extraction(py_file, tmp_path):
    chunks = chunk_file(py_file, repo_root=tmp_path)
    update = next(c for c in chunks if c.name == "update")
    assert "expected_score" in update.calls


def test_javascript_chunks(js_file, tmp_path):
    chunks = chunk_file(js_file, repo_root=tmp_path)
    by_name = {c.name: c for c in chunks if c.name}

    assert "reconnect" in by_name
    assert "Reconnect with exponential backoff" in by_name["reconnect"].text
    assert "heartbeat" in by_name  # named arrow function
    assert "GameServer" in by_name
    assert by_name["tick"].parent == "GameServer"
    assert "reconnect" in by_name["tick"].calls


TS_SAMPLE = textwrap.dedent('''
    export interface Player {
        id: string;
        rating: number;
    }

    export enum MatchResult {
        Win = 1,
        Loss = 0,
    }

    // Expected score for player A.
    export function expectedScore(ra: number, rb: number): number {
        return 1 / (1 + 10 ** ((rb - ra) / 400));
    }

    export const updateRating = (p: Player, result: MatchResult): number => {
        return p.rating + 32 * (result - expectedScore(p.rating, 1500));
    };

    export class Matchmaker {
        queue: Player[] = [];
        enqueue(p: Player) {
            this.queue.push(p);
        }
    }
''')

TSX_SAMPLE = textwrap.dedent('''
    interface Props {
        title: string;
    }

    export function Leaderboard({ title }: Props) {
        return <div className="board">{title}</div>;
    }

    export const ScoreRow = ({ score }: { score: number }) => {
        return <span>{score}</span>;
    };
''')


def test_typescript_chunks(tmp_path):
    f = tmp_path / "elo.ts"
    f.write_text(TS_SAMPLE)
    chunks = chunk_file(f, repo_root=tmp_path)
    by_name = {c.name: c for c in chunks if c.name}

    assert by_name["Player"].kind == "interface"
    assert by_name["MatchResult"].kind == "enum"
    assert by_name["expectedScore"].kind == "function"
    assert "Expected score for player A" in by_name["expectedScore"].text
    assert "updateRating" in by_name  # typed arrow function
    assert "expectedScore" in by_name["updateRating"].calls
    assert by_name["Matchmaker"].kind == "class"
    assert by_name["enqueue"].parent == "Matchmaker"


def test_tsx_chunks(tmp_path):
    f = tmp_path / "Board.tsx"
    f.write_text(TSX_SAMPLE)
    chunks = chunk_file(f, repo_root=tmp_path)
    by_name = {c.name: c for c in chunks if c.name}

    assert by_name["Leaderboard"].kind == "function"
    assert "<div" in by_name["Leaderboard"].text
    assert "ScoreRow" in by_name
    assert by_name["Props"].kind == "interface"


def test_headers_have_locations(py_file, tmp_path):
    chunks = chunk_file(py_file, repo_root=tmp_path)
    for c in chunks:
        assert c.header.startswith("# elo.py:")


def test_chunk_hash_stable(py_file, tmp_path):
    a = chunk_file(py_file, repo_root=tmp_path)
    b = chunk_file(py_file, repo_root=tmp_path)
    assert [c.chunk_hash for c in a] == [c.chunk_hash for c in b]


def test_binary_file_skipped(tmp_path):
    f = tmp_path / "img.py"
    f.write_bytes(b"\x89PNG\r\n\x1a\n\xff\xfe" + bytes(range(256)))
    assert chunk_file(f, repo_root=tmp_path) == []
