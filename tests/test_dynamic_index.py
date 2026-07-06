import json
import textwrap
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from repograg import dynamic_index as dyn
from repograg import server
from repograg.embedder import HashEmbedder


# ------------------------------------------------------------ URL validation
@pytest.mark.parametrize("url,expected", [
    ("https://github.com/expressjs/express", ("expressjs", "express")),
    ("https://github.com/expressjs/express.git", ("expressjs", "express")),
    ("https://github.com/expressjs/express/", ("expressjs", "express")),
    ("http://github.com/a/b", ("a", "b")),
    ("https://www.github.com/a/b", ("a", "b")),
    ("  https://github.com/a/repo.name-x_1  ", ("a", "repo.name-x_1")),
])
def test_parse_accepts(url, expected):
    assert dyn.parse_github_url(url) == expected


@pytest.mark.parametrize("url", [
    "https://gitlab.com/a/b",                      # wrong host
    "https://github.com/onlyowner",                # no repo
    "https://github.com/a/b/tree/main",            # deep link, not a repo URL
    "https://github.com.evil.com/a/b",             # host suffix trick
    "https://github.com@evil.com/a/b",             # userinfo trick
    "https://evil.com/github.com/a/b",             # host in path
    "git@github.com:a/b.git",                      # ssh form not allowed
    "javascript:alert(1)",
    "https://github.com/a/b?ref=x",                # query string
    "https://github.com/-bad/repo",                # invalid owner
    "https://github.com/a/..",                     # path traversal as repo
    "",
])
def test_parse_rejects(url):
    with pytest.raises(ValueError):
        dyn.parse_github_url(url)


# ------------------------------------------------------- job flow (mocked IO)
SAMPLE = textwrap.dedent('''
    def expected_score(ra, rb):
        """Elo expected score."""
        return 1 / (1 + 10 ** ((rb - ra) / 400))
''')


@pytest.fixture
def client(tmp_path: Path, monkeypatch):
    (tmp_path / "showcase.json").write_text(json.dumps([]))
    fresh = server.AppState()
    fresh.load_manifest(tmp_path)
    fresh.embedder = HashEmbedder(dim=64)
    fresh.answerer_checked = True
    monkeypatch.setattr(server, "state", fresh)
    monkeypatch.setattr(server, "DYNAMIC_DIR", tmp_path / "dynamic")
    yield TestClient(server.app)


def fake_clone_ok(owner, repo, dest: Path):
    dest.mkdir(parents=True)
    (dest / "elo.py").write_text(SAMPLE)


def test_from_url_rejects_bad_url(client):
    resp = client.post("/api/repos/from-url", json={"url": "https://gitlab.com/a/b"})
    assert resp.status_code == 400
    assert "GitHub" in resp.json()["detail"]


def test_from_url_full_job_success(client, monkeypatch):
    monkeypatch.setattr(dyn, "check_repo_size", lambda o, r: None)
    monkeypatch.setattr(dyn, "clone_repo", fake_clone_ok)

    resp = client.post("/api/repos/from-url", json={"url": "https://github.com/a/tiny"})
    assert resp.status_code == 200
    job_id = resp.json()["job_id"]

    # TestClient runs background tasks before returning → job is terminal
    status = client.get(f"/api/repos/from-url/{job_id}").json()
    assert status["status"] == "done", status
    repo_id = status["repo_id"]

    # registered like any showcase repo: listable, queryable, browsable
    repos = client.get("/api/repos").json()
    assert any(r["id"] == repo_id for r in repos)
    q = client.post("/api/query", json={"repo": repo_id, "query": "expected_score"}).json()
    assert any(r["name"] == "expected_score" for r in q["results"])
    body = client.get("/api/file", params={"repo": repo_id, "path": "elo.py"}).json()
    assert "def expected_score" in body["content"]


def test_from_url_clone_failure_surfaces_message(client, monkeypatch):
    monkeypatch.setattr(dyn, "check_repo_size", lambda o, r: None)

    def failing_clone(owner, repo, dest):
        raise dyn.DynamicIndexError("git clone failed: repository not found")

    monkeypatch.setattr(dyn, "clone_repo", failing_clone)
    resp = client.post("/api/repos/from-url", json={"url": "https://github.com/a/nope"})
    status = client.get(f"/api/repos/from-url/{resp.json()['job_id']}").json()
    assert status["status"] == "error"
    assert "repository not found" in status["error"]


def test_from_url_too_large_rejected(client, monkeypatch):
    def too_big(owner, repo):
        raise dyn.DynamicIndexError("repository is ~500 MB — over the limit")

    monkeypatch.setattr(dyn, "check_repo_size", too_big)
    resp = client.post("/api/repos/from-url", json={"url": "https://github.com/a/huge"})
    status = client.get(f"/api/repos/from-url/{resp.json()['job_id']}").json()
    assert status["status"] == "error"
    assert "over the limit" in status["error"]


def test_job_status_unknown_404(client):
    assert client.get("/api/repos/from-url/nonexistent").status_code == 404


def test_empty_repo_yields_clear_error(client, monkeypatch):
    monkeypatch.setattr(dyn, "check_repo_size", lambda o, r: None)

    def empty_clone(owner, repo, dest: Path):
        dest.mkdir(parents=True)
        (dest / "photo.png").write_bytes(b"\x89PNG")  # nothing indexable

    monkeypatch.setattr(dyn, "clone_repo", empty_clone)
    resp = client.post("/api/repos/from-url", json={"url": "https://github.com/a/empty"})
    status = client.get(f"/api/repos/from-url/{resp.json()['job_id']}").json()
    assert status["status"] == "error"
    assert "no indexable source files" in status["error"]
