from repograg.answer import (
    AnswerGenerator,
    extract_citations,
    validate_citations,
)
from repograg.retrieval import RetrievalResult


def make_result(file_path="src/elo.py", start=10, end=20, name="update_elo"):
    return RetrievalResult(
        chunk={
            "id": 1,
            "file_path": file_path,
            "start_line": start,
            "end_line": end,
            "name": name,
            "parent": "",
            "kind": "function",
            "language": "python",
            "text": "def update_elo(): ...",
            "header": f"# {file_path}:{start}-{end}",
            "calls": "[]",
        },
        score=1.0,
        sources=["bm25"],
    )


class StubBlock:
    type = "text"

    def __init__(self, text):
        self.text = text


class StubResponse:
    stop_reason = "end_turn"

    def __init__(self, text):
        self.content = [StubBlock(text)]


class StubClient:
    """Returns queued responses in order."""

    def __init__(self, *texts):
        self._texts = list(texts)
        self.calls = 0

        outer = self

        class Messages:
            def create(self, **kwargs):
                outer.calls += 1
                return StubResponse(outer._texts.pop(0))

        self.messages = Messages()


def test_extract_citations():
    cits = extract_citations(
        "Ratings update in update_elo [src/elo.py:10-20], "
        "using expected_score [src/elo.py:3]."
    )
    assert len(cits) == 2
    assert cits[0].file_path == "src/elo.py"
    assert (cits[0].start_line, cits[0].end_line) == (10, 20)
    assert (cits[1].start_line, cits[1].end_line) == (3, 3)


def test_validate_citations_rejects_fabricated():
    results = [make_result()]
    cits = extract_citations(
        "Real [src/elo.py:12-15]. Fabricated file [src/fake.py:1-5]. "
        "Out of range [src/elo.py:100-110]."
    )
    valid = validate_citations(cits, results)
    assert len(valid) == 1
    assert valid[0].file_path == "src/elo.py"


def test_answer_with_valid_citations():
    gen = AnswerGenerator(client=StubClient(
        "update_elo mutates the ratings dict [src/elo.py:10-20]."
    ))
    ans = gen.answer("how do ratings update", [make_result()])
    assert ans.citations
    assert gen.client.calls == 1


def test_answer_retries_when_uncited():
    gen = AnswerGenerator(client=StubClient(
        "Ratings update in place.",  # no citations → retry
        "Ratings update in place [src/elo.py:10-20].",
    ))
    ans = gen.answer("how do ratings update", [make_result()])
    assert gen.client.calls == 2
    assert ans.citations
    assert "[src/elo.py:10-20]" in ans.text
