"""LLM answer generation over retrieved chunks, with enforced file:line citations.

The model is instructed to cite every claim as [file:start-end]. Citations are
parsed out of the answer and validated against the retrieved chunks — a
citation only counts if it points at a file/line range that was actually
retrieved. If the first attempt produces no valid citations, one corrective
retry is made.

Degrades gracefully: if the google-genai SDK or credentials are missing,
callers get None from build_generator() and should fall back to
retrieval-only output.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass, field

from .retrieval import RetrievalResult, format_context

# gemini-2.5-flash-lite has the highest free-tier daily quota (1,000 RPD as of
# 2026-07); override via env if the free-tier lineup changes.
DEFAULT_MODEL = os.environ.get("REPOGRAG_ANSWER_MODEL", "gemini-2.5-flash-lite")

SYSTEM_PROMPT = """\
You are a codebase assistant. Answer questions about a repository using ONLY \
the code chunks provided in the context block. Each chunk is tagged with its \
location as loc="file:start-end".

Rules:
- Every factual claim about the code MUST carry an inline citation of the \
form [file:start-end] using the exact file path and line numbers from a \
chunk's loc attribute. You may cite a sub-range of a chunk's lines.
- Cite as you go, next to each claim — not just in a list at the end.
- If the context is insufficient to answer, say so plainly and cite the \
closest relevant chunk(s).
- Be concise and concrete. Reference function/class names as they appear.\
"""

CITATION_RE = re.compile(r"\[([\w./\\-]+\.\w+):(\d+)(?:-(\d+))?\]")


@dataclass
class Citation:
    file_path: str
    start_line: int
    end_line: int

    def as_dict(self) -> dict:
        return {
            "file_path": self.file_path,
            "start_line": self.start_line,
            "end_line": self.end_line,
        }


@dataclass
class Answer:
    text: str
    citations: list[Citation] = field(default_factory=list)
    model: str = ""

    def as_dict(self) -> dict:
        return {
            "text": self.text,
            "citations": [c.as_dict() for c in self.citations],
            "model": self.model,
        }


def extract_citations(text: str) -> list[Citation]:
    """Parse [file:start-end] citations out of answer text."""
    out: list[Citation] = []
    for m in CITATION_RE.finditer(text):
        start = int(m.group(2))
        end = int(m.group(3)) if m.group(3) else start
        out.append(Citation(m.group(1), start, max(start, end)))
    return out


def validate_citations(
    citations: list[Citation], results: list[RetrievalResult]
) -> list[Citation]:
    """Keep only citations that overlap a retrieved chunk's file + line range."""
    valid: list[Citation] = []
    seen: set[tuple[str, int, int]] = set()
    for cit in citations:
        key = (cit.file_path, cit.start_line, cit.end_line)
        if key in seen:
            continue
        for r in results:
            c = r.chunk
            if c["file_path"] == cit.file_path and not (
                cit.end_line < c["start_line"] or cit.start_line > c["end_line"]
            ):
                valid.append(cit)
                seen.add(key)
                break
    return valid


class AnswerGenerator:
    """Generates cited answers via the Gemini API.

    A stub client can be injected for tests: it must expose
    .models.generate_content(...) returning an object with .text.
    """

    def __init__(self, model: str = DEFAULT_MODEL, client=None):
        self.model = model
        if client is None:
            from google import genai  # lazy import — optional dependency at runtime

            client = genai.Client()  # reads GEMINI_API_KEY / GOOGLE_API_KEY
        self.client = client

    def _complete(self, messages: list[dict]) -> str:
        contents = [
            {
                "role": "model" if m["role"] == "assistant" else "user",
                "parts": [{"text": m["content"]}],
            }
            for m in messages
        ]
        response = self.client.models.generate_content(
            model=self.model,
            contents=contents,
            config={
                "system_instruction": SYSTEM_PROMPT,
                "max_output_tokens": 2048,
            },
        )
        # .text is None when the response was blocked or empty
        return getattr(response, "text", None) or ""

    def answer(self, query: str, results: list[RetrievalResult]) -> Answer:
        context = format_context(results)
        user_msg = (
            f"<context>\n{context}\n</context>\n\n"
            f"Question: {query}\n\n"
            "Answer with inline [file:start-end] citations."
        )
        messages = [{"role": "user", "content": user_msg}]
        text = self._complete(messages)
        citations = validate_citations(extract_citations(text), results)

        if not citations and results and text:
            # enforce: one corrective retry demanding proper citations
            messages.append({"role": "assistant", "content": text})
            messages.append({
                "role": "user",
                "content": (
                    "Your answer is missing valid [file:start-end] citations "
                    "matching the loc attributes in the context. Rewrite it "
                    "with a citation after every claim."
                ),
            })
            retry = self._complete(messages)
            retry_citations = validate_citations(extract_citations(retry), results)
            if retry_citations:
                text, citations = retry, retry_citations

        return Answer(text=text, citations=citations, model=self.model)


def build_generator(model: str = DEFAULT_MODEL) -> AnswerGenerator | None:
    """AnswerGenerator if the SDK + credentials are usable, else None."""
    try:
        return AnswerGenerator(model=model)
    except Exception:
        return None
