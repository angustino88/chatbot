"""The lab's written guidelines, narrowed to the sections that answer a question.

While all guidelines together are short they are returned whole: nothing can be missed. Once they grow past
``FULL_TEXT_CHARS``, only the best-matching sections reach the model.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from .text import bm25

KNOWLEDGE_DIR = Path(__file__).parent / "knowledge"
FULL_TEXT_CHARS = 4000
SECTION_CHARS = 1500
MAX_SECTIONS = 4

_HEADING = re.compile(r"^(#{1,6})\s+(.*)$")


@dataclass(frozen=True)
class Section:
    title: str  # the headings above the text, "Booking rules > Weekends"
    body: str

    @property
    def text(self) -> str:
        return f"{self.title}\n{self.body}".strip()


def _split_long(body: str) -> list[str]:
    """Pieces of at most about ``SECTION_CHARS``, cut between lines."""
    pieces: list[str] = []
    current = ""
    for line in body.splitlines():
        if current and len(current) + len(line) > SECTION_CHARS:
            pieces.append(current.strip())
            current = ""
        current += line + "\n"
    pieces.append(current.strip())
    return [p for p in pieces if p]


def split_sections(markdown: str, fallback_title: str) -> list[Section]:
    sections: list[Section] = []
    path: list[tuple[int, str]] = []
    lines: list[str] = []

    def flush() -> None:
        title = " > ".join(name for _, name in path) or fallback_title
        sections.extend(Section(title, p) for p in _split_long("\n".join(lines)))
        lines.clear()

    for line in markdown.splitlines():
        if match := _HEADING.match(line):
            flush()
            level = len(match.group(1))
            path = [(n, name) for n, name in path if n < level]
            path.append((level, match.group(2).strip()))
        else:
            lines.append(line)
    flush()
    return sections


@lru_cache(maxsize=4)
def load_sections(directory: Path = KNOWLEDGE_DIR) -> tuple[Section, ...]:
    """Read once per process: the files ship with the application."""
    return tuple(
        section
        for path in sorted(directory.glob("*.md"))
        for section in split_sections(
            path.read_text(encoding="utf-8"), path.stem.replace("_", " ")
        )
    )


def search(question: str | None, sections: tuple[Section, ...]) -> str:
    if not sections:
        return "No guidelines are published."
    if sum(len(s.text) for s in sections) <= FULL_TEXT_CHARS:
        return "\n\n".join(s.text for s in sections)
    scores = bm25(question or "", [s.text for s in sections])
    ranked = sorted(range(len(sections)), key=lambda i: -scores[i])
    best = [sections[i] for i in ranked[:MAX_SECTIONS] if scores[i] > 0]
    if best:
        return "\n\n".join(s.text for s in best)
    titles = "\n".join(f"- {t}" for t in dict.fromkeys(s.title for s in sections))
    return (
        "No section matches these words. Ask again with words from one of these sections, or tell the user "
        f"the guidelines do not cover it:\n{titles}"
    )
