"""The lab's documents (policies, rules, procedures), narrowed to the sections that answer a question.

While all documents together are short they are returned whole: nothing can be missed. Once they grow past
``FULL_TEXT_CHARS``, only the best-matching sections reach the model.
"""

from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

from .documents import Document, DocumentError, Section, read_document
from .text import bm25, closest, squash

logger = logging.getLogger(__name__)

EXAMPLES_DIR = Path(__file__).parent / "knowledge"
FULL_TEXT_CHARS = 4000
MAX_SECTIONS = 4
PART_CHARS = 12_000  # of a document read as a whole, about 3000 tokens
MAX_LISTED = 50
MAX_HEADINGS = 12


@dataclass(frozen=True)
class Library:
    documents: tuple[Document, ...] = ()
    skipped: dict[str, str] = field(default_factory=dict)  # file: why it is not used

    # Search ------------------------------------------------------------------------------

    def search(self, question: str) -> dict[str, Any]:
        found = [(d, s) for d in self.documents for s in d.sections]
        if not found:
            return {"note": "The lab has not published any documents."}
        if sum(len(s.text) for _, s in found) > FULL_TEXT_CHARS:
            scores = bm25(question, [f"{d.title}\n{s.text}" for d, s in found])
            ranked = sorted(range(len(found)), key=lambda i: -scores[i])
            found = [found[i] for i in ranked[:MAX_SECTIONS] if scores[i] > 0]
        if not found:
            return {
                "note": "No section has these words. Search again with other words (synonyms, or the language "
                "of the documents), or tell the user the documents do not cover it.",
                "documents": [d.title for d in self.documents[:MAX_LISTED]],
            }
        return {
            "results": [
                {"document": d.title, "section": s.title or None, "text": s.body}
                for d, s in found
            ]
        }

    # Reading -----------------------------------------------------------------------------

    def contents(self) -> dict[str, Any]:
        return {
            "total": len(self.documents),
            "documents": [
                {
                    "document": d.title,
                    "pages": d.pages,
                    "sections": None if d.pages else _chapters(d) or None,
                }
                for d in self.documents[:MAX_LISTED]
            ],
        }

    def read(self, name: str, part: int = 1) -> dict[str, Any]:
        titles = [d.title for d in self.documents]
        matches = [t for t in titles if squash(t) == squash(name)]
        matches = matches or closest(name, titles)
        if len(matches) != 1:
            return {
                "error": f"No single document is called {name!r}.",
                "did_you_mean": matches or titles[:MAX_LISTED],
            }
        document = next(d for d in self.documents if d.title == matches[0])
        parts = _parts(document)
        if not 1 <= part <= len(parts):
            return {"error": f"{document.title} has parts 1 to {len(parts)}."}
        return {
            "document": document.title,
            "part": part,
            "parts": len(parts),
            "text": parts[part - 1],
        }


def _chapters(document: Document) -> list[str]:
    names = (s.title.split(" > ")[0] for s in document.sections if s.title)
    return list(dict.fromkeys(names))[:MAX_HEADINGS]


def _parts(document: Document) -> list[str]:
    """The whole document in pieces of about ``PART_CHARS``, each starting with the heading it is under."""
    parts: list[str] = []
    current = ""
    above: Section | None = None
    for section in document.sections:
        if current and len(current) + len(section.text) > PART_CHARS:
            parts.append(current.strip())
            current, above = "", None
        same = above is not None and above.title == section.title
        current += (section.body if same else f"\n{section.text}") + "\n"
        above = section
    parts.append(current.strip())
    return parts


def _with_unique_titles(documents: dict[str, Document]) -> tuple[Document, ...]:
    """Two files with one title (an old and a new version) are told apart by file name."""
    titles = [squash(d.title) for d in documents.values()]
    return tuple(
        replace(d, title=f"{d.title} ({file})")
        if titles.count(squash(d.title)) > 1
        else d
        for file, d in documents.items()
    )


Stamp = tuple[int, int]  # modification time and size


class KnowledgeBase:
    """The documents in one folder and its subfolders, read again when a file changes."""

    def __init__(self, directory: Path = EXAMPLES_DIR) -> None:
        if not directory.is_dir():
            raise ValueError(f"The documents folder {str(directory)!r} does not exist")
        self.directory = directory
        self._lock = asyncio.Lock()
        self._read: dict[str, tuple[Stamp, Document | DocumentError]] = {}
        self._library: Library | None = None

    async def library(self) -> Library:
        """The current documents. Only new and changed files are read, outside the event loop."""
        async with self._lock:
            return await asyncio.to_thread(self._refresh)

    def _files(self) -> dict[str, tuple[Path, Stamp]]:
        files = {}
        for path in sorted(self.directory.rglob("*")):
            name = path.relative_to(self.directory)
            # Hidden files and folders, and the lock files Word leaves next to an open document
            if any(part.startswith((".", "~$")) for part in name.parts):
                continue
            try:
                if path.is_file():
                    stat = path.stat()
                    files[name.as_posix()] = (path, (stat.st_mtime_ns, stat.st_size))
            except OSError:  # removed since the folder was listed
                continue
        return files

    def _refresh(self) -> Library:
        if self._library is not None and not self.directory.is_dir():
            logger.error(
                "Documents folder %s is gone; keeping the last", self.directory
            )
            return self._library
        files = self._files()
        stamps = {name: stamp for name, (_, stamp) in files.items()}
        if self._library is not None and stamps == {
            name: stamp for name, (stamp, _) in self._read.items()
        }:
            return self._library

        read: dict[str, tuple[Stamp, Document | DocumentError]] = {}
        for name, (path, stamp) in files.items():
            known = self._read.get(name)
            if known and known[0] == stamp:
                read[name] = known
                continue
            try:
                read[name] = (stamp, read_document(path))
            except (DocumentError, OSError) as exc:
                error = exc if isinstance(exc, DocumentError) else DocumentError(exc)
                logger.warning("Lab document %s is not used: %s", name, error)
                read[name] = (stamp, error)
        results = {name: result for name, (_, result) in read.items()}
        library = Library(
            _with_unique_titles(
                {n: r for n, r in results.items() if isinstance(r, Document)}
            ),
            {n: str(r) for n, r in results.items() if isinstance(r, DocumentError)},
        )
        self._read, self._library = read, library
        logger.info(
            "Lab documents: %d in use, %d skipped",
            len(library.documents),
            len(library.skipped),
        )
        return library
