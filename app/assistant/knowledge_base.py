"""The lab's documents (policies, rules, procedures), narrowed to the sections that answer a question.

While all documents together are short they are returned whole: nothing can be missed. Once they grow past
``FULL_TEXT_CHARS``, only the best-matching sections reach the model.
"""

from __future__ import annotations

import asyncio
import logging
import os
import unicodedata
import uuid
from collections.abc import AsyncIterable
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

from .documents import (
    MAX_FILE_BYTES,
    TOO_LARGE,
    Document,
    DocumentError,
    Section,
    check_supported,
    read_document,
)
from .text import bm25, closest, squash

logger = logging.getLogger(__name__)

EXAMPLES_DIR = Path(__file__).parent / "knowledge"
FULL_TEXT_CHARS = 4000
MAX_SECTIONS = 4
PART_CHARS = 12_000  # of a document read as a whole, about 3000 tokens
MAX_LISTED = 50
MAX_HEADINGS = 12


MAX_NAME_BYTES = 200
UPLOAD_PREFIX = ".upload-"  # hidden, so a half-written file is never read

# folder: put there by whoever runs the server; upload: by an administrator in LabMango
Source = Literal["folder", "upload", "example"]


@dataclass(frozen=True)
class SourceFile:
    name: str  # path in its folder
    source: Source
    size: int
    modified_ns: int
    document: Document | None = None
    problem: str | None = None  # why it is not used

    @property
    def modified_at(self) -> datetime:
        return datetime.fromtimestamp(self.modified_ns / 1e9, timezone.utc)


@dataclass(frozen=True)
class Library:
    files: tuple[SourceFile, ...] = ()

    @property
    def documents(self) -> tuple[Document, ...]:
        return tuple(f.document for f in self.files if f.document)

    @property
    def skipped(self) -> dict[str, str]:
        return {f.name: f.problem for f in self.files if f.problem}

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


def _with_unique_titles(files: list[SourceFile]) -> tuple[SourceFile, ...]:
    """Two files with one title (an old and a new version) are told apart by file name."""
    titles = [squash(f.document.title) for f in files if f.document]
    return tuple(
        replace(f, document=replace(f.document, title=f"{f.document.title} ({f.name})"))
        if f.document and titles.count(squash(f.document.title)) > 1
        else f
        for f in files
    )


class DocumentExists(Exception):
    """An uploaded document already has this name."""


class UploadsOff(Exception):
    """No folder for uploads is configured."""


def clean_name(name: str) -> str:
    """The file name to store an upload under. Raises :class:`DocumentError` for one that is not a plain name."""
    name = unicodedata.normalize("NFC", name).strip()
    if (
        not name
        or name.startswith((".", "~$"))
        or any(ch in "/\\" or unicodedata.category(ch).startswith("C") for ch in name)
    ):
        raise DocumentError("this is not a usable file name")
    if len(name.encode()) > MAX_NAME_BYTES:
        raise DocumentError("the file name is too long")
    check_supported(name)
    return name


def _list_files(root: Path, source: Source) -> list[tuple[Path, SourceFile]]:
    files = []
    for path in sorted(root.rglob("*")):
        name = path.relative_to(root)
        # Hidden files and folders, and the lock files Word leaves next to an open document
        if any(part.startswith((".", "~$")) for part in name.parts):
            continue
        try:
            if path.is_file():
                stat = path.stat()
                file = SourceFile(
                    name.as_posix(), source, stat.st_size, stat.st_mtime_ns
                )
                files.append((path, file))
        except OSError:  # removed since the folder was listed
            continue
    return files


def _read(path: Path, file: SourceFile) -> SourceFile:
    try:
        return replace(file, document=read_document(path))
    except (DocumentError, OSError) as exc:
        logger.warning(
            "Lab document %s is not used: %s (%r)", file.name, exc, exc.__cause__
        )
        return replace(file, problem=str(exc))


class KnowledgeBase:
    """The documents of the server's folder and the uploaded ones, read again when a file changes.

    The bundled examples stand in only while there is neither a folder nor an upload.
    """

    def __init__(
        self, directory: Path | None = None, uploads: Path | None = None
    ) -> None:
        if directory is not None and not directory.is_dir():
            raise ValueError(f"The documents folder {str(directory)!r} does not exist")
        if uploads is not None:
            uploads.mkdir(parents=True, exist_ok=True)
            if not os.access(uploads, os.W_OK):
                raise ValueError(f"The upload folder {str(uploads)!r} is not writable")
            for leftover in uploads.glob(f"{UPLOAD_PREFIX}*"):  # of a stopped server
                leftover.unlink(missing_ok=True)
        self.directory = directory
        self.uploads = uploads
        self._lock = asyncio.Lock()
        self._read_files: list[SourceFile] = []
        self._library: Library | None = None

    async def library(self) -> Library:
        """The current documents. Only new and changed files are read, outside the event loop."""
        async with self._lock:
            return await asyncio.to_thread(self._refresh)

    def _refresh(self) -> Library:
        known = {(f.source, f.name, f.size, f.modified_ns): f for f in self._read_files}
        found: list[tuple[Path | None, SourceFile]] = []
        roots: list[tuple[Path | None, Source]] = [
            (self.directory, "folder"),
            (self.uploads, "upload"),
        ]
        for root, source in roots:
            if root is None:
                continue
            if root.is_dir():
                found += _list_files(root, source)
            else:
                logger.error("Documents folder %s is gone; keeping the last", root)
                found += [(None, f) for f in self._read_files if f.source == source]
        if not found and self.directory is None:
            found += _list_files(EXAMPLES_DIR, "example")

        read = [
            known.get((f.source, f.name, f.size, f.modified_ns))
            or (_read(path, f) if path else f)
            for path, f in found
        ]
        if self._library is None or read != self._read_files:
            self._read_files = read
            self._library = Library(_with_unique_titles(read))
            logger.info(
                "Lab documents: %d in use, %d skipped",
                len(self._library.documents),
                len(self._library.skipped),
            )
        return self._library

    # Uploads -----------------------------------------------------------------------------

    async def save(
        self, name: str, content: AsyncIterable[bytes], *, replace: bool = False
    ) -> SourceFile:
        """Store an upload, once it proved to be readable. The old version stays in use until then."""
        if self.uploads is None:
            raise UploadsOff()
        name = clean_name(name)
        target = self.uploads / name
        if self.directory is not None and (self.directory / name).exists():
            raise DocumentError("the server's documents folder has a file of this name")
        if target.exists() and not replace:
            raise DocumentExists(name)
        part = self.uploads / f"{UPLOAD_PREFIX}{uuid.uuid4().hex}{target.suffix}"
        try:
            size = 0
            with part.open("wb") as file:
                async for chunk in content:
                    size += len(chunk)
                    if size > MAX_FILE_BYTES:
                        raise DocumentError(TOO_LARGE)
                    file.write(chunk)
            await asyncio.to_thread(read_document, part)
            async with self._lock:
                if target.exists() and not replace:
                    raise DocumentExists(name)
                part.replace(target)
        finally:
            part.unlink(missing_ok=True)
        library = await self.library()
        return next(f for f in library.files if (f.source, f.name) == ("upload", name))

    async def delete(self, name: str) -> bool:
        """Remove an uploaded document. False when there is none of this name."""
        if self.uploads is None:
            raise UploadsOff()
        try:
            target = self.uploads / clean_name(name)
        except DocumentError:
            return False
        async with self._lock:
            if not target.is_file():
                return False
            target.unlink()
        return True
