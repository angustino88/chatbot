"""Lab documents (Markdown, text, Word, PDF) read into titled sections.

A section is what a search returns and what an answer cites, so each keeps the headings above it, or its page
for a PDF, which has no reliable headings.
"""

from __future__ import annotations

import re
import textwrap
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import docx
from docx.oxml.ns import qn
from docx.text.paragraph import Paragraph
from pypdf import PdfReader

SECTION_CHARS = 1500
MAX_FILE_BYTES = 20 * 1024 * 1024
TOO_LARGE = f"larger than {MAX_FILE_BYTES // 1024**2} MB"

_HEADING = re.compile(r"^ {0,3}(#{1,6})\s+(.*?)(?:\s+#+)?\s*$")
_FENCE = re.compile(r"^ {0,3}(```|~~~)")
_COMMENT = re.compile(r"<!--.*?-->", re.DOTALL)
_WORD_HEADING = re.compile(r"^heading (\d)$", re.IGNORECASE)

Line = tuple[int, str]  # heading level (0: ordinary text) and the text


class DocumentError(Exception):
    """The file cannot be used. The message tells its owner why; the cause is for the log."""


@dataclass(frozen=True)
class Section:
    title: str  # the headings above the text, "Visitors > Badges"; empty for text before the first one
    body: str

    @property
    def text(self) -> str:
        return f"{self.title}\n{self.body}".strip()


@dataclass(frozen=True)
class Document:
    title: str
    sections: tuple[Section, ...]
    pages: int | None = None  # PDF only; its sections are named after pages
    warning: str | None = None


def _split_long(body: str) -> list[str]:
    """Pieces of at most ``SECTION_CHARS``, cut between lines, or between words of a longer line."""
    pieces: list[str] = []
    current = ""
    for line in body.splitlines():
        for part in (
            textwrap.wrap(line, SECTION_CHARS) if len(line) > SECTION_CHARS else [line]
        ):
            if current and len(current) + len(part) > SECTION_CHARS:
                pieces.append(current.strip())
                current = ""
            current += part + "\n"
    pieces.append(current.strip())
    return [p for p in pieces if p]


def _build(lines: Iterable[Line], fallback_title: str) -> Document:
    """The document's title is its only top heading, when that comes first; otherwise the file's name."""
    lines = list(lines)
    levels = [level for level, _ in lines if level]
    titled = bool(levels) and levels[0] == 1 and levels.count(1) == 1
    title = fallback_title

    sections: list[Section] = []
    path: list[Line] = []
    body: list[str] = []

    def flush() -> None:
        name = " > ".join(text for _, text in path)
        sections.extend(Section(name, piece) for piece in _split_long("\n".join(body)))
        body.clear()

    for level, text in lines:
        if not level:
            body.append(text)
            continue
        flush()
        if titled and level == 1:
            title = text or title
            continue
        path = [(n, name) for n, name in path if n < level]
        path.append((level, text))
    flush()
    return Document(title, tuple(sections))


def _markdown_lines(text: str) -> Iterator[Line]:
    fence: str | None = None
    for line in _COMMENT.sub("", text).splitlines():
        if match := _FENCE.match(line):
            if fence is None:
                fence = match.group(1)
            elif fence == match.group(1):
                fence = None
        elif fence is None and (match := _HEADING.match(line)):
            yield len(match.group(1)), match.group(2).strip("* ")
            continue
        yield 0, line


def _read_text(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8-sig")
    except UnicodeDecodeError as exc:
        raise DocumentError("the text is not UTF-8; save it as UTF-8") from exc


def _from_markdown(path: Path, title: str) -> Document:
    return _build(_markdown_lines(_read_text(path)), title)


def _from_text(path: Path, title: str) -> Document:
    return _build(((0, line) for line in _read_text(path).splitlines()), title)


# Word ----------------------------------------------------------------------------------
# Read from the XML: python-docx's own paragraph text leaves out content controls and tracked insertions,
# and a policy must not lose sentences silently.

# Deleted text, tab stops and other settings, and the second copy of a text box for old Word versions
_NOT_TEXT = {
    qn("w:del"),
    qn("w:moveFrom"),
    qn("w:pPr"),
    "{http://schemas.openxmlformats.org/markup-compatibility/2006}Fallback",
}
_BREAKS = {qn("w:br"), qn("w:cr")}


def _word_text(element: Any) -> str:
    """The text as it reads with all tracked changes accepted."""
    out = []
    for child in element.iterchildren("*"):
        if child.tag in _NOT_TEXT:
            continue
        if child.tag == qn("w:t"):
            out.append(child.text or "")
        elif child.tag == qn("w:tab"):
            out.append(" ")
        elif child.tag in _BREAKS:
            out.append("\n")
        elif child.tag == qn("w:noBreakHyphen"):
            out.append("-")
        else:
            out.append(_word_text(child))
            if child.tag == qn("w:p"):  # a paragraph in a table cell or text box
                out.append("\n")
    return "".join(out)


def _nearest(element: Any, *tags: str) -> Iterator[Any]:
    """The outermost elements with these tags, in reading order, also inside content controls."""
    for child in element.iterchildren("*"):
        if child.tag in tags:
            yield child
        elif child.tag not in _NOT_TEXT:
            yield from _nearest(child, *tags)


def _style_names(paragraph: Paragraph) -> list[str]:
    """The style and the ones it is based on, so a company's own heading style counts as a heading."""
    names = []
    style = paragraph.style
    while style is not None and len(names) < 10:
        names.append(style.name or "")
        style = style.base_style
    return names


def _from_word(path: Path, title: str) -> Document:
    document = docx.Document(str(path))
    lines: list[Line] = []
    has_title = False
    for block in _nearest(document.element.body, qn("w:p"), qn("w:tbl")):
        if block.tag == qn("w:tbl"):
            for row in _nearest(block, qn("w:tr")):
                cells = [
                    " ".join(_word_text(c).split()) for c in _nearest(row, qn("w:tc"))
                ]
                if any(cells):
                    lines.append((0, " | ".join(cells)))
            continue
        text = _word_text(block).strip()
        if not text:
            continue
        styles = _style_names(Paragraph(block, document))
        if any(name.lower().startswith("toc") for name in styles):
            continue
        if "Title" in styles and not has_title:
            has_title = True
            lines.append((1, " ".join(text.split())))
            continue
        heading = next((m for name in styles if (m := _WORD_HEADING.match(name))), None)
        if heading:
            # Below the title, when there is one, so that chapters do not compete with it.
            lines.append((int(heading.group(1)) + has_title, " ".join(text.split())))
            continue
        properties = block.pPr
        listed = properties is not None and properties.numPr is not None
        listed = listed or any(name.startswith("List ") for name in styles)
        lines.append((0, f"- {text}" if listed else text))
    return _build(lines, title)


# PDF -----------------------------------------------------------------------------------


def _from_pdf(path: Path, title: str) -> Document:
    pages = [page.extract_text() for page in PdfReader(path).pages]
    sections = tuple(
        Section(f"Page {number}", piece)
        for number, text in enumerate(pages, 1)
        for piece in _split_long(text.replace("\x00", ""))
    )
    empty = sum(1 for text in pages if not text.strip())
    if not sections:
        raise DocumentError("the PDF holds no text; a scanned PDF needs OCR first")
    warning = f"{empty} of {len(pages)} pages hold no text" if empty else None
    return Document(title, sections, pages=len(pages), warning=warning)


READERS: dict[str, Callable[[Path, str], Document]] = {
    ".md": _from_markdown,
    ".markdown": _from_markdown,
    ".txt": _from_text,
    ".docx": _from_word,
    ".pdf": _from_pdf,
}


def check_supported(name: str) -> None:
    suffix = Path(name).suffix
    if suffix.lower() not in READERS:
        raise DocumentError(
            f"{suffix or 'a file without extension'} is not supported; use {', '.join(READERS)}"
        )


def read_document(path: Path) -> Document:
    """Raises :class:`DocumentError` with the reason when the file cannot be used."""
    check_supported(path.name)
    if path.stat().st_size > MAX_FILE_BYTES:
        raise DocumentError(TOO_LARGE)
    title = " ".join(re.split(r"[\s_-]+", path.stem)).strip() or path.name
    try:
        document = READERS[path.suffix.lower()](path, title[0].upper() + title[1:])
    except DocumentError:
        raise
    except (
        Exception
    ) as exc:  # the parsers raise many kinds for a damaged or protected file
        raise DocumentError(
            "cannot be read; it may be damaged or password protected"
        ) from exc
    if not document.sections:
        raise DocumentError("holds no text")
    return document
