"""Check the lab documents the assistant answers from: ``python -m app.knowledge_check ["key words"]``.

Lists what was read from each file and which files are not used, and why. With key words, also prints the sections
the assistant would get for them. It needs no Redis, LabMango or LLM. Exits 1 when a file is not used.
"""

from __future__ import annotations

import argparse
import asyncio
import logging
import sys
from pathlib import Path

from app.assistant.knowledge_base import KnowledgeBase


async def main(
    directory: Path | None, question: str | None, uploads: Path | None = None
) -> bool:
    library = await KnowledgeBase(directory, uploads).library()
    where = " and ".join(str(p) for p in (directory, uploads) if p)
    print(f"{where or 'Bundled examples'}: {len(library.documents)} documents")
    for document in library.documents:
        size = sum(len(s.body) for s in document.sections)
        extent = f"{document.pages} pages, " if document.pages else ""
        print(f"  ok    {document.title}  ({extent}{size:,} characters)")
        if document.warning:
            print(f"        warning: {document.warning}")
    for file, reason in library.skipped.items():
        print(f"  SKIP  {file}: {reason}")
    if question:
        found = library.search(question)
        print(f"\nFor {question!r}:")
        for result in found.get("results", []):
            source = ", ".join(filter(None, (result["document"], result["section"])))
            print(f"\n[{source}]\n{result['text']}")
        if note := found.get("note"):
            print(note)
    return not library.skipped


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("question", nargs="?")
    parser.add_argument("--dir", type=Path, help="instead of the configured folders")
    args = parser.parse_args()
    logging.disable()  # the report below says the same
    folder, upload_folder = args.dir, None
    if folder is None:
        from app.settings import get_settings

        folder = get_settings().knowledge_dir
        upload_folder = get_settings().knowledge_upload_dir
    try:
        ok = asyncio.run(main(folder, args.question, upload_folder))
        sys.exit(0 if ok else 1)
    except ValueError as exc:
        sys.exit(str(exc))
