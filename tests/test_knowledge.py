"""The lab's documents: reading files, searching them and answering from them."""

import os

import docx
import pytest
from docx.enum.style import WD_STYLE_TYPE
from docx.oxml import parse_xml
from docx.oxml.ns import nsdecls
from pypdf import PdfWriter
from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject

from app import knowledge_check
from app.assistant.documents import SECTION_CHARS, DocumentError, read_document
from app.assistant.knowledge_base import (
    EXAMPLES_DIR,
    MAX_SECTIONS,
    PART_CHARS,
    KnowledgeBase,
)
from app.conversation.engine import Conversation
from app.settings import Settings
from tests.conftest import Script, no_status

FILLER = "Keep the area tidy and label every cable that you leave behind.\n" * 12
HANDBOOK = (
    "# Lab handbook\n"
    + "".join(
        f"## {t}\n{FILLER}"
        for t in ("Cleaning", "Parking", "Fire drills", "Waste", "Tools", "Lockers")
    )
    + "## Visitors\n### Badges\nEvery guest wears a red badge and stays with their host.\n"
)


def write_pdf(path, *pages: str, password: str | None = None):
    """One line of text per page; an empty string is a page without text, like a scan."""
    writer = PdfWriter()
    for text in pages:
        page = writer.add_blank_page(612, 792)
        font = DictionaryObject(
            {
                NameObject("/Type"): NameObject("/Font"),
                NameObject("/Subtype"): NameObject("/Type1"),
                NameObject("/BaseFont"): NameObject("/Helvetica"),
            }
        )
        page[NameObject("/Resources")] = DictionaryObject(
            {NameObject("/Font"): DictionaryObject({NameObject("/F1"): font})}
        )
        if text:
            stream = DecodedStreamObject()
            stream.set_data(f"BT /F1 12 Tf 72 700 Td ({text}) Tj ET".encode())
            page[NameObject("/Contents")] = writer._add_object(stream)
    if password:
        writer.encrypt(password, algorithm="RC4-128")
    writer.write(path)


def bodies(document) -> str:
    return "\n".join(s.body for s in document.sections)


# Reading files -------------------------------------------------------------------------


def test_markdown_keeps_the_headings_above_each_section(tmp_path):
    path = tmp_path / "handbook.md"
    path.write_text(
        "\ufeff# Lab handbook\nWelcome.\n<!-- draft: ask Kim -->\n"
        "## Visitors ##\nAsk first.\n### Badges\nWear one.\n"
        "```sh\n# not a heading\n```\n## Food\nNot at the benches.\n",
        encoding="utf-8",
    )
    document = read_document(path)
    assert document.title == "Lab handbook"
    assert [s.title for s in document.sections] == [
        "",
        "Visitors",
        "Visitors > Badges",
        "Food",
    ]
    assert "# not a heading" in document.sections[2].body
    assert "draft" not in bodies(document)


def test_a_document_without_one_top_heading_is_named_after_its_file(tmp_path):
    path = tmp_path / "safety_rules-2026.md"
    path.write_text("# Lasers\nWear goggles.\n# Acids\nWear gloves.\n")
    document = read_document(path)
    assert document.title == "Safety rules 2026"
    assert [s.title for s in document.sections] == ["Lasers", "Acids"]


def test_long_text_without_line_breaks_is_split_and_nothing_is_lost(tmp_path):
    path = tmp_path / "rules.txt"
    text = " ".join(f"word{i}" for i in range(2000))
    path.write_text(text)
    document = read_document(path)
    assert max(len(s.body) for s in document.sections) <= SECTION_CHARS
    assert bodies(document).split() == text.split()


def test_word_headings_lists_tables_and_custom_styles(tmp_path):
    source = docx.Document()
    source.add_paragraph("Chemical Safety", style="Title")
    source.add_heading("Storage", 1)
    source.add_paragraph("Keep acids and bases apart.", style="List Bullet")
    company = source.styles.add_style("Company Heading", WD_STYLE_TYPE.PARAGRAPH)
    company.base_style = source.styles["Heading 2"]
    source.add_paragraph("Limits", style="Company Heading")
    table = source.add_table(rows=2, cols=2)
    for cell, text in zip(
        [c for row in table.rows for c in row.cells],
        ["Chemical", "Limit", "Acetone", "5 L"],
    ):
        cell.text = text
    inner = table.cell(1, 1).add_table(rows=1, cols=1)
    inner.cell(0, 0).text = "per cabinet"
    path = tmp_path / "chem.docx"
    source.save(path)

    document = read_document(path)
    assert document.title == "Chemical Safety"
    assert [(s.title, s.body) for s in document.sections] == [
        ("Storage", "- Keep acids and bases apart."),
        ("Storage > Limits", "Chemical | Limit\nAcetone | 5 L per cabinet"),
    ]


def test_word_text_in_content_controls_and_tracked_changes_is_kept(tmp_path):
    source = docx.Document()
    body = source.element.body
    for xml in (
        "<w:sdt {ns}><w:sdtContent><w:p><w:r><w:t>Approved by the lab head.</w:t></w:r></w:p></w:sdtContent></w:sdt>",
        "<w:p {ns}><w:r><w:t xml:space='preserve'>Food is </w:t></w:r>"
        "<w:del w:id='1' w:author='a'><w:r><w:delText>allowed</w:delText></w:r></w:del>"
        "<w:ins w:id='2' w:author='a'><w:r><w:t>forbidden</w:t></w:r></w:ins>"
        "<w:r><w:t>.</w:t></w:r></w:p>",
    ):
        body.insert(len(body) - 1, parse_xml(xml.format(ns=nsdecls("w"))))
    path = tmp_path / "food.docx"
    source.save(path)
    assert (
        bodies(read_document(path)) == "Approved by the lab head.\nFood is forbidden."
    )


def test_pdf_sections_are_pages_and_pages_without_text_are_reported(tmp_path):
    path = tmp_path / "laser-manual.pdf"
    write_pdf(path, "Wear goggles.", "", "Close the shutter.")
    document = read_document(path)
    assert (document.title, document.pages) == ("Laser manual", 3)
    assert [(s.title, s.body) for s in document.sections] == [
        ("Page 1", "Wear goggles."),
        ("Page 3", "Close the shutter."),
    ]
    assert document.warning == "1 of 3 pages hold no text"


def test_files_that_cannot_be_used_say_why(tmp_path):
    write_pdf(tmp_path / "scan.pdf", "")
    write_pdf(tmp_path / "locked.pdf", "Secret", password="pw")
    (tmp_path / "broken.docx").write_bytes(b"not a zip")
    (tmp_path / "old.doc").write_bytes(b"\xd0\xcf")
    (tmp_path / "latin.md").write_bytes("Caf\xe9".encode("latin-1"))
    (tmp_path / "empty.md").write_text("# Title only\n")
    for name, reason in {
        "scan.pdf": "OCR",
        "locked.pdf": "password protected",
        "broken.docx": "damaged",
        "old.doc": ".doc is not supported",
        "latin.md": "UTF-8",
        "empty.md": "no text",
    }.items():
        with pytest.raises(DocumentError, match=reason):
            read_document(tmp_path / name)


# The folder ------------------------------------------------------------------------------


async def test_short_documents_are_returned_whole():
    library = await KnowledgeBase(EXAMPLES_DIR).library()
    results = library.search("anything")["results"]
    assert len(results) == sum(len(d.sections) for d in library.documents) == 2


async def test_long_documents_are_narrowed_to_the_matching_sections(tmp_path):
    (tmp_path / "handbook.md").write_text(HANDBOOK)
    (tmp_path / "vi").mkdir()
    (tmp_path / "vi" / "khach.md").write_text(
        "# Quy định khách\nKhách phải đeo thẻ.\n", encoding="utf-8"
    )
    library = await KnowledgeBase(tmp_path).library()

    results = library.search("visitor guest badge")["results"]
    assert len(results) <= MAX_SECTIONS
    assert results[0]["document"] == "Lab handbook"
    assert results[0]["section"] == "Visitors > Badges"
    assert library.search("quy dinh khach")["results"][0]["document"] == (
        "Quy định khách"
    )

    nothing = library.search("zeppelin")
    assert "No section has these words" in nothing["note"]
    assert "Lab handbook" in nothing["documents"]


async def test_changes_in_the_folder_are_picked_up_without_a_restart(tmp_path):
    rules, bad = tmp_path / "rules.md", tmp_path / "bad.pdf"
    rules.write_text("No food.")
    bad.write_bytes(b"%PDF-half a file")
    (tmp_path / "~$rules.docx").write_bytes(b"lock")
    (tmp_path / ".hidden").mkdir()
    (tmp_path / ".hidden" / "x.md").write_text("Hidden.")
    base = KnowledgeBase(tmp_path)

    first = await base.library()
    assert [d.title for d in first.documents] == ["Rules"]
    assert list(first.skipped) == ["bad.pdf"]
    assert await base.library() is first  # nothing changed: nothing read again

    rules.write_text("Food in the kitchen only.")
    os.utime(rules, ns=(1, 1))
    write_pdf(bad, "Now complete.")
    second = await base.library()
    assert "kitchen" in str(second.search("food")) and not second.skipped

    rules.unlink()
    assert [d.title for d in (await base.library()).documents] == ["Bad"]
    bad.unlink()
    assert "not published any" in (await base.library()).search("food")["note"]


async def test_documents_stay_available_when_the_folder_disappears(tmp_path):
    folder = tmp_path / "docs"
    folder.mkdir()
    (folder / "rules.md").write_text("No food.")
    base = KnowledgeBase(folder)
    library = await base.library()
    folder.rename(tmp_path / "moved")
    assert await base.library() is library


async def test_two_documents_with_one_title_are_told_apart(tmp_path):
    for name in ("v1.md", "v2.md"):
        (tmp_path / name).write_text(f"# Visitor policy\nThis is {name}.\n")
    library = await KnowledgeBase(tmp_path).library()
    assert [d.title for d in library.documents] == [
        "Visitor policy (v1.md)",
        "Visitor policy (v2.md)",
    ]
    assert "This is v2" in library.read("Visitor policy (v2.md)")["text"]
    assert len(library.read("visitor policy")["did_you_mean"]) == 2


async def test_a_long_document_is_read_in_parts_that_add_up(tmp_path):
    text = "# Manual\n" + "".join(
        f"## Step {i}\n{'x' * 50} number{i}\n" * 1 for i in range(400)
    )
    (tmp_path / "manual.md").write_text(text)
    library = await KnowledgeBase(tmp_path).library()
    first = library.read("manual")
    parts = [library.read("manual", n)["text"] for n in range(1, first["parts"] + 1)]
    assert len(parts) > 1 and max(map(len, parts)) <= PART_CHARS * 1.1
    assert all(f"number{i}\n" in "\n".join(parts) + "\n" for i in range(400))
    assert "parts 1 to" in library.read("manual", 99)["error"]
    assert "manual" in str(library.read("budget")["did_you_mean"]).lower()


# In the chat -----------------------------------------------------------------------------


async def test_the_assistant_answers_from_the_documents(
    make_conversation, tmp_path, store
):
    (tmp_path / "handbook.md").write_text(HANDBOOK)
    script = Script(
        ("tool", ("read_lab_document", {})),
        ("tool", ("search_lab_documents", {"question": "visitor guest badge"})),
        ("tool", ("read_lab_document", {"document": "lab handbook"})),
        ("text", "Guests wear a red badge. Source: Lab handbook, Visitors"),
    )
    conv: Conversation = make_conversation(script)
    conv.knowledge = KnowledgeBase(tmp_path)
    [reply] = await conv.handle("Can I bring a visitor?", no_status)

    assert reply["text"].endswith("Source: Lab handbook, Visitors")
    listed, found, whole = script.tool_returns()
    assert listed["documents"][0]["sections"][-1] == "Visitors"
    assert "red badge" in found["results"][0]["text"]
    assert whole["parts"] == 1 and "red badge" in whole["text"]


# Configuration ---------------------------------------------------------------------------


def test_the_folder_setting(tmp_path):
    def settings(value: str) -> Settings:
        return Settings(_env_file=None, KNOWLEDGE_DIR=value)

    assert settings("").knowledge_dir == EXAMPLES_DIR
    assert settings(str(tmp_path)).knowledge_dir == tmp_path
    with pytest.raises(ValueError, match="does not exist"):
        KnowledgeBase(tmp_path / "missing")


async def test_the_check_command_reports_unused_files(tmp_path, capsys):
    (tmp_path / "rules.md").write_text("No food at the benches.")
    assert await knowledge_check.main(tmp_path, "food")
    assert "[Rules]\nNo food at the benches." in capsys.readouterr().out

    (tmp_path / "old.doc").write_bytes(b"x")
    assert not await knowledge_check.main(tmp_path, None)
    assert "SKIP  old.doc" in capsys.readouterr().out
