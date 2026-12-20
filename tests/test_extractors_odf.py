"""Tests for the stdlib-only OpenDocument extractors (.odt/.ods/.odp).

Fixtures are minimal ODF packages built in memory (zipfile + ElementTree):
no network, no external files. Coverage: heading ``#`` prefixes (default and
clamped outline levels), lists, tables with ``" | "`` cells, sheet/slide
markers, ODP notes skipping (both mechanisms), repeat expansion with the
``REPEAT_CAP``, empty bodies, ``meta.xml`` metadata blocks (full mapping,
all three kinds, backward compatibility without meta.xml, broken meta.xml
is best-effort), corrupt input -> ``ExtractorError``, and the package-level
dispatch/availability.
"""
import io
import xml.etree.ElementTree as ET
import zipfile

import pytest

from rag.indexer.extractors import ExtractorError, available_exts, extract
from rag.indexer.extractors.odf import REPEAT_CAP, extract_odp, extract_ods, extract_odt

NS = {
    "office": "urn:oasis:names:tc:opendocument:xmlns:office:1.0",
    "text": "urn:oasis:names:tc:opendocument:xmlns:text:1.0",
    "table": "urn:oasis:names:tc:opendocument:xmlns:table:1.0",
    "draw": "urn:oasis:names:tc:opendocument:xmlns:drawing:1.0",
    "presentation": "urn:oasis:names:tc:opendocument:xmlns:presentation:1.0",
}

for _prefix, _uri in NS.items():
    ET.register_namespace(_prefix, _uri)

MIME_ODT = "application/vnd.oasis.opendocument.text"
MIME_ODS = "application/vnd.oasis.opendocument.spreadsheet"
MIME_ODP = "application/vnd.oasis.opendocument.presentation"


def _q(kind: str, local: str) -> str:
    """Qualified tag name for ElementTree building."""
    return f"{{{NS[kind]}}}{local}"


def _odf_package(content_xml: str, mimetype: str = MIME_ODT,
                 meta_xml: str | None = None) -> bytes:
    """A minimal ODF package: a ZIP with a mimetype entry + content.xml
    (+ an optional meta.xml entry)."""
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("mimetype", mimetype)
        zf.writestr("content.xml", content_xml)
        if meta_xml is not None:
            zf.writestr("meta.xml", meta_xml)
    return buf.getvalue()


def _meta_xml(title="Meta Title", creator="Meta Author", subject="Meta Subject",
              description="Meta Description", date="2023-05-06T07:08:09",
              generator="TestGen 1.0") -> str:
    """A minimal ODF meta.xml (document properties) with the given fields."""
    return f"""<?xml version="1.0" encoding="UTF-8"?>
<office:document-meta
    xmlns:office="urn:oasis:names:tc:opendocument:xmlns:office:1.0"
    xmlns:meta="urn:oasis:names:tc:opendocument:xmlns:meta:1.0"
    xmlns:dc="http://purl.org/dc/elements/1.1/">
  <dc:title>{title}</dc:title>
  <dc:creator>{creator}</dc:creator>
  <dc:subject>{subject}</dc:subject>
  <dc:description>{description}</dc:description>
  <dc:date>{date}</dc:date>
  <meta:generator>{generator}</meta:generator>
</office:document-meta>
"""


def _serialize(root) -> str:
    return ET.tostring(root, encoding="unicode")


def _odt_root():
    root = ET.Element(_q("office", "document-content"))
    body = ET.SubElement(root, _q("office", "body"))
    text = ET.SubElement(body, _q("office", "text"))
    return root, text


def _ods_root():
    root = ET.Element(_q("office", "document-content"))
    body = ET.SubElement(root, _q("office", "body"))
    spreadsheet = ET.SubElement(body, _q("office", "spreadsheet"))
    return root, spreadsheet


def _odp_root():
    root = ET.Element(_q("office", "document-content"))
    body = ET.SubElement(root, _q("office", "body"))
    presentation = ET.SubElement(body, _q("office", "presentation"))
    return root, presentation


def _cell(row, text: str = "", **attrs):
    cell = ET.SubElement(row, _q("table", "cell"), attrs)
    if text:
        ET.SubElement(cell, _q("text", "p")).text = text
    return cell


def _add_text_frame(page, blocks):
    """A draw:frame -> draw:text-box with (kind, text) blocks (h/p)."""
    frame = ET.SubElement(page, _q("draw", "frame"))
    text_box = ET.SubElement(frame, _q("draw", "text-box"))
    for kind, text in blocks:
        if kind == "h":
            el = ET.SubElement(text_box, _q("text", "h"),
                               {_q("text", "outline-level"): "1"})
        else:
            el = ET.SubElement(text_box, _q("text", "p"))
        el.text = text


# --- ODT -------------------------------------------------------------------------


def test_odt_headings_paragraphs_lists_tables():
    root, text = _odt_root()
    heading = ET.SubElement(text, _q("text", "h"), {_q("text", "outline-level"): "1"})
    heading.text = "Intro "
    span = ET.SubElement(heading, _q("text", "span"))
    span.text = "bold"
    span.tail = " tail"  # inline markup is flattened, spacing preserved
    ET.SubElement(text, _q("text", "p")).text = "first para"
    ET.SubElement(text, _q("text", "p"))  # empty paragraph: skipped
    listing = ET.SubElement(text, _q("text", "list"))
    for item_text in ("first item", "second item"):
        item = ET.SubElement(listing, _q("text", "list-item"))
        ET.SubElement(item, _q("text", "p")).text = item_text
    table = ET.SubElement(text, _q("table", "table"))
    row1 = ET.SubElement(table, _q("table", "row"))
    _cell(row1, "a")
    _cell(row1, "b")
    row2 = ET.SubElement(table, _q("table", "row"))
    _cell(row2, "c")
    _cell(row2)  # empty cell kept inside a non-empty row
    result = extract_odt(_odf_package(_serialize(root)))
    assert result == (
        "# Intro bold tail\n\n"
        "first para\n\n"
        "- first item\n\n"
        "- second item\n\n"
        "a | b\n\n"
        "c | "
    )


def test_odt_outline_levels_default_and_clamp():
    root, text = _odt_root()
    h = ET.SubElement(text, _q("text", "h"))  # no attribute -> default 1
    h.text = "no level"
    h6 = ET.SubElement(text, _q("text", "h"), {_q("text", "outline-level"): "6"})
    h6.text = "level six"
    hbig = ET.SubElement(text, _q("text", "h"), {_q("text", "outline-level"): "99"})
    hbig.text = "clamped"
    hjunk = ET.SubElement(text, _q("text", "h"), {_q("text", "outline-level"): "abc"})
    hjunk.text = "junk"
    result = extract_odt(_odf_package(_serialize(root)))
    assert "# no level" in result
    assert "###### level six" in result
    assert "###### clamped" in result  # above 6 -> clamped
    assert "# junk" in result  # invalid -> default 1


def test_odt_repeat_expansion_capped():
    root, text = _odt_root()
    table = ET.SubElement(text, _q("table", "table"))
    row = ET.SubElement(table, _q("table", "row"),
                        {_q("table", "number-rows-repeated"): str(REPEAT_CAP + 36)})
    _cell(row, "x", **{_q("table", "number-columns-repeated"): str(REPEAT_CAP + 100)})
    result = extract_odt(_odf_package(_serialize(root)))
    row_text = " | ".join(["x"] * REPEAT_CAP)
    blocks = result.split("\n\n")
    assert len(blocks) == REPEAT_CAP  # rows capped, not 100
    assert all(block == row_text for block in blocks)  # columns capped too


def test_odt_empty_body_is_empty_string():
    root, _text = _odt_root()
    assert extract_odt(_odf_package(_serialize(root))) == ""


# --- ODS -------------------------------------------------------------------------


def test_ods_sheets_values_repeats_and_empty_rows():
    root, spreadsheet = _ods_root()
    sheet1 = ET.SubElement(spreadsheet, _q("table", "table"), {_q("table", "name"): "Budget"})
    row1 = ET.SubElement(sheet1, _q("table", "row"))
    _cell(row1, "42.5", **{_q("office", "value"): "42.5"})  # office:value wins
    _cell(row1, "income")
    _cell(row1, "", **{_q("office", "value"): "7",
                       _q("table", "number-columns-repeated"): "3"})
    ET.SubElement(sheet1, _q("table", "row"))  # fully empty row: skipped
    row_rep = ET.SubElement(sheet1, _q("table", "row"),
                            {_q("table", "number-rows-repeated"): "2"})
    _cell(row_rep, "r")
    _cell(row_rep, "s")
    sheet2 = ET.SubElement(spreadsheet, _q("table", "table"))  # no name -> Sheet 2
    row2 = ET.SubElement(sheet2, _q("table", "row"))
    _cell(row2, "z")
    result = extract_ods(_odf_package(_serialize(root), MIME_ODS))
    assert result == (
        "=== Sheet: Budget ===\n\n"
        "42.5 | income | 7 | 7 | 7\n\n"
        "r | s\n\n"
        "r | s\n\n"
        "=== Sheet: Sheet 2 ===\n\n"
        "z"
    )


def test_ods_empty_body_is_empty_string():
    root, _spreadsheet = _ods_root()
    assert extract_ods(_odf_package(_serialize(root), MIME_ODS)) == ""


# --- ODP -------------------------------------------------------------------------


def test_odp_slides_and_notes_skipped():
    root, presentation = _odp_root()
    slide1 = ET.SubElement(presentation, _q("draw", "page"), {_q("draw", "name"): "page1"})
    _add_text_frame(slide1, [("h", "Title"), ("p", "body")])
    # speaker notes inside the slide (presentation:notes subtree): not indexed
    notes = ET.SubElement(slide1, _q("presentation", "notes"))
    notes_frame = ET.SubElement(notes, _q("draw", "frame"),
                                {_q("presentation", "class"): "notes"})
    notes_box = ET.SubElement(notes_frame, _q("draw", "text-box"))
    ET.SubElement(notes_box, _q("text", "p")).text = "speaker notes text"
    # a notes "page" (presentation:class="notes"): skipped entirely, not numbered
    notes_page = ET.SubElement(presentation, _q("draw", "page"),
                               {_q("presentation", "class"): "notes"})
    _add_text_frame(notes_page, [("p", "notes page text")])
    slide2 = ET.SubElement(presentation, _q("draw", "page"), {_q("draw", "name"): "page2"})
    _add_text_frame(slide2, [("p", "third slide")])
    result = extract_odp(_odf_package(_serialize(root), MIME_ODP))
    assert result == (
        "=== Slide 1 ===\n\n"
        "# Title\n\n"
        "body\n\n"
        "=== Slide 2 ===\n\n"  # numbering counts visible slides only
        "third slide"
    )
    assert "notes" not in result.lower()
    assert "speaker" not in result


def test_odp_empty_body_is_empty_string():
    root, _presentation = _odp_root()
    assert extract_odp(_odf_package(_serialize(root), MIME_ODP)) == ""


# --- metadata (meta.xml) ------------------------------------------------------------


def _make_kind(kind: str):
    """(content_xml, mimetype, extractor) for one of odt/ods/odp, one block."""
    if kind == "odt":
        root, text = _odt_root()
        ET.SubElement(text, _q("text", "p")).text = "body"
        return _serialize(root), MIME_ODT, extract_odt
    if kind == "ods":
        root, spreadsheet = _ods_root()
        sheet = ET.SubElement(spreadsheet, _q("table", "table"))
        _cell(ET.SubElement(sheet, _q("table", "row")), "body")
        return _serialize(root), MIME_ODS, extract_ods
    root, presentation = _odp_root()
    _add_text_frame(ET.SubElement(presentation, _q("draw", "page")), [("p", "body")])
    return _serialize(root), MIME_ODP, extract_odp


def test_odt_metadata_block_full_mapping():
    root, text = _odt_root()
    ET.SubElement(text, _q("text", "p")).text = "body"
    result = extract_odt(_odf_package(_serialize(root), meta_xml=_meta_xml()))
    assert result == (
        "=== Document metadata ===\n"
        "Title: Meta Title\n"
        "Author: Meta Author\n"
        "Subject: Meta Subject\n"
        "Description: Meta Description\n"
        "Creator: TestGen 1.0\n"  # meta:generator -> Creator
        "Created: 2023-05-06"  # dc:date normalized to YYYY-MM-DD
        "\n\n"
        "body"
    )


@pytest.mark.parametrize("kind", ["odt", "ods", "odp"])
def test_odf_metadata_all_kinds(kind):
    content, mimetype, fn = _make_kind(kind)
    result = fn(_odf_package(content, mimetype, meta_xml=_meta_xml()))
    assert result.startswith("=== Document metadata ===\n")
    for line in ("Title: Meta Title", "Author: Meta Author",
                 "Subject: Meta Subject", "Description: Meta Description",
                 "Creator: TestGen 1.0", "Created: 2023-05-06"):
        assert line in result
    assert result.endswith("\n\nbody")  # the content follows the block


def test_odf_without_meta_xml_unchanged():
    root, text = _odt_root()
    ET.SubElement(text, _q("text", "p")).text = "body"
    # no meta.xml entry at all: the extraction is byte-for-byte the old one
    assert extract_odt(_odf_package(_serialize(root))) == "body"


def test_odf_broken_meta_xml_does_not_break_extraction():
    root, text = _odt_root()
    ET.SubElement(text, _q("text", "p")).text = "body"
    # meta.xml is best-effort: a broken entry must not affect the content
    result = extract_odt(
        _odf_package(_serialize(root), meta_xml="<office:document-meta><unclosed>")
    )
    assert result == "body"


def test_odf_meta_xml_empty_fields_are_skipped():
    root, text = _odt_root()
    ET.SubElement(text, _q("text", "p")).text = "body"
    meta = _meta_xml(title="", subject="   ", date="")
    result = extract_odt(_odf_package(_serialize(root), meta_xml=meta))
    assert result == (
        "=== Document metadata ===\n"
        "Author: Meta Author\n"
        "Description: Meta Description\n"
        "Creator: TestGen 1.0"
        "\n\n"
        "body"
    )


# --- corrupt input -----------------------------------------------------------------


def test_odf_corrupt_input_raises():
    missing_entry = io.BytesIO()
    with zipfile.ZipFile(missing_entry, "w") as zf:
        zf.writestr("README", "no content here")
    bad_xml = io.BytesIO()
    with zipfile.ZipFile(bad_xml, "w") as zf:
        zf.writestr("content.xml", "<office:document-content><unclosed>")
    for fn, kind in ((extract_odt, "ODT"), (extract_ods, "ODS"), (extract_odp, "ODP")):
        with pytest.raises(ExtractorError, match=f"{kind} unreadable"):
            fn(b"not a zip at all")
        with pytest.raises(ExtractorError, match=f"{kind} unreadable"):
            fn(missing_entry.getvalue())
        with pytest.raises(ExtractorError, match=f"{kind} unreadable"):
            fn(bad_xml.getvalue())


# --- package-level dispatch and availability ---------------------------------------


def test_extract_dispatch_odf():
    root, text = _odt_root()
    ET.SubElement(text, _q("text", "p")).text = "dispatched odt"
    assert extract(_odf_package(_serialize(root)), "doc.ODT") == "dispatched odt"

    root2, spreadsheet = _ods_root()
    sheet = ET.SubElement(spreadsheet, _q("table", "table"))
    _cell(ET.SubElement(sheet, _q("table", "row")), "v")
    assert extract(_odf_package(_serialize(root2), MIME_ODS), "doc.ods") == (
        "=== Sheet: Sheet 1 ===\n\nv"
    )

    root3, presentation = _odp_root()
    _add_text_frame(ET.SubElement(presentation, _q("draw", "page")),
                    [("p", "hello odp")])
    assert extract(_odf_package(_serialize(root3), MIME_ODP), "doc.odp") == (
        "=== Slide 1 ===\n\nhello odp"
    )


def test_stdlib_odf_exts_always_available():
    avail = available_exts()
    for ext in (".odt", ".ods", ".odp"):
        assert ext in avail  # stdlib-only: no library needed
