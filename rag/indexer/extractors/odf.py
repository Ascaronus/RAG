"""Text extraction from OpenDocument formats (.odt/.ods/.odp) — stdlib only.

Pure Python, NO new dependency: ``zipfile`` + ``xml.etree.ElementTree``.
Every ODF file is a ZIP package whose ``content.xml`` holds the document
body (``office:body`` -> ``office:text`` / ``office:spreadsheet`` /
``office:presentation``).

- ODT: headings (``#``*level prefixes from ``text:outline-level``, default
  1, clamped to 1..6), paragraphs, lists (``- `` per ``text:list-item``) and
  tables (``table:table-row`` -> cells joined by ``" | "``, cell text = the
  joined ``text:p`` paragraphs), all in document order;
- ODS: one ``=== Sheet: <name> ===`` block per ``table:table`` (name from the
  ``table:name`` attribute, ``Sheet N`` when empty), rows as ``" | "``-joined
  cell values (``office:value`` when present, otherwise the cell text);
- ODP: one ``=== Slide N ===`` block per visible slide, then the text of the
  slide's frames (``draw:frame`` -> ``draw:text-box`` -> ``text:h``/``text:p``)
  in document order; ``text:h`` gets ``#`` prefixes like in ODT.

All blocks are joined with a blank line (``"\\n\\n"``); list items are
individual blocks too (``- ...``).

The package's ``meta.xml`` (document properties) is mapped onto the
canonical metadata keys (``dc:title``/``dc:creator``/``dc:subject``/
``dc:description``/``dc:date``/``meta:generator``) and prepended as a
``=== Document metadata ===`` block (see ``.metadata``). It is best-effort:
a missing or broken ``meta.xml`` never affects the content extraction.

Limitations (deliberate):
- speaker notes are NOT indexed: ``presentation:notes`` subtrees inside a
  slide and ``draw:page`` elements marked ``presentation:class="notes"``
  are skipped (slide numbering counts visible slides only);
- repeated cells/rows (``table:number-columns-repeated`` /
  ``table:number-rows-repeated``) are expanded but capped at ``REPEAT_CAP``
  copies, so a pathological file cannot blow up the extracted text;
- nested tables are flattened into the outer cell's text, not indexed as
  separate tables;
- embedded objects, charts and images are ignored (no OCR in this module).

Unreadable input (not a ZIP / no ``content.xml`` / XML parse error) raises
``ExtractorError`` ("<KIND> unreadable: ...") — a deterministic skip on the
source side. An empty result is allowed: the source filters by MIN_CHARS.
"""
import io
import xml.etree.ElementTree as ET
import zipfile

from . import ExtractorError
from .metadata import format_metadata

# ODF namespaces (OASIS OpenDocument)
_OFFICE = "urn:oasis:names:tc:opendocument:xmlns:office:1.0"
_TEXT = "urn:oasis:names:tc:opendocument:xmlns:text:1.0"
_TABLE = "urn:oasis:names:tc:opendocument:xmlns:table:1.0"
_DRAW = "urn:oasis:names:tc:opendocument:xmlns:drawing:1.0"
_PRESENTATION = "urn:oasis:names:tc:opendocument:xmlns:presentation:1.0"
_DC = "http://purl.org/dc/elements/1.1/"
_META_NS = "urn:oasis:names:tc:opendocument:xmlns:meta:1.0"

# Cap for table:number-columns-repeated / table:number-rows-repeated expansion.
REPEAT_CAP = 64


def _q(namespace: str, local: str) -> str:
    """Clark-notation qualified name for ElementTree tag/attribute lookup."""
    return f"{{{namespace}}}{local}"


def _read_meta_fields(zf: zipfile.ZipFile) -> dict:
    """Canonical metadata fields from the package's ``meta.xml`` (best-effort).

    Maps ``dc:title``/``dc:creator``/``dc:subject``/``dc:description``/
    ``dc:date`` and ``meta:generator`` onto the canonical keys. Any problem
    (missing entry, unreadable XML) yields ``{}``: metadata never breaks
    content extraction — only ``content.xml`` failures raise.
    """
    try:
        raw = zf.read("meta.xml")
        root = ET.fromstring(raw)
    except Exception:
        return {}
    fields: dict[str, str] = {}
    for tag, canonical in (
        (_q(_DC, "title"), "Title"),
        (_q(_DC, "creator"), "Author"),
        (_q(_DC, "subject"), "Subject"),
        (_q(_DC, "description"), "Description"),
        (_q(_DC, "date"), "Created"),
        (_q(_META_NS, "generator"), "Creator"),
    ):
        elem = root.find(tag)
        if elem is not None and elem.text and elem.text.strip():
            fields[canonical] = elem.text.strip()
    return fields


def _open_package(body: bytes, kind: str):
    """Open the ODF ZIP package once -> (``content.xml`` root, meta.xml fields).

    ``kind`` is the human-readable format name used in the error message
    ("ODT"/"ODS"/"ODP"). Any ``content.xml`` failure (not a ZIP, missing
    entry, bad XML) raises ``ExtractorError``; ``meta.xml`` is best-effort
    (:func:`_read_meta_fields` never raises).
    """
    try:
        with zipfile.ZipFile(io.BytesIO(body)) as zf:
            raw = zf.read("content.xml")
            meta_fields = _read_meta_fields(zf)
    except Exception as e:
        raise ExtractorError(f"{kind} unreadable: {e}") from None
    try:
        return ET.fromstring(raw), meta_fields
    except ET.ParseError as e:
        raise ExtractorError(f"{kind} unreadable: {e}") from None


def _metadata_parts(fields: dict) -> list[str]:
    """The ``=== Document metadata ===`` block as the first part (or none)."""
    block = format_metadata(fields)
    return [block] if block else []


def _repeat_count(elem, attr: str) -> int:
    """Repeat count requested by *elem* for *attr*, clamped to ``REPEAT_CAP``.

    A missing/invalid attribute means 1; values above the cap are truncated
    (never 0 or negative).
    """
    try:
        n = int(elem.get(attr) or 1)
    except (TypeError, ValueError):
        n = 1
    return max(1, min(n, REPEAT_CAP))


def _inline_text(elem) -> str:
    """All text under *elem* with inline markup flattened (text:span, text:a).

    Text nodes keep their own whitespace, so a plain concatenation preserves
    the sentence spacing ("Hello " + "bold" + " world").
    """
    return "".join(elem.itertext()).strip()


def _block_text(elem) -> str:
    """Text of a block container (cell, list item): one chunk per descendant
    ``text:p``, chunks joined with " ". Falls back to the flattened inline
    text when there is no ``text:p`` (bare fragments, heading bodies).
    """
    chunks = []
    for p in elem.iter(_q(_TEXT, "p")):
        t = _inline_text(p)
        if t:
            chunks.append(t)
    if chunks:
        return " ".join(chunks)
    return _inline_text(elem)


def _outline_level(heading) -> int:
    """Heading level from ``text:outline-level`` (default 1, clamped to 1..6)."""
    try:
        level = int(heading.get(_q(_TEXT, "outline-level")) or 1)
    except (TypeError, ValueError):
        level = 1
    return max(1, min(level, 6))


def _iter_rows(table):
    """``table:table-row`` elements of *table* in document order.

    Direct rows plus rows wrapped in ``table:table-header-rows`` /
    ``table:table-row-group``; nested ``table:table`` elements are NOT
    descended into (they are flattened into the outer cell's text instead).
    """
    for child in table:
        if child.tag == _q(_TABLE, "row"):
            yield child
        elif child.tag in (_q(_TABLE, "header-rows"), _q(_TABLE, "row-group")):
            yield from _iter_rows(child)


def _iter_cells(row):
    """Direct ``table:table-cell`` / ``table:covered-table-cell`` children."""
    for child in row:
        if child.tag in (_q(_TABLE, "cell"), _q(_TABLE, "covered-cell")):
            yield child


def _walk_table(table, parts: list[str], value_attr: str | None = None) -> None:
    """Flatten one table into ``" | "``-joined row blocks (repeats expanded).

    ``value_attr``: when given and present (non-empty) on a cell, the cell's
    value is that attribute — ODS ``office:value`` for numeric cells;
    otherwise the cell's text is used.
    """
    for row in _iter_rows(table):
        for _ in range(_repeat_count(row, _q(_TABLE, "number-rows-repeated"))):
            cells: list[str] = []
            for cell in _iter_cells(row):
                text = None
                if value_attr is not None:
                    attr_value = cell.get(value_attr)
                    if attr_value is not None and attr_value.strip():
                        text = attr_value.strip()
                if text is None:
                    text = _block_text(cell)
                cells.extend([text] * _repeat_count(
                    cell, _q(_TABLE, "number-columns-repeated")))
            if any(c.strip() for c in cells):  # skip fully empty rows
                parts.append(" | ".join(cells))


def _walk_odt_text(container, parts: list[str]) -> None:
    """Flatten one ODF text container (``office:text`` / ``text:section``)."""
    for child in container:
        tag = child.tag
        if tag == _q(_TEXT, "h"):
            text = _inline_text(child)
            if text:
                parts.append(f"{'#' * _outline_level(child)} {text}")
        elif tag == _q(_TEXT, "p"):
            text = _inline_text(child)
            if text:
                parts.append(text)
        elif tag == _q(_TEXT, "list"):
            for item in child:
                if item.tag != _q(_TEXT, "list-item"):
                    continue
                text = _block_text(item)
                if text:
                    parts.append(f"- {text}")
        elif tag == _q(_TABLE, "table"):
            _walk_table(child, parts)
        elif tag == _q(_TEXT, "section"):
            _walk_odt_text(child, parts)
        # anything else (metadata, drawing anchors without text) — ignored


def extract_odt(body: bytes) -> str:
    """ODT bytes -> text: headings, paragraphs, lists and tables in order.

    The ``meta.xml`` metadata (when present) is prepended as a
    ``=== Document metadata ===`` block (best-effort).

    Exceptions:
        ExtractorError : not a ZIP / no ``content.xml`` / XML parse error.
    """
    root, meta_fields = _open_package(body, "ODT")
    parts: list[str] = _metadata_parts(meta_fields)
    office_body = root.find(_q(_OFFICE, "body"))
    text_body = office_body.find(_q(_OFFICE, "text")) if office_body is not None else None
    if text_body is None:
        return ""
    _walk_odt_text(text_body, parts)
    return "\n\n".join(parts)


def extract_ods(body: bytes) -> str:
    """ODS bytes -> text: one ``=== Sheet: <name> ===`` block per spreadsheet.

    Cell value = ``office:value`` attribute when present (numbers), otherwise
    the cell's ``text:p`` text. Repeated columns/rows are expanded up to
    ``REPEAT_CAP``; fully empty rows are skipped. The ``meta.xml`` metadata
    (when present) is prepended as a ``=== Document metadata ===`` block
    (best-effort).

    Exceptions:
        ExtractorError : not a ZIP / no ``content.xml`` / XML parse error.
    """
    root, meta_fields = _open_package(body, "ODS")
    parts: list[str] = _metadata_parts(meta_fields)
    office_body = root.find(_q(_OFFICE, "body"))
    spreadsheet = (
        office_body.find(_q(_OFFICE, "spreadsheet")) if office_body is not None else None
    )
    if spreadsheet is None:
        return ""
    sheets = [child for child in spreadsheet if child.tag == _q(_TABLE, "table")]
    for n, sheet in enumerate(sheets, 1):
        name = (sheet.get(_q(_TABLE, "name")) or "").strip() or f"Sheet {n}"
        parts.append(f"=== Sheet: {name} ===")
        _walk_table(sheet, parts, value_attr=_q(_OFFICE, "value"))
    return "\n\n".join(parts)


def _walk_slide(page, parts: list[str]) -> None:
    """Text blocks of one slide's frames in document order.

    Recurses through the frame tree (``draw:frame`` -> ``draw:text-box`` ->
    text content); ``presentation:notes`` subtrees (speaker notes) are
    skipped — notes are not indexed (module docstring).
    """

    def walk(elem) -> None:
        for child in elem:
            if child.tag == _q(_PRESENTATION, "notes"):
                continue
            if child.tag == _q(_TEXT, "h"):
                text = _inline_text(child)
                if text:
                    parts.append(f"{'#' * _outline_level(child)} {text}")
            elif child.tag == _q(_TEXT, "p"):
                text = _inline_text(child)
                if text:
                    parts.append(text)
            else:
                walk(child)

    walk(page)


def extract_odp(body: bytes) -> str:
    """ODP bytes -> text: one ``=== Slide N ===`` block per visible slide.

    Speaker notes are NOT indexed: ``presentation:notes`` subtrees and
    ``draw:page`` elements with ``presentation:class="notes"`` are skipped,
    and slide numbering counts visible slides only. The ``meta.xml`` metadata
    (when present) is prepended as a ``=== Document metadata ===`` block
    (best-effort).

    Exceptions:
        ExtractorError : not a ZIP / no ``content.xml`` / XML parse error.
    """
    root, meta_fields = _open_package(body, "ODP")
    parts: list[str] = _metadata_parts(meta_fields)
    office_body = root.find(_q(_OFFICE, "body"))
    presentation = (
        office_body.find(_q(_OFFICE, "presentation")) if office_body is not None else None
    )
    if presentation is None:
        return ""
    pages = [child for child in presentation if child.tag == _q(_DRAW, "page")]
    n = 0
    for page in pages:
        if (page.get(_q(_PRESENTATION, "class")) or "") == "notes":
            continue  # a notes page: not indexed, not numbered
        n += 1
        parts.append(f"=== Slide {n} ===")
        _walk_slide(page, parts)
    return "\n\n".join(parts)
