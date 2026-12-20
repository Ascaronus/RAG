"""Text extraction from EPUB e-books (stdlib only: zipfile + ElementTree +
html.parser).

Structure followed: the ZIP package holds ``META-INF/container.xml`` whose
``rootfile@full-path`` points at the OPF package document; the OPF lists the
metadata (``dc:title``, ``dc:creator``, ``dc:subject``, ``dc:description``,
``dc:date``), the manifest (id -> href/media-type) and the spine (reading
order). Chapter files are XHTML documents resolved relative to the OPF
directory (``../`` and percent-escapes handled).

Each XHTML chapter is flattened with ``html.parser``: block-level tags
(p, div, h1-h6, li, tr, br, section, article, header, footer, blockquote,
pre) become line breaks, ``h1``-``h6`` become ``#``-prefixed markdown
headings, ``script``/``style``/``head`` content is dropped, character
entities are decoded (``convert_charrefs``), whitespace inside a line is
collapsed. Chapters are joined with blank lines; the OPF metadata (when
present) is prepended as a ``=== Document metadata ===`` block (see
``.metadata``), so a document without metadata extracts as the chapters
alone.

Limitations (deliberate):
- images, CSS and fonts are ignored (no OCR in this module);
- spine entries that are not XHTML (by media-type, or by extension when the
  media-type is absent) are skipped;
- a spine entry whose file is missing from the package is skipped silently;
- an EPUB whose spine yields no readable chapter raises ``ExtractorError``
  ("EPUB contains no readable chapters").

Not a ZIP / no container.xml / no rootfile / unreadable OPF ->
``ExtractorError`` ("EPUB unreadable: ...") — a deterministic skip.
"""
import io
import posixpath
import urllib.parse
import xml.etree.ElementTree as ET
import zipfile
from html.parser import HTMLParser

from . import ExtractorError
from .metadata import format_metadata

_OPF_NS = "http://www.idpf.org/2007/opf"
_DC_NS = "http://purl.org/dc/elements/1.1/"

_XHTML_MEDIA_TYPES = frozenset({"application/xhtml+xml"})
_XHTML_EXTS = frozenset({".xhtml", ".html", ".htm"})


class _ChapterText(HTMLParser):
    """Flatten one XHTML chapter into text blocks (module docstring)."""

    _HEADINGS = {"h1": 1, "h2": 2, "h3": 3, "h4": 4, "h5": 5, "h6": 6}
    _BLOCKS = frozenset({
        "p", "div", "li", "tr", "br", "section", "article",
        "header", "footer", "blockquote", "pre",
    })
    # subtrees whose content is never body text
    _SKIP = frozenset({"script", "style", "head"})

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.blocks: list[str] = []
        self._buf: list[str] = []
        self._skip = 0
        self._prefix = ""

    def flush(self) -> None:
        """Emit the buffered text as one block (whitespace collapsed)."""
        raw = "".join(self._buf)
        self._buf = []
        prefix, self._prefix = self._prefix, ""
        if self._skip:
            return
        text = " ".join(raw.split())  # collapse whitespace inside a line
        if not text:
            return
        self.blocks.append(prefix + text)

    def handle_starttag(self, tag, attrs):
        if tag in self._SKIP:
            self._skip += 1
            return
        if self._skip:
            return
        if tag in self._HEADINGS:
            self.flush()
            self._prefix = "#" * self._HEADINGS[tag] + " "
        elif tag in self._BLOCKS:
            self.flush()
        # inline tags (span, em, strong, a, code, ...): text just flows

    def handle_endtag(self, tag):
        if tag in self._SKIP:
            self._skip = max(0, self._skip - 1)
            return
        if self._skip:
            return
        if tag in self._HEADINGS or tag in self._BLOCKS:
            self.flush()

    def handle_data(self, data):
        if self._skip:
            return
        self._buf.append(data)


def _chapter_text(raw: bytes) -> str:
    """XHTML chapter bytes -> blocks joined with blank lines."""
    parser = _ChapterText()
    parser.feed(raw.decode("utf-8", errors="replace"))
    parser.close()
    parser.flush()  # trailing text after the last block tag
    return "\n\n".join(parser.blocks)


def _read_opf_path(zf: zipfile.ZipFile) -> str:
    """``rootfile@full-path`` from META-INF/container.xml (namespace-agnostic)."""
    raw = zf.read("META-INF/container.xml")  # KeyError -> ExtractorError outside
    root = ET.fromstring(raw)
    for elem in root.iter():
        if elem.tag == "rootfile" or elem.tag.endswith("}rootfile"):
            full_path = (elem.get("full-path") or "").strip()
            if full_path:
                return full_path
    raise ExtractorError("EPUB unreadable: container.xml has no rootfile")


def _dc_fields(metadata_el) -> dict:
    """Canonical metadata fields from the OPF ``<metadata>`` element.

    Maps ``dc:title``/``dc:creator``/``dc:subject``/``dc:description``/
    ``dc:date`` onto the canonical keys (see ``.metadata``); missing or
    empty elements are skipped.
    """
    fields: dict[str, str] = {}
    for local, canonical in (
        ("title", "Title"),
        ("creator", "Author"),
        ("subject", "Subject"),
        ("description", "Description"),
        ("date", "Created"),
    ):
        elem = metadata_el.find(f"{{{_DC_NS}}}{local}")
        if elem is not None and elem.text and elem.text.strip():
            fields[canonical] = elem.text.strip()
    return fields


def _parse_opf(zf: zipfile.ZipFile, opf_path: str):
    """OPF package document -> (metadata fields, manifest, spine idrefs).

    fields: canonical-key mapping of the dc:* metadata elements (see
    ``_dc_fields``); manifest: {id: (media-type, href)}; spine: ordered list
    of idrefs.
    """
    raw = zf.read(opf_path)  # KeyError -> ExtractorError outside
    root = ET.fromstring(raw)
    metadata = root.find(f"{{{_OPF_NS}}}metadata")
    fields = _dc_fields(metadata) if metadata is not None else {}
    manifest: dict[str, tuple[str, str]] = {}
    manifest_el = root.find(f"{{{_OPF_NS}}}manifest")
    if manifest_el is not None:
        for item in manifest_el:
            if item.tag != f"{{{_OPF_NS}}}item":
                continue
            item_id = item.get("id")
            href = item.get("href")
            if not item_id or not href:
                continue
            manifest[item_id] = (item.get("media-type") or "", href)
    spine: list[str] = []
    spine_el = root.find(f"{{{_OPF_NS}}}spine")
    if spine_el is not None:
        for itemref in spine_el:
            if itemref.tag == f"{{{_OPF_NS}}}itemref":
                idref = itemref.get("idref")
                if idref:
                    spine.append(idref)
    return fields, manifest, spine


def _is_chapter(media_type: str, href: str) -> bool:
    """XHTML chapter test: media-type first, file extension as fallback."""
    media_type = (media_type or "").strip().lower()
    if media_type:
        return media_type in _XHTML_MEDIA_TYPES
    return posixpath.splitext(href)[1].lower() in _XHTML_EXTS


def _resolve(opf_path: str, href: str) -> str:
    """Resolve a manifest href relative to the OPF directory (posix paths)."""
    href = urllib.parse.unquote(href.split("#", 1)[0])  # drop fragment, decode %XX
    return posixpath.normpath(posixpath.join(posixpath.dirname(opf_path), href))


def extract_epub(body: bytes) -> str:
    """EPUB bytes -> text: the metadata block (when present), then the chapters.

    The OPF dc:* metadata (title/creator/subject/description/date) is
    prepended as a ``=== Document metadata ===`` block (see ``.metadata``);
    a document without metadata extracts as the chapters alone.

    Exceptions:
        ExtractorError : not a ZIP / no container.xml / no rootfile / OPF
                         unreadable / no readable chapter in the spine.
    """
    fields: dict[str, str] = {}
    chapters: list[str] = []
    try:
        with zipfile.ZipFile(io.BytesIO(body)) as zf:
            opf_path = _read_opf_path(zf)
            fields, manifest, spine = _parse_opf(zf, opf_path)
            for idref in spine:
                item = manifest.get(idref)
                if item is None:
                    continue  # dangling spine reference: silent skip
                media_type, href = item
                if not _is_chapter(media_type, href):
                    continue  # css/image/font/ncx: not a chapter
                try:
                    raw = zf.read(_resolve(opf_path, href))
                except KeyError:
                    continue  # chapter file missing from the package: silent skip
                text = _chapter_text(raw)
                if text:
                    chapters.append(text)
    except ExtractorError:
        raise
    except Exception as e:
        # Corrupt file (not a zip / does not parse) — a deterministic skip
        raise ExtractorError(f"EPUB unreadable: {e}") from None
    if not chapters:
        raise ExtractorError("EPUB contains no readable chapters")
    parts: list[str] = []
    block = format_metadata(fields)
    if block:
        parts.append(block)
    parts.extend(chapters)
    return "\n\n".join(parts)
