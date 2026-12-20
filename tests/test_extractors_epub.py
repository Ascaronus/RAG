"""Tests for the stdlib-only EPUB extractor (.epub).

Fixtures are minimal EPUB packages built in memory (zipfile + string XML):
META-INF/container.xml -> OPS/package.opf -> XHTML chapters. No network, no
external files. Coverage: the ``=== Document metadata ===`` block (full
dc:* mapping, backward compatibility without metadata), ``#`` heading
prefixes, chapter order, script/style/head dropped, entities decoded, path
resolution with ``../``, missing chapter files skipped silently, non-XHTML
spine items skipped, corrupt/empty EPUBs -> ``ExtractorError``, and the
package-level dispatch/availability.
"""
import io
import zipfile

import pytest

from rag.indexer.extractors import ExtractorError, available_exts, extract
from rag.indexer.extractors.epub import extract_epub

CONTAINER = """<?xml version="1.0" encoding="UTF-8"?>
<container version="1.0" xmlns="urn:oasis:names:tc:opendocument:xmlns:container">
  <rootfiles>
    <rootfile full-path="OPS/package.opf" media-type="application/oebps-package+xml"/>
  </rootfiles>
</container>
"""

OPF_TEMPLATE = """<?xml version="1.0" encoding="UTF-8"?>
<package xmlns="http://www.idpf.org/2007/opf" version="3.0" unique-identifier="uid">
  <metadata xmlns:dc="http://purl.org/dc/elements/1.1/">
    <dc:identifier id="uid">urn:uuid:test-epub</dc:identifier>
    <dc:title>{title}</dc:title>
    <dc:creator>{creator}</dc:creator>
  </metadata>
  <manifest>
{manifest}
  </manifest>
  <spine>
{spine}
  </spine>
</package>
"""


def _opf(*, title="Test Book", creator="Test Author", manifest=(), spine=()) -> str:
    return OPF_TEMPLATE.format(
        title=title,
        creator=creator,
        manifest="\n".join(f'    {item}' for item in manifest),
        spine="\n".join(f'    {item}' for item in spine),
    )


def _build_epub(opf: str, files: dict[str, str], *, container: str | None = CONTAINER) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("mimetype", "application/epub+zip")
        if container is not None:
            zf.writestr("META-INF/container.xml", container)
        zf.writestr("OPS/package.opf", opf)
        for path, content in files.items():
            zf.writestr(path, content)
    return buf.getvalue()


CH1 = """<?xml version="1.0" encoding="UTF-8"?>
<html xmlns="http://www.w3.org/1999/xhtml">
<head>
<title>Chapter One</title>
<style>p { color: red; }</style>
<script>var secret = "script content";</script>
</head>
<body>
<h1>Chapter One</h1>
<p>First paragraph with &amp; entity and &lt;tag&gt;.</p>
<ul><li>item one</li><li>item two</li></ul>
</body>
</html>
"""

CH2 = """<?xml version="1.0" encoding="UTF-8"?>
<html xmlns="http://www.w3.org/1999/xhtml">
<head><title>Chapter Two</title></head>
<body>
<h2>Sub Heading</h2>
<p>Second chapter body.</p>
</body>
</html>
"""


def test_epub_metadata_block_headings_order_and_entities():
    epub = _build_epub(
        _opf(
            manifest=[
                '<item id="style" href="style.css" media-type="text/css"/>',
                '<item id="ch1" href="text/ch1.xhtml" media-type="application/xhtml+xml"/>',
                '<item id="ch2" href="text/ch2.xhtml" media-type="application/xhtml+xml"/>',
            ],
            spine=['<itemref idref="ch1"/>', '<itemref idref="ch2"/>'],
        ),
        {
            "OPS/style.css": "p { color: red; }",
            "OPS/text/ch1.xhtml": CH1,
            "OPS/text/ch2.xhtml": CH2,
        },
    )
    result = extract_epub(epub)
    assert result == (
        "=== Document metadata ===\n"
        "Title: Test Book\n"
        "Author: Test Author"
        "\n\n"
        "# Chapter One\n\n"
        "First paragraph with & entity and <tag>.\n\n"
        "item one\n\n"
        "item two\n\n"
        "## Sub Heading\n\n"
        "Second chapter body."
    )
    # head/script/style content is dropped
    for junk in ("script content", "color: red", "Chapter One</title>"):
        assert junk not in result


def test_epub_missing_chapter_file_skipped_silently():
    epub = _build_epub(
        _opf(
            manifest=[
                '<item id="ch1" href="text/ch1.xhtml" media-type="application/xhtml+xml"/>',
                '<item id="chx" href="text/missing.xhtml" media-type="application/xhtml+xml"/>',
                '<item id="ch2" href="text/ch2.xhtml" media-type="application/xhtml+xml"/>',
            ],
            spine=['<itemref idref="ch1"/>', '<itemref idref="chx"/>', '<itemref idref="ch2"/>'],
        ),
        {
            "OPS/text/ch1.xhtml": CH1,
            "OPS/text/ch2.xhtml": CH2,
        },
    )
    result = extract_epub(epub)  # no exception; the missing chapter is skipped
    assert "First paragraph" in result
    assert "Second chapter body." in result


def test_epub_path_resolution_with_dotdot():
    # the OPF lives in OPS/, the chapter one level up: href="../text/ch0.xhtml"
    epub = _build_epub(
        _opf(
            manifest=['<item id="ch0" href="../text/ch0.xhtml" media-type="application/xhtml+xml"/>'],
            spine=['<itemref idref="ch0"/>'],
        ),
        {"text/ch0.xhtml": "<html><body><p>resolved via dotdot</p></body></html>"},
    )
    assert extract_epub(epub) == (
        "=== Document metadata ===\n"
        "Title: Test Book\n"
        "Author: Test Author"
        "\n\n"
        "resolved via dotdot"
    )


def test_epub_non_xhtml_spine_items_skipped():
    epub = _build_epub(
        _opf(
            manifest=[
                '<item id="nav" href="nav.xhtml" media-type="application/x-dtbncx+xml"/>',
                '<item id="style" href="style.css" media-type="text/css"/>',
                '<item id="ch1" href="text/ch1.xhtml" media-type="application/xhtml+xml"/>',
            ],
            spine=['<itemref idref="nav"/>', '<itemref idref="style"/>', '<itemref idref="ch1"/>'],
        ),
        {
            "OPS/nav.xhtml": "<html><body><p>nav content</p></body></html>",
            "OPS/style.css": "p { color: red; }",
            "OPS/text/ch1.xhtml": CH1,
        },
    )
    result = extract_epub(epub)
    assert "nav content" not in result
    assert "First paragraph" in result


def test_epub_without_metadata_starts_with_chapter():
    epub = _build_epub(
        _opf(
            title="",
            creator="",
            manifest=['<item id="ch1" href="text/ch1.xhtml" media-type="application/xhtml+xml"/>'],
            spine=['<itemref idref="ch1"/>'],
        ),
        {"OPS/text/ch1.xhtml": CH1},
    )
    result = extract_epub(epub)
    # no metadata at all: no block, the chapters start the document
    assert "Document metadata" not in result
    assert result.startswith("# Chapter One")


FULL_META_OPF = """<?xml version="1.0" encoding="UTF-8"?>
<package xmlns="http://www.idpf.org/2007/opf" version="3.0" unique-identifier="uid">
  <metadata xmlns:dc="http://purl.org/dc/elements/1.1/">
    <dc:identifier id="uid">urn:uuid:test-epub</dc:identifier>
    <dc:title>Full Book</dc:title>
    <dc:creator>Full Author</dc:creator>
    <dc:subject>Fiction</dc:subject>
    <dc:description>Blurb text</dc:description>
    <dc:date>2021-03-04T05:06:07Z</dc:date>
  </metadata>
  <manifest>
    <item id="ch1" href="text/ch1.xhtml" media-type="application/xhtml+xml"/>
  </manifest>
  <spine>
    <itemref idref="ch1"/>
  </spine>
</package>
"""


def test_epub_metadata_full_mapping():
    epub = _build_epub(
        FULL_META_OPF,
        {"OPS/text/ch1.xhtml": "<html><body><p>body text</p></body></html>"},
    )
    result = extract_epub(epub)
    assert result == (
        "=== Document metadata ===\n"
        "Title: Full Book\n"
        "Author: Full Author\n"
        "Subject: Fiction\n"
        "Description: Blurb text\n"
        "Created: 2021-03-04"  # dc:date normalized to YYYY-MM-DD
        "\n\n"
        "body text"
    )


def test_epub_corrupt_or_empty_raises():
    with pytest.raises(ExtractorError, match="EPUB unreadable"):
        extract_epub(b"not a zip at all")
    # no container.xml
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("OPS/package.opf", _opf())
    with pytest.raises(ExtractorError, match="EPUB unreadable"):
        extract_epub(buf.getvalue())
    # container.xml without a rootfile
    with pytest.raises(ExtractorError, match="EPUB unreadable"):
        extract_epub(_build_epub(
            _opf(), {},
            container='<?xml version="1.0"?><container xmlns="urn:oasis:names:tc:opendocument:xmlns:container"><rootfiles/></container>',
        ))
    # spine with no readable chapter (only css/ncx items)
    with pytest.raises(ExtractorError, match="no readable chapters"):
        extract_epub(_build_epub(
            _opf(
                manifest=['<item id="style" href="style.css" media-type="text/css"/>'],
                spine=['<itemref idref="style"/>'],
            ),
            {"OPS/style.css": "p { color: red; }"},
        ))
    # empty spine
    with pytest.raises(ExtractorError, match="no readable chapters"):
        extract_epub(_build_epub(_opf(), {}))


def test_extract_dispatch_epub():
    epub = _build_epub(
        _opf(
            manifest=['<item id="ch1" href="text/ch1.xhtml" media-type="application/xhtml+xml"/>'],
            spine=['<itemref idref="ch1"/>'],
        ),
        {"OPS/text/ch1.xhtml": "<html><body><p>dispatched epub</p></body></html>"},
    )
    assert extract(epub, "doc.EPUB") == (
        "=== Document metadata ===\n"
        "Title: Test Book\n"
        "Author: Test Author"
        "\n\n"
        "dispatched epub"
    )


def test_epub_ext_always_available():
    assert ".epub" in available_exts()  # stdlib-only: no library needed
