"""Tests for the PDF extractor (``pdf.py``): page markers, the metadata
block and the per-page OCR routing.

The real pypdf is optional in this repo, so the tests inject a fake ``pypdf``
module (the same pattern as test_ocr.py): ``PdfReader`` reports the given
pages/metadata, ``PdfWriter`` re-emits a single-page PDF (deterministic
sentinel bytes). No network: the OCR transport is always a local fake.
"""
import sys
import types
import urllib.error

import pytest

from rag.indexer import settings
from rag.indexer.extractors import ExtractorError, NoTextLayer, extract
from rag.indexer.extractors import ocr as ocr_module
from rag.indexer.extractors import pdf as pdf_module
from rag.indexer.extractors.pdf import OCR_MAX_PAGES, OCR_MIN_CHARS, extract_pdf

OCR_URL = "http://ocr.local/ocr"

# bytes the fake PdfWriter emits for a re-emitted single-page PDF
SINGLE_PAGE = b"%PDF-1.4 fake-single-page"


def install_fake_pypdf(monkeypatch, pages=("",), metadata=None,
                       encrypted=False, reader_exc=None):
    """Inject a fake ``pypdf`` module.

    ``pages``: one entry per page — ``extract_text()`` returns the entry.
    ``metadata``: dict backing ``reader.metadata`` (None -> the attribute is
    absent, like a reader without metadata). ``encrypted``/``reader_exc``
    drive the error branches. The PDF bytes passed to ``extract_pdf`` are
    irrelevant to the fake.
    """
    module = types.ModuleType("pypdf")

    class FakePage:
        def __init__(self, text):
            self._text = text

        def extract_text(self):
            return self._text

    class FakeReader:
        def __init__(self, stream):
            if reader_exc is not None:
                raise reader_exc
            self.is_encrypted = encrypted
            self.pages = [FakePage(t) for t in pages]
            if metadata is not None:
                self.metadata = metadata

    class FakeWriter:
        def __init__(self):
            self.pages: list = []

        def add_page(self, page):
            self.pages.append(page)

        def write(self, buf):
            buf.write(SINGLE_PAGE)

    module.PdfReader = FakeReader
    module.PdfWriter = FakeWriter
    monkeypatch.setitem(sys.modules, "pypdf", module)


class FakeTransport:
    """Stand-in for the OCR transport: records calls, canned result."""

    def __init__(self, body=b"", exc=None):
        self.body = body
        self.exc = exc
        self.calls: list[dict] = []

    def __call__(self, url, body, headers, timeout):
        self.calls.append({"url": url, "body": body, "headers": headers, "timeout": timeout})
        if self.exc is not None:
            raise self.exc
        return 200, "text/plain; charset=utf-8", self.body


# --- page markers --------------------------------------------------------------


def test_pdf_page_markers_and_blank_pages(monkeypatch):
    monkeypatch.setattr(pdf_module, "MIN_CHARS", 5)
    monkeypatch.setattr(settings, "OCR_URL", "")
    install_fake_pypdf(monkeypatch, pages=("first page text", "   ", "  third page  "))
    result = extract_pdf(b"%PDF-1.4 fake")
    assert result == (
        "=== Page 1 ===\n\n"
        "first page text\n\n"
        "=== Page 3 ===\n\n"  # the whitespace-only page 2 contributes nothing
        "third page"  # page text is stripped
    )


def test_pdf_no_pages_no_text_layer(monkeypatch):
    monkeypatch.setattr(settings, "OCR_URL", "")
    install_fake_pypdf(monkeypatch, pages=())
    with pytest.raises(NoTextLayer):
        extract_pdf(b"%PDF-1.4 fake")


# --- metadata block -------------------------------------------------------------


def test_pdf_metadata_block(monkeypatch):
    monkeypatch.setattr(pdf_module, "MIN_CHARS", 5)
    monkeypatch.setattr(settings, "OCR_URL", "")
    metadata = {
        "/Title": "Meta Title",
        "/Author": "Meta Author",
        "/Subject": "Meta Subject",
        "/Keywords": "k1, k2",
        "/Creator": "Meta Creator",
        "/CreationDate": "D:20230115120000Z",
        "/ModDate": "D:20240220130000+03'00'",
    }
    install_fake_pypdf(monkeypatch, pages=("body text here",), metadata=metadata)
    result = extract_pdf(b"%PDF-1.4 fake")
    assert result == (
        "=== Document metadata ===\n"
        "Title: Meta Title\n"
        "Author: Meta Author\n"
        "Subject: Meta Subject\n"
        "Keywords: k1, k2\n"
        "Creator: Meta Creator\n"
        "Created: 2023-01-15\n"  # pypdf D: dates are normalized
        "Modified: 2024-02-20"
        "\n\n"
        "=== Page 1 ===\n\n"
        "body text here"
    )


def test_pdf_metadata_creator_falls_back_to_producer(monkeypatch):
    monkeypatch.setattr(pdf_module, "MIN_CHARS", 5)
    monkeypatch.setattr(settings, "OCR_URL", "")
    install_fake_pypdf(
        monkeypatch,
        pages=("body",),
        metadata={"/Producer": "Prod Tool", "/CreationDate": "D:20230115120000Z"},
    )
    result = extract_pdf(b"%PDF-1.4 fake")
    assert "Creator: Prod Tool" in result
    assert "Created: 2023-01-15" in result
    # Creator wins over Producer when both are present
    install_fake_pypdf(
        monkeypatch,
        pages=("body",),
        metadata={"/Creator": "Real Creator", "/Producer": "Prod Tool"},
    )
    result2 = extract_pdf(b"%PDF-1.4 fake")
    assert "Creator: Real Creator" in result2
    assert "Prod Tool" not in result2


def test_pdf_missing_metadata_does_not_break(monkeypatch):
    monkeypatch.setattr(pdf_module, "MIN_CHARS", 5)
    monkeypatch.setattr(settings, "OCR_URL", "")
    # metadata=None: the fake reader has no .metadata attribute at all
    install_fake_pypdf(monkeypatch, pages=("body text",), metadata=None)
    result = extract_pdf(b"%PDF-1.4 fake")
    assert result == "=== Page 1 ===\n\nbody text"
    assert "Document metadata" not in result


# --- error branches ---------------------------------------------------------------


def test_pdf_corrupt_and_encrypted(monkeypatch):
    install_fake_pypdf(monkeypatch, reader_exc=RuntimeError("boom"))
    with pytest.raises(ExtractorError, match="PDF unreadable"):
        extract_pdf(b"garbage")
    install_fake_pypdf(monkeypatch, encrypted=True)
    with pytest.raises(ExtractorError, match="encrypted"):
        extract_pdf(b"%PDF-1.4 fake")


def test_pdf_no_text_layer_without_ocr(monkeypatch):
    monkeypatch.setattr(settings, "OCR_URL", "")
    install_fake_pypdf(monkeypatch, pages=("", "  "))
    with pytest.raises(NoTextLayer):
        extract_pdf(b"%PDF-1.4 fake")


# --- per-page OCR ------------------------------------------------------------------


def test_pdf_per_page_ocr_only_for_thin_pages(monkeypatch):
    monkeypatch.setattr(pdf_module, "MIN_CHARS", 5)
    monkeypatch.setattr(settings, "OCR_URL", OCR_URL)
    transport = FakeTransport(body=b"recovered page text")
    monkeypatch.setattr(ocr_module, "_default_transport", transport)
    install_fake_pypdf(
        monkeypatch,
        pages=("y" * (OCR_MIN_CHARS + 2), "", "x" * (OCR_MIN_CHARS - 1)),
    )
    result = extract_pdf(b"%PDF-1.4 fake")
    assert result == "\n\n".join((
        "=== Page 1 ===",
        "y" * (OCR_MIN_CHARS + 2),  # thick page: kept, no OCR
        "=== Page 2 ===",
        "recovered page text",  # empty page: OCR result replaces it
        "=== Page 3 ===",
        "recovered page text",  # 15-char page: below OCR_MIN_CHARS -> OCR
    ))
    # only the two thin pages went to OCR, each as a single-page re-emission
    assert len(transport.calls) == 2
    bodies = [c["body"] for c in transport.calls]
    assert any(b'filename="page-2.pdf"' in b for b in bodies)
    assert any(b'filename="page-3.pdf"' in b for b in bodies)
    assert all(SINGLE_PAGE in b for b in bodies)


def test_pdf_ocr_max_pages_cap(monkeypatch):
    monkeypatch.setattr(pdf_module, "MIN_CHARS", 5)
    monkeypatch.setattr(settings, "OCR_URL", OCR_URL)
    monkeypatch.setattr(pdf_module, "OCR_MAX_PAGES", 2)
    transport = FakeTransport(body=b"")  # empty OCR result: pages stay raw
    monkeypatch.setattr(ocr_module, "_default_transport", transport)
    install_fake_pypdf(monkeypatch, pages=("", "", "", ""))
    with pytest.raises(NoTextLayer):
        extract_pdf(b"%PDF-1.4 fake")
    assert len(transport.calls) == 2  # capped at OCR_MAX_PAGES, not 4
    # the module default is the documented safety cap
    assert OCR_MAX_PAGES == 200


def test_pdf_ocr_error_keeps_raw_text(monkeypatch):
    monkeypatch.setattr(pdf_module, "MIN_CHARS", 5)
    monkeypatch.setattr(settings, "OCR_URL", OCR_URL)
    transport = FakeTransport(exc=urllib.error.URLError("connection refused"))
    monkeypatch.setattr(ocr_module, "_default_transport", transport)
    install_fake_pypdf(monkeypatch, pages=("x" * (OCR_MIN_CHARS - 1),))
    result = extract_pdf(b"%PDF-1.4 fake")
    # the OcrError is logged; the page keeps its raw text and the result stands
    assert result == "=== Page 1 ===\n\n" + "x" * (OCR_MIN_CHARS - 1)


# --- dispatch ------------------------------------------------------------------------


def test_extract_dispatch_pdf(monkeypatch):
    monkeypatch.setattr(pdf_module, "MIN_CHARS", 5)
    monkeypatch.setattr(settings, "OCR_URL", "")
    install_fake_pypdf(monkeypatch, pages=("dispatched pdf text",))
    assert extract(b"%PDF-1.4 fake", "doc.PDF") == (
        "=== Page 1 ===\n\ndispatched pdf text"
    )
