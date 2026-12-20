"""Tests for the shared document-metadata helpers (``metadata.py``).

Roadmap section 2 ("unified document pipeline"): every format extractor maps
its native metadata onto the canonical keys and prepends the block produced
here. Coverage: canonical ordering (independent of the input order),
empty-value skipping, extra keys appended after the canonical ones, the
empty-input contract, date normalization of Created/Modified, and the
``normalize_date`` input classes (datetime/date objects, pypdf ``D:``
strings, ISO-8601, garbage passthrough, None).
"""
import datetime as dt

from rag.indexer.extractors.metadata import (
    CANONICAL_FIELDS,
    METADATA_HEADER,
    format_metadata,
    normalize_date,
)


def test_canonical_fields_tuple():
    assert CANONICAL_FIELDS == (
        "Title", "Author", "Subject", "Keywords",
        "Description", "Creator", "Created", "Modified",
    )


def test_format_metadata_keeps_canonical_order():
    # the input order is deliberately scrambled: the output must follow
    # CANONICAL_FIELDS, not the insertion order
    fields = {
        "Modified": "2024-02-20",
        "Created": "2023-01-15",
        "Keywords": "k",
        "Title": "t",
        "Description": "d",
        "Author": "a",
        "Subject": "s",
        "Creator": "c",
    }
    assert format_metadata(fields) == "\n".join((
        METADATA_HEADER,
        "Title: t",
        "Author: a",
        "Subject: s",
        "Keywords: k",
        "Description: d",
        "Creator: c",
        "Created: 2023-01-15",
        "Modified: 2024-02-20",
    ))


def test_format_metadata_skips_empty_values():
    fields = {
        "Title": "kept",
        "Author": None,
        "Subject": "",
        "Keywords": "   ",
        "Description": "  also kept  ",  # stripped, still non-empty
    }
    assert format_metadata(fields) == "\n".join((
        METADATA_HEADER,
        "Title: kept",
        "Description: also kept",
    ))


def test_format_metadata_appends_extra_keys_after_canonical():
    fields = {"Title": "t", "PageCount": 42, "Author": "a", "Note": "x"}
    lines = format_metadata(fields).splitlines()
    assert lines[:3] == [METADATA_HEADER, "Title: t", "Author: a"]
    # extras keep their insertion order after the canonical block
    assert lines[3:] == ["PageCount: 42", "Note: x"]


def test_format_metadata_empty_input_returns_empty_string():
    assert format_metadata({}) == ""
    assert format_metadata({"Title": "", "Author": None, "Created": ""}) == ""


def test_format_metadata_normalizes_created_modified():
    result = format_metadata({
        "Created": "D:20230115120000Z",
        "Modified": dt.datetime(2024, 2, 20, 13, 0),
        "Title": "t",
    })
    assert "Created: 2023-01-15" in result
    assert "Modified: 2024-02-20" in result


def test_normalize_date_datetime_and_date_objects():
    assert normalize_date(dt.datetime(2023, 1, 15, 12, 0, 0)) == "2023-01-15"
    assert normalize_date(dt.date(2023, 1, 15)) == "2023-01-15"


def test_normalize_date_pypdf_strings():
    assert normalize_date("D:20230115120000Z") == "2023-01-15"
    assert normalize_date("D:20230115120000+03'00'") == "2023-01-15"


def test_normalize_date_iso_string():
    assert normalize_date("2023-01-15T10:00:00") == "2023-01-15"


def test_normalize_date_garbage_passthrough_and_none():
    assert normalize_date("  not a date  ") == "not a date"  # stripped as-is
    assert normalize_date("D:broken") == "D:broken"  # not enough digits
    assert normalize_date(None) == ""
    assert normalize_date("   ") == ""
