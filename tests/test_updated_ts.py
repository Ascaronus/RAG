"""The external-source update time: to_unix_ts parsing and the payload stamp.

The connectors hand their source-system stamps over in every shape the
external systems use (unix seconds/millis/micros/nanos, ISO 8601 with the
Atlassian and Jira offset variants, HTTP-date, datetime, day-only strings);
``to_unix_ts`` normalises them to unix seconds and 0 for anything it cannot
parse. ``index_document`` stamps a positive value into ``payload.updated_ts``
and leaves the payload byte-for-byte the same when a source has no date —
the same conditional-label pattern as the git branch/commit_ts fields.
"""
from datetime import datetime, timezone

import pytest

from rag.indexer import indexing
from rag.indexer.sources.base import Doc, to_unix_ts

# 2023-12-19T15:33:20Z — the reference instant of the matrix below
REF = 1703000000


# --- to_unix_ts: the epoch magnitudes -------------------------------------------------

def test_epoch_integers_are_scaled_by_magnitude():
    assert to_unix_ts(REF) == REF                      # seconds
    assert to_unix_ts(REF * 1000 + 123) == REF         # milliseconds
    assert to_unix_ts(REF * 1_000_000 + 123456) == REF  # microseconds
    assert to_unix_ts(REF * 1_000_000_000 + 123456789) == REF  # nanoseconds


def test_epoch_floats_and_strings():
    assert to_unix_ts(REF + 0.5) == REF
    # the Slack ts shape: epoch seconds with a microsecond fraction
    assert to_unix_ts(f"{REF}.123456") == REF
    assert to_unix_ts(str(REF)) == REF


# --- to_unix_ts: the string calendar formats ------------------------------------------

def test_iso_strings_with_the_real_world_variants():
    ref_iso = "2023-12-19T15:33:20+00:00"
    assert to_unix_ts(ref_iso) == REF
    assert to_unix_ts(ref_iso.replace("+00:00", "Z")) == REF
    # Jira: the offset without a colon
    assert to_unix_ts("2023-12-19T18:33:20+0300") == REF
    # the Atlassian comma-decimal milliseconds (Bitbucket)
    assert to_unix_ts("2023-12-19T15:33:20,553+0000") == REF
    # the naive ServiceNow/RSS shape: read as UTC
    assert to_unix_ts("2023-12-19 15:33:20") == REF
    # date-only: the UTC midnight of the day (the chat connectors' granularity)
    assert to_unix_ts("2023-12-19") == REF - (15 * 3600 + 33 * 60 + 20)


def test_http_date_rfc1123():
    # the WebDAV Last-Modified shape (Nextcloud)
    assert to_unix_ts("Tue, 19 Dec 2023 15:33:20 GMT") == REF


def test_datetime_instances():
    assert to_unix_ts(datetime.fromtimestamp(REF, tz=timezone.utc)) == REF
    # a naive datetime is read as UTC, like a naive string
    assert to_unix_ts(datetime(2023, 12, 19, 15, 33, 20)) == REF


# --- to_unix_ts: the honest zero --------------------------------------------------------

@pytest.mark.parametrize("value", [
    None, True, False, "", "   ", "garbage", "2023-13-45", -5, 0, [], {}, object(),
])
def test_unparseable_values_return_zero(value):
    assert to_unix_ts(value) == 0


# --- Doc: the new field defaults ---------------------------------------------------------

def test_doc_updated_ts_defaults_to_zero():
    doc = Doc(id="TM-1", title="t", url="u", text="x")
    assert doc.updated_ts == 0
    assert doc.space == "" and doc.kind == "issue"


# --- index_document: the payload stamp ----------------------------------------------------

class _FakeProvider:
    def embed(self, batch):
        return [[0.0, float(len(t))] for t in batch]


class _FakePlan:
    entries = [{"name": "m", "dim": 2, "collection": "code", "model": "m"}]

    def provider(self, name):
        return _FakeProvider()


class _FakeSrc:
    name = "youtrack"
    slug = "youtrack.example.com"


class _FakeEnc:
    def encode_ordinary(self, text):
        return list(text)


def _capture_payloads(monkeypatch):
    captured: list[dict] = []
    monkeypatch.setattr(indexing, "upsert_points",
                        lambda points, collection=None: captured.extend(points))
    monkeypatch.setattr(indexing, "get_encoding", _FakeEnc)
    return captured


def test_index_document_stamps_a_positive_updated_ts(monkeypatch):
    captured = _capture_payloads(monkeypatch)
    doc = Doc(id="TM-1", title="t", url="u", text="hello world",
              updated_ts=REF)
    ids = indexing.index_document(_FakePlan(), _FakeSrc(), doc)
    assert ids and len(captured) == len(ids)
    for point in captured:
        assert point["payload"]["updated_ts"] == REF
        # the rest of the external payload contract is unchanged
        assert point["payload"]["source"] == "youtrack"
        assert point["payload"]["commit"] == ""


def test_index_document_without_a_date_keeps_the_payload_unchanged(monkeypatch):
    # the date-less source pattern: no updated_ts key at all, like the git
    # points without the history labels
    captured = _capture_payloads(monkeypatch)
    doc = Doc(id="TM-2", title="t", url="u", text="hello world")
    indexing.index_document(_FakePlan(), _FakeSrc(), doc)
    assert captured
    for point in captured:
        assert "updated_ts" not in point["payload"]
