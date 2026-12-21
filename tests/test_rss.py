"""RSS/Atom connector (rag.indexer.sources.rss).

Fully offline: a scripted urlopen stub serving raw XML bytes (the same
pattern as test_nextcloud), no network, no real feeds.
"""
import urllib.error

import pytest

from rag.indexer.sources import rss

FEED_URL = "https://news.example.com/feed.xml"
RSS_ENV = {"RAG_RSS_FEEDS": FEED_URL}
_PUBLISHED = "2023-11-14 22:13"  # "Tue, 14 Nov 2023 22:13:20 GMT" in UTC


# ---------------------------------------------------------------- helpers

class _FakeResponse:
    def __init__(self, body: bytes):
        self._body = body

    def read(self) -> bytes:
        return self._body

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def _stub_urlopen(monkeypatch, responses, calls=None):
    """One scripted outcome per request, in order: bytes are served, an
    Exception is raised; (Request, kwargs) pairs are recorded into calls."""
    queue = list(responses)

    def fake(req, *a, **k):
        if calls is not None:
            calls.append((req, k))
        if not queue:
            raise AssertionError("unexpected request")
        item = queue.pop(0)
        if isinstance(item, Exception):
            raise item
        return _FakeResponse(item)

    monkeypatch.setattr(rss.urllib.request, "urlopen", fake)


def _http_error(code: int) -> Exception:
    return urllib.error.HTTPError("https://news.example.com", code, "err", {}, None)


def _rss_item(title="First", link="https://example.com/1", description="Hello",
              pub_date="Tue, 14 Nov 2023 22:13:20 GMT", guid="guid-1") -> str:
    parts = ["<item>", f"<title>{title}</title>"]
    if link is not None:
        parts.append(f"<link>{link}</link>")
    if description is not None:
        parts.append(f"<description>{description}</description>")
    if pub_date is not None:
        parts.append(f"<pubDate>{pub_date}</pubDate>")
    if guid is not None:
        parts.append(f"<guid>{guid}</guid>")
    parts.append("</item>")
    return "".join(parts)


def _rss_xml(*items: str) -> bytes:
    return ('<?xml version="1.0" encoding="UTF-8"?>'
            '<rss version="2.0"><channel><title>Test feed</title>'
            + "".join(items) +
            "</channel></rss>").encode()


def _atom_entry(title="Atom entry", id_="atom-1", links=None, content=None,
                summary=None, updated="2023-11-14T22:13:20Z",
                published=None) -> str:
    parts = ["<entry>", f"<title>{title}</title>"]
    for rel, href in (links or [("alternate", "https://example.com/a1")]):
        rel_attr = "" if rel is None else f' rel="{rel}"'
        parts.append(f"<link{rel_attr} href=\"{href}\"/>")
    if id_ is not None:
        parts.append(f"<id>{id_}</id>")
    if content is not None:
        parts.append(f'<content type="html">{content}</content>')
    if summary is not None:
        parts.append(f"<summary>{summary}</summary>")
    if updated is not None:
        parts.append(f"<updated>{updated}</updated>")
    if published is not None:
        parts.append(f"<published>{published}</published>")
    parts.append("</entry>")
    return "".join(parts)


def _atom_xml(*entries: str) -> bytes:
    return ('<?xml version="1.0" encoding="UTF-8"?>'
            '<feed xmlns="http://www.w3.org/2005/Atom">'
            + "".join(entries) +
            "</feed>").encode()


def _make_src(**overrides) -> rss.RssSource:
    env = dict(RSS_ENV)
    env.update(overrides)
    src = rss.create(env)
    assert src is not None
    return src


# =================================================================== gate

def test_gate_requires_valid_urls():
    assert rss.create({}) is None
    assert rss.create({"RAG_RSS_FEEDS": ""}) is None
    assert rss.create({"RAG_RSS_FEEDS": " , "}) is None
    assert rss.create({"RAG_RSS_FEEDS": "not a url"}) is None
    assert rss.create({"RAG_RSS_FEEDS": "ftp://example.com/feed"}) is None
    assert rss.create({"RAG_RSS_FEEDS": "/relative/path.xml"}) is None


def test_gate_dedup_and_order(capsys):
    src = rss.create({"RAG_RSS_FEEDS": "https://b.example.com/a.xml,"
                                        "https://a.example.com/f,"
                                        "https://b.example.com/a.xml, junk"})
    assert src.feeds == ["https://b.example.com/a.xml", "https://a.example.com/f"]
    assert "invalid RAG_RSS_FEEDS" in capsys.readouterr().out


def test_fields():
    src = _make_src()
    assert src.name == "rss"
    assert src.slug == "rss"
    assert src.kind == "page"


def test_registered_in_registry():
    from rag.indexer.sources import create_source, source_names
    assert "rss" in source_names()
    assert create_source("rss", {}) is None


# ================================================================ RSS 2.0

def test_rss_item_doc_fields(monkeypatch):
    _stub_urlopen(monkeypatch, [
        _rss_xml(_rss_item(description="&lt;p&gt;Hello &lt;b&gt;world&lt;/b&gt;&lt;/p&gt;")),
    ])
    src = _make_src()
    src.sync()
    (doc,) = list(src.documents())
    assert doc.id == "guid-1"
    assert doc.title == "First"
    assert doc.url == "https://example.com/1"      # the real permalink
    assert doc.space == "news.example.com"          # the feed host
    assert doc.kind == "page"
    assert doc.text == f"[{_PUBLISHED}] First\n\nHello world"  # HTML flattened
    assert doc.meta["feed"] == FEED_URL
    assert doc.meta["published"] == _PUBLISHED
    assert doc.meta["format"] == "rss"


def test_rss_html_entities_flattened(monkeypatch):
    _stub_urlopen(monkeypatch, [_rss_xml(_rss_item(description="A &amp; B &lt;3"))])
    src = _make_src()
    src.sync()
    (doc,) = list(src.documents())
    assert "A & B <3" in doc.text


def test_rss_empty_channel_no_docs(monkeypatch):
    _stub_urlopen(monkeypatch, [
        b'<?xml version="1.0"?><rss version="2.0"><channel><title>x</title>'
        b"</channel></rss>",
    ])
    src = _make_src()
    src.sync()
    assert list(src.documents()) == []


# =================================================================== Atom

def test_atom_prefers_alternate_link_and_content(monkeypatch):
    _stub_urlopen(monkeypatch, [
        _atom_xml(_atom_entry(
            links=[("self", "https://example.com/self"),
                   ("alternate", "https://example.com/a1")],
            content="&lt;p&gt;Content here&lt;/p&gt;",
            summary="ignored summary",
        )),
    ])
    src = _make_src()
    src.sync()
    (doc,) = list(src.documents())
    assert doc.id == "atom-1"
    assert doc.url == "https://example.com/a1"
    assert "Content here" in doc.text
    assert "ignored summary" not in doc.text
    assert doc.meta["format"] == "atom"


def test_atom_summary_fallback_and_published_date(monkeypatch):
    _stub_urlopen(monkeypatch, [
        _atom_xml(_atom_entry(
            links=[(None, "https://example.com/x")],  # no rel -> default alternate
            summary="Sum &amp; marrow",
            updated=None,
            published="2023-01-02T03:04:05Z",
        )),
    ])
    src = _make_src()
    src.sync()
    (doc,) = list(src.documents())
    assert doc.meta["published"] == "2023-01-02 03:04"
    assert "Sum & marrow" in doc.text


# =================================================================== dates

def test_broken_date_item_survives(monkeypatch):
    _stub_urlopen(monkeypatch, [_rss_xml(_rss_item(pub_date="not a date"))])
    src = _make_src()
    src.sync()
    (doc,) = list(src.documents())  # a broken date does not kill the item
    assert doc.meta["published"] == ""
    assert doc.text.startswith("First\n\n")  # no empty "[]" prefix


def test_missing_date_item_survives(monkeypatch):
    _stub_urlopen(monkeypatch, [_rss_xml(_rss_item(pub_date=None))])
    src = _make_src()
    src.sync()
    (doc,) = list(src.documents())
    assert doc.meta["published"] == ""
    assert doc.text.startswith("First\n\n")


def test_rfc822_offset_converted_to_utc(monkeypatch):
    _stub_urlopen(monkeypatch, [
        _rss_xml(_rss_item(pub_date="Tue, 14 Nov 2023 00:13:20 +0200")),
    ])
    src = _make_src()
    src.sync()
    (doc,) = list(src.documents())
    assert doc.meta["published"] == "2023-11-13 22:13"


# ============================================================= id fallbacks

def test_id_falls_back_to_link(monkeypatch):
    _stub_urlopen(monkeypatch, [_rss_xml(_rss_item(guid=None))])
    src = _make_src()
    src.sync()
    (doc,) = list(src.documents())
    assert doc.id == "https://example.com/1"


def test_id_falls_back_to_sha1_and_is_stable(monkeypatch):
    body = _rss_xml(_rss_item(guid=None, link=None))
    _stub_urlopen(monkeypatch, [body, body])
    src = _make_src()
    src.sync()
    (doc,) = list(src.documents())
    assert len(doc.id) == 40
    int(doc.id, 16)  # a sha1 hex digest
    src.sync()
    (doc2,) = list(src.documents())
    assert doc2.id == doc.id  # stable across cycles (dedup-compatible)


def test_same_guid_in_two_feeds_same_id(monkeypatch):
    # the indexer's dedup collapses the same article carried by two feeds —
    # that is the intended behaviour of the guid-based id
    src = _make_src(RAG_RSS_FEEDS="https://a.example.com/f,https://b.example.com/f")
    _stub_urlopen(monkeypatch, [_rss_xml(_rss_item()), _rss_xml(_rss_item())])
    src.sync()
    docs = list(src.documents())
    assert len(docs) == 2
    assert docs[0].id == docs[1].id == "guid-1"


# ================================================================ content

def test_item_without_content_skipped(monkeypatch, capsys):
    _stub_urlopen(monkeypatch, [_rss_xml(_rss_item(description=None))])
    src = _make_src()
    src.sync()
    assert list(src.documents()) == []  # title-only is not knowledge
    assert "items without content: 1" in capsys.readouterr().out


def test_whitespace_content_skipped(monkeypatch):
    _stub_urlopen(monkeypatch, [_rss_xml(_rss_item(description="   "))])
    src = _make_src()
    src.sync()
    assert list(src.documents()) == []


def test_keep_head(monkeypatch):
    monkeypatch.setattr(rss, "MAX_DOC_CHARS", 10)
    _stub_urlopen(monkeypatch, [
        _rss_xml(_rss_item(description="x" * 200)),
    ])
    src = _make_src()
    src.sync()
    (doc,) = list(src.documents())
    assert doc.text == "[2023-11-1"  # the head survives, not the tail


def test_item_cap(monkeypatch, capsys):
    monkeypatch.setattr(rss, "MAX_ITEMS_PER_FEED", 2)
    _stub_urlopen(monkeypatch, [_rss_xml(
        _rss_item(guid="g1"), _rss_item(guid="g2"), _rss_item(guid="g3"),
    )])
    src = _make_src()
    src.sync()
    assert len(list(src.documents())) == 2
    assert "item cap 2 reached" in capsys.readouterr().out


# ================================================================== errors

def test_feed_isolation_transient_does_not_touch_others(monkeypatch):
    src = _make_src(RAG_RSS_FEEDS="https://a.example.com/f,https://b.example.com/f")
    _stub_urlopen(monkeypatch, [
        urllib.error.URLError("connection refused"),
        _rss_xml(_rss_item()),
    ])
    src.sync()
    docs = []
    with pytest.raises(RuntimeError) as excinfo:
        for doc in src.documents():
            docs.append(doc)  # yields the good feed's doc, then raises
    assert len(docs) == 1
    assert docs[0].id == "guid-1"
    assert "failure" in str(excinfo.value)


def test_404_skipped_without_error(monkeypatch, capsys):
    _stub_urlopen(monkeypatch, [_http_error(404)])
    src = _make_src()
    src.sync()
    assert list(src.documents()) == []  # no raise: feeds are public
    assert "HTTP 404" in capsys.readouterr().out


def test_401_403_skipped_without_error(monkeypatch, capsys):
    src = _make_src(RAG_RSS_FEEDS="https://a.example.com/f,https://b.example.com/f")
    _stub_urlopen(monkeypatch, [_http_error(401), _http_error(403)])
    src.sync()
    assert list(src.documents()) == []  # deterministic skip, no errors
    out = capsys.readouterr().out
    assert "HTTP 401" in out
    assert "HTTP 403" in out


def test_500_transient(monkeypatch):
    _stub_urlopen(monkeypatch, [_http_error(500)])
    src = _make_src()
    src.sync()
    with pytest.raises(RuntimeError):
        list(src.documents())


def test_parse_error_skipped_deterministically(monkeypatch, capsys):
    _stub_urlopen(monkeypatch, [b"<rss><channel><item>unclosed"])
    src = _make_src()
    src.sync()
    assert list(src.documents()) == []
    out = capsys.readouterr().out
    assert "XML parse error" in out
    assert "errors: 0" in out


def test_unknown_root_skipped(monkeypatch, capsys):
    _stub_urlopen(monkeypatch, [b"<html><body><p>not a feed</p></body></html>"])
    src = _make_src()
    src.sync()
    assert list(src.documents()) == []
    assert "unsupported feed format" in capsys.readouterr().out


def test_all_feeds_transient_blocks(monkeypatch):
    src = _make_src(RAG_RSS_FEEDS="https://a.example.com/f,https://b.example.com/f")
    _stub_urlopen(monkeypatch, [
        urllib.error.URLError("down"),
        urllib.error.URLError("down"),
    ])
    src.sync()
    # no documents at all and the walk reports the failures: prune blocked
    with pytest.raises(RuntimeError) as excinfo:
        list(src.documents())
    assert "2 feed failure" in str(excinfo.value)


# ============================================================ request shape

def test_request_headers_and_timeout(monkeypatch):
    calls: list = []
    _stub_urlopen(monkeypatch, [_rss_xml()], calls=calls)
    src = _make_src()
    src.sync()
    (req, kwargs) = calls[0]
    assert req.full_url == FEED_URL
    assert req.get_header("User-agent") == rss.USER_AGENT
    assert kwargs.get("timeout") == rss.REQUEST_TIMEOUT == 30


def test_summary_print(monkeypatch, capsys):
    src = _make_src(RAG_RSS_FEEDS="https://a.example.com/f,https://b.example.com/f")
    _stub_urlopen(monkeypatch, [
        _rss_xml(_rss_item(guid="g1"), _rss_item(guid="g2")),
        _rss_xml(_rss_item(guid="g3", description=None)),
    ])
    src.sync()
    out = capsys.readouterr().out
    assert "feeds: 2, items: 3, docs: 2, errors: 0" in out
    assert "items without content: 1" in out