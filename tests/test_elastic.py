"""Elasticsearch / OpenSearch connector (rag.indexer.sources.elastic).

HTTP-level tests stub the transport the same way test_loki/test_bitbucket
stub theirs: monkeypatched urlopen (no network), a scripted fake pops one
response per request and records every call for URL/header/body assertions.
The document-model tests call _doc() directly — no transport involved.
"""
import base64
import json
import urllib.error

import pytest

from rag.indexer.sources import elastic

ES_ENV = {"ELASTICSEARCH_URL": "https://es.example.com:9200",
          "ELASTICSEARCH_INDICES": "docs"}
OS_ENV = {"OPENSEARCH_URL": "https://os.example.com:9200",
          "OPENSEARCH_INDICES": "logs-*"}


# ---------------------------------------------------------------- helpers

def _http_error(code: int):
    """A urlopen stub raising HTTPError(code) — for error-mapping tests."""
    def boom(req, *a, **k):
        raise urllib.error.HTTPError(
            getattr(req, "full_url", ""), code, "err", {}, None)
    return boom


class _FakeResponse:
    def __init__(self, body: bytes = b"{}"):
        self._body = body

    def read(self) -> bytes:
        return self._body

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


class _FakeES:
    """Scripted urlopen stub: one response per non-DELETE request, in order.

    A response is a dict (JSON body), bytes, or an Exception instance to
    raise. DELETE (the best-effort scroll cleanup) never consumes a scripted
    response: it answers `delete_response` (an Exception to raise, or an
    empty success by default). Every call is recorded.
    """

    def __init__(self, responses, delete_response=None):
        self.responses = list(responses)
        self.delete_response = delete_response
        self.calls: list[dict] = []

    def __call__(self, req, *a, **k):
        body = req.data
        self.calls.append({
            "method": req.get_method(),
            "url": req.full_url,
            "headers": dict(req.headers),
            "body": body.decode() if body else None,
        })
        if req.get_method() == "DELETE":
            item = self.delete_response if self.delete_response is not None else {}
        else:
            item = self.responses.pop(0) if self.responses else {}
        if isinstance(item, Exception):
            raise item
        if isinstance(item, bytes):
            return _FakeResponse(item)
        return _FakeResponse(json.dumps(item).encode())


def _hit(doc_id: str, source: dict) -> dict:
    return {"_id": doc_id, "_source": source}


def _page(hits: list[dict], scroll_id: str = "s1") -> dict:
    return {"_scroll_id": scroll_id, "hits": {"hits": hits}}


def _src(env_extra: dict | None = None) -> elastic.ElasticSource:
    env = dict(ES_ENV)
    if env_extra:
        env.update(env_extra)
    src = elastic.create_elasticsearch(env)
    assert src is not None
    return src


# =================================================================== gate

def test_gate_requires_url_and_indices():
    assert elastic.create_elasticsearch({}) is None
    assert elastic.create_elasticsearch({"ELASTICSEARCH_URL": "https://es.example.com"}) is None
    assert elastic.create_elasticsearch({"ELASTICSEARCH_INDICES": "docs"}) is None
    assert elastic.create_elasticsearch({**ES_ENV, "ELASTICSEARCH_INDICES": " , "}) is None


def test_gate_opensearch_is_independent():
    # the two prefixes never mix: each factory reads only its own series
    assert elastic.create_opensearch({}) is None
    assert elastic.create_opensearch(
        {"OPENSEARCH_URL": "https://os.example.com"}) is None
    assert elastic.create_opensearch({"OPENSEARCH_INDICES": "logs-*"}) is None
    assert elastic.create_elasticsearch(dict(OS_ENV)) is None       # no ELASTICSEARCH_*
    assert elastic.create_opensearch(dict(ES_ENV)) is None  # no OPENSEARCH_*


def test_factory_attributes_and_defaults():
    src = _src()
    assert src.name == "elasticsearch"
    assert src.prefix == "ELASTICSEARCH"
    assert src.slug == "es.example.com:9200"
    assert src.indices == ["docs"]
    assert src.kind == "document"
    assert src.username == ""
    assert src.password == ""
    assert src.api_key == ""


def test_opensearch_factory_attributes():
    src = elastic.create_opensearch(dict(OS_ENV))
    assert src is not None
    assert src.name == "opensearch"
    assert src.prefix == "OPENSEARCH"
    assert src.slug == "os.example.com:9200"
    assert src.indices == ["logs-*"]


def test_indices_dedup_preserve_order():
    src = _src({"ELASTICSEARCH_INDICES": "logs-*, docs,logs-*, ,web"})
    assert src.indices == ["logs-*", "docs", "web"]


def test_registered_in_registry():
    from rag.indexer.sources import create_source, source_names
    names = source_names()
    assert "elasticsearch" in names
    assert "opensearch" in names
    assert create_source("elasticsearch", {}) is None
    assert create_source("opensearch", {}) is None


# ============================================================ auth headers

def test_no_auth_header_by_default(monkeypatch):
    fake = _FakeES([_page([])])
    monkeypatch.setattr(elastic.urllib.request, "urlopen", fake)
    _src().sync()
    assert "Authorization" not in fake.calls[0]["headers"]


def test_basic_auth_header(monkeypatch):
    fake = _FakeES([_page([])])
    monkeypatch.setattr(elastic.urllib.request, "urlopen", fake)
    src = _src({"ELASTICSEARCH_USERNAME": "reader",
                "ELASTICSEARCH_PASSWORD": "secret-pass"})
    src.sync()
    expected = "Basic " + base64.b64encode(b"reader:secret-pass").decode()
    assert fake.calls[0]["headers"]["Authorization"] == expected


def test_api_key_takes_priority_over_basic(monkeypatch):
    fake = _FakeES([_page([])])
    monkeypatch.setattr(elastic.urllib.request, "urlopen", fake)
    src = _src({"ELASTICSEARCH_USERNAME": "reader",
                "ELASTICSEARCH_PASSWORD": "secret-pass",
                "ELASTICSEARCH_API_KEY": "fake-api-key"})
    src.sync()
    # the canonical ES/OpenSearch API-key form wins over Basic
    assert fake.calls[0]["headers"]["Authorization"] == "ApiKey fake-api-key"


# ============================================================= scroll flow

def test_scroll_flow_and_cleanup(monkeypatch):
    fake = _FakeES([
        _page([_hit("1", {"t": "a"}), _hit("2", {"t": "b"})], scroll_id="s1"),
        _page([_hit("3", {"t": "c"})], scroll_id="s2"),
        _page([], scroll_id="s2"),  # an empty page ends the walk
    ])
    monkeypatch.setattr(elastic.urllib.request, "urlopen", fake)
    src = _src()
    src.sync()
    docs = list(src.documents())
    assert [d.meta["doc_id"] for d in docs] == ["1", "2", "3"]
    methods = [c["method"] for c in fake.calls]
    assert methods == ["POST", "POST", "POST", "DELETE"]
    # the best-effort cleanup targets the last scroll id
    assert fake.calls[-1]["url"].endswith("/_search/scroll/s2")


def test_scroll_request_bodies(monkeypatch):
    fake = _FakeES([_page([_hit("1", {"t": "a"})], scroll_id="s1"), _page([])])
    monkeypatch.setattr(elastic.urllib.request, "urlopen", fake)
    _src().sync()
    assert json.loads(fake.calls[0]["body"]) == {
        "size": elastic.BATCH_SIZE, "query": {"match_all": {}}}
    assert json.loads(fake.calls[1]["body"]) == {
        "scroll": elastic.SCROLL_TTL, "scroll_id": "s1"}


def test_scroll_url_and_index_quoting(monkeypatch):
    fake = _FakeES([_page([], scroll_id="")])
    monkeypatch.setattr(elastic.urllib.request, "urlopen", fake)
    _src({"ELASTICSEARCH_INDICES": "logs-*"}).sync()
    # `*` stays safe in the index name (index patterns contain it)
    assert fake.calls[0]["url"] == (
        "https://es.example.com:9200/logs-*/_search?scroll=2m")


def test_index_name_is_percent_quoted(monkeypatch):
    fake = _FakeES([_page([])])
    monkeypatch.setattr(elastic.urllib.request, "urlopen", fake)
    _src({"ELASTICSEARCH_INDICES": "my index"}).sync()
    assert "/my%20index/_search" in fake.calls[0]["url"]


def test_clear_scroll_errors_are_ignored(monkeypatch):
    # the DELETE of the scroll context fails — the walk still completed
    fake = _FakeES(
        [_page([_hit("1", {"t": "a"})], scroll_id="s1"),
         _page([], scroll_id="s1")],
        delete_response=urllib.error.HTTPError(
            "https://es.example.com", 500, "err", {}, None),
    )
    monkeypatch.setattr(elastic.urllib.request, "urlopen", fake)
    src = _src()
    src.sync()  # must not raise
    assert len(list(src.documents())) == 1
    assert src._errors == []


def test_max_docs_per_index_cap(monkeypatch, capsys):
    monkeypatch.setattr(elastic, "MAX_DOCS_PER_INDEX", 2)
    hits = [_hit(str(i), {"t": i}) for i in range(5)]
    fake = _FakeES([_page(hits, scroll_id="s1")])
    monkeypatch.setattr(elastic.urllib.request, "urlopen", fake)
    src = _src()
    src.sync()
    assert len(list(src.documents())) == 2
    assert "doc cap 2 reached" in capsys.readouterr().out


# ============================================================ document model

def test_doc_shape():
    src = _src()
    doc = src._doc("docs", _hit("42", {"title": "Hello"}))
    assert doc.id == "docs:42"
    assert doc.title == "docs/42"
    assert doc.url == ""        # an ES document has no per-document web URL
    assert doc.space == ""
    assert doc.kind == "document"
    assert doc.meta == {"index": "docs", "doc_id": "42", "field_count": 1}


def test_text_scalars_and_nested_json():
    src = _src()
    doc = src._doc("docs", _hit("1", {
        "title": "Hello",
        "count": 7,
        "tags": ["a", "b"],
        "nested": {"k": "v"},
    }))
    lines = doc.text.splitlines()
    assert lines[0] == "title: Hello"
    assert lines[1] == "count: 7"
    assert lines[2] == 'tags: ["a", "b"]'
    assert lines[3] == 'nested: {"k": "v"}'
    assert doc.meta["field_count"] == 4


def test_nested_json_keeps_unicode():
    src = _src()
    doc = src._doc("docs", _hit("1", {"label": "café", "n": {"x": 1}}))
    # ensure_ascii=False: the value stays readable, no \uXXXX escapes
    assert "café" in doc.text
    assert "\\u" not in doc.text


def test_none_fields_skipped():
    src = _src()
    doc = src._doc("docs", _hit("1", {"a": 1, "b": None, "c": "x"}))
    assert doc.meta["field_count"] == 2
    assert "b:" not in doc.text


def test_hit_without_source_skipped():
    src = _src()
    assert src._doc("docs", {"_id": "1"}) is None
    assert src._doc("docs", {"_id": "1", "_source": "not-a-dict"}) is None


def test_hit_without_id_skipped():
    src = _src()
    assert src._doc("docs", {"_source": {"a": 1}}) is None


def test_empty_source_skipped():
    # no renderable field — the hit carries no knowledge
    src = _src()
    assert src._doc("docs", _hit("1", {})) is None


def test_field_truncation(monkeypatch):
    monkeypatch.setattr(elastic, "MAX_FIELD_CHARS", 10)
    src = _src()
    doc = src._doc("docs", _hit("1", {"big": "x" * 100}))
    assert doc.text == "big: " + "x" * 10


def test_doc_text_truncation(monkeypatch):
    monkeypatch.setattr(elastic, "MAX_DOC_CHARS", 20)
    src = _src()
    doc = src._doc("docs", _hit("1", {"a": "x" * 100}))
    assert len(doc.text) == 20


def test_sync_summary(capsys, monkeypatch):
    fake = _FakeES([_page([_hit("1", {"t": "a"})], scroll_id="s1"),
                    _page([], scroll_id="s1")])
    monkeypatch.setattr(elastic.urllib.request, "urlopen", fake)
    _src().sync()
    out = capsys.readouterr().out
    assert "[elasticsearch:es.example.com:9200] indices 1, docs 1, errors 0" in out


# =================================================================== errors

def test_401_maps_to_auth_error(monkeypatch):
    monkeypatch.setattr(elastic.urllib.request, "urlopen", _http_error(401))
    src = _src()
    with pytest.raises(elastic.ElasticAuthError, match="ELASTICSEARCH_USERNAME"):
        src.sync()


def test_403_auth_error_names_opensearch_vars(monkeypatch):
    monkeypatch.setattr(elastic.urllib.request, "urlopen", _http_error(403))
    src = elastic.create_opensearch(dict(OS_ENV))
    with pytest.raises(elastic.ElasticAuthError, match="OPENSEARCH_PASSWORD"):
        src.sync()


def test_404_index_skipped_with_log(monkeypatch, capsys):
    # index A is gone (404 — deterministic), index B is fine
    def fake(req, *a, **k):
        url = req.full_url
        if "/gone/_search" in url:
            raise urllib.error.HTTPError(url, 404, "err", {}, None)
        # no scroll id: the walk of the good index ends after this page
        return _FakeResponse(json.dumps(
            _page([_hit("1", {"t": "a"})], scroll_id="")).encode())

    monkeypatch.setattr(elastic.urllib.request, "urlopen", fake)
    src = _src({"ELASTICSEARCH_INDICES": "gone,docs"})
    src.sync()
    out = capsys.readouterr().out
    assert "gone: " in out and "skipping" in out
    assert src._errors == []   # deterministic, not transient
    assert [d.id for d in src.documents()] == ["docs:1"]


def test_429_transient_blocks_prune(monkeypatch):
    monkeypatch.setattr(elastic.urllib.request, "urlopen", _http_error(429))
    src = _src()
    src.sync()  # must not raise here: the failure is collected
    assert len(src._errors) == 1
    with pytest.raises(RuntimeError, match="failures"):
        list(src.documents())


def test_500_transient(monkeypatch):
    monkeypatch.setattr(elastic.urllib.request, "urlopen", _http_error(500))
    src = _src()
    src.sync()
    assert src._errors and "HTTP 500" in src._errors[0]


def test_network_error_transient(monkeypatch):
    def boom(req, *a, **k):
        raise urllib.error.URLError("connection refused")

    monkeypatch.setattr(elastic.urllib.request, "urlopen", boom)
    src = _src()
    src.sync()
    assert src._errors and "connection refused" in src._errors[0]


def test_error_envelope_at_200_is_transient(monkeypatch):
    body = {"error": {"type": "search_phase_execution_exception",
                      "reason": "No mapping found for [x]"}}
    monkeypatch.setattr(
        elastic.urllib.request, "urlopen",
        lambda req, *a, **k: _FakeResponse(json.dumps(body).encode()))
    src = _src()
    src.sync()
    assert src._errors and "No mapping found" in src._errors[0]


def test_error_envelope_message_is_cut(monkeypatch):
    body = {"error": {"reason": "x" * 500}}
    monkeypatch.setattr(
        elastic.urllib.request, "urlopen",
        lambda req, *a, **k: _FakeResponse(json.dumps(body).encode()))
    src = _src()
    src.sync()
    # the body message is cut to 200 chars (the request body is never printed)
    assert len(src._errors[0]) < 400
    assert "x" * 201 not in src._errors[0]


def test_non_json_response_is_transient(monkeypatch):
    monkeypatch.setattr(
        elastic.urllib.request, "urlopen",
        lambda req, *a, **k: _FakeResponse(b"<html>oops</html>"))
    src = _src()
    src.sync()
    assert src._errors and "not JSON" in src._errors[0]


def test_one_bad_index_keeps_other_docs(monkeypatch):
    # a transient failure on index A does not discard the docs of index B;
    # they are yielded before the prune-blocking raise
    def fake(req, *a, **k):
        url = req.full_url
        if "/bad/_search" in url:
            raise urllib.error.HTTPError(url, 503, "err", {}, None)
        return _FakeResponse(json.dumps(
            _page([_hit("1", {"t": "a"})], scroll_id="")).encode())

    monkeypatch.setattr(elastic.urllib.request, "urlopen", fake)
    src = _src({"ELASTICSEARCH_INDICES": "bad,good"})
    src.sync()
    docs = []
    with pytest.raises(RuntimeError, match="failures"):
        for d in src.documents():
            docs.append(d)
    assert [d.id for d in docs] == ["good:1"]


def test_sync_resets_previous_docs(monkeypatch):
    fake = _FakeES([
        _page([_hit("1", {"t": "a"})]), _page([]),
        _page([_hit("1", {"t": "a"})]), _page([]),
    ])
    monkeypatch.setattr(elastic.urllib.request, "urlopen", fake)
    src = _src()
    src.sync()
    src.sync()
    assert len(list(src.documents())) == 1