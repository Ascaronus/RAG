"""ServiceNow connector (rag.indexer.sources.servicenow).

HTTP-level tests mock the transport the same way test_github mocks the
github connector: a scripted subclass (no network) for parsing/pagination and
monkeypatched urlopen for the HTTP-error mapping and the request headers.
"""
import base64
import urllib.error

import pytest

from rag.indexer.sources import servicenow

# ---------------------------------------------------------------- helpers

def _http_error(code: int):
    """A urlopen stub raising HTTPError(code) — for error-mapping tests."""
    def boom(req, *a, **k):
        raise urllib.error.HTTPError(
            getattr(req, "full_url", ""), code, "err", {}, None
        )
    return boom


def _article(sys_id: str = "abc123", number: str = "KB0000001",
             short: str = "How to reset a password",
             text: str = "<p>Reset it <b>here</b>.</p>",
             updated: str = "2026-12-01 12:00:00",
             state: str = "published") -> dict:
    return {"sys_id": sys_id, "number": number, "short_description": short,
            "text": text, "sys_updated_on": updated, "workflow_state": state}


def _page(rows: list) -> dict:
    """A Table API body: {"result": [...]}."""
    return {"result": rows}


class _ScriptedSnow(servicenow.ServiceNowSource):
    """ServiceNowSource with a scripted _get_json: one reply per call, in
    order. An exhausted script answers {} (the calls stay recorded for
    assertions); an Exception in the queue is raised instead of returned."""

    def __init__(self, responses, mode: str = "bearer",
                 secret: str = "snow_token_secret",
                 instance: str = "https://dev12345.service-now.com"):
        super().__init__(instance, mode, secret)
        self._responses = list(responses)
        self.calls: list[tuple[str, dict | None]] = []

    def _get_json(self, path, params=None):
        self.calls.append((path, params))
        if self._responses:
            item = self._responses.pop(0)
            if isinstance(item, Exception):
                raise item
            return item
        return {}


# =================================================================== gate

SNOW_ENV = {"SNOW_INSTANCE": "https://dev12345.service-now.com",
            "SNOW_TOKEN": "snow_token_secret"}


def test_gate_requires_instance_and_credentials():
    assert servicenow.create({}) is None
    assert servicenow.create({"SNOW_TOKEN": "t"}) is None   # no instance
    assert servicenow.create(
        {"SNOW_INSTANCE": "https://x.service-now.com"}) is None
    # the basic scheme needs the WHOLE user+password pair
    assert servicenow.create(
        {"SNOW_INSTANCE": "https://x.service-now.com", "SNOW_USER": "u"}) is None
    assert servicenow.create(
        {"SNOW_INSTANCE": "https://x.service-now.com",
         "SNOW_PASSWORD": "p"}) is None


def test_gate_basic_credentials():
    src = servicenow.create({
        "SNOW_INSTANCE": "https://dev12345.service-now.com",
        "SNOW_USER": "api.user",
        "SNOW_PASSWORD": "s3cret",
    })
    assert src is not None
    assert src._mode == "basic"
    assert src._secret == "api.user:s3cret"
    expected = "Basic " + base64.b64encode(b"api.user:s3cret").decode()
    assert src._auth_header() == expected


def test_gate_token_wins_over_basic():
    src = servicenow.create({**SNOW_ENV, "SNOW_USER": "u",
                             "SNOW_PASSWORD": "p"})
    assert src is not None
    assert src._mode == "bearer"
    assert src._secret == "snow_token_secret"


def test_gate_attributes_and_slug():
    src = servicenow.create(dict(SNOW_ENV))
    assert src is not None
    assert src.name == "servicenow"
    assert src.kind == "kb-article"
    assert src.slug == "dev12345.service-now.com"
    assert src.instance == "https://dev12345.service-now.com"


def test_registered_in_registry():
    from rag.indexer.sources import create_source, source_names
    assert "servicenow" in source_names()
    assert create_source("servicenow", {}) is None


# =================================================================== docs

def test_article_doc_fields():
    src = _ScriptedSnow([_page([_article()])])
    src.sync()
    (doc,) = list(src.documents())
    assert doc.id == "KB0000001"
    assert doc.title == "How to reset a password"
    assert doc.url == ("https://dev12345.service-now.com/nav_to.do"
                       "?uri=kb_article.do?sys_id=abc123")
    assert doc.space == "published"
    assert doc.kind == "kb-article"
    assert doc.meta == {"state": "published",
                        "updated_at": "2026-12-01 12:00:00",
                        "sys_id": "abc123"}
    text = doc.text
    assert text.startswith("KB0000001 — How to reset a password")
    assert "State: published" in text
    assert "Updated: 2026-12-01 12:00:00" in text
    assert "Reset it here." in text   # the HTML is stripped


def test_article_id_falls_back_to_sys_id():
    src = _ScriptedSnow([_page([_article(number="")])])
    src.sync()
    (doc,) = list(src.documents())
    assert doc.id == "abc123"
    assert doc.text.startswith("abc123 — How to reset a password")


def test_row_without_identity_is_skipped():
    row = _article()
    row["sys_id"] = ""
    row["number"] = ""
    src = _ScriptedSnow([_page([
        row, _article(sys_id="def456", number="KB0000002")])])
    src.sync()
    assert [d.id for d in src.documents()] == ["KB0000002"]


def test_html_stripping_is_deterministic():
    html = ("<div><p>Hello   <b>world</b></p>"
            "<script>var x = 1;</script>"
            "<p>Second &amp; paragraph<br>next line</p></div>")
    src = _ScriptedSnow([_page([_article(text=html)])])
    src.sync()
    (doc,) = list(src.documents())
    assert "Hello world" in doc.text        # tags stripped, spaces collapsed
    assert "var x" not in doc.text          # script content dropped
    assert "Second & paragraph" in doc.text  # entities unescaped
    assert "next line" in doc.text          # <br> became a line break
    # deterministic: the same input always yields the same text
    assert servicenow._html_to_text(html) == servicenow._html_to_text(html)


def test_doc_text_truncated(monkeypatch):
    monkeypatch.setattr(servicenow, "MAX_DOC_CHARS", 60)
    src = _ScriptedSnow([_page([_article(text="<p>" + "y" * 500 + "</p>")])])
    src.sync()
    (doc,) = list(src.documents())
    assert len(doc.text) <= 60


# ============================================================== pagination

def test_request_params():
    src = _ScriptedSnow([_page([])])
    src.sync()
    path, params = src.calls[0]
    assert path == "/api/now/table/kb_knowledge"
    assert params == {
        "sysparm_display_value": "true",
        "sysparm_fields": servicenow.FIELDS,
        "sysparm_limit": servicenow.PAGE_SIZE,
        "sysparm_offset": 0,
    }


def test_offset_pagination_to_the_end(monkeypatch):
    monkeypatch.setattr(servicenow, "PAGE_SIZE", 2)
    src = _ScriptedSnow([
        _page([_article(sys_id="s1", number="KB1"),
               _article(sys_id="s2", number="KB2")]),   # full page: continue
        _page([_article(sys_id="s3", number="KB3")]),   # short: the walk ends
    ])
    src.sync()
    assert [c[1]["sysparm_offset"] for c in src.calls] == [0, 2]
    assert all(c[1]["sysparm_limit"] == 2 for c in src.calls)
    assert [d.id for d in src.documents()] == ["KB1", "KB2", "KB3"]


def test_article_cap(monkeypatch):
    monkeypatch.setattr(servicenow, "PAGE_SIZE", 2)
    monkeypatch.setattr(servicenow, "MAX_ARTICLES", 2)
    src = _ScriptedSnow([
        _page([_article(sys_id="s1", number="KB1"),
               _article(sys_id="s2", number="KB2")]),
    ])
    src.sync()
    assert len(src.calls) == 1   # the cap stops before the next page
    assert len(list(src.documents())) == 2


# ================================================================== errors

def test_401_and_403_map_to_auth_error_without_secret(monkeypatch):
    src = servicenow.create(dict(SNOW_ENV))
    for code in (401, 403):
        monkeypatch.setattr(servicenow.urllib.request, "urlopen",
                            _http_error(code))
        with pytest.raises(
                servicenow.ServiceNowAuthError,
                match="SNOW_USER/SNOW_PASSWORD or SNOW_TOKEN") as exc:
            src._request("/api/now/table/kb_knowledge")
        assert "snow_token_secret" not in str(exc.value)


def test_500_maps_to_transient(monkeypatch):
    src = servicenow.create(dict(SNOW_ENV))
    monkeypatch.setattr(servicenow.urllib.request, "urlopen", _http_error(500))
    with pytest.raises(RuntimeError, match="HTTP 500"):
        src._request("/api/now/table/kb_knowledge")


def test_non_json_response_is_transient(monkeypatch):
    monkeypatch.setattr(servicenow.urllib.request, "urlopen",
                        lambda req, *a, **k: _FakeResponse(b"<html>oops</html>"))
    src = servicenow.create(dict(SNOW_ENV))
    with pytest.raises(RuntimeError, match="not JSON"):
        src._get_json("/api/now/table/kb_knowledge")


def test_transient_page_error_blocks_prune(monkeypatch):
    monkeypatch.setattr(servicenow, "PAGE_SIZE", 2)
    src = _ScriptedSnow([
        _page([_article(sys_id="s1", number="KB1"),
               _article(sys_id="s2", number="KB2")]),   # full page: continue
        RuntimeError("ServiceNow: HTTP 503"),
    ])
    src.sync()  # must not raise here
    assert len(src._errors) == 1
    docs = []
    with pytest.raises(RuntimeError, match="failures"):
        for d in src.documents():
            docs.append(d)
    assert [d.id for d in docs] == ["KB1", "KB2"]   # the partial walk is kept


def test_auth_error_fails_the_cycle():
    src = _ScriptedSnow([servicenow.ServiceNowAuthError(
        "ServiceNow: HTTP 401 — check SNOW_USER/SNOW_PASSWORD or SNOW_TOKEN")])
    with pytest.raises(servicenow.ServiceNowAuthError, match="SNOW_TOKEN"):
        src.sync()


def test_malformed_body_is_transient():
    src = _ScriptedSnow([{"error": {"message": "Table does not exist"}}])
    src.sync()  # must not raise here
    assert len(src._errors) == 1


# ============================================================== headers

class _FakeResponse:
    def __init__(self, body: bytes = b"{}"):
        self._body = body

    def read(self) -> bytes:
        return self._body

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def test_authorization_header_basic_vs_token(monkeypatch):
    captured: dict = {}

    def fake_urlopen(req, *a, **k):
        captured.update(req.headers)
        return _FakeResponse(b'{"result": []}')

    monkeypatch.setattr(servicenow.urllib.request, "urlopen", fake_urlopen)
    src = servicenow.create({
        "SNOW_INSTANCE": "https://dev12345.service-now.com",
        "SNOW_USER": "api.user",
        "SNOW_PASSWORD": "s3cret",
    })
    src._request("/api/now/table/kb_knowledge")
    expected = "Basic " + base64.b64encode(b"api.user:s3cret").decode()
    assert captured["Authorization"] == expected

    src = servicenow.create(dict(SNOW_ENV))
    src._request("/api/now/table/kb_knowledge")
    assert captured["Authorization"] == "Bearer snow_token_secret"
    assert captured.get("User-agent")   # honest UA from base.py
