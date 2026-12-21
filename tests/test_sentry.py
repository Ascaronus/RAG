"""Sentry connector (rag.indexer.sources.sentry).

HTTP-level tests mock the transport the same way test_bitbucket/test_linear
mock theirs: a scripted _request (no network) for the paginated walk and
monkeypatched urlopen for the HTTP-error mapping and the request headers.
"""
import json
import urllib.error
import urllib.parse

import pytest

from rag.indexer.sources import sentry

# ---------------------------------------------------------------- helpers

def _http_error(code: int):
    """A urlopen stub raising HTTPError(code) — for error-mapping tests."""
    def boom(req, *a, **k):
        raise urllib.error.HTTPError(
            getattr(req, "full_url", ""), code, "err", {}, None
        )
    return boom


class _FakeResponse:
    def __init__(self, body: bytes = b"[]", headers: dict | None = None):
        self._body = body
        self.headers = headers or {}

    def read(self) -> bytes:
        return self._body

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


class _Capture:
    """A urlopen stub capturing the request URLs and headers."""

    def __init__(self, body: bytes = b"[]"):
        self.body = body
        self.urls: list[str] = []
        self.headers: list[dict] = []

    def __call__(self, req, *a, **k):
        self.urls.append(req.full_url)
        self.headers.append(dict(req.headers))
        return _FakeResponse(self.body)


def _issue(**overrides) -> dict:
    issue = {
        "id": 123,
        "shortId": "ACME-1A",
        "title": "ZeroDivisionError: division by zero",
        "culprit": "app.views:handle",
        "permalink": "https://sentry.io/organizations/acme/issues/123/",
        "count": 42,
        "firstSeen": "2026-11-01T10:00:00Z",
        "lastSeen": "2026-12-20T08:30:00Z",
        "level": "error",
        "platform": "python",
        "project": {"id": 7, "slug": "backend", "name": "Backend"},
        "metadata": {"value": "division by zero"},
    }
    issue.update(overrides)
    return issue


NEXT_URL = "https://sentry.io/api/0/organizations/acme/issues/?cursor=abc123&query="


def _link(next_url: str = NEXT_URL, results: str = "true",
          prev: str = "") -> str:
    """A Link header in the real Sentry shape: each segment carries its OWN
    rel and results parameters (`<prev>; rel="previous"; results="...",
    <next>; rel="next"; results="..."`). The previous segment is included
    only when a previous page exists (then its results is "true")."""
    segments = []
    if prev:
        segments.append(f'<{prev}>; rel="previous"; results="true"')
    segments.append(f'<{next_url}>; rel="next"; results="{results}"')
    return ", ".join(segments)


class _ScriptedSentry(sentry.SentrySource):
    """SentrySource with a scripted _request: one (body, headers) per call."""

    def __init__(self, responses, org="acme", projects=None, query=""):
        super().__init__(sentry.DEFAULT_URL, "fake-token", org,
                         list(projects or []), query)
        self._responses = list(responses)
        self.urls: list[str] = []

    def _request(self, url):
        self.urls.append(url)
        if not self._responses:
            raise AssertionError(f"unexpected request: {url}")
        item = self._responses.pop(0)
        if isinstance(item, Exception):
            raise item
        return item   # (body str, headers dict)


def _page(issues: list[dict], link: str = "") -> tuple[str, dict]:
    headers = {"link": link} if link else {}
    return json.dumps(issues), headers


# =================================================================== gate

SENTRY_ENV = {"SENTRY_TOKEN": "fake-token", "SENTRY_ORG": "acme"}


def test_gate_requires_token():
    assert sentry.create({"SENTRY_ORG": "acme"}) is None
    assert sentry.create({}) is None
    assert sentry.create({"SENTRY_TOKEN": "   ", "SENTRY_ORG": "acme"}) is None


def test_gate_requires_org():
    assert sentry.create({"SENTRY_TOKEN": "t"}) is None
    assert sentry.create({**SENTRY_ENV, "SENTRY_ORG": "  "}) is None


def test_gate_attributes_and_defaults():
    src = sentry.create(dict(SENTRY_ENV))
    assert src is not None
    assert src.name == "sentry"
    assert src.slug == "sentry"
    assert src.kind == "issue"
    assert src.base == sentry.DEFAULT_URL
    assert src.org == "acme"
    assert src.projects == []
    assert src.query == ""


def test_gate_projects_parsed_deduped():
    src = sentry.create({**SENTRY_ENV, "SENTRY_PROJECTS": "backend, web ,backend"})
    assert src.projects == ["backend", "web"]


def test_gate_url_override_strips_trailing_slash():
    src = sentry.create({**SENTRY_ENV, "SENTRY_URL": "https://us.sentry.io/"})
    assert src.base == "https://us.sentry.io"


def test_registered_in_registry():
    from rag.indexer.sources import create_source, source_names
    assert "sentry" in source_names()
    assert create_source("sentry", {}) is None


# ============================================================ auth / params

def test_bearer_header_and_default_params(monkeypatch):
    capture = _Capture()
    monkeypatch.setattr(sentry.urllib.request, "urlopen", capture)
    src = sentry.create({**SENTRY_ENV, "SENTRY_TOKEN": "secret-token"})
    src.sync()
    assert capture.headers[0]["Authorization"] == "Bearer secret-token"
    parsed = urllib.parse.urlparse(capture.urls[0])
    assert parsed.path == "/api/0/organizations/acme/issues/"
    params = urllib.parse.parse_qs(parsed.query, keep_blank_values=True)
    # the empty query is sent explicitly (determinism: without the
    # parameter the server applies its own is:unresolved default)
    assert params["query"] == [""]
    assert params["sort"] == ["date"]
    assert params["limit"] == ["100"]


def test_repeating_project_params(monkeypatch):
    capture = _Capture()
    monkeypatch.setattr(sentry.urllib.request, "urlopen", capture)
    src = sentry.create({**SENTRY_ENV, "SENTRY_PROJECTS": "backend,web"})
    src.sync()
    params = urllib.parse.parse_qs(
        urllib.parse.urlparse(capture.urls[0]).query)
    assert params["project"] == ["backend", "web"]


def test_query_param_from_env(monkeypatch):
    capture = _Capture()
    monkeypatch.setattr(sentry.urllib.request, "urlopen", capture)
    src = sentry.create({**SENTRY_ENV, "SENTRY_QUERY": "is:unresolved level:error"})
    src.sync()
    params = urllib.parse.parse_qs(
        urllib.parse.urlparse(capture.urls[0]).query)
    assert params["query"] == ["is:unresolved level:error"]


def test_secret_never_enters_error_messages(monkeypatch):
    monkeypatch.setattr(sentry.urllib.request, "urlopen", _http_error(401))
    src = sentry.create({**SENTRY_ENV, "SENTRY_TOKEN": "secret-token"})
    with pytest.raises(sentry.SentryAuthError) as exc_info:
        src._request("https://sentry.io/api/0/x")
    assert "secret-token" not in str(exc_info.value)
    assert "SENTRY_TOKEN" in str(exc_info.value)


# =========================================================== Link parsing

def test_parse_link_real_format_page_one():
    # the real Sentry first-page shape: TWO segments, each with its own rel
    # and results; the previous segment says results="false" (no previous
    # results exist) — that must NOT stop the walk, the next segment's flag
    # decides
    link = ('<https://sentry.io/api/0/organizations/acme/issues/?cursor=a>; '
            'rel="previous"; results="false", '
            f'<{NEXT_URL}>; rel="next"; results="true"')
    assert sentry._parse_link(link) == (NEXT_URL, True)


def test_parse_link_real_format_last_page():
    # the last page: a previous page exists (results="true"), the next
    # segment says results="false"
    link = ('<https://sentry.io/api/0/organizations/acme/issues/?cursor=a>; '
            'rel="previous"; results="true", '
            f'<{NEXT_URL}>; rel="next"; results="false"')
    assert sentry._parse_link(link) == (NEXT_URL, False)


def test_parse_link_next_without_results_flag():
    # a next segment without the results flag keeps the walk going
    # (MAX_PAGES bounds it)
    link = f'<{NEXT_URL}>; rel="next"'
    assert sentry._parse_link(link) == (NEXT_URL, True)


def test_parse_link_missing_header():
    assert sentry._parse_link("") == ("", True)


def test_parse_link_url_with_comma():
    # a URL may carry commas (the server echoes our query= parameter in
    # the next link) — the regex parser must not split inside it
    url = "https://sentry.io/api/0/organizations/acme/issues/?cursor=c&query=level:error,count:[1,100]"
    link = f'<{url}>; rel="next"; results="true"'
    assert sentry._parse_link(link) == (url, True)


# ============================================================ paginated walk

def test_walk_follows_next_link_verbatim():
    src = _ScriptedSentry([
        _page([_issue(id=1), _issue(id=2)], link=_link()),
        _page([_issue(id=3)]),   # no Link header -> stop
    ])
    src.sync()
    assert [d.id for d in src.documents()] == ["SEN-1", "SEN-2", "SEN-3"]
    assert len(src.urls) == 2
    assert src.urls[1] == NEXT_URL   # the next URL followed verbatim


def test_walk_stops_on_results_false():
    # the next segment's results="false" flag stops the walk
    src = _ScriptedSentry([
        _page([_issue(id=1)], link=_link(results="false")),
    ])
    src.sync()
    assert [d.id for d in src.documents()] == ["SEN-1"]
    assert len(src.urls) == 1


def test_walk_continues_despite_previous_segment_results_false():
    # production regression: the real first-page header carries
    # results="false" on the PREVIOUS segment — a parser that reads the
    # flag from any segment would stop after page one; the walk must
    # continue on the next segment's flag
    link = ('<https://sentry.io/api/0/organizations/acme/issues/?cursor=a>; '
            'rel="previous"; results="false", '
            f'<{NEXT_URL}>; rel="next"; results="true"')
    src = _ScriptedSentry([
        _page([_issue(id=1)], link=link),
        _page([_issue(id=2)]),
    ])
    src.sync()
    assert [d.id for d in src.documents()] == ["SEN-1", "SEN-2"]
    assert len(src.urls) == 2
    assert src.urls[1] == NEXT_URL


def test_walk_stops_without_link_header():
    src = _ScriptedSentry([_page([_issue(id=1)])])
    src.sync()
    assert [d.id for d in src.documents()] == ["SEN-1"]
    assert len(src.urls) == 1


def test_max_pages_cap(monkeypatch, capsys):
    monkeypatch.setattr(sentry, "MAX_PAGES", 2)
    src = _ScriptedSentry([
        _page([_issue(id=1)], link=_link()),
        _page([_issue(id=2)], link=_link()),
        _page([_issue(id=3)], link=_link()),   # never requested
    ])
    src.sync()
    assert len(src.urls) == 2
    assert [d.id for d in src.documents()] == ["SEN-1", "SEN-2"]
    assert "page cap 2 reached" in capsys.readouterr().out


def test_max_issues_cap(monkeypatch, capsys):
    monkeypatch.setattr(sentry, "MAX_ISSUES", 3)
    src = _ScriptedSentry([
        _page([_issue(id=1), _issue(id=2)], link=_link()),
        _page([_issue(id=3), _issue(id=4)], link=_link()),   # 4 > cap 3 -> truncate
        _page([_issue(id=5)], link=_link()),              # never requested
    ])
    src.sync()
    assert [d.id for d in src.documents()] == ["SEN-1", "SEN-2", "SEN-3"]
    assert "issue cap 3 reached" in capsys.readouterr().out


# ================================================================= errors

def test_401_maps_to_auth_error(monkeypatch):
    src = sentry.create(dict(SENTRY_ENV))
    monkeypatch.setattr(sentry.urllib.request, "urlopen", _http_error(401))
    with pytest.raises(sentry.SentryAuthError, match="SENTRY_TOKEN"):
        src._request("https://sentry.io/api/0/x")


def test_403_maps_to_auth_error(monkeypatch):
    src = sentry.create(dict(SENTRY_ENV))
    monkeypatch.setattr(sentry.urllib.request, "urlopen", _http_error(403))
    with pytest.raises(sentry.SentryAuthError, match="SENTRY_TOKEN"):
        src._request("https://sentry.io/api/0/x")


def test_404_maps_to_not_found(monkeypatch):
    src = sentry.create(dict(SENTRY_ENV))
    monkeypatch.setattr(sentry.urllib.request, "urlopen", _http_error(404))
    with pytest.raises(sentry.SentryNotFound):
        src._request("https://sentry.io/api/0/x")


def test_429_maps_to_transient(monkeypatch):
    src = sentry.create(dict(SENTRY_ENV))
    monkeypatch.setattr(sentry.urllib.request, "urlopen", _http_error(429))
    with pytest.raises(RuntimeError, match="HTTP 429"):
        src._request("https://sentry.io/api/0/x")


def test_500_maps_to_transient(monkeypatch):
    src = sentry.create(dict(SENTRY_ENV))
    monkeypatch.setattr(sentry.urllib.request, "urlopen", _http_error(500))
    with pytest.raises(RuntimeError, match="HTTP 500"):
        src._request("https://sentry.io/api/0/x")


def test_org_404_skips_the_source(capsys):
    src = _ScriptedSentry([
        sentry.SentryNotFound(
            "Sentry https://sentry.io/api/0/x: HTTP 404"),
    ])
    src.sync()   # must not raise
    assert list(src.documents()) == []
    assert src._errors == []   # deterministic, not transient
    assert "organization missing" in capsys.readouterr().out


def test_transient_error_blocks_prune():
    src = _ScriptedSentry([
        RuntimeError("Sentry https://sentry.io/api/0/x: HTTP 500"),
    ])
    src.sync()   # must not raise here
    assert len(src._errors) == 1
    with pytest.raises(RuntimeError, match="failures"):
        list(src.documents())


def test_non_json_response_is_transient():
    src = _ScriptedSentry([("<html>oops</html>", {})])
    src.sync()
    assert len(src._errors) == 1
    with pytest.raises(RuntimeError, match="failures"):
        list(src.documents())


def test_auth_error_fails_the_cycle():
    src = _ScriptedSentry([
        sentry.SentryAuthError(
            "Sentry https://sentry.io/api/0/x: HTTP 401 — check SENTRY_TOKEN"),
    ])
    with pytest.raises(sentry.SentryAuthError, match="SENTRY_TOKEN"):
        src.sync()


# ================================================================ documents

def test_doc_fields():
    src = _ScriptedSentry([_page([_issue()])])
    src.sync()
    (doc,) = list(src.documents())
    assert doc.id == "SEN-123"
    assert doc.title == "ZeroDivisionError: division by zero"
    assert doc.url == "https://sentry.io/organizations/acme/issues/123/"
    assert doc.space == "Backend"
    assert doc.kind == "issue"
    text = doc.text
    assert text.startswith(
        "SEN-123 — ZeroDivisionError: division by zero (ACME-1A)")
    assert "Culprit: app.views:handle" in text
    assert "Level: error" in text
    assert "Project: Backend" in text
    assert "Events: 42" in text
    assert "First seen: 2026-11-01T10:00:00Z" in text
    assert "Last seen: 2026-12-20T08:30:00Z" in text
    assert doc.meta["shortId"] == "ACME-1A"
    assert doc.meta["level"] == "error"
    assert doc.meta["project"] == "backend"
    assert doc.meta["count"] == 42
    assert doc.meta["firstSeen"] == "2026-11-01T10:00:00Z"
    assert doc.meta["lastSeen"] == "2026-12-20T08:30:00Z"


def test_space_falls_back_to_project_slug():
    src = _ScriptedSentry([_page([_issue(project={"id": 7, "slug": "backend"})])])
    src.sync()
    (doc,) = list(src.documents())
    assert doc.space == "backend"


def test_space_falls_back_to_org():
    src = _ScriptedSentry([_page([_issue(project=None)])])
    src.sync()
    (doc,) = list(src.documents())
    assert doc.space == "acme"


def test_partial_issue_is_defensive():
    # a bare issue object must not crash the doc building
    src = _ScriptedSentry([_page([{"id": 5}])])
    src.sync()
    (doc,) = list(src.documents())
    assert doc.id == "SEN-5"
    assert doc.title == "SEN-5"
    assert doc.url == ""
    assert doc.space == "acme"
    assert doc.text.startswith("SEN-5 —")


def test_issue_without_int_id_is_skipped():
    src = _ScriptedSentry([_page([_issue(), {"id": "bad"},
                                  {"title": "no id"}, _issue(id=9)])])
    src.sync()
    assert [d.id for d in src.documents()] == ["SEN-123", "SEN-9"]


def test_sync_summary(capsys):
    src = _ScriptedSentry([_page([_issue(id=1), _issue(id=2)])])
    src.sync()
    assert "[sentry:sentry] issues fetched: 2, errors: 0" \
        in capsys.readouterr().out