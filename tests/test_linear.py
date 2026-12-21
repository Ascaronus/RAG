"""Linear connector (rag.indexer.sources.linear).

HTTP-level tests mock the transport the same way test_sources_ext mocks the
gitlab connector: a scripted subclass (no network) for parsing/pagination and
monkeypatched urlopen for the HTTP-error mapping, the GraphQL errors at HTTP
200 and the request headers.
"""
import json
import urllib.error

import pytest

from rag.indexer.sources import linear

# ---------------------------------------------------------------- helpers

def _http_error(code: int):
    """A urlopen stub raising HTTPError(code) — for error-mapping tests."""
    def boom(req, *a, **k):
        raise urllib.error.HTTPError(
            getattr(req, "full_url", ""), code, "err", {}, None
        )
    return boom


def _connection(issues: list, has_next: bool = False,
                end_cursor: str | None = None) -> dict:
    return {"nodes": issues,
            "pageInfo": {"hasNextPage": has_next, "endCursor": end_cursor}}


def _issue(identifier: str = "ENG-123", title: str = "Login fails",
           description: str = "steps here",
           url: str = "https://linear.app/issue/ENG-123",
           state: str = "In Progress", priority: int = 3,
           team: str = "ENG", comments: list | None = None,
           updated: str = "2026-12-01T00:00:00Z") -> dict:
    issue = {
        "id": "uuid-1",
        "identifier": identifier,
        "title": title,
        "description": description,
        "url": url,
        "priority": priority,
        "updatedAt": updated,
        "state": {"name": state},
        "team": {"key": team},
    }
    issue["comments"] = {"nodes": comments or []}
    return issue


def _comment(body: str = "looks fine", user: str = "alice",
             created: str = "2026-12-02T00:00:00Z") -> dict:
    return {"body": body, "createdAt": created, "user": {"name": user}}


class _ScriptedLinear(linear.LinearSource):
    """LinearSource with a scripted _request: one connection per call."""

    def __init__(self, responses, teams=()):
        super().__init__(linear.DEFAULT_URL, "key", list(teams))
        self._responses = list(responses)
        self.calls: list[tuple[str, dict]] = []

    def _request(self, query, variables):
        self.calls.append((query, variables))
        if not self._responses:
            raise AssertionError(f"unexpected request: {query}")
        item = self._responses.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


class _FakeResponse:
    def __init__(self, body: bytes = b"{}"):
        self._body = body

    def read(self) -> bytes:
        return self._body

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


_EMPTY_PAGE = b'{"data": {"issues": {"nodes": [], "pageInfo": {"hasNextPage": false}}}}'

# =================================================================== gate

LINEAR_ENV = {"LINEAR_API_KEY": "lin_api_key"}


def test_gate_requires_api_key():
    assert linear.create({}) is None
    assert linear.create({"LINEAR_TEAMS": "ENG"}) is None
    assert linear.create({"LINEAR_API_KEY": "   "}) is None


def test_gate_attributes_and_defaults():
    src = linear.create(dict(LINEAR_ENV))
    assert src is not None
    assert src.name == "linear"
    assert src.slug == "linear"
    assert src.url == linear.DEFAULT_URL
    assert src.teams == []


def test_gate_teams_parsed_deduped():
    src = linear.create({**LINEAR_ENV, "LINEAR_TEAMS": "ENG, WEB ,ENG, OPS"})
    assert src is not None
    assert src.teams == ["ENG", "WEB", "OPS"]


def test_gate_url_override():
    src = linear.create({
        **LINEAR_ENV,
        "LINEAR_URL": "https://linear.example.com/graphql",
    })
    assert src is not None
    assert src.url == "https://linear.example.com/graphql"


def test_registered_in_registry():
    from rag.indexer.sources import create_source, source_names
    assert "linear" in source_names()
    assert create_source("linear", {}) is None


# =================================================================== docs

def test_issue_doc_fields():
    src = _ScriptedLinear([
        _connection([_issue(comments=[_comment()])]),
    ])
    src.sync()
    (doc,) = list(src.documents())
    assert doc.id == "ENG-123"
    assert doc.title == "Login fails"
    assert doc.url == "https://linear.app/issue/ENG-123"
    assert doc.space == "ENG"
    assert doc.kind == "issue"
    assert doc.meta["state"] == "In Progress"
    assert doc.meta["priority"] == 3
    assert doc.meta["team"] == "ENG"
    assert doc.meta["comments"] == 1
    text = doc.text
    assert text.startswith("ENG-123 — Login fails")
    assert "State: In Progress" in text
    assert "Priority: medium" in text   # priority 3 -> medium
    assert "steps here" in text
    assert "## Comments (1)" in text
    assert "alice" in text and "looks fine" in text


def test_priority_labels_mapping():
    src = _ScriptedLinear([])
    for value, label in linear.PRIORITY_LABELS.items():
        doc = src._doc(_issue(priority=value))
        assert f"Priority: {label}" in doc.text


def test_issue_without_identifier_uses_uuid():
    issue = _issue(identifier="", url="")
    src = _ScriptedLinear([_connection([issue])])
    src.sync()
    (doc,) = list(src.documents())
    assert doc.id == "uuid-1"
    assert doc.url == "https://linear.app/issue/uuid-1"   # fallback URL


def test_issue_without_identifier_and_uuid_is_skipped():
    issue = _issue(identifier="", url="")
    issue["id"] = ""
    src = _ScriptedLinear([_connection([issue, _issue()])])
    src.sync()
    docs = list(src.documents())
    assert len(docs) == 1
    assert docs[0].id == "ENG-123"


def test_team_falls_back_to_identifier_prefix():
    issue = _issue()
    del issue["team"]
    src = _ScriptedLinear([_connection([issue])])
    src.sync()
    (doc,) = list(src.documents())
    assert doc.space == "ENG"   # "ENG-123".rsplit("-", 1)[0]


def test_comments_with_empty_body_are_skipped():
    src = _ScriptedLinear([_connection([
        _issue(comments=[_comment(body=""), _comment(body="ok")]),
    ])])
    src.sync()
    (doc,) = list(src.documents())
    assert doc.meta["comments"] == 1
    assert doc.text.count("--- ") == 1


# ============================================================== pagination

def test_pagination_follows_cursor():
    src = _ScriptedLinear([
        _connection([_issue(identifier="ENG-1")],
                    has_next=True, end_cursor="cur1"),
        _connection([_issue(identifier="ENG-2")],
                    has_next=True, end_cursor="cur2"),
        _connection([_issue(identifier="ENG-3")]),
    ])
    src.sync()
    assert [d.id for d in src.documents()] == ["ENG-1", "ENG-2", "ENG-3"]
    assert [c[1]["after"] for c in src.calls] == ["", "cur1", "cur2"]


def test_pagination_stops_on_empty_cursor():
    src = _ScriptedLinear([
        _connection([_issue(identifier="ENG-1")],
                    has_next=True, end_cursor=""),
    ])
    src.sync()
    assert len(list(src.documents())) == 1
    assert len(src.calls) == 1


def test_issue_cap_stops_the_walk(monkeypatch):
    monkeypatch.setattr(linear, "MAX_ISSUES", 2)
    src = _ScriptedLinear([
        _connection([_issue(identifier="ENG-1"), _issue(identifier="ENG-2")],
                    has_next=True, end_cursor="cur1"),
    ])
    src.sync()
    assert [d.id for d in src.documents()] == ["ENG-1", "ENG-2"]
    assert len(src.calls) == 1   # the cap stops before the next page


# ============================================================= team filter

def test_team_filter_goes_into_query_and_variables():
    src = _ScriptedLinear([_connection([])], teams=["ENG", "WEB"])
    src.sync()
    query, variables = src.calls[0]
    assert "$teamKeys: [String!]" in query
    assert "filter: {team: {key: {in: $teamKeys}}}" in query
    assert variables["teamKeys"] == ["ENG", "WEB"]


def test_no_filter_without_teams():
    src = _ScriptedLinear([_connection([])])
    src.sync()
    query, variables = src.calls[0]
    assert "filter" not in query
    assert variables["teamKeys"] == []


# ================================================================== errors

def test_401_maps_to_auth_error(monkeypatch):
    src = linear.create(dict(LINEAR_ENV))
    monkeypatch.setattr(linear.urllib.request, "urlopen", _http_error(401))
    with pytest.raises(linear.LinearAuthError, match="LINEAR_API_KEY"):
        src._request("query {}", {})


def test_403_maps_to_auth_error(monkeypatch):
    src = linear.create(dict(LINEAR_ENV))
    monkeypatch.setattr(linear.urllib.request, "urlopen", _http_error(403))
    with pytest.raises(linear.LinearAuthError, match="LINEAR_API_KEY"):
        src._request("query {}", {})


def test_500_maps_to_transient(monkeypatch):
    src = linear.create(dict(LINEAR_ENV))
    monkeypatch.setattr(linear.urllib.request, "urlopen", _http_error(500))
    with pytest.raises(RuntimeError, match="HTTP 500"):
        src._request("query {}", {})


def test_graphql_errors_at_200_unauthorized_maps_to_auth(monkeypatch):
    body = json.dumps({"errors": [
        {"message": "Request unauthorized",
         "extensions": {"code": "UNAUTHORIZED"}},
    ]}).encode()
    monkeypatch.setattr(linear.urllib.request, "urlopen",
                        lambda req, *a, **k: _FakeResponse(body))
    src = linear.create(dict(LINEAR_ENV))
    with pytest.raises(linear.LinearAuthError, match="LINEAR_API_KEY"):
        src._request("query {}", {})


def test_graphql_errors_at_200_other_are_transient(monkeypatch):
    body = json.dumps({"errors": [{"message": "Internal error"}]}).encode()
    monkeypatch.setattr(linear.urllib.request, "urlopen",
                        lambda req, *a, **k: _FakeResponse(body))
    src = linear.create(dict(LINEAR_ENV))
    with pytest.raises(RuntimeError, match="query failed"):
        src._request("query {}", {})


def test_non_json_response_is_transient(monkeypatch):
    monkeypatch.setattr(linear.urllib.request, "urlopen",
                        lambda req, *a, **k: _FakeResponse(b"<html>oops</html>"))
    src = linear.create(dict(LINEAR_ENV))
    with pytest.raises(RuntimeError, match="not JSON"):
        src._request("query {}", {})


def test_malformed_connection_is_transient():
    src = _ScriptedLinear([{"nodes": "not-a-list"}])
    src.sync()  # must not raise here
    assert len(src._errors) == 1


def test_transient_page_error_keeps_partial_result_and_blocks_prune():
    src = _ScriptedLinear([
        _connection([_issue(identifier="ENG-1")],
                    has_next=True, end_cursor="cur1"),
        RuntimeError("Linear GraphQL: HTTP 503"),
    ])
    src.sync()  # must not raise here
    assert len(src._errors) == 1
    docs = []
    with pytest.raises(RuntimeError, match="failures"):
        for d in src.documents():
            docs.append(d)
    assert [d.id for d in docs] == ["ENG-1"]   # the partial walk is kept


def test_auth_error_fails_the_cycle():
    src = _ScriptedLinear([linear.LinearAuthError(
        "Linear GraphQL: HTTP 401 — check LINEAR_API_KEY")])
    with pytest.raises(linear.LinearAuthError, match="LINEAR_API_KEY"):
        src.sync()


# ================================================================= headers

def test_authorization_header_is_the_raw_key_without_bearer(monkeypatch):
    captured: dict = {}

    def fake_urlopen(req, *a, **k):
        captured.update(req.headers)
        return _FakeResponse(_EMPTY_PAGE)

    monkeypatch.setattr(linear.urllib.request, "urlopen", fake_urlopen)
    src = linear.create({**LINEAR_ENV, "LINEAR_API_KEY": "lin_api_secret"})
    src._request("query {}", {})
    # the personal API key is the WHOLE header value: no "Bearer " prefix
    assert captured["Authorization"] == "lin_api_secret"


def test_request_is_post_with_graphql_payload(monkeypatch):
    captured: dict = {}

    def fake_urlopen(req, *a, **k):
        captured["url"] = req.full_url
        captured["data"] = json.loads(req.data.decode())
        return _FakeResponse(_EMPTY_PAGE)

    monkeypatch.setattr(linear.urllib.request, "urlopen", fake_urlopen)
    src = linear.create(dict(LINEAR_ENV))
    src._request("query Issues { issues { nodes { id } } }", {"after": ""})
    assert captured["url"] == linear.DEFAULT_URL
    assert captured["data"] == {
        "query": "query Issues { issues { nodes { id } } }",
        "variables": {"after": ""},
    }