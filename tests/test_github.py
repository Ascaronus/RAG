"""GitHub connector (rag.indexer.sources.github).

HTTP-level tests mock the transport the same way test_sources_ext mocks the
gitlab connector: a scripted subclass (no network) for parsing/pagination and
monkeypatched urlopen for the HTTP-error mapping and the request headers.
"""
import json
import urllib.error

import pytest

from rag.indexer.sources import github

# ---------------------------------------------------------------- helpers

def _http_error(code: int, headers: dict | None = None):
    """A urlopen stub raising HTTPError(code) — for error-mapping tests."""
    def boom(req, *a, **k):
        raise urllib.error.HTTPError(
            getattr(req, "full_url", ""), code, "err", headers or {}, None
        )
    return boom


def _issue(number: int = 1, title: str = "Bug", state: str = "open",
           body: str = "something broke", labels=None, user: str = "alice",
           updated: str = "2026-12-01T00:00:00Z", is_pr: bool = False) -> dict:
    item = {
        "number": number,
        "title": title,
        "state": state,
        "body": body,
        "labels": [{"name": name} for name in labels or []],
        "user": {"login": user},
        "updated_at": updated,
        "html_url": f"https://github.com/o/r/issues/{number}",
    }
    if is_pr:
        item["pull_request"] = {"url": f"https://api.github.com/repos/o/r/pulls/{number}"}
    return item


def _pull(number: int = 2, base: str = "main", head: str = "feature") -> dict:
    item = _issue(number=number, title="Feature PR")
    item["base"] = {"ref": base}
    item["head"] = {"ref": head}
    return item


class _ScriptedGitHub(github.GitHubSource):
    """GitHubSource with a scripted _get_json: one reply per call, in order.

    An exhausted script answers [] (the calls stay recorded for assertions);
    an Exception in the queue is raised instead of returned.
    """

    def __init__(self, responses, repos=("o/r",), token: str = "t"):
        super().__init__("https://api.github.com", token, list(repos))
        self._responses = list(responses)
        self.calls: list[tuple[str, dict | None]] = []

    def _get_json(self, path, params=None):
        self.calls.append((path, params))
        if self._responses:
            item = self._responses.pop(0)
            if isinstance(item, Exception):
                raise item
            return item
        return []


# =================================================================== gate

GITHUB_ENV = {"GITHUB_REPOS": "o/r", "GITHUB_TOKEN": "t"}


def test_gate_requires_repos():
    assert github.create({}) is None
    assert github.create({"GITHUB_TOKEN": "t"}) is None
    assert github.create({"GITHUB_REPOS": " , "}) is None


def test_gate_normalizes_entries_and_dedups():
    src = github.create({
        "GITHUB_REPOS": "o/r, https://github.com/o2/r2 ,o/r, bad/entry/extra",
        "GITHUB_TOKEN": "t",
    })
    assert src is not None
    assert src.repos == ["o/r", "o2/r2"]  # URL normalized, dup and bad dropped
    assert src.token == "t"
    assert src.base == github.DEFAULT_URL
    assert src.name == "github"
    assert src.slug == "api.github.com"


def test_gate_github_url_and_optional_token():
    src = github.create({
        "GITHUB_REPOS": "o/r",
        "GITHUB_URL": "https://ghe.example.com/api/v3",
    })
    assert src is not None
    assert src.base == "https://ghe.example.com/api/v3"
    assert src.slug == "ghe.example.com"
    assert src.token == ""  # the token is optional: public repos work without it


def test_registered_in_registry():
    from rag.indexer.sources import create_source, source_names
    assert "github" in source_names()
    assert create_source("github", {}) is None


# ================================================================ issues

def test_issues_skip_pr_items_and_index_cards():
    src = _ScriptedGitHub([
        [_issue(1), _issue(2, is_pr=True), _issue(3)],  # issues page (PR filtered)
        [],                                              # comments #1
        [],                                              # comments #3
        [],                                              # pulls page (empty)
    ])
    src.sync()
    assert {d.id for d in src.documents()} == {"o/r/issues/1", "o/r/issues/3"}
    assert all(d.kind == "issue" for d in src.documents())


def test_issue_doc_fields():
    src = _ScriptedGitHub([
        [_issue(7, title="Crash", state="closed", body="trace", labels=["bug", "p1"])],
        [],   # comments
        [],   # pulls
    ])
    src.sync()
    (doc,) = list(src.documents())
    assert doc.id == "o/r/issues/7"
    assert doc.title == "#7 Crash"
    assert doc.url == "https://github.com/o/r/issues/7"
    assert doc.space == "o/r"
    assert doc.kind == "issue"
    assert doc.meta["repo"] == "o/r"
    assert doc.meta["number"] == 7
    assert doc.meta["state"] == "closed"
    assert doc.meta["labels"] == ["bug", "p1"]
    assert doc.meta["author"] == "alice"
    assert doc.meta["updated_at"] == "2026-12-01T00:00:00Z"
    assert doc.meta["comments"] == 0


def test_card_text_header_body_and_comments_oldest_first():
    comments_newest_first = [
        {"body": "newer note", "created_at": "2026-12-02T00:00:00Z",
         "user": {"login": "bob"}},
        {"body": "older note", "created_at": "2026-12-01T12:00:00Z",
         "user": {"login": "carl"}},
    ]
    src = _ScriptedGitHub([
        [_issue(1, body="the body")],
        comments_newest_first,
        [],  # pulls
    ])
    src.sync()
    (doc,) = list(src.documents())
    text = doc.text
    assert text.startswith("#1 Bug")
    assert "State: open" in text
    assert "Labels:" not in text  # no labels on this card
    assert "Author: alice" in text
    assert "the body" in text
    assert "## Comments (2)" in text
    # the API returns newest first; the rendered section is chronological
    assert text.index("older note") < text.index("newer note")
    assert doc.meta["comments"] == 2


def test_card_text_labels_and_truncation(monkeypatch):
    monkeypatch.setattr(github, "MAX_DOC_CHARS", 60)
    src = _ScriptedGitHub([
        [_issue(1, labels=["bug"])],
        [],  # comments
        [],  # pulls
    ])
    src.sync()
    (doc,) = list(src.documents())
    assert len(doc.text) <= 60
    assert "Labels: bug" in doc.text


def test_comment_text_truncated(monkeypatch):
    monkeypatch.setattr(github, "MAX_COMMENT_CHARS", 5)
    src = _ScriptedGitHub([
        [_issue(1)],
        [{"body": "x" * 100, "created_at": "d", "user": {"login": "bob"}}],
        [],  # pulls
    ])
    src.sync()
    (doc,) = list(src.documents())
    assert "x" * 5 in doc.text
    assert "x" * 6 not in doc.text


def test_pagination_stops_on_short_page_and_caps_items(monkeypatch):
    monkeypatch.setattr(github, "MAX_ITEMS_PER_REPO", 3)
    src = _ScriptedGitHub([
        [_issue(i) for i in range(1, 6)],  # one page of 5, cap 3
        [],  # pulls
    ])
    src.sync()
    list_calls = [c for c in src.calls if c[0].endswith("/issues")]
    assert len(list_calls) == 1  # short page: no second request
    assert len([d for d in src.documents() if d.id.startswith("o/r/issues/")]) == 3


def test_pagination_second_page_when_full(monkeypatch):
    # a full first page forces the second request; comments default to []
    src = _ScriptedGitHub([[_issue(i) for i in range(1, github.PER_PAGE + 1)]])
    src.sync()
    list_calls = [c for c in src.calls if c[0].endswith("/issues")]
    assert len(list_calls) == 2
    assert list_calls[1][1]["page"] == 2


def test_comments_request_params():
    src = _ScriptedGitHub([[_issue(1)], [], []])
    src.sync()
    comment_calls = [c for c in src.calls if "/comments" in c[0]]
    assert len(comment_calls) == 1
    params = comment_calls[0][1]
    assert params["per_page"] == github.MAX_COMMENTS_PER_DOC
    assert params["sort"] == "created"
    assert params["direction"] == "desc"


# ================================================================= pulls

def test_pull_doc_fields_and_branches():
    src = _ScriptedGitHub([
        [],          # issues page (empty)
        [_pull(9)],  # pulls page
        [],          # comments #9
    ])
    src.sync()
    (doc,) = list(src.documents())
    assert doc.id == "o/r/pulls/9"
    assert doc.kind == "pull_request"
    assert doc.meta["base"] == "main"
    assert doc.meta["head"] == "feature"
    assert "feature -> main" in doc.text


# ================================================================ errors

def test_repo_404_is_skipped_and_next_repo_processed():
    src = _ScriptedGitHub(
        [
            github.GitHubNotFound("GitHub /repos/o/gone/issues: HTTP 404"),
            [],  # repo2 issues page
            [],  # repo2 pulls page
        ],
        repos=("o/gone", "o/kept"),
    )
    src.sync()  # must not raise
    assert src._errors == []  # a missing repo is deterministic, not transient
    assert [c[0] for c in src.calls if "/repos/o/kept" in c[0]]


def test_auth_error_fails_the_cycle():
    src = _ScriptedGitHub([github.GitHubAuthError(
        "GitHub /repos/o/r/issues: HTTP 401 — check GITHUB_TOKEN")])
    with pytest.raises(github.GitHubAuthError, match="GITHUB_TOKEN"):
        src.sync()


def test_transient_repo_error_blocks_prune():
    src = _ScriptedGitHub(
        [
            RuntimeError("GitHub /repos/o/r/issues: HTTP 500"),
            [],  # repo2 issues page
            [],  # repo2 pulls page
        ],
        repos=("o/r", "o/kept"),
    )
    src.sync()  # one bad repo does not stop the others
    assert len(src._errors) == 1
    with pytest.raises(RuntimeError, match="card failures"):
        list(src.documents())


def test_comment_failure_keeps_the_card():
    src = _ScriptedGitHub([
        [_issue(1)],
        RuntimeError("GitHub comments: HTTP 500"),
        [],  # pulls
    ])
    src.sync()
    # the error is reported at the end of documents() (prune blocked), but the
    # card itself survives: collect it despite the trailing raise
    docs = []
    with pytest.raises(RuntimeError, match="card failures"):
        for d in src.documents():
            docs.append(d)
    (doc,) = docs
    assert doc.meta["comments"] == 0
    assert "## Comments" not in doc.text
    assert len(src._errors) == 1


def test_401_maps_to_auth_error(monkeypatch):
    src = github.create(dict(GITHUB_ENV))
    monkeypatch.setattr(github.urllib.request, "urlopen", _http_error(401))
    with pytest.raises(github.GitHubAuthError, match="GITHUB_TOKEN"):
        src._request("/repos/o/r/issues")


def test_404_maps_to_not_found(monkeypatch):
    src = github.create(dict(GITHUB_ENV))
    monkeypatch.setattr(github.urllib.request, "urlopen", _http_error(404))
    with pytest.raises(github.GitHubNotFound):
        src._request("/repos/o/r/issues")


def test_403_rate_limit_message(monkeypatch):
    src = github.create(dict(GITHUB_ENV))
    monkeypatch.setattr(
        github.urllib.request, "urlopen",
        _http_error(403, {"X-RateLimit-Remaining": "0"}),
    )
    with pytest.raises(RuntimeError, match="rate limit"):
        src._request("/repos/o/r/issues")


def test_500_maps_to_transient(monkeypatch):
    src = github.create(dict(GITHUB_ENV))
    monkeypatch.setattr(github.urllib.request, "urlopen", _http_error(500))
    with pytest.raises(RuntimeError, match="HTTP 500"):
        src._request("/repos/o/r/issues")


# ============================================================== headers

class _FakeResponse:
    headers: dict = {}

    def read(self) -> bytes:
        return b"[]"

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def test_authorization_header_only_with_token(monkeypatch):
    captured: dict = {}

    def fake_urlopen(req, *a, **k):
        captured.update(req.headers)
        return _FakeResponse()

    monkeypatch.setattr(github.urllib.request, "urlopen", fake_urlopen)
    src = github.create({"GITHUB_REPOS": "o/r", "GITHUB_TOKEN": "secret-token"})
    src._request("/repos/o/r/issues")
    assert captured["Authorization"] == "Bearer secret-token"
    assert captured["Accept"] == "application/vnd.github+json"

    captured.clear()
    src = github.create({"GITHUB_REPOS": "o/r"})
    src._request("/repos/o/r/issues")
    assert "Authorization" not in captured
