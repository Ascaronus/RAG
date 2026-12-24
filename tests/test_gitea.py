"""Gitea connector (rag.indexer.sources.gitea).

HTTP-level tests mock the transport the same way test_github mocks the
github connector: a scripted subclass (no network) for parsing/pagination and
monkeypatched urlopen for the HTTP-error mapping and the request headers.
"""
import urllib.error

import pytest

from rag.indexer.sources import gitea

# ---------------------------------------------------------------- helpers

def _http_error(code: int):
    """A urlopen stub raising HTTPError(code) — for error-mapping tests."""
    def boom(req, *a, **k):
        raise urllib.error.HTTPError(
            getattr(req, "full_url", ""), code, "err", {}, None
        )
    return boom


def _repo(owner: str = "acme", name: str = "backend") -> dict:
    return {"id": 1, "name": name, "full_name": f"{owner}/{name}",
            "owner": {"login": owner}}


def _issue(number: int = 12, title: str = "Login fails", state: str = "open",
           body: str = "steps here", user: str = "alice",
           updated: str = "2026-12-01T00:00:00Z", is_pr: bool = False) -> dict:
    item = {
        "number": number,
        "title": title,
        "state": state,
        "body": body,
        "user": {"login": user},
        "updated_at": updated,
    }
    if is_pr:
        item["pull_request"] = {
            "url": "https://git.example.com/acme/backend/pulls/12"}
    return item


def _comment(body: str = "looks fine", user: str = "bob",
             created: str = "2026-12-02T00:00:00Z") -> dict:
    return {"body": body, "created_at": created, "user": {"login": user}}


class _ScriptedGitea(gitea.GiteaSource):
    """GiteaSource with a scripted _get_json: one reply per call, in order.

    An exhausted script answers [] (the calls stay recorded for assertions);
    an Exception in the queue is raised instead of returned.
    """

    def __init__(self, responses, repos=("acme/backend",),
                 url: str = "https://git.example.com"):
        super().__init__(url, "gitea_token_secret", list(repos))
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

GITEA_ENV = {"GITEA_URL": "https://git.example.com",
             "GITEA_TOKEN": "gitea_token_secret"}


def test_gate_requires_url_and_token():
    assert gitea.create({}) is None
    assert gitea.create({"GITEA_TOKEN": "t"}) is None
    assert gitea.create({"GITEA_URL": "https://git.example.com"}) is None
    assert gitea.create({"GITEA_URL": "   ", "GITEA_TOKEN": "t"}) is None


def test_gate_attributes_and_slug():
    src = gitea.create(dict(GITEA_ENV))
    assert src is not None
    assert src.name == "gitea"
    assert src.kind == "issue"
    assert src.slug == "git.example.com"
    assert src.base == "https://git.example.com"
    assert src.repos == []   # empty GITEA_REPOS: walk every visible repo
    # the trailing slash is stripped from the base URL
    src = gitea.create({**GITEA_ENV, "GITEA_URL": "https://git.example.com/"})
    assert src is not None
    assert src.base == "https://git.example.com"


def test_gate_repos_parsed_deduped_invalid_skipped():
    src = gitea.create({**GITEA_ENV, "GITEA_REPOS": "o/r, o2/r2 ,o/r, bad"})
    assert src is not None
    assert src.repos == ["o/r", "o2/r2"]


def test_gate_repos_without_valid_entry_is_not_created():
    # a non-empty list on a typo must not silently widen to every repo
    assert gitea.create({**GITEA_ENV, "GITEA_REPOS": "bad, worse"}) is None


def test_registered_in_registry():
    from rag.indexer.sources import create_source, source_names
    assert "gitea" in source_names()
    assert create_source("gitea", {}) is None


# =================================================================== docs

def test_issue_doc_fields():
    src = _ScriptedGitea([
        [_issue(12, title="Login fails", body="steps here")],  # issues page
        [_comment()],                                          # comments #12
    ])
    src.sync()
    (doc,) = list(src.documents())
    assert doc.id == "acme/backend#12"
    assert doc.title == "Login fails"
    assert doc.url == "https://git.example.com/acme/backend/issues/12"
    assert doc.space == "acme/backend"
    assert doc.kind == "issue"
    assert doc.meta == {"state": "open", "author": "alice", "comments": 1,
                        "updated_at": "2026-12-01T00:00:00Z",
                        "pull_request": False}
    text = doc.text
    assert text.startswith("acme/backend#12 — Login fails")
    assert "State: open" in text
    assert "Author: alice" in text
    assert "Updated: 2026-12-01T00:00:00Z" in text
    assert "steps here" in text
    assert "## Comments (1)" in text
    assert "--- bob @ 2026-12-02T00:00:00Z ---" in text
    assert "looks fine" in text


def test_pr_separated_from_issues():
    # the issues endpoint returns both: the pull_request field decides
    src = _ScriptedGitea([
        [_issue(8, title="Plain"), _issue(9, title="Feature", is_pr=True)],
        [], [],   # comments of #8 and #9
    ])
    src.sync()
    docs = {d.id: d for d in src.documents()}
    assert docs["acme/backend#8"].kind == "issue"
    assert docs["acme/backend#8"].meta["pull_request"] is False
    assert docs["acme/backend#8"].url.endswith("/acme/backend/issues/8")
    assert docs["acme/backend#9"].kind == "pull_request"
    assert docs["acme/backend#9"].meta["pull_request"] is True
    assert docs["acme/backend#9"].url.endswith("/acme/backend/pulls/9")


def test_empty_comments_body_skipped():
    src = _ScriptedGitea([
        [_issue(1)],
        [_comment(body=""), _comment(body="ok")],
    ])
    src.sync()
    (doc,) = list(src.documents())
    assert doc.meta["comments"] == 1
    assert doc.text.count("--- ") == 1


def test_item_without_number_is_skipped():
    item = _issue(1)
    item["number"] = None
    src = _ScriptedGitea([[item, _issue(2)], [], []])
    src.sync()
    assert [d.id for d in src.documents()] == ["acme/backend#2"]


def test_doc_text_truncated(monkeypatch):
    monkeypatch.setattr(gitea, "MAX_DOC_CHARS", 50)
    src = _ScriptedGitea([[_issue(1, body="x" * 500)], []])
    src.sync()
    (doc,) = list(src.documents())
    assert len(doc.text) <= 50


# ============================================================== pagination

def test_issues_pagination_params_and_short_page():
    src = _ScriptedGitea([
        [_issue(1), _issue(2)],   # short page: no second request
        [], [],                   # comments of #1 and #2
    ])
    src.sync()
    list_calls = [c for c in src.calls if c[0].endswith("/issues")]
    assert len(list_calls) == 1
    assert list_calls[0][1] == {"state": "all", "limit": gitea.PAGE_SIZE,
                                "page": 1}


def test_issues_pagination_second_page_when_full(monkeypatch):
    monkeypatch.setattr(gitea, "PAGE_SIZE", 2)
    src = _ScriptedGitea([
        [_issue(1), _issue(2)],   # full first page -> second request
        [_issue(3)],
        [], [], [],
    ])
    src.sync()
    list_calls = [c for c in src.calls if c[0].endswith("/issues")]
    assert len(list_calls) == 2
    assert list_calls[1][1]["page"] == 2
    assert [d.id for d in src.documents()] == [
        "acme/backend#1", "acme/backend#2", "acme/backend#3"]


def test_issue_cap_per_repo(monkeypatch):
    monkeypatch.setattr(gitea, "MAX_ISSUES_PER_REPO", 2)
    src = _ScriptedGitea([
        [_issue(1), _issue(2), _issue(3)],
        [], [],
    ])
    src.sync()
    assert [d.id for d in src.documents()] == [
        "acme/backend#1", "acme/backend#2"]


def test_repo_search_discovers_repos():
    src = _ScriptedGitea(
        [
            [_repo("o1", "r1"), _repo("o2", "r2")],  # /repos/search page 1
            [], [],                                   # o1/r1 + o2/r2 issues
        ],
        repos=(),
    )
    src.sync()
    assert [c[0] for c in src.calls if "/repos/search" in c[0]] == ["/repos/search"]
    assert [c[0] for c in src.calls if c[0].endswith("/issues")] == [
        "/repos/o1/r1/issues", "/repos/o2/r2/issues"]


def test_repo_search_wrapper_shape_and_cap(monkeypatch):
    # the {"data": [...]} wrapper is accepted; MAX_REPOS truncates the walk
    monkeypatch.setattr(gitea, "MAX_REPOS", 1)
    src = _ScriptedGitea(
        [
            {"data": [_repo("o1", "r1"), _repo("o2", "r2")]},
            [],                                       # o1/r1 issues only
        ],
        repos=(),
    )
    src.sync()
    assert [c[0] for c in src.calls if c[0].endswith("/issues")] == [
        "/repos/o1/r1/issues"]


# ================================================================== errors

def test_explicit_repo_404_is_skipped_and_cycle_continues():
    src = _ScriptedGitea(
        [
            gitea.GiteaNotFound("Gitea /repos/o/gone/issues: HTTP 404"),
            [],   # kept repo issues page
            [],   # kept repo comments (none)
        ],
        repos=("o/gone", "o/kept"),
    )
    src.sync()  # must not raise
    assert src._errors == []   # a missing repo is deterministic, not transient
    assert [c[0] for c in src.calls if "/repos/o/kept" in c[0]]


def test_401_and_403_map_to_auth_error_without_token(monkeypatch):
    src = gitea.create(dict(GITEA_ENV))
    for code in (401, 403):
        monkeypatch.setattr(gitea.urllib.request, "urlopen", _http_error(code))
        with pytest.raises(gitea.GiteaAuthError,
                           match="GITEA_TOKEN") as exc:
            src._request("/repos/acme/backend/issues")
        assert "gitea_token_secret" not in str(exc.value)


def test_500_maps_to_transient_and_404_to_not_found(monkeypatch):
    src = gitea.create(dict(GITEA_ENV))
    monkeypatch.setattr(gitea.urllib.request, "urlopen", _http_error(500))
    with pytest.raises(RuntimeError, match="HTTP 500"):
        src._request("/repos/acme/backend/issues")
    monkeypatch.setattr(gitea.urllib.request, "urlopen", _http_error(404))
    with pytest.raises(gitea.GiteaNotFound):
        src._request("/repos/acme/backend/issues")


def test_non_json_response_is_transient(monkeypatch):
    monkeypatch.setattr(gitea.urllib.request, "urlopen",
                        lambda req, *a, **k: _FakeResponse(b"<html>oops</html>"))
    src = gitea.create(dict(GITEA_ENV))
    with pytest.raises(RuntimeError, match="not JSON"):
        src._get_json("/repos/acme/backend/issues")


def test_transient_comment_error_blocks_prune_keeps_card():
    src = _ScriptedGitea([
        [_issue(1)],
        RuntimeError("Gitea comments: HTTP 503"),
    ])
    src.sync()  # must not raise here
    assert len(src._errors) == 1
    docs = []
    with pytest.raises(RuntimeError, match="failures"):
        for d in src.documents():
            docs.append(d)
    assert [d.id for d in docs] == ["acme/backend#1"]   # the card survives


def test_auth_error_fails_the_cycle():
    src = _ScriptedGitea([gitea.GiteaAuthError(
        "Gitea: HTTP 401 — access denied, check GITEA_TOKEN")])
    with pytest.raises(gitea.GiteaAuthError, match="GITEA_TOKEN"):
        src.sync()


# ============================================================== headers

class _FakeResponse:
    def __init__(self, body: bytes = b"[]"):
        self._body = body

    def read(self) -> bytes:
        return self._body

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def test_authorization_header_is_gitea_token_form(monkeypatch):
    captured: dict = {}

    def fake_urlopen(req, *a, **k):
        captured.update(req.headers)
        return _FakeResponse()

    monkeypatch.setattr(gitea.urllib.request, "urlopen", fake_urlopen)
    src = gitea.create({**GITEA_ENV, "GITEA_TOKEN": "gitea_secret_token"})
    src._request("/repos/acme/backend/issues")
    # the canonical Gitea form: "token <TOKEN>", not Bearer
    assert captured["Authorization"] == "token gitea_secret_token"
    assert captured.get("User-agent")   # honest UA from base.py
