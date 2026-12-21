"""Bitbucket connector (rag.indexer.sources.bitbucket).

HTTP-level tests mock the transport the same way test_sources_ext mocks the
gitlab connector: a scripted subclass (no network) for parsing/pagination and
monkeypatched urlopen for the HTTP-error mapping and the request headers.
"""
import base64
import json
import urllib.error

import pytest

from rag.indexer.sources import bitbucket

# ---------------------------------------------------------------- helpers

def _http_error(code: int):
    """A urlopen stub raising HTTPError(code) — for error-mapping tests."""
    def boom(req, *a, **k):
        raise urllib.error.HTTPError(
            getattr(req, "full_url", ""), code, "err", {}, None
        )
    return boom


def _repo(slug: str = "api", branch: str = "main", ws: str = "ws") -> dict:
    return {"name": slug, "full_name": f"{ws}/{slug}",
            "mainbranch": {"name": branch}}


def _file(path: str) -> dict:
    return {"type": "commit_file", "path": path}


def _dir(path: str) -> dict:
    return {"type": "commit_directory", "path": path}


def _page(values: list) -> tuple[str, dict]:
    """A paginated listing reply (body, headers)."""
    return json.dumps({"values": values, "page": 1, "pagelen": 100}), {}


def _pr(pid: int = 5, title: str = "Feature", state: str = "OPEN",
       description: str = "the body", author: str = "alice",
       source: str = "feature", target: str = "main",
       html_link: str = "") -> dict:
    pr = {
        "id": pid,
        "title": title,
        "state": state,
        "description": description,
        "author": {"display_name": author},
        "source": {"branch": {"name": source}},
        "destination": {"branch": {"name": target}},
        "updated_on": "2026-12-01T00:00:00+00:00",
        "links": {},
    }
    if html_link:
        pr["links"]["html"] = {"href": html_link}
    return pr


def _comment(text: str, user: str = "bob", created: str = "2026-12-02",
             deleted: bool = False) -> dict:
    c = {"content": {"raw": text, "markup": "markdown"},
         "user": {"display_name": user},
         "created_on": created}
    if deleted:
        c["deleted"] = True
    return c


class _ScriptedBitbucket(bitbucket.BitbucketSource):
    """BitbucketSource with a scripted _request: (body, headers) per call."""

    def __init__(self, responses, workspaces=(("ws", ""),)):
        super().__init__("https://api.bitbucket.org", "t", "", list(workspaces))
        self._responses = list(responses)
        self.calls: list[tuple[str, dict | None]] = []

    def _request(self, path, params=None):
        self.calls.append((path, params))
        if not self._responses:
            raise AssertionError(f"unexpected request: {path}")
        item = self._responses.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


# workspace entry with one repo, empty tree, empty PR states — the tail
# every full-workspace flow ends with
_EMPTY_PR_TAIL = [_page([]), _page([]), _page([])]


# =================================================================== gate

BITBUCKET_ENV = {"BITBUCKET_TOKEN": "t", "BITBUCKET_WORKSPACES": "ws"}


def test_gate_requires_token():
    assert bitbucket.create({"BITBUCKET_WORKSPACES": "ws"}) is None
    assert bitbucket.create({}) is None


def test_gate_requires_workspaces():
    assert bitbucket.create({"BITBUCKET_TOKEN": "t"}) is None
    assert bitbucket.create({**BITBUCKET_ENV, "BITBUCKET_WORKSPACES": " , "}) is None


def test_gate_parses_entries_dedups_and_drops_invalid():
    src = bitbucket.create({
        "BITBUCKET_TOKEN": "t",
        "BITBUCKET_WORKSPACES": "ws1, ws2/api ,ws1, bad/a/b/c",
    })
    assert src is not None
    assert src.workspaces == [("ws1", ""), ("ws2", "api")]
    assert src.token == "t"
    assert src.base == bitbucket.DEFAULT_URL
    assert src.name == "bitbucket"
    assert src.slug == "api.bitbucket.org"


def test_gate_url_and_username():
    src = bitbucket.create({
        **BITBUCKET_ENV,
        "BITBUCKET_URL": "https://bitbucket.example.com",
        "BITBUCKET_USERNAME": "alice",
    })
    assert src is not None
    assert src.base == "https://bitbucket.example.com"
    assert src.slug == "bitbucket.example.com"
    assert src.username == "alice"


def test_registered_in_registry():
    from rag.indexer.sources import create_source, source_names
    assert "bitbucket" in source_names()
    assert create_source("bitbucket", {}) is None


# =================================================================== files

def test_tree_walk_pagination_and_extension_filter(monkeypatch):
    monkeypatch.setattr(bitbucket, "PAGE_SIZE", 2)
    src = _ScriptedBitbucket([
        _page([_repo()]),                                   # repo listing
        _page([_file("a.py"), _dir("docs")]),               # root page 1 (full)
        _page([_file("img.png")]),                          # root page 2 (short)
        _page([_file("docs/b.md")]),                        # docs/ listing
        ("print('a')", {}),                                 # raw a.py
        ("# b", {}),                                        # raw docs/b.md
        *_EMPTY_PR_TAIL,
    ])
    src.sync()
    ids = {d.id for d in src.documents()}
    assert ids == {"ws/api/src/a.py", "ws/api/src/docs/b.md"}  # img.png filtered
    assert all(d.kind == "code" for d in src.documents())


def test_file_doc_fields():
    src = _ScriptedBitbucket([
        _page([_repo(branch="develop")]),
        _page([_file("pkg/app.py")]),
        ("print('hi')", {}),
        *_EMPTY_PR_TAIL,
    ])
    src.sync()
    (doc,) = list(src.documents())
    assert doc.id == "ws/api/src/pkg/app.py"
    assert doc.title == "pkg/app.py"
    assert doc.url == "https://bitbucket.org/ws/api/src/develop/pkg/app.py"
    assert doc.text == "print('hi')"
    assert doc.space == "ws"
    assert doc.kind == "code"
    assert doc.meta["repo"] == "ws/api"
    assert doc.meta["branch"] == "develop"
    assert doc.meta["path"] == "pkg/app.py"


def test_max_files_per_repo_cap(monkeypatch):
    monkeypatch.setattr(bitbucket, "MAX_FILES_PER_REPO", 2)
    src = _ScriptedBitbucket([
        _page([_repo()]),
        _page([_file(f"f{i}.py") for i in range(5)]),  # one page, cap 2
        ("f0", {}),
        ("f1", {}),
        *_EMPTY_PR_TAIL,
    ])
    src.sync()
    tree_calls = [c for c in src.calls
                  if "/src/" in c[0] and c[1] is not None]  # listings, not raws
    assert len(tree_calls) == 1  # cap hit inside the first listing
    assert len(list(src.documents())) == 2


def test_max_dir_listings_cap(monkeypatch):
    monkeypatch.setattr(bitbucket, "MAX_DIR_LISTINGS", 1)
    src = _ScriptedBitbucket([
        _page([_repo()]),
        _page([_dir("docs")]),   # root listing only; docs/ never listed
        *_EMPTY_PR_TAIL,
    ])
    src.sync()
    assert list(src.documents()) == []
    assert src._errors == []  # the cap is a bounded walk, not a failure


# ============================================================ pull requests

def test_pr_doc_fields_and_comments():
    src = _ScriptedBitbucket([
        _page([_repo()]),
        _page([]),  # empty tree
        _page([_pr(html_link="https://bitbucket.org/ws/api/pull-requests/5")]),
        _page([]),  # merged
        _page([]),  # declined
        _page([_comment("nice"), _comment("gone", deleted=True)]),
    ])
    src.sync()
    (doc,) = list(src.documents())
    assert doc.id == "ws/api/pullrequests/5"
    assert doc.title == "#5 Feature"
    assert doc.url == "https://bitbucket.org/ws/api/pull-requests/5"
    assert doc.space == "ws"
    assert doc.kind == "pull_request"
    assert doc.meta["repo"] == "ws/api"
    assert doc.meta["state"] == "OPEN"
    assert doc.meta["author"] == "alice"
    assert doc.meta["source"] == "feature"
    assert doc.meta["destination"] == "main"
    assert doc.meta["comments"] == 1
    text = doc.text
    assert text.startswith("#5 Feature")
    assert "State: OPEN" in text
    assert "Author: alice" in text
    assert "feature -> main" in text
    assert "the body" in text
    assert "## Comments (1)" in text
    assert "bob" in text and "nice" in text
    assert "gone" not in text  # the deleted comment is dropped
    # all three states were walked
    state_calls = [c for c in src.calls if c[0].endswith("/pullrequests")]
    assert [c[1]["state"] for c in state_calls] == ["open", "merged", "declined"]


def test_pr_description_falls_back_to_rendered():
    pr = _pr(description="")
    del pr["description"]
    pr["rendered"] = {"description": {"raw": "rendered body", "markup": "markdown"}}
    src = _ScriptedBitbucket([
        _page([_repo()]),
        _page([]),
        _page([pr]),
        _page([]),
        _page([]),
        _page([]),  # no comments
    ])
    src.sync()
    (doc,) = list(src.documents())
    assert "rendered body" in doc.text


def test_pr_cap_across_states(monkeypatch):
    monkeypatch.setattr(bitbucket, "MAX_PRS_PER_REPO", 2)
    src = _ScriptedBitbucket([
        _page([_repo()]),
        _page([]),
        _page([_pr(1), _pr(2), _pr(3)]),  # cap hit inside the open state
        _page([]),  # comments #1
        _page([]),  # comments #2
    ])
    src.sync()
    prs = [d for d in src.documents() if d.kind == "pull_request"]
    assert len(prs) == 2  # the cap stops the state walk (no merged/declined)


def test_pr_comments_failure_keeps_pr():
    src = _ScriptedBitbucket([
        _page([_repo()]),
        _page([]),
        _page([_pr()]),
        _page([]),
        _page([]),
        RuntimeError("Bitbucket comments: HTTP 500"),
    ])
    src.sync()
    # the error is reported at the end of documents() (prune blocked), but
    # the PR itself survives: collect it despite the trailing raise
    docs = []
    with pytest.raises(RuntimeError, match="failures"):
        for d in src.documents():
            docs.append(d)
    (doc,) = docs
    assert doc.meta["comments"] == 0
    assert "## Comments" not in doc.text
    assert len(src._errors) == 1


# =================================================================== errors

def test_401_maps_to_auth_error(monkeypatch):
    src = bitbucket.create(dict(BITBUCKET_ENV))
    monkeypatch.setattr(bitbucket.urllib.request, "urlopen", _http_error(401))
    with pytest.raises(bitbucket.BitbucketAuthError, match="BITBUCKET_TOKEN"):
        src._request("/2.0/repositories/ws")


def test_403_maps_to_auth_error(monkeypatch):
    src = bitbucket.create(dict(BITBUCKET_ENV))
    monkeypatch.setattr(bitbucket.urllib.request, "urlopen", _http_error(403))
    with pytest.raises(bitbucket.BitbucketAuthError, match="BITBUCKET_TOKEN"):
        src._request("/2.0/repositories/ws")


def test_404_maps_to_not_found(monkeypatch):
    src = bitbucket.create(dict(BITBUCKET_ENV))
    monkeypatch.setattr(bitbucket.urllib.request, "urlopen", _http_error(404))
    with pytest.raises(bitbucket.BitbucketNotFound):
        src._request("/2.0/repositories/ws")


def test_500_maps_to_transient(monkeypatch):
    src = bitbucket.create(dict(BITBUCKET_ENV))
    monkeypatch.setattr(bitbucket.urllib.request, "urlopen", _http_error(500))
    with pytest.raises(RuntimeError, match="HTTP 500"):
        src._request("/2.0/repositories/ws")


def test_workspace_404_is_skipped():
    src = _ScriptedBitbucket([bitbucket.BitbucketNotFound(
        "Bitbucket /2.0/repositories/gone: HTTP 404")])
    src.sync()  # must not raise
    assert list(src.documents()) == []
    assert src._errors == []  # deterministic, not transient


def test_repo_404_is_skipped():
    src = _ScriptedBitbucket(
        [bitbucket.BitbucketNotFound("Bitbucket /2.0/repositories/ws/gone: HTTP 404")],
        workspaces=(("ws", "gone"),),
    )
    src.sync()  # must not raise
    assert list(src.documents()) == []
    assert src._errors == []


def test_transient_repo_error_blocks_prune():
    src = _ScriptedBitbucket([
        RuntimeError("Bitbucket /2.0/repositories/ws: HTTP 500"),
    ])
    src.sync()  # must not raise here
    assert len(src._errors) == 1
    with pytest.raises(RuntimeError, match="failures"):
        list(src.documents())


def test_auth_error_fails_the_cycle():
    src = _ScriptedBitbucket([bitbucket.BitbucketAuthError(
        "Bitbucket /2.0/repositories/ws: HTTP 401 — check BITBUCKET_TOKEN")])
    with pytest.raises(bitbucket.BitbucketAuthError, match="BITBUCKET_TOKEN"):
        src.sync()


def test_per_repo_isolation_inside_workspace():
    src = _ScriptedBitbucket([
        _page([_repo("bad"), _repo("good")]),
        RuntimeError("Bitbucket tree for ws/bad: HTTP 500"),  # bad repo fails
        _page([_file("x.py")]),                               # good repo tree
        ("content", {}),                                      # raw x.py
        *_EMPTY_PR_TAIL,                                      # good repo PRs
    ])
    src.sync()
    assert len(src._errors) == 1
    docs = []
    with pytest.raises(RuntimeError, match="failures"):
        for d in src.documents():
            docs.append(d)
    ids = {d.id for d in docs if d.kind == "code"}
    assert ids == {"ws/good/src/x.py"}


def test_file_404_is_skipped():
    src = _ScriptedBitbucket([
        _page([_repo()]),
        _page([_file("a.py")]),
        bitbucket.BitbucketNotFound("Bitbucket src: HTTP 404"),
        *_EMPTY_PR_TAIL,
    ])
    src.sync()
    assert list(src.documents()) == []
    assert src._errors == []


def test_file_transient_error_is_collected():
    src = _ScriptedBitbucket([
        _page([_repo()]),
        _page([_file("a.py")]),
        RuntimeError("Bitbucket src: HTTP 503"),
        *_EMPTY_PR_TAIL,
    ])
    src.sync()
    assert len(src._errors) == 1
    with pytest.raises(RuntimeError, match="failures"):
        list(src.documents())


# ================================================================== headers

class _FakeResponse:
    headers: dict = {}

    def __init__(self, body: bytes = b"{}"):
        self._body = body

    def read(self) -> bytes:
        return self._body

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def test_authorization_header_bearer_without_username(monkeypatch):
    captured: dict = {}

    def fake_urlopen(req, *a, **k):
        captured.update(req.headers)
        return _FakeResponse()

    monkeypatch.setattr(bitbucket.urllib.request, "urlopen", fake_urlopen)
    src = bitbucket.create({**BITBUCKET_ENV, "BITBUCKET_TOKEN": "secret-token"})
    src._request("/2.0/repositories/ws")
    assert captured["Authorization"] == "Bearer secret-token"


def test_authorization_header_basic_with_username(monkeypatch):
    captured: dict = {}

    def fake_urlopen(req, *a, **k):
        captured.update(req.headers)
        return _FakeResponse()

    monkeypatch.setattr(bitbucket.urllib.request, "urlopen", fake_urlopen)
    src = bitbucket.create({**BITBUCKET_ENV, "BITBUCKET_TOKEN": "secret-token",
                            "BITBUCKET_USERNAME": "alice"})
    src._request("/2.0/repositories/ws")
    expected = "Basic " + base64.b64encode(b"alice:secret-token").decode()
    assert captured["Authorization"] == expected