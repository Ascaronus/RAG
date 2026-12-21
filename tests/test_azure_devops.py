"""Azure DevOps connector (rag.indexer.sources.azure_devops).

HTTP-level tests mock the transport the same way test_sources_ext mocks the
gitlab connector: a scripted subclass (no network) for parsing/pagination and
monkeypatched urlopen for the HTTP-error mapping and the request headers.
"""
import base64
import json
import urllib.error

import pytest

from rag.indexer.sources import azure_devops

# ---------------------------------------------------------------- helpers

def _http_error(code: int):
    """A urlopen stub raising HTTPError(code) — for error-mapping tests."""
    def boom(req, *a, **k):
        raise urllib.error.HTTPError(
            getattr(req, "full_url", ""), code, "err", {}, None
        )
    return boom


def _wiql(ids: list[int]) -> dict:
    return {"workItems": [{"id": i, "url": f"https://dev.azure.com/x/_apis/wit/workItems/{i}"}
                          for i in ids]}


def _work_item(wi_id: int = 42, title: str = "Login fails", state: str = "New",
               wtype: str = "Bug", description: str = "steps here",
               assigned: str = "alice", changed: str = "2026-12-01T00:00:00Z") -> dict:
    return {
        "id": wi_id,
        "fields": {
            "System.Title": title,
            "System.State": state,
            "System.WorkItemType": wtype,
            "System.Description": description,
            "System.AssignedTo": assigned,
            "System.ChangedDate": changed,
        },
    }


def _repos(*names: str) -> dict:
    return {"count": len(names),
            "value": [{"id": f"r{i}", "name": name} for i, name in enumerate(names)]}


def _pr(pr_id: int = 7, title: str = "Feature PR", status: str = "active",
        source: str = "refs/heads/feature", target: str = "refs/heads/main",
        author: str = "bob", description: str = "the body") -> dict:
    return {
        "pullRequestId": pr_id,
        "title": title,
        "status": status,
        "sourceRefName": source,
        "targetRefName": target,
        "createdBy": {"displayName": author},
        "creationDate": "2026-12-01T00:00:00Z",
        "description": description,
    }


def _comment(content: str, author: str = "carl", date: str = "2026-12-02T00:00:00Z",
             comment_type: str = "text", deleted: bool = False) -> dict:
    c = {"author": {"displayName": author}, "content": content,
         "publishedDate": date, "commentType": comment_type}
    if deleted:
        c["isDeleted"] = True
    return c


def _threads(comments: list[dict]) -> dict:
    return {"count": 1, "value": [{"id": 1, "comments": comments}]}


class _ScriptedAzureDevOps(azure_devops.AzureDevOpsSource):
    """AzureDevOpsSource with a scripted _request: (body, headers) per call."""

    def __init__(self, responses, projects=("proj",), org="my-org"):
        super().__init__("https://dev.azure.com", "t", org, list(projects))
        self._responses = list(responses)
        self.calls: list[tuple[str, str, dict | None, dict | None]] = []

    def _request(self, method, path, params=None, payload=None):
        self.calls.append((method, path, params, payload))
        if not self._responses:
            raise AssertionError(f"unexpected request: {path}")
        item = self._responses.pop(0)
        if isinstance(item, Exception):
            raise item
        return json.dumps(item), {}


# project flow: WIQL + work items + repositories + per-repo PRs + threads

def test_gate_requires_every_variable():
    assert azure_devops.create({}) is None
    assert azure_devops.create({"AZURE_DEVOPS_ORG": "o",
                                "AZURE_DEVOPS_PROJECTS": "p"}) is None
    assert azure_devops.create({"AZURE_DEVOPS_TOKEN": "t",
                                "AZURE_DEVOPS_PROJECTS": "p"}) is None
    assert azure_devops.create({"AZURE_DEVOPS_TOKEN": "t",
                                "AZURE_DEVOPS_ORG": "o"}) is None
    assert azure_devops.create({"AZURE_DEVOPS_TOKEN": "t", "AZURE_DEVOPS_ORG": "o",
                                "AZURE_DEVOPS_PROJECTS": " , "}) is None


def test_gate_attributes():
    src = azure_devops.create({
        "AZURE_DEVOPS_TOKEN": "t",
        "AZURE_DEVOPS_ORG": "my-org",
        "AZURE_DEVOPS_PROJECTS": "web, api",
    })
    assert src is not None
    assert src.base == azure_devops.DEFAULT_URL
    assert src.org == "my-org"
    assert src.projects == ["web", "api"]
    assert src.name == "azure-devops"
    assert src.slug == "dev.azure.com"


def test_gate_url_override():
    src = azure_devops.create({
        "AZURE_DEVOPS_TOKEN": "t",
        "AZURE_DEVOPS_ORG": "o",
        "AZURE_DEVOPS_PROJECTS": "p",
        "AZURE_DEVOPS_URL": "https://devops.example.com",
    })
    assert src is not None
    assert src.base == "https://devops.example.com"
    assert src.slug == "devops.example.com"


def test_registered_in_registry():
    from rag.indexer.sources import create_source, source_names
    assert "azure-devops" in source_names()
    assert create_source("azure-devops", {}) is None


# ============================================================== work items

def test_work_item_doc_fields():
    src = _ScriptedAzureDevOps([
        _wiql([42]),
        [_work_item()],
        _repos(),  # no repositories
    ])
    src.sync()
    (doc,) = list(src.documents())
    assert doc.id == "my-org/proj/workitems/42"
    assert doc.title == "Login fails"
    assert doc.url == "https://dev.azure.com/my-org/proj/_workitems/edit/42"
    assert doc.space == "proj"
    assert doc.kind == "issue"
    assert "State: New" in doc.text
    assert "Type: Bug" in doc.text
    assert "Assigned: alice" in doc.text
    assert "steps here" in doc.text
    assert doc.meta["work_item_type"] == "Bug"
    assert doc.meta["state"] == "New"


def test_wiql_request_shape():
    src = _ScriptedAzureDevOps([_wiql([]), [], _repos()])
    src.sync()
    method, path, params, payload = src.calls[0]
    assert method == "POST"
    assert path == "/my-org/proj/_apis/wit/wiql"
    assert params == {"$top": azure_devops.MAX_WORK_ITEMS,
                      "api-version": azure_devops.API_VERSION}
    assert payload == {"query": azure_devops.WIQL_QUERY}


def test_wiql_batching_of_ids():
    ids = list(range(1, 251))  # 250 ids -> two batches of WIQL_BATCH
    src = _ScriptedAzureDevOps([
        _wiql(ids),
        [_work_item(1)],   # first batch reply
        [_work_item(250)],  # second batch reply
        _repos(),
    ])
    src.sync()
    wi_calls = [c for c in src.calls if c[1].endswith("/wit/workitems")]
    assert len(wi_calls) == 2
    first_ids = wi_calls[0][2]["ids"].split(",")
    second_ids = wi_calls[1][2]["ids"].split(",")
    assert len(first_ids) == azure_devops.WIQL_BATCH
    assert len(second_ids) == 250 - azure_devops.WIQL_BATCH
    assert wi_calls[0][2]["$expand"] == "fields"


def test_work_item_cap(monkeypatch):
    monkeypatch.setattr(azure_devops, "MAX_WORK_ITEMS", 3)
    src = _ScriptedAzureDevOps([
        _wiql([1, 2, 3, 4, 5]),  # $top caps server-side; the client cap too
        [_work_item(i) for i in (1, 2, 3)],
        _repos(),
    ])
    src.sync()
    wi_calls = [c for c in src.calls if c[1].endswith("/wit/workitems")]
    assert len(wi_calls) == 1
    assert wi_calls[0][2]["ids"] == "1,2,3"
    assert len(list(src.documents())) == 3


def test_html_description_is_stripped():
    src = _ScriptedAzureDevOps([
        _wiql([1]),
        [_work_item(description="<p>Hello <b>world</b></p>"
                                "<script>var x = 1;</script>")],
        _repos(),
    ])
    src.sync()
    (doc,) = list(src.documents())
    assert "Hello world" in doc.text
    assert "var x" not in doc.text


def test_work_item_without_fields_gets_id_title():
    src = _ScriptedAzureDevOps([
        _wiql([9]),
        [{"id": 9}],
        _repos(),
    ])
    src.sync()
    (doc,) = list(src.documents())
    assert doc.id == "my-org/proj/workitems/9"
    assert doc.title == "#9"


# ============================================================ pull requests

def test_pull_request_doc_fields_and_comments():
    src = _ScriptedAzureDevOps([
        _wiql([]),                       # no work items
        _repos("web"),
        {"count": 1, "value": [_pr()]},
        _threads([
            _comment("looks good"),
            _comment("system noise", comment_type="system"),
            _comment("gone", deleted=True),
        ]),
    ])
    src.sync()
    (doc,) = list(src.documents())
    assert doc.id == "my-org/proj/pullrequests/7@web"
    assert doc.title == "#7 Feature PR"
    assert doc.url == "https://dev.azure.com/my-org/proj/_git/web/pullrequest/7"
    assert doc.space == "proj"
    assert doc.kind == "pull_request"
    assert doc.meta["repo"] == "web"
    assert doc.meta["status"] == "active"
    assert doc.meta["author"] == "bob"
    assert doc.meta["source"] == "feature"   # refs/heads/ prefix stripped
    assert doc.meta["target"] == "main"
    assert doc.meta["comments"] == 1
    text = doc.text
    assert "Status: active" in text
    assert "Author: bob" in text
    assert "feature -> main" in text
    assert "the body" in text
    assert "## Comments (1)" in text
    assert "carl" in text and "looks good" in text
    assert "system noise" not in text
    assert "gone" not in text


def test_pr_cap(monkeypatch):
    monkeypatch.setattr(azure_devops, "MAX_PRS_PER_REPO", 2)
    src = _ScriptedAzureDevOps([
        _wiql([]),
        _repos("web"),
        {"count": 3, "value": [_pr(1), _pr(2), _pr(3)]},
        _threads([]),  # comments #1
        _threads([]),  # comments #2
    ])
    src.sync()
    prs = [d for d in src.documents() if d.kind == "pull_request"]
    assert len(prs) == 2


def test_pr_comments_failure_keeps_pr():
    src = _ScriptedAzureDevOps([
        _wiql([]),
        _repos("web"),
        {"count": 1, "value": [_pr()]},
        RuntimeError("Azure DevOps threads: HTTP 500"),
    ])
    src.sync()
    docs = []
    with pytest.raises(RuntimeError, match="failures"):
        for d in src.documents():
            docs.append(d)
    (doc,) = docs
    assert doc.meta["comments"] == 0
    assert "## Comments" not in doc.text
    assert len(src._errors) == 1


def test_per_repo_isolation():
    src = _ScriptedAzureDevOps([
        _wiql([]),
        _repos("bad", "good"),
        RuntimeError("Azure DevOps pull requests: HTTP 500"),  # bad repo fails
        {"count": 1, "value": [_pr()]},                        # good repo PRs
        _threads([]),
    ])
    src.sync()
    assert len(src._errors) == 1
    docs = []
    with pytest.raises(RuntimeError, match="failures"):
        for d in src.documents():
            docs.append(d)
    assert len([d for d in docs if d.kind == "pull_request"]) == 1


# =================================================================== errors

def test_401_maps_to_auth_error(monkeypatch):
    src = azure_devops.create({"AZURE_DEVOPS_TOKEN": "t", "AZURE_DEVOPS_ORG": "o",
                               "AZURE_DEVOPS_PROJECTS": "p"})
    monkeypatch.setattr(azure_devops.urllib.request, "urlopen", _http_error(401))
    with pytest.raises(azure_devops.AzureDevOpsAuthError, match="AZURE_DEVOPS_TOKEN"):
        src._request("GET", "/o/p/_apis/wit/workitems")


def test_403_maps_to_auth_error(monkeypatch):
    src = azure_devops.create({"AZURE_DEVOPS_TOKEN": "t", "AZURE_DEVOPS_ORG": "o",
                               "AZURE_DEVOPS_PROJECTS": "p"})
    monkeypatch.setattr(azure_devops.urllib.request, "urlopen", _http_error(403))
    with pytest.raises(azure_devops.AzureDevOpsAuthError, match="AZURE_DEVOPS_TOKEN"):
        src._request("GET", "/o/p/_apis/wit/workitems")


def test_404_maps_to_not_found(monkeypatch):
    src = azure_devops.create({"AZURE_DEVOPS_TOKEN": "t", "AZURE_DEVOPS_ORG": "o",
                               "AZURE_DEVOPS_PROJECTS": "p"})
    monkeypatch.setattr(azure_devops.urllib.request, "urlopen", _http_error(404))
    with pytest.raises(azure_devops.AzureDevOpsNotFound):
        src._request("GET", "/o/p/_apis/wit/workitems")


def test_500_maps_to_transient(monkeypatch):
    src = azure_devops.create({"AZURE_DEVOPS_TOKEN": "t", "AZURE_DEVOPS_ORG": "o",
                               "AZURE_DEVOPS_PROJECTS": "p"})
    monkeypatch.setattr(azure_devops.urllib.request, "urlopen", _http_error(500))
    with pytest.raises(RuntimeError, match="HTTP 500"):
        src._request("GET", "/o/p/_apis/wit/workitems")


def test_project_404_is_skipped_and_next_project_processed():
    src = _ScriptedAzureDevOps(
        [
            azure_devops.AzureDevOpsNotFound(
                "Azure DevOps /o/gone/_apis/wit/wiql: HTTP 404"),
            _wiql([]),
            _repos(),
        ],
        projects=("gone", "kept"),
    )
    src.sync()  # must not raise
    assert src._errors == []  # deterministic, not transient
    wiql_calls = [c for c in src.calls if c[1].endswith("/wit/wiql")]
    assert len(wiql_calls) == 2


def test_transient_project_error_blocks_prune():
    src = _ScriptedAzureDevOps(
        [RuntimeError("Azure DevOps /o/p/_apis/wit/wiql: HTTP 500")],
        projects=("p",),
    )
    src.sync()  # must not raise here
    assert len(src._errors) == 1
    with pytest.raises(RuntimeError, match="failures"):
        list(src.documents())


def test_auth_error_fails_the_cycle():
    src = _ScriptedAzureDevOps([azure_devops.AzureDevOpsAuthError(
        "Azure DevOps wiql: HTTP 401 — check AZURE_DEVOPS_TOKEN")])
    with pytest.raises(azure_devops.AzureDevOpsAuthError, match="AZURE_DEVOPS_TOKEN"):
        src.sync()


def test_org_segment_is_url_encoded():
    src = _ScriptedAzureDevOps([_wiql([]), [], _repos()], org="my org")
    src.sync()
    method, path, params, payload = src.calls[0]
    assert path == "/my%20org/proj/_apis/wit/wiql"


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


def test_authorization_header_basic_empty_user(monkeypatch):
    captured: dict = {}

    def fake_urlopen(req, *a, **k):
        captured.update(req.headers)
        return _FakeResponse()

    monkeypatch.setattr(azure_devops.urllib.request, "urlopen", fake_urlopen)
    src = azure_devops.create({"AZURE_DEVOPS_TOKEN": "secret-token",
                               "AZURE_DEVOPS_ORG": "o",
                               "AZURE_DEVOPS_PROJECTS": "p"})
    src._request("GET", "/o/p/_apis/wit/workitems")
    expected = "Basic " + base64.b64encode(b":secret-token").decode()
    assert captured["Authorization"] == expected