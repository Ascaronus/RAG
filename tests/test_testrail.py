"""TestRail connector (rag.indexer.sources.testrail).

HTTP-level tests mock the transport the same way test_bitbucket/test_linear
mock theirs: a scripted subclass (no network) for parsing/pagination and
monkeypatched urlopen for the HTTP-error mapping and the request headers.
"""
import base64
import json
import urllib.error

import pytest

from rag.indexer.sources import testrail

# ---------------------------------------------------------------- helpers

def _http_error(code: int):
    """A urlopen stub raising HTTPError(code) — for error-mapping tests."""
    def boom(req, *a, **k):
        raise urllib.error.HTTPError(
            getattr(req, "full_url", ""), code, "err", {}, None
        )
    return boom


class _FakeResponse:
    def __init__(self, body: bytes = b"{}"):
        self._body = body
        self.headers: dict = {}

    def read(self) -> bytes:
        return self._body

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def _case(case_id: int = 1, title: str = "Login works", **overrides) -> dict:
    case = {
        "id": case_id,
        "title": title,
        "section_id": 5,
        "suite_id": 10,
        "template_id": 1,
        "type_id": 1,
        "priority_id": 2,
        "milestone_id": None,
        "refs": "AUTH-101",
        "created_on": 1764585600,
        "updated_on": 1767177600,
        "custom_steps": "",
        "custom_expected": "",
        "custom_preconditions": "",
        "custom_mission": "",
        "custom_goals": "",
        "custom_steps_separated": [],
        "estimate": None,
    }
    case.update(overrides)
    return case


def _cases_page(cases: list[dict], next_url: str | None = None,
                with_links: bool = True) -> dict:
    """A get_cases payload; with_links=False models a Server with
    pagination disabled (no `_links` at all)."""
    page = {"offset": 0, "limit": 250, "size": len(cases), "cases": cases}
    if with_links:
        page["_links"] = {"next": next_url, "prev": None}
    return page


def _flow(cases_pages: list[dict], projects=None, suites=None, types=None,
          priorities=None) -> list:
    """The scripted responses of a full sync() of project 3, in call order:
    get_projects, get_suites, get_case_types, get_priorities, then the case
    pages."""
    responses: list = [projects if projects is not None else [],
                       suites or [], types or [], priorities or []]
    responses += cases_pages
    return responses


class _ScriptedTestRail(testrail.TestRailSource):
    """TestRailSource with a scripted _get_json: one payload per call."""

    def __init__(self, responses, project_ids=(3,)):
        super().__init__("https://acme.testrail.net", "qa@example.com",
                         "fake-api-key", list(project_ids))
        self._responses = list(responses)
        self.calls: list[tuple[str, dict | None]] = []

    def _get_json(self, url, params=None):
        self.calls.append((url, params))
        if not self._responses:
            raise AssertionError(f"unexpected request: {url}")
        item = self._responses.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


# =================================================================== gate

TESTRAIL_ENV = {"TESTRAIL_URL": "https://acme.testrail.net",
                "TESTRAIL_EMAIL": "qa@example.com",
                "TESTRAIL_API_KEY": "fake-api-key",
                "TESTRAIL_PROJECTS": "3"}


def test_gate_requires_all_four_vars():
    assert testrail.create({}) is None
    for key in ("TESTRAIL_URL", "TESTRAIL_EMAIL", "TESTRAIL_API_KEY",
                "TESTRAIL_PROJECTS"):
        partial = {k: v for k, v in TESTRAIL_ENV.items() if k != key}
        assert testrail.create(partial) is None


def test_gate_attributes_and_host_normalization():
    src = testrail.create({**TESTRAIL_ENV,
                           "TESTRAIL_URL": "https://acme.testrail.net/"})
    assert src is not None
    assert src.name == "testrail"
    assert src.slug == "testrail"
    assert src.base == "https://acme.testrail.net"   # trailing slash stripped
    assert src.host == "https://acme.testrail.net"
    assert src.project_ids == [3]


def test_gate_projects_parsed_deduped_and_invalid_dropped():
    src = testrail.create({**TESTRAIL_ENV, "TESTRAIL_PROJECTS": "3, 4 ,3, abc"})
    assert src.project_ids == [3, 4]


def test_registered_in_registry():
    from rag.indexer.sources import create_source, source_names
    assert "testrail" in source_names()
    assert create_source("testrail", {}) is None


# ============================================================ auth / URLs

def test_basic_auth_header_and_api_url(monkeypatch):
    captured: dict = {}

    def fake_urlopen(req, *a, **k):
        captured.update(req.headers)
        captured["url"] = req.full_url
        return _FakeResponse(b"[]")

    monkeypatch.setattr(testrail.urllib.request, "urlopen", fake_urlopen)
    src = testrail.create({**TESTRAIL_ENV, "TESTRAIL_API_KEY": "secret-key"})
    src._request("get_projects")
    expected = "Basic " + base64.b64encode(
        b"qa@example.com:secret-key").decode()
    assert captured["Authorization"] == expected
    assert captured["url"] == ("https://acme.testrail.net/index.php"
                               "?/api/v2/get_projects")


def test_secret_never_enters_error_messages(monkeypatch):
    monkeypatch.setattr(testrail.urllib.request, "urlopen", _http_error(401))
    src = testrail.create({**TESTRAIL_ENV, "TESTRAIL_API_KEY": "secret-key"})
    with pytest.raises(testrail.TestRailAuthError) as exc_info:
        src._request("get_projects")
    assert "secret-key" not in str(exc_info.value)
    assert "TESTRAIL_API_KEY" in str(exc_info.value)


def test_api_url_uses_ampersand_params(monkeypatch):
    # the canonical TestRail form: `&` after the method path (the URL
    # already carries `?` from `index.php?`)
    captured: dict = {}

    def fake_urlopen(req, *a, **k):
        captured["url"] = req.full_url
        return _FakeResponse(b"{}")

    monkeypatch.setattr(testrail.urllib.request, "urlopen", fake_urlopen)
    src = testrail.create(dict(TESTRAIL_ENV))
    src._request("get_cases/3", {"limit": 250, "offset": 0})
    assert captured["url"] == ("https://acme.testrail.net/index.php"
                               "?/api/v2/get_cases/3&limit=250&offset=0")


# ============================================================== pagination

def test_pagination_follows_next_link_verbatim(monkeypatch):
    monkeypatch.setattr(testrail, "PAGE_SIZE", 2)
    src = _ScriptedTestRail(_flow([
        _cases_page([_case(1), _case(2)],
                    next_url="/api/v2/get_cases/3&limit=2&offset=2"),
        _cases_page([_case(3)], next_url=None),
    ]))
    src.sync()
    assert [d.id for d in src.documents()] == ["TR-1", "TR-2", "TR-3"]
    # the second request followed the server's link verbatim, glued to the
    # host (the root-absolute TestRail form with `&`)
    followed = [c for c in src.calls
                if c[0].startswith("https://acme.testrail.net/api/v2/")]
    assert len(followed) == 1
    assert followed[0][0] == ("https://acme.testrail.net"
                              "/api/v2/get_cases/3&limit=2&offset=2")


def test_pagination_stops_without_links_key():
    # a Server with pagination disabled: everything in one page, no `_links`
    src = _ScriptedTestRail(_flow([
        _cases_page([_case(1), _case(2)], with_links=False),
    ]))
    src.sync()
    assert [d.id for d in src.documents()] == ["TR-1", "TR-2"]
    case_calls = [c for c in src.calls if "get_cases" in c[0]]
    assert len(case_calls) == 1


def test_pagination_stops_on_empty_cases():
    src = _ScriptedTestRail(_flow([
        _cases_page([], next_url="/api/v2/get_cases/3&limit=250&offset=250"),
    ]))
    src.sync()
    assert list(src.documents()) == []
    # the empty page stopped the walk even though a next link was present
    case_calls = [c for c in src.calls if "get_cases" in c[0]]
    assert len(case_calls) == 1


def test_max_cases_cap(monkeypatch):
    monkeypatch.setattr(testrail, "MAX_CASES", 3)
    monkeypatch.setattr(testrail, "PAGE_SIZE", 2)
    src = _ScriptedTestRail(_flow([
        _cases_page([_case(1), _case(2)],
                    next_url="/api/v2/get_cases/3&limit=2&offset=2"),
        _cases_page([_case(3), _case(4)]),
    ]))
    src.sync()
    assert [d.id for d in src.documents()] == ["TR-1", "TR-2", "TR-3"]


# ================================================================= errors

def test_401_maps_to_auth_error(monkeypatch):
    src = testrail.create(dict(TESTRAIL_ENV))
    monkeypatch.setattr(testrail.urllib.request, "urlopen", _http_error(401))
    with pytest.raises(testrail.TestRailAuthError, match="TESTRAIL_API_KEY"):
        src._request("get_projects")


def test_403_maps_to_skip_project(monkeypatch):
    src = testrail.create(dict(TESTRAIL_ENV))
    monkeypatch.setattr(testrail.urllib.request, "urlopen", _http_error(403))
    with pytest.raises(testrail.TestRailSkipProject):
        src._request("get_cases/3")


def test_400_maps_to_skip_project(monkeypatch):
    src = testrail.create(dict(TESTRAIL_ENV))
    monkeypatch.setattr(testrail.urllib.request, "urlopen", _http_error(400))
    with pytest.raises(testrail.TestRailSkipProject):
        src._request("get_cases/999")


def test_404_maps_to_skip_project(monkeypatch):
    src = testrail.create(dict(TESTRAIL_ENV))
    monkeypatch.setattr(testrail.urllib.request, "urlopen", _http_error(404))
    with pytest.raises(testrail.TestRailSkipProject):
        src._request("get_cases/999")


def test_500_maps_to_transient(monkeypatch):
    src = testrail.create(dict(TESTRAIL_ENV))
    monkeypatch.setattr(testrail.urllib.request, "urlopen", _http_error(500))
    with pytest.raises(RuntimeError, match="HTTP 500"):
        src._request("get_projects")


def test_non_json_response_is_transient(monkeypatch):
    monkeypatch.setattr(testrail.urllib.request, "urlopen",
                        lambda req, *a, **k: _FakeResponse(b"<html>oops</html>"))
    src = testrail.create(dict(TESTRAIL_ENV))
    with pytest.raises(RuntimeError, match="not JSON"):
        src._get_json("get_projects")


def test_project_skip_does_not_stop_the_cycle():
    src = _ScriptedTestRail([
        [],    # get_projects
        [], [], [],   # get_suites / get_case_types / get_priorities
        testrail.TestRailSkipProject("TestRail get_cases/3: HTTP 403"),
    ])
    src.sync()  # must not raise
    assert list(src.documents()) == []
    assert src._errors == []  # deterministic, not transient


def test_one_bad_project_does_not_stop_the_others():
    src = _ScriptedTestRail([
        [{"id": 3, "name": "Acme"}],       # get_projects
        [], [], [],                         # lookups of project 3
        testrail.TestRailSkipProject("TestRail get_cases/3: HTTP 404"),
        [], [], [],                         # lookups of project 4
        _cases_page([_case(9)]),            # cases of project 4
    ], project_ids=(3, 4))
    src.sync()
    assert [d.id for d in src.documents()] == ["TR-9"]
    assert src._errors == []


def test_transient_error_blocks_prune():
    src = _ScriptedTestRail([
        [], [], [], [],
        RuntimeError("TestRail get_cases/3: HTTP 500"),
    ])
    src.sync()  # must not raise here
    assert len(src._errors) == 1
    with pytest.raises(RuntimeError, match="failures"):
        list(src.documents())


def test_auth_error_fails_the_cycle():
    src = _ScriptedTestRail([
        testrail.TestRailAuthError(
            "TestRail get_projects: HTTP 401 — access denied, "
            "check TESTRAIL_EMAIL / TESTRAIL_API_KEY"),
    ])
    with pytest.raises(testrail.TestRailAuthError, match="TESTRAIL_API_KEY"):
        src.sync()


def test_projects_map_failure_is_best_effort():
    src = _ScriptedTestRail([
        RuntimeError("TestRail get_projects: HTTP 500"),
        [], [], [],
        _cases_page([_case(1)]),
    ])
    src.sync()
    # the failure is collected (prune blocked), but the cases are still
    # indexed with the fallback space name
    docs = []
    with pytest.raises(RuntimeError, match="failures"):
        for d in src.documents():
            docs.append(d)
    assert docs[0].space == "project-3"


def test_lookup_transient_failure_is_collected():
    src = _ScriptedTestRail([
        [],
        RuntimeError("TestRail get_suites/3: HTTP 503"),   # suites
        [], [],                                            # types, priorities
        _cases_page([_case(1)]),
    ])
    src.sync()
    assert len(src._errors) == 1
    docs = []
    with pytest.raises(RuntimeError, match="failures"):
        for d in src.documents():
            docs.append(d)
    (doc,) = docs
    assert "Suite: " not in doc.text   # indexed without the suite name


# ============================================================== documents

def test_doc_fields_with_maps():
    src = _ScriptedTestRail(_flow(
        [_cases_page([_case(
            77,
            title="Checkout flow",
            suite_id=10,
            type_id=6,
            priority_id=3,
            refs="CHK-200",
            custom_steps_separated=[
                {"content": "<p>Open cart</p>",
                 "expected": "<p>Cart visible</p>"},
                {"content": "Press pay", "expected": ""},
            ],
            custom_preconditions="User is logged in",
            custom_mission="Verify checkout",
            custom_goals="Checkout works",
        )])],
        projects=[{"id": 3, "name": "Acme"}],
        suites=[{"id": 10, "name": "Checkout"}],
        types=[{"id": 6, "name": "Error"}],
        priorities=[{"id": 3, "name": "High"}],
    ))
    src.sync()
    (doc,) = list(src.documents())
    assert doc.id == "TR-77"
    assert doc.title == "Checkout flow"
    assert doc.url == "https://acme.testrail.net/index.php?/cases/view/77"
    assert doc.space == "Acme"          # the project name from get_projects
    assert doc.kind == "testcase"
    text = doc.text
    assert text.startswith("TR-77 — Checkout flow")
    assert "Suite: Checkout" in text
    assert "Refs: CHK-200" in text
    assert "Type: Error" in text
    assert "Priority: High" in text
    assert "User is logged in" in text
    assert "## Steps (2)" in text
    assert "1. Open cart -> Cart visible" in text
    assert "2. Press pay" in text
    assert "Verify checkout" in text
    assert "Checkout works" in text
    assert doc.meta["suite_id"] == 10
    assert doc.meta["section_id"] == 5
    assert doc.meta["type"] == "Error"
    assert doc.meta["priority"] == "High"
    assert doc.meta["updated_on"] == 1767177600


def test_doc_steps_fallback_to_custom_steps_pair():
    src = _ScriptedTestRail(_flow([
        _cases_page([_case(
            5,
            custom_steps="<p>Step one</p>",
            custom_expected="<p>Expected one</p>",
        )]),
    ]))
    src.sync()
    (doc,) = list(src.documents())
    assert "Steps:\nStep one" in doc.text
    assert "Expected:\nExpected one" in doc.text
    assert "## Steps" not in doc.text


def test_space_falls_back_to_project_id():
    src = _ScriptedTestRail(_flow(
        [_cases_page([_case(1)])],
        projects=[],   # get_projects empty or failed
    ))
    src.sync()
    (doc,) = list(src.documents())
    assert doc.space == "project-3"


def test_case_without_int_id_is_skipped():
    src = _ScriptedTestRail(_flow([
        _cases_page([_case(), {"id": "bad"}, _case(2)]),
    ]))
    src.sync()
    assert [d.id for d in src.documents()] == ["TR-1", "TR-2"]