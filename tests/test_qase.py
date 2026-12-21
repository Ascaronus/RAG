"""Qase connector (rag.indexer.sources.qase).

HTTP-level tests mock the transport the same way test_bitbucket/test_linear
mock theirs: a scripted subclass (no network) for parsing/pagination and
monkeypatched urlopen for the HTTP-error mapping and the request headers.
"""
import json
import urllib.error

import pytest

from rag.indexer.sources import qase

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
        "description": "<p>Description text</p>",
        "preconditions": "<p>Pre text</p>",
        "postconditions": "<p>Post text</p>",
        "steps": [],
        "severity": 2,
        "priority": 1,
        "type": 1,
        "status": 0,
        "automation": 0,
        "suite_id": 10,
        "milestone_id": None,
        "custom_fields": [],
        "created_at": "2026-11-01T10:00:00Z",
        "updated_at": "2026-12-01T10:00:00Z",
    }
    case.update(overrides)
    return case


def _entities_page(cases: list[dict], total=None) -> dict:
    """A cases-listing envelope: {"status": true, "result": {...}}."""
    return {"status": True,
            "result": {"total": total, "count": len(cases),
                       "entities": cases}}


def _suite_envelope(suites: list[dict]) -> dict:
    return {"status": True, "result": suites}


class _ScriptedQase(qase.QaseSource):
    """QaseSource with a scripted _get_json: one envelope per call."""

    def __init__(self, responses, projects=("AUTO",)):
        super().__init__(qase.DEFAULT_URL, "fake-token", list(projects))
        self._responses = list(responses)
        self.calls: list[tuple[str, dict | None]] = []

    def _get_json(self, path, params=None):
        self.calls.append((path, params))
        if not self._responses:
            raise AssertionError(f"unexpected request: {path}")
        item = self._responses.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


# =================================================================== gate

QASE_ENV = {"QASE_TOKEN": "fake-token", "QASE_PROJECTS": "AUTO"}


def test_gate_requires_token():
    assert qase.create({"QASE_PROJECTS": "AUTO"}) is None
    assert qase.create({}) is None
    assert qase.create({"QASE_TOKEN": "   "}) is None


def test_gate_requires_projects():
    assert qase.create({"QASE_TOKEN": "t"}) is None
    assert qase.create({**QASE_ENV, "QASE_PROJECTS": " , "}) is None


def test_gate_attributes_and_defaults():
    src = qase.create(dict(QASE_ENV))
    assert src is not None
    assert src.name == "qase"
    assert src.slug == "qase"
    assert src.kind == "testcase"
    assert src.base == qase.DEFAULT_URL
    assert src.projects == ["AUTO"]
    assert src.token == "fake-token"


def test_gate_projects_parsed_deduped():
    src = qase.create({**QASE_ENV, "QASE_PROJECTS": "AUTO, STORE ,AUTO"})
    assert src.projects == ["AUTO", "STORE"]


def test_gate_url_override_strips_trailing_slash():
    src = qase.create({**QASE_ENV, "QASE_URL": "https://qase.example.com/v1/"})
    assert src.base == "https://qase.example.com/v1"


def test_registered_in_registry():
    from rag.indexer.sources import create_source, source_names
    assert "qase" in source_names()
    assert create_source("qase", {}) is None


# ================================================================= headers

def test_token_header_is_not_bearer(monkeypatch):
    captured: dict = {}

    def fake_urlopen(req, *a, **k):
        captured.update(req.headers)
        return _FakeResponse(json.dumps({"status": True}).encode())

    monkeypatch.setattr(qase.urllib.request, "urlopen", fake_urlopen)
    src = qase.create({**QASE_ENV, "QASE_TOKEN": "secret-token"})
    src._request("/case/AUTO")
    # the canonical Qase header name: `Token`, not `Authorization: Bearer`
    assert captured["Token"] == "secret-token"
    assert "Authorization" not in captured


# ============================================================== pagination

def test_pagination_walks_pages_and_stops_on_total(monkeypatch):
    monkeypatch.setattr(qase, "PAGE_SIZE", 2)
    src = _ScriptedQase([
        _entities_page([_case(1), _case(2)], total=3),   # full page
        _entities_page([_case(3)], total=3),             # short page
        _suite_envelope([]),
    ])
    src.sync()
    assert [d.id for d in src.documents()] == ["QC-1", "QC-2", "QC-3"]
    case_calls = [c for c in src.calls if c[0].startswith("/case/")]
    assert [c[1] for c in case_calls] == [
        {"limit": 2, "offset": 0}, {"limit": 2, "offset": 2}]


def test_pagination_stops_on_short_page(monkeypatch):
    monkeypatch.setattr(qase, "PAGE_SIZE", 2)
    src = _ScriptedQase([
        _entities_page([_case(1), _case(2)]),   # full page, no total stop
        _entities_page([_case(3)]),             # short page -> stop
        _suite_envelope([]),
    ])
    src.sync()
    assert [d.id for d in src.documents()] == ["QC-1", "QC-2", "QC-3"]


def test_max_cases_cap(monkeypatch):
    monkeypatch.setattr(qase, "MAX_CASES", 3)
    monkeypatch.setattr(qase, "PAGE_SIZE", 2)
    src = _ScriptedQase([
        _entities_page([_case(1), _case(2)]),   # page 1
        _entities_page([_case(3), _case(4)]),   # page 2 -> 4 > cap 3
        _suite_envelope([]),
    ])
    src.sync()
    assert [d.id for d in src.documents()] == ["QC-1", "QC-2", "QC-3"]


# ============================================================== envelope

def test_status_false_envelope_error_message(monkeypatch):
    body = json.dumps({"status": False,
                       "errorMessage": "Project not found"}).encode()
    monkeypatch.setattr(qase.urllib.request, "urlopen",
                        lambda req, *a, **k: _FakeResponse(body))
    src = qase.create(dict(QASE_ENV))
    with pytest.raises(RuntimeError, match="Project not found"):
        src._get_json("/case/GONE")


def test_status_false_envelope_error_key(monkeypatch):
    # the `error` key also occurs in the wild — accepted alongside
    # `errorMessage`
    body = json.dumps({"status": False, "error": "bad request"}).encode()
    monkeypatch.setattr(qase.urllib.request, "urlopen",
                        lambda req, *a, **k: _FakeResponse(body))
    src = qase.create(dict(QASE_ENV))
    with pytest.raises(RuntimeError, match="bad request"):
        src._get_json("/case/AUTO")


def test_non_json_response_is_transient(monkeypatch):
    monkeypatch.setattr(qase.urllib.request, "urlopen",
                        lambda req, *a, **k: _FakeResponse(b"<html>oops</html>"))
    src = qase.create(dict(QASE_ENV))
    with pytest.raises(RuntimeError, match="not JSON"):
        src._get_json("/case/AUTO")


# ================================================================= errors

def test_401_maps_to_auth_error(monkeypatch):
    src = qase.create(dict(QASE_ENV))
    monkeypatch.setattr(qase.urllib.request, "urlopen", _http_error(401))
    with pytest.raises(qase.QaseAuthError, match="QASE_TOKEN"):
        src._request("/case/AUTO")


def test_403_maps_to_auth_error(monkeypatch):
    src = qase.create(dict(QASE_ENV))
    monkeypatch.setattr(qase.urllib.request, "urlopen", _http_error(403))
    with pytest.raises(qase.QaseAuthError, match="QASE_TOKEN"):
        src._request("/case/AUTO")


def test_404_maps_to_not_found(monkeypatch):
    src = qase.create(dict(QASE_ENV))
    monkeypatch.setattr(qase.urllib.request, "urlopen", _http_error(404))
    with pytest.raises(qase.QaseNotFound):
        src._request("/case/GONE")


def test_429_maps_to_transient(monkeypatch):
    src = qase.create(dict(QASE_ENV))
    monkeypatch.setattr(qase.urllib.request, "urlopen", _http_error(429))
    with pytest.raises(RuntimeError, match="HTTP 429"):
        src._request("/case/AUTO")


def test_500_maps_to_transient(monkeypatch):
    src = qase.create(dict(QASE_ENV))
    monkeypatch.setattr(qase.urllib.request, "urlopen", _http_error(500))
    with pytest.raises(RuntimeError, match="HTTP 500"):
        src._request("/case/AUTO")


def test_transient_error_blocks_prune():
    src = _ScriptedQase([RuntimeError("Qase /case/AUTO: HTTP 500")])
    src.sync()  # must not raise here
    assert len(src._errors) == 1
    with pytest.raises(RuntimeError, match="failures"):
        list(src.documents())


def test_project_404_is_skipped():
    src = _ScriptedQase([qase.QaseNotFound("Qase /case/GONE: HTTP 404")],
                        projects=("GONE",))
    src.sync()  # must not raise
    assert list(src.documents()) == []
    assert src._errors == []  # deterministic, not transient


def test_one_bad_project_does_not_stop_the_others():
    src = _ScriptedQase([
        qase.QaseNotFound("Qase /case/GONE: HTTP 404"),
        _entities_page([_case(7, title="Good project case")]),
        _suite_envelope([]),
    ], projects=("GONE", "AUTO"))
    src.sync()
    assert [d.id for d in src.documents()] == ["QC-7"]
    assert src._errors == []


def test_auth_error_fails_the_cycle():
    src = _ScriptedQase([qase.QaseAuthError(
        "Qase /case/AUTO: HTTP 401 — check QASE_TOKEN")])
    with pytest.raises(qase.QaseAuthError, match="QASE_TOKEN"):
        src.sync()


# ============================================================== documents

def test_doc_fields_and_html_flattening():
    src = _ScriptedQase([
        _entities_page([_case(
            42,
            title="Checkout flow",
            description="<p>Check the <b>cart</b></p>",
            preconditions="<p>User is logged in</p>",
            postconditions="<p>Order is created</p>",
            steps=[
                {"position": 1, "action": "<p>Open cart</p>",
                 "expected_result": "<p>Cart is visible</p>"},
                {"position": 2, "action": "Press pay", "expected_result": ""},
            ],
        )]),
        _suite_envelope([{"id": 10, "title": "Checkout", "parent_id": None}]),
    ])
    src.sync()
    (doc,) = list(src.documents())
    assert doc.id == "QC-42"
    assert doc.title == "Checkout flow"
    assert doc.url == "https://app.qase.io/project/AUTO?case=42"
    assert doc.space == "AUTO"
    assert doc.kind == "testcase"
    text = doc.text
    assert text.startswith("QC-42 — Checkout flow")
    assert "Suite: Checkout" in text
    assert "Severity: critical" in text      # severity 2
    assert "Priority: 1" in text             # raw number (no default labels)
    assert "Type: functional" in text        # type 1
    assert "Status: actual" in text          # status 0
    assert "Automation: manual" in text      # automation 0
    assert "Check the cart" in text          # HTML flattened
    assert "User is logged in" in text
    assert "Order is created" in text
    assert "## Steps (2)" in text
    assert "1. Open cart -> Cart is visible" in text
    assert "2. Press pay" in text
    assert doc.meta["severity"] == "critical"
    assert doc.meta["suite_id"] == 10
    assert doc.meta["updated_at"] == "2026-12-01T10:00:00Z"


def test_enum_labels_default_scale():
    src = _ScriptedQase([])
    doc = src._doc("AUTO",
                   _case(severity=6, type=7, status=2, automation=2), {})
    assert "Severity: trivial" in doc.text
    assert "Type: acceptance" in doc.text
    assert "Status: deprecated" in doc.text
    assert "Automation: automated" in doc.text


def test_unknown_enum_value_is_raw_number():
    src = _ScriptedQase([])
    doc = src._doc("AUTO", _case(severity=99, type=0), {})
    assert "Severity: 99" in doc.text
    assert "Type: 0" in doc.text


def test_steps_sorted_by_position():
    src = _ScriptedQase([])
    case = _case(steps=[
        {"position": 2, "action": "second", "expected_result": ""},
        {"position": 1, "action": "first", "expected_result": ""},
    ])
    doc = src._doc("AUTO", case, {})
    assert doc.text.index("1. first") < doc.text.index("2. second")


def test_custom_fields():
    src = _ScriptedQase([
        _entities_page([_case(custom_fields=[
            {"id": "abc123", "value": "value-1"},
            {"id": "def456", "value": ""},
        ])]),
        _suite_envelope([]),
    ])
    src.sync()
    (doc,) = list(src.documents())
    assert "## Custom fields" in doc.text
    assert "- abc123: value-1" in doc.text
    assert "- def456" in doc.text   # empty value: the id only


def test_suite_map_maps_ids_to_titles():
    src = _ScriptedQase([
        _entities_page([_case(suite_id=10), _case(2, suite_id=99)]),
        _suite_envelope([{"id": 10, "title": "Suite A"},
                         {"id": 20, "title": "Suite B"}]),
    ])
    src.sync()
    docs = list(src.documents())
    assert "Suite: Suite A" in docs[0].text
    assert "Suite: " not in docs[1].text   # unknown suite_id -> no suite line


def test_suite_failure_keeps_cases_without_names():
    src = _ScriptedQase([
        _entities_page([_case()]),
        RuntimeError("Qase /suite/AUTO: HTTP 500"),
    ])
    src.sync()
    docs = []
    with pytest.raises(RuntimeError, match="failures"):
        for d in src.documents():
            docs.append(d)
    (doc,) = docs
    assert "Suite: " not in doc.text
    assert len(src._errors) == 1


def test_case_without_int_id_is_skipped():
    src = _ScriptedQase([
        _entities_page([_case(), {"id": "not-an-int", "title": "bad"},
                        _case(2)]),
        _suite_envelope([]),
    ])
    src.sync()
    assert [d.id for d in src.documents()] == ["QC-1", "QC-2"]