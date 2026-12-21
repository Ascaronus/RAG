"""E2E tests for GET /control/processors.

The real web app over the provider registry and the extractors package (their
top-level imports are stdlib-only — the web image constraint). The response is
a read-only slice: names, extension lists and booleans, never configuration
values (the OCR block reports whether the endpoint is configured, not its URL).

Contract under test:

- the built-in extractors processor is listed (builtin, available, sorted
  extensions covering the SUPPORTED_EXTS surface);
- custom handlers registered through ``register_processor`` appear grouped by
  processor name and extend ``custom_extensions``;
- ``ocr.configured`` mirrors RAG_OCR_URL without ever returning its value;
- any authenticated session may read (no write endpoints exist).
"""
import pytest
from fastapi.testclient import TestClient

from rag.providers import processors
from rag.web import main

ADMIN_PASS = "admin-test-pass"


class _DummyProcessor:
    """A custom handler as an integration would register it."""

    name = "dummy"

    def extensions(self):
        return {".xyz"}

    def available(self):
        return True

    def extract(self, body: bytes, filename: str) -> str:
        return ""


@pytest.fixture(autouse=True)
def clean_throttle():
    main._FAILS.clear()
    yield
    main._FAILS.clear()


@pytest.fixture(autouse=True)
def clean_custom_processors():
    # a custom handler registered by a test must never leak into the others
    yield
    processors.reset_processors()


@pytest.fixture
def client():
    return TestClient(main.app)


def login(client, username="admin", password=ADMIN_PASS):
    return client.post("/auth/login", json={"username": username,
                                            "password": password})


# --- roles ------------------------------------------------------------------------------

def test_requires_session(client):
    assert client.get("/control/processors").status_code == 401


def test_viewer_can_read(client):
    login(client, "viewer", "viewer-test-pass")
    assert client.get("/control/processors").status_code == 200


# --- the built-in surface -------------------------------------------------------------------

def test_builtin_extractors_entry(client):
    login(client)
    body = client.get("/control/processors").json()
    entries = {entry["name"]: entry for entry in body["processors"]}
    assert "extractors" in entries
    entry = entries["extractors"]
    assert entry["builtin"] is True
    assert entry["available"] is True
    assert ".pdf" in entry["extensions"]
    assert entry["extensions"] == sorted(entry["extensions"])
    # the supported surface mirrors the extractors package
    assert ".pdf" in body["extractors"]["supported"]
    assert body["extractors"]["supported"] == sorted(body["extractors"]["supported"])
    assert body["custom_extensions"] == []


def test_ocr_configured_flag_without_the_value(client, monkeypatch):
    login(client)
    monkeypatch.setenv("RAG_OCR_URL", "http://ocr.internal:8000/extract")
    body = client.get("/control/processors").json()
    # only the boolean: the endpoint value never leaves the server
    assert body["ocr"] == {"configured": True}
    assert "ocr.internal" not in body.__str__()


def test_ocr_not_configured_by_default(client, monkeypatch):
    login(client)
    monkeypatch.delenv("RAG_OCR_URL", raising=False)
    assert client.get("/control/processors").json()["ocr"] == {"configured": False}


# --- custom handlers -------------------------------------------------------------------------

def test_custom_processor_appears_in_the_view(client):
    login(client)
    processors.register_processor(_DummyProcessor())
    body = client.get("/control/processors").json()
    entries = {entry["name"]: entry for entry in body["processors"]}
    assert "dummy" in entries
    assert entries["dummy"] == {"name": "dummy", "builtin": False,
                                "extensions": [".xyz"], "available": True}
    assert body["custom_extensions"] == [".xyz"]
    # the built-in entry survives next to the custom one
    assert entries["extractors"]["builtin"] is True


def test_processors_sorted_by_name(client):
    login(client)
    processors.register_processor(_DummyProcessor())
    names = [entry["name"] for entry in
             client.get("/control/processors").json()["processors"]]
    assert names == sorted(names)
