"""Google Drive source (rag.indexer.sources.gdrive).

Fully offline: a scripted source subclass (recorded requests + queued
replies) drives the branching/pagination/error-flow tests, and monkeypatched
urlopen drives the HTTP-error mapping, the request headers and the download
cap. The factory and token-provider tests fake the google-auth modules via
sys.modules monkeypatching — the tests never need the network and never
assume whether the real google-auth is installed. The extractor layer is
monkeypatched on the gdrive module itself (like test_s3 does for s3).
"""
import io
import json
import sys
import types
import urllib.error
from datetime import datetime, timedelta, timezone

import pytest

from rag.indexer.sources import gdrive

# ---------------------------------------------------------------- helpers


def _file(file_id: str, name: str, mime: str = "text/markdown",
          size: int | None = None, modified: str = "2026-12-01T00:00:00Z",
          link: str | None = None) -> dict:
    item = {"id": file_id, "name": name, "mimeType": mime,
            "modifiedTime": modified}
    if size is not None:
        item["size"] = size
    if link is not None:
        item["webViewLink"] = link
    return item


def _listing(files: list[dict], token: str | None = None) -> bytes:
    data: dict = {"files": files}
    if token is not None:
        data["nextPageToken"] = token
    return json.dumps(data).encode()


class ScriptedGDrive(gdrive.GDriveSource):
    """GDriveSource with a scripted _request: one reply per call, in order.

    A reply is (body bytes, headers) or an Exception instance to raise; an
    exhausted script answers an empty JSON object. Every request is
    recorded as (path, params).
    """

    def __init__(self, responses, folders=("folder1",), **kwargs):
        super().__init__(lambda: "test-token", list(folders), **kwargs)
        self._responses = list(responses)
        self.calls: list[tuple[str, dict | None]] = []

    def _request(self, path, params=None, cap=False):
        self.calls.append((path, params))
        if self._responses:
            item = self._responses.pop(0)
            if isinstance(item, Exception):
                raise item
            return item
        return b"{}", {}


def _source(**kwargs) -> gdrive.GDriveSource:
    return gdrive.GDriveSource(lambda: "test-token", ["folder1"], **kwargs)


def _http_error(code: int, body: bytes | None = None):
    """A urlopen stub raising HTTPError(code) with an optional body —
    for error-mapping tests."""
    def boom(req, *a, **k):
        fp = io.BytesIO(body) if body is not None else None
        raise urllib.error.HTTPError(
            getattr(req, "full_url", ""), code, "err", {}, fp
        )
    return boom


class _FakeCreds:
    """google-auth credentials double: records refresh calls."""

    instances: list = []

    def __init__(self, token: str | None = "initial-token"):
        self.token = token
        self.expiry = None
        self.refresh_calls = 0

    @property
    def valid(self) -> bool:
        return bool(self.token)

    def refresh(self, request):
        self.refresh_calls += 1
        self.token = "refreshed-token"


@pytest.fixture
def fake_google(monkeypatch, tmp_path):
    """Fake google.oauth2/google.auth modules in sys.modules: the factory
    and the token provider never touch the network or the real library.
    Works whether or not the real google-auth is installed (setitem
    restores the previous state)."""
    key = tmp_path / "sa-key.json"
    key.write_text('{"type": "service_account", "project_id": "p"}')
    _FakeCreds.instances = []

    requests_mod = types.ModuleType("google.auth.transport.requests")
    requests_mod.Request = lambda: types.SimpleNamespace()
    transport = types.ModuleType("google.auth.transport")
    transport.requests = requests_mod
    auth = types.ModuleType("google.auth")
    auth.transport = transport
    service_account = types.ModuleType("google.oauth2.service_account")

    class Credentials:
        @staticmethod
        def from_service_account_file(filename, scopes=None):
            creds = _FakeCreds()
            creds.filename = filename
            creds.scopes = scopes
            _FakeCreds.instances.append(creds)
            return creds

    service_account.Credentials = Credentials
    oauth2 = types.ModuleType("google.oauth2")
    oauth2.service_account = service_account
    google = types.ModuleType("google")
    google.oauth2 = oauth2
    google.auth = auth

    for name, module in [
        ("google", google),
        ("google.oauth2", oauth2),
        ("google.oauth2.service_account", service_account),
        ("google.auth", auth),
        ("google.auth.transport", transport),
        ("google.auth.transport.requests", requests_mod),
    ]:
        monkeypatch.setitem(sys.modules, name, module)
    return str(key)


# =================================================================== gate


def test_gate_without_folders_or_credentials():
    assert gdrive.create({}) is None
    assert gdrive.create({"GDRIVE_FOLDERS": ""}) is None
    assert gdrive.create({"GDRIVE_FOLDERS": " , "}) is None
    # folders alone are not enough: the key file is required too
    assert gdrive.create({"GDRIVE_FOLDERS": "1abc"}) is None
    assert gdrive.create({"GDRIVE_CREDENTIALS_FILE": "/nonexistent/sa.json"}) is None


def test_gate_runs_before_the_google_auth_import(monkeypatch):
    # no entry: the source is not created even when google-auth cannot be
    # imported (the gates come first)
    monkeypatch.setitem(sys.modules, "google.oauth2", None)
    assert gdrive.create({}) is None


def test_parse_folders_normalizes_dedups_and_drops_junk():
    folders = gdrive._parse_folders(
        " 1abc , https://drive.google.com/drive/folders/2def?usp=sharing ,"
        " https://drive.google.com/drive/mobile/folders/3ghi ,"
        " https://drive.google.com/drive/u/0/folders?id=4jkl ,"
        " 1abc , , bad id , https://example.com/nope "
    )
    # bare ids and all URL variants normalized, dup dropped, junk warned+skipped
    assert folders == ["1abc", "2def", "3ghi", "4jkl"]


def test_registered_in_registry():
    # importing this module registered the factory (the package __init__ is
    # not touched by design: the gdrive import stays opt-in until wired up)
    from rag.indexer.sources import registry, source_names
    assert "gdrive" in registry._REGISTRY
    assert "gdrive" in source_names()


# =============================================================== factory


def test_factory_builds_source(fake_google):
    src = gdrive.create({
        "GDRIVE_FOLDERS": "1abc, https://drive.google.com/drive/folders/2def",
        "GDRIVE_CREDENTIALS_FILE": fake_google,
    })
    assert src is not None
    assert isinstance(src, gdrive.GDriveSource)
    assert src.name == "gdrive"
    assert src.kind == "document"
    assert src.slug == "drive"          # state key gdrive:drive
    assert src.folders == ["1abc", "2def"]
    assert src.max_kb == gdrive.DEFAULT_MAX_FILE_KB
    assert src.max_files == gdrive.DEFAULT_MAX_FILES
    provider = src._token_provider.__self__
    assert isinstance(provider, gdrive.ServiceAccountTokenProvider)
    assert provider._credentials_file == fake_google
    assert provider._scopes == [gdrive.DEFAULT_SCOPES]


def test_factory_scopes_and_int_params(fake_google):
    src = gdrive.create({
        "GDRIVE_FOLDERS": "1abc",
        "GDRIVE_CREDENTIALS_FILE": fake_google,
        "GDRIVE_SCOPES": " https://www.googleapis.com/auth/drive.metadata.readonly , ",
        "GDRIVE_MAX_FILE_KB": "7",
        "GDRIVE_MAX_FILES": "10",
    })
    assert src.max_kb == 7
    assert src.max_files == 10
    assert src._token_provider.__self__._scopes == [
        "https://www.googleapis.com/auth/drive.metadata.readonly"]
    # invalid values fall back to the defaults
    src = gdrive.create({
        "GDRIVE_FOLDERS": "1abc",
        "GDRIVE_CREDENTIALS_FILE": fake_google,
        "GDRIVE_MAX_FILE_KB": "abc",
        "GDRIVE_MAX_FILES": "0",
    })
    assert src.max_kb == gdrive.DEFAULT_MAX_FILE_KB
    assert src.max_files == gdrive.DEFAULT_MAX_FILES


def test_factory_unreadable_key_file_raises(tmp_path):
    with pytest.raises(RuntimeError, match="cannot read service account key file"):
        gdrive.create({
            "GDRIVE_FOLDERS": "1abc",
            "GDRIVE_CREDENTIALS_FILE": str(tmp_path / "missing.json"),
        })


def test_factory_without_google_auth_raises(monkeypatch, tmp_path):
    # None in sys.modules makes `import google.oauth2` raise ImportError even
    # when the real package is installed: the test works in both environments
    key = tmp_path / "sa-key.json"
    key.write_text("{}")
    monkeypatch.setitem(sys.modules, "google.oauth2", None)
    monkeypatch.setitem(sys.modules, "google.auth", None)
    with pytest.raises(RuntimeError) as excinfo:
        gdrive.create({
            "GDRIVE_FOLDERS": "1abc",
            "GDRIVE_CREDENTIALS_FILE": str(key),
        })
    assert "google-auth" in str(excinfo.value)
    assert "docker/indexer-gdrive-requirements.txt" in str(excinfo.value)


# ========================================================= token provider


def test_token_provider_creates_credentials_once(fake_google):
    provider = gdrive.ServiceAccountTokenProvider(
        fake_google, [gdrive.DEFAULT_SCOPES])
    assert provider.token() == "initial-token"
    assert provider.token() == "initial-token"   # valid: no second creation
    assert len(_FakeCreds.instances) == 1
    creds = _FakeCreds.instances[0]
    assert creds.filename == fake_google
    assert creds.scopes == [gdrive.DEFAULT_SCOPES]
    assert creds.refresh_calls == 0


def test_token_provider_refreshes_expired_credentials(fake_google):
    provider = gdrive.ServiceAccountTokenProvider(
        fake_google, [gdrive.DEFAULT_SCOPES])
    assert provider.token() == "initial-token"
    creds = _FakeCreds.instances[0]
    creds.token = None            # invalid
    creds.expiry = datetime.now(timezone.utc) - timedelta(minutes=5)
    assert provider.token() == "refreshed-token"
    assert creds.refresh_calls == 1


# ============================================================== branching


def test_text_file_doc_fields():
    body = b"# Title\n\nSome indexed text."
    src = ScriptedGDrive([
        (_listing([_file("file1", "notes.md", size=len(body),
                         link="https://drive.google.com/file/d/file1/view")]), {}),
        (body, {}),
    ])
    src.sync()
    (doc,) = list(src.documents())
    assert doc.id == "file1"
    assert doc.title == "notes.md"
    assert doc.url == "https://drive.google.com/file/d/file1/view"
    assert doc.space == "folder1"
    assert doc.kind == "document"
    assert doc.text == body.decode()
    assert doc.meta["file_id"] == "file1"
    assert doc.meta["name"] == "notes.md"
    assert doc.meta["mime_type"] == "text/markdown"
    assert doc.meta["size"] == len(body)
    assert doc.meta["modified_time"] == "2026-12-01T00:00:00Z"
    assert doc.meta["folder"] == "folder1"
    assert "extractor" not in doc.meta   # meta.extractor is documents only
    assert src._errors == []


def test_url_fallback_without_web_view_link():
    src = ScriptedGDrive([
        (_listing([_file("file1", "notes.md", size=4)]), {}),
        (b"abcd", {}),
    ])
    src.sync()
    (doc,) = list(src.documents())
    assert doc.url == "https://drive.google.com/file/d/file1/view"


def test_document_extraction_and_meta(monkeypatch):
    text = "extracted document text;" * 12  # over the default MIN_CHARS
    monkeypatch.setattr(gdrive, "available_exts", lambda: {".pdf"})
    monkeypatch.setattr(gdrive, "extract", lambda body, filename: text)
    body = b"%PDF-1.4 fake bytes"
    src = ScriptedGDrive([
        (_listing([_file("file1", "spec.pdf", size=len(body))]), {}),
        (body, {}),
    ])
    src.sync()
    (doc,) = list(src.documents())
    assert doc.title == "spec.pdf"
    assert doc.text == text
    assert doc.meta["extractor"] == "pdf"
    assert doc.meta["chars"] == len(text)
    assert doc.meta["size"] == len(body)


def test_document_without_library_skipped_without_download(monkeypatch):
    monkeypatch.setattr(gdrive, "available_exts", lambda: set())
    src = ScriptedGDrive([(_listing([_file("file1", "spec.pdf", size=10)]), {})])
    src.sync()  # must not raise
    assert list(src.documents()) == []
    assert [p for p, _ in src.calls if p != "/files"] == []  # no download


def test_document_shorter_than_min_chars_skipped(monkeypatch):
    monkeypatch.setattr(gdrive, "available_exts", lambda: {".pdf"})
    monkeypatch.setattr(gdrive, "extract", lambda body, filename: "too short")
    src = ScriptedGDrive([
        (_listing([_file("file1", "thin.pdf", size=4)]), {}),
        (b"%PDF", {}),
    ])
    src.sync()
    assert list(src.documents()) == []


def test_binary_content_skipped():
    src = ScriptedGDrive([
        (_listing([_file("file1", "blob.md", size=11)]), {}),
        (b"hello\x00world", {}),
    ])
    src.sync()
    assert list(src.documents()) == []


def test_empty_file_skipped():
    src = ScriptedGDrive([
        (_listing([_file("file1", "empty.md", size=4)]), {}),
        (b"   \n ", {}),
    ])
    src.sync()
    assert list(src.documents()) == []


def test_oversized_skipped_before_download():
    # no body scripted: a download attempt would answer {} — the size gate
    # from the listing must stop the file before any download
    src = ScriptedGDrive(
        [(_listing([_file("file1", "big.md", size=5000)]), {})],
        max_kb=1,
    )
    src.sync()  # must not raise
    assert list(src.documents()) == []
    assert [p for p, _ in src.calls if p != "/files"] == []


def test_oversized_download_stream_skipped():
    # the listing size fits, but the stream passes the cap mid-download
    src = ScriptedGDrive(
        [
            (_listing([_file("file1", "stream.md", size=10)]), {}),
            gdrive._FileTooLarge("larger than limit 1 KB"),
        ],
        max_kb=1,
    )
    src.sync()  # must not raise
    assert list(src.documents()) == []


def test_other_extension_skipped_without_download():
    src = ScriptedGDrive([
        (_listing([_file("file1", "app.exe", size=8),
                   _file("file2", "archive.zip", size=4)]), {}),
    ])
    src.sync()
    assert list(src.documents()) == []
    assert [p for p, _ in src.calls if p != "/files"] == []


def test_text_truncated_to_max_doc_chars(monkeypatch):
    monkeypatch.setattr(gdrive, "MAX_DOC_CHARS", 10)
    body = b"x" * 100
    src = ScriptedGDrive([
        (_listing([_file("file1", "big.md", size=len(body))]), {}),
        (body, {}),
    ])
    src.sync()
    (doc,) = list(src.documents())
    assert doc.text == "x" * 10


# ============================================================ google-native


DOC_TEXT = "exported google doc text;" * 12  # over the default MIN_CHARS


def test_google_doc_exports_to_text_plain():
    src = ScriptedGDrive([
        (_listing([_file("file1", "Report",
                         mime="application/vnd.google-apps.document")]), {}),
        (DOC_TEXT.encode(), {}),
    ])
    src.sync()
    (doc,) = list(src.documents())
    assert doc.id == "file1"
    assert doc.title == "Report"
    assert doc.text == DOC_TEXT
    export_calls = [(p, prm) for p, prm in src.calls if p == "/files/file1/export"]
    assert len(export_calls) == 1
    assert export_calls[0][1] == {"mimeType": "text/plain"}


def test_google_sheet_exports_to_text_csv():
    src = ScriptedGDrive([
        (_listing([_file("file1", "Budget",
                         mime="application/vnd.google-apps.spreadsheet")]), {}),
        (DOC_TEXT.encode(), {}),
    ])
    src.sync()
    (doc,) = list(src.documents())
    assert doc.text == DOC_TEXT
    export_calls = [prm for p, prm in src.calls if p.endswith("/export")]
    assert export_calls == [{"mimeType": "text/csv"}]


def test_google_slides_exports_to_text_plain():
    src = ScriptedGDrive([
        (_listing([_file("file1", "Deck",
                         mime="application/vnd.google-apps.presentation")]), {}),
        (DOC_TEXT.encode(), {}),
    ])
    src.sync()
    (doc,) = list(src.documents())
    assert doc.text == DOC_TEXT
    export_calls = [prm for p, prm in src.calls if p.endswith("/export")]
    assert export_calls == [{"mimeType": "text/plain"}]


def test_other_google_native_skipped():
    src = ScriptedGDrive([
        (_listing([_file("file1", "Form", mime="application/vnd.google-apps.form"),
                   _file("file2", "Sketch",
                         mime="application/vnd.google-apps.drawing")]), {}),
    ])
    src.sync()  # must not raise
    assert list(src.documents()) == []
    assert [p for p, _ in src.calls if p != "/files"] == []  # no export


def test_shortcut_skipped():
    # v1 limitation: shortcuts are not resolved to their target files
    src = ScriptedGDrive([
        (_listing([_file("file1", "Alias",
                         mime="application/vnd.google-apps.shortcut")]), {}),
    ])
    src.sync()  # must not raise
    assert list(src.documents()) == []
    assert [p for p, _ in src.calls if p != "/files"] == []


def test_empty_export_skipped():
    src = ScriptedGDrive([
        (_listing([_file("file1", "Empty",
                         mime="application/vnd.google-apps.document")]), {}),
        (b"   ", {}),
    ])
    src.sync()
    assert list(src.documents()) == []


# ============================================== listing: pages / caps / query


def test_listing_query_and_fields():
    src = ScriptedGDrive([(_listing([]), {})])
    src.sync()
    path, params = src.calls[0]
    assert path == "/files"
    # the folder id is single-quoted, trashed files are excluded
    assert params["q"] == "'folder1' in parents and trashed = false"
    assert params["fields"] == (
        "nextPageToken, files(id, name, mimeType, size, modifiedTime, "
        "webViewLink, shortcutDetails)")
    assert params["pageSize"] == gdrive.LIST_PAGE_SIZE
    assert "pageToken" not in params


def test_listing_pagination_two_pages():
    src = ScriptedGDrive([
        (_listing([_file("file1", "a.md", size=1)], token="t1"), {}),
        (_listing([_file("file2", "b.md", size=1)]), {}),
        (b"a", {}),
        (b"b", {}),
    ])
    src.sync()
    assert {d.title for d in src.documents()} == {"a.md", "b.md"}
    assert len(src.calls) == 4
    assert "pageToken" not in src.calls[0][1]
    assert src.calls[1][1]["pageToken"] == "t1"


def test_max_files_caps_and_stops_pagination():
    src = ScriptedGDrive(
        [
            (_listing([_file(f"file{i}", f"f{i}.md", size=1) for i in range(5)],
                      token="t1"), {}),
            (b"x", {}), (b"x", {}), (b"x", {}),
        ],
        max_files=3,
    )
    src.sync()
    assert len(list(src.documents())) == 3
    # cap reached on the first page: no second listing request
    assert len([1 for p, _ in src.calls if p == "/files"]) == 1


def test_multiple_folders_are_listed():
    # each folder is walked completely (listing + its downloads) before the
    # next one, so the scripted replies follow that order
    src = ScriptedGDrive(
        [
            (_listing([_file("file1", "a.md", size=1)]), {}),
            (b"a", {}),
            (_listing([_file("file2", "b.md", size=1)]), {}),
            (b"b", {}),
        ],
        folders=("folder1", "folder2"),
    )
    src.sync()
    docs = list(src.documents())
    assert {d.id for d in docs} == {"file1", "file2"}
    assert {d.space for d in docs} == {"folder1", "folder2"}
    listings = [prm for p, prm in src.calls if p == "/files"]
    assert len(listings) == 2
    assert listings[0]["q"].startswith("'folder1'")
    assert listings[1]["q"].startswith("'folder2'")


# ================================================================= errors


def test_missing_folder_is_a_deterministic_skip():
    src = ScriptedGDrive(
        [
            gdrive.GDriveNotFound("Drive /files: HTTP 404 — gone"),
            (_listing([_file("file1", "a.md", size=1)]), {}),
            (b"a", {}),
        ],
        folders=("gone", "kept"),
    )
    src.sync()  # must not raise
    assert src._errors == []  # deterministic: does not block the prune
    assert [d.title for d in src.documents()] == ["a.md"]


def test_listing_error_blocks_prune():
    src = ScriptedGDrive([RuntimeError("Drive /files: HTTP 500 — temporary")])
    src.sync()  # must not raise: the failure is collected
    with pytest.raises(RuntimeError, match="listing failures"):
        list(src.documents())


def test_quota_listing_error_lands_in_errors_and_blocks_prune():
    src = ScriptedGDrive([RuntimeError(
        "Drive /files: HTTP 403 — quota/rate limit (quotaExceeded) — temporary")])
    src.sync()  # must not raise: the failure is collected
    assert len(src._errors) == 1
    assert "quotaExceeded" in src._errors[0]
    with pytest.raises(RuntimeError, match="listing failures"):
        list(src.documents())


def test_download_failure_soft_skip_does_not_raise():
    src = ScriptedGDrive([
        (_listing([_file("file1", "good.md", size=2),
                   _file("file2", "bad.md", size=2)]), {}),
        (b"ok", {}),
        RuntimeError("Drive /files/file2: HTTP 500 — temporary"),
    ])
    src.sync()
    docs = list(src.documents())  # must not raise: files are soft skips
    assert [d.title for d in docs] == ["good.md"]
    assert src._errors == []


def test_401_maps_to_token_rejected(monkeypatch):
    src = _source()
    monkeypatch.setattr(gdrive.urllib.request, "urlopen", _http_error(401))
    with pytest.raises(RuntimeError) as excinfo:
        src._request("/files")
    message = str(excinfo.value)
    assert "token rejected" in message
    assert "test-token" not in message  # the token never leaks into errors


def test_404_maps_to_not_found(monkeypatch):
    src = _source()
    monkeypatch.setattr(gdrive.urllib.request, "urlopen", _http_error(404))
    with pytest.raises(gdrive.GDriveNotFound):
        src._request("/files/file1")


def test_410_maps_to_not_found(monkeypatch):
    src = _source()
    monkeypatch.setattr(gdrive.urllib.request, "urlopen", _http_error(410))
    with pytest.raises(gdrive.GDriveNotFound):
        src._request("/files/file1")


def test_403_quota_maps_to_transient_without_echoing_the_body(monkeypatch):
    body = json.dumps({"error": {
        "code": 403,
        "message": "SECRET-MESSAGE",
        "errors": [{"reason": "quotaExceeded", "domain": "global",
                    "message": "SECRET-DETAIL"}],
    }}).encode()
    src = _source()
    monkeypatch.setattr(gdrive.urllib.request, "urlopen", _http_error(403, body))
    with pytest.raises(RuntimeError) as excinfo:
        src._request("/files")
    message = str(excinfo.value)
    assert "quotaExceeded" in message
    # the body is never echoed: only whitelisted reasons are quoted
    assert "SECRET-MESSAGE" not in message
    assert "SECRET-DETAIL" not in message
    assert "test-token" not in message


def test_403_access_not_configured_hint(monkeypatch):
    body = json.dumps({"error": {
        "code": 403, "message": "denied",
        "errors": [{"reason": "accessNotConfigured"}],
    }}).encode()
    src = _source()
    monkeypatch.setattr(gdrive.urllib.request, "urlopen", _http_error(403, body))
    with pytest.raises(RuntimeError, match="Drive API is enabled"):
        src._request("/files")


def test_403_unknown_body_still_transient(monkeypatch):
    # a non-JSON body must not crash the mapping: only the code is quoted
    src = _source()
    monkeypatch.setattr(gdrive.urllib.request, "urlopen",
                        _http_error(403, b"<html>not json</html>"))
    with pytest.raises(RuntimeError, match="HTTP 403"):
        src._request("/files")


def test_429_and_500_map_to_transient(monkeypatch):
    for code in (429, 500, 503):
        src = _source()
        monkeypatch.setattr(gdrive.urllib.request, "urlopen", _http_error(code))
        with pytest.raises(RuntimeError, match=f"HTTP {code}"):
            src._request("/files")


def test_network_error_maps_to_runtime_error(monkeypatch):
    def boom(req, *a, **k):
        raise urllib.error.URLError("connection refused")

    src = _source()
    monkeypatch.setattr(gdrive.urllib.request, "urlopen", boom)
    with pytest.raises(RuntimeError, match="connection refused"):
        src._request("/files")


# ============================================================== headers/cap


class _FakeResponse:
    """A urlopen reply double: fixed body, chunked reads, context manager."""

    def __init__(self, body: bytes = b"{}"):
        self._body = body
        self.headers: dict = {}

    def read(self, n: int = -1) -> bytes:
        if n is None or n < 0:
            data, self._body = self._body, b""
            return data
        data, self._body = self._body[:n], self._body[n:]
        return data

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def test_request_url_params_headers_and_token_per_call(monkeypatch):
    captured: list = []

    def fake_urlopen(req, *a, **k):
        captured.append((req.full_url, dict(req.headers)))
        return _FakeResponse()

    monkeypatch.setattr(gdrive.urllib.request, "urlopen", fake_urlopen)
    calls = {"n": 0}

    def token():
        calls["n"] += 1
        return "test-token"

    src = gdrive.GDriveSource(token, ["folder1"])
    src._request("/files", {"q": "x", "pageSize": 200})
    src._request("/files")
    # the token is fetched per request: it is always fresh
    assert calls["n"] == 2
    url, headers = captured[0]
    assert url == "https://www.googleapis.com/drive/v3/files?q=x&pageSize=200"
    assert headers["Authorization"] == "Bearer test-token"
    assert headers["Accept"] == "application/json"
    assert headers["User-agent"] == gdrive.USER_AGENT
    assert captured[1][1]["Authorization"] == "Bearer test-token"


def test_download_cap_keeps_small_body(monkeypatch):
    monkeypatch.setattr(gdrive.urllib.request, "urlopen",
                        lambda req, *a, **k: _FakeResponse(b"hello"))
    src = _source(max_kb=1)
    body, _ = src._request("/files/file1", {"alt": "media"}, cap=True)
    assert body == b"hello"


def test_download_cap_aborts_oversized_stream(monkeypatch):
    class BigResponse:
        headers: dict = {}

        def read(self, n: int = -1) -> bytes:
            return b"x" * (n if n and n > 0 else 65536)

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    monkeypatch.setattr(gdrive.urllib.request, "urlopen",
                        lambda req, *a, **k: BigResponse())
    src = _source(max_kb=1)
    with pytest.raises(gdrive._FileTooLarge):
        src._request("/files/file1", {"alt": "media"}, cap=True)


def test_sync_resets_previous_docs():
    class LoopSource(ScriptedGDrive):
        def _request(self, path, params=None, cap=False):
            self.calls.append((path, params))
            if path == "/files":
                return (_listing([_file("file1", "a.md", size=1)]), {})
            return (b"a", {})

    src = LoopSource([])
    src.sync()
    src.sync()
    assert len(list(src.documents())) == 1
