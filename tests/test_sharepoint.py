"""SharePoint connector (rag.indexer.sources.sharepoint).

Fully offline: a scripted Microsoft Graph fake (the token endpoint plus a
route table) is substituted for urlopen the same way test_nextcloud/
test_loki stub theirs. One monkeypatched urlopen covers both modules:
sharepoint and _graph reference the same urllib.request module object.
The extractor layer is monkeypatched on the sharepoint module (the module
imports available_exts/extract at the top level, like nextcloud).
"""
import json
import urllib.error
import urllib.parse

import pytest

from rag.indexer.sources import sharepoint

SITE = "contoso.sharepoint.com,sites,0123abcd-56ef-7890-abcd-ef1234567890"
SITE_QUOTED = urllib.parse.quote(SITE, safe="")
DRIVE_ID = "b1b2b3b4-0000-1111-2222-333344445555"
FOLDER_ID = "folder-1"

SP_ENV = {"SHAREPOINT_TENANT_ID": "tenant-1",
          "SHAREPOINT_CLIENT_ID": "client-1",
          "SHAREPOINT_CLIENT_SECRET": "fake-client-secret",
          "SHAREPOINT_SITES": SITE}


# ---------------------------------------------------------------- helpers

class _FakeResponse:
    def __init__(self, body: bytes = b"{}"):
        self._body = body

    def read(self) -> bytes:
        return self._body

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def _http_error(code: int) -> urllib.error.HTTPError:
    """An HTTPError(code) instance — for the route tables and payloads
    (the fake raises whatever Exception payload a route holds)."""
    return urllib.error.HTTPError("", code, "err", {}, None)


def _item(item_id: str, name: str, size: int = 10, folder: bool = False) -> dict:
    item = {"id": item_id, "name": name, "size": size,
            "lastModifiedDateTime": "2026-01-02T03:04:05Z",
            "webUrl": f"https://contoso.sharepoint.com/:x:/r/sites/{name}"}
    if folder:
        item["folder"] = {}
    return item


class _FakeGraph:
    """Scripted Microsoft Graph fake: the token endpoint plus a route table
    (url substring -> payload dict / bytes / Exception to raise). The first
    matching route wins, so specific routes must be added first. Every
    request is recorded for the URL/header assertions."""

    def __init__(self):
        self.token_payload: object = {"access_token": "fake-token",
                                      "expires_in": 3599}
        self.routes: list[tuple[str, object]] = []
        self.calls: list[dict] = []
        self.token_calls = 0

    def route(self, needle: str, payload: object) -> None:
        self.routes.append((needle, payload))

    def __call__(self, req, *a, **k):
        url = req.full_url
        body = req.data
        self.calls.append({"url": url, "method": req.get_method(),
                           "headers": dict(req.headers),
                           "body": body.decode() if body else None})
        if "login.microsoftonline.com" in url:
            self.token_calls += 1
            item = self.token_payload
        else:
            item = None
            for needle, payload in self.routes:
                if needle in url:
                    item = payload
                    break
            if item is None:
                raise AssertionError(f"unexpected request: {url}")
        if isinstance(item, Exception):
            raise item
        if isinstance(item, (bytes, bytearray)):
            return _FakeResponse(bytes(item))
        return _FakeResponse(json.dumps(item).encode())

    def paths(self) -> list[str]:
        return [c["url"] for c in self.calls
                if "login.microsoftonline.com" not in c["url"]]


def _drives_page(drives: list[tuple[str, str]], next_link: str = "") -> dict:
    page = {"value": [{"id": d, "name": n} for d, n in drives]}
    if next_link:
        page["@odata.nextLink"] = next_link
    return page


def _children_page(items: list[dict], next_link: str = "") -> dict:
    page = {"value": items}
    if next_link:
        page["@odata.nextLink"] = next_link
    return page


def _basic(fake: _FakeGraph, root_children=None, content=b"# Hi\n") -> _FakeGraph:
    """The minimal working scenario: one site, one drive, one file."""
    fake.route(f"/sites/{SITE_QUOTED}/drives",
               _drives_page([(DRIVE_ID, "Documents")]))
    fake.route("/content", content)
    fake.route("/children",
               _children_page(root_children if root_children is not None
                              else [_item("item-1", "notes.md")]))
    return fake


def _src(env_extra: dict | None = None) -> sharepoint.SharePointSource:
    env = dict(SP_ENV)
    if env_extra:
        env.update(env_extra)
    src = sharepoint.create(env)
    assert src is not None
    return src


def _mount(monkeypatch, fake: _FakeGraph) -> _FakeGraph:
    monkeypatch.setattr(sharepoint.urllib.request, "urlopen", fake)
    return fake


# =================================================================== gate

def test_gate_requires_everything():
    assert sharepoint.create({}) is None
    env = dict(SP_ENV)
    for key in ("SHAREPOINT_TENANT_ID", "SHAREPOINT_CLIENT_ID",
                "SHAREPOINT_CLIENT_SECRET", "SHAREPOINT_SITES"):
        partial = {k: v for k, v in env.items() if k != key}
        assert sharepoint.create(partial) is None, key
    assert sharepoint.create({**SP_ENV, "SHAREPOINT_SITES": " ; "}) is None


def test_gate_sites_split_on_semicolon_commas_survive():
    # Graph site ids contain commas — the separator is `;` (LOKI_QUERIES
    # precedent); dedup preserves order
    src = _src({"SHAREPOINT_SITES": f"{SITE};other-site;{SITE}"})
    assert src.sites == [SITE, "other-site"]


def test_gate_drives_filter_parsed():
    src = _src({"SHAREPOINT_DRIVES": "d1,d2,d1"})
    assert src.drives == ["d1", "d2"]
    assert _src().drives == []


def test_registered_in_registry():
    from rag.indexer.sources import create_source, source_names
    assert "sharepoint" in source_names()
    assert create_source("sharepoint", {}) is None


def test_slug_and_name():
    src = _src()
    assert src.name == "sharepoint"
    assert src.slug == "sharepoint"   # state key `sharepoint:sharepoint`
    assert src.kind == "document"


# ================================================================== token

def test_token_request_shape(monkeypatch):
    fake = _mount(monkeypatch, _FakeGraph())
    _basic(fake)
    _src().sync()
    token_call = fake.calls[0]
    assert token_call["url"] == ("https://login.microsoftonline.com/"
                                 "tenant-1/oauth2/v2.0/token")
    assert token_call["method"] == "POST"
    headers = {k.lower(): v for k, v in token_call["headers"].items()}
    assert headers["content-type"] == "application/x-www-form-urlencoded"
    assert headers["user-agent"] == sharepoint.USER_AGENT
    body = token_call["body"]
    assert "grant_type=client_credentials" in body
    assert "client_id=client-1" in body
    assert "scope=https%3A%2F%2Fgraph.microsoft.com%2F.default" in body


def test_token_fetched_once_per_cycle(monkeypatch):
    fake = _mount(monkeypatch, _FakeGraph())
    _basic(fake)
    src = _src({"SHAREPOINT_SITES": f"{SITE};other-site"})
    fake.route("/sites/other-site/drives", _drives_page([]))
    src.sync()
    assert fake.token_calls == 1


def test_token_http_error_wrapped_without_secret(monkeypatch):
    fake = _mount(monkeypatch, _FakeGraph())
    fake.token_payload = _http_error(400)
    with pytest.raises(sharepoint.SharePointAuthError,
                       match="SHAREPOINT_CLIENT_SECRET") as excinfo:
        _src().sync()
    assert "fake-client-secret" not in str(excinfo.value)
    assert "Files.Read.All" in str(excinfo.value)


def test_token_network_error_wrapped(monkeypatch):
    def boom(req, *a, **k):
        raise urllib.error.URLError("connection refused")
    monkeypatch.setattr(sharepoint.urllib.request, "urlopen", boom)
    with pytest.raises(sharepoint.SharePointAuthError,
                       match="connection refused"):
        _src().sync()


# ================================================================= drives

def test_site_id_quoted_in_path(monkeypatch):
    fake = _mount(monkeypatch, _FakeGraph())
    _basic(fake)
    _src().sync()
    drives_call = next(c for c in fake.calls if "/drives" in c["url"])
    assert SITE_QUOTED in drives_call["url"]   # commas percent-encoded
    assert "%2C" in drives_call["url"]


def test_drives_filter_applied(monkeypatch):
    fake = _mount(monkeypatch, _FakeGraph())
    fake.route(f"/sites/{SITE_QUOTED}/drives",
               _drives_page([(DRIVE_ID, "Documents"), ("other-drive", "Specs")]))
    fake.route("/content", b"ok")
    fake.route("/children", _children_page([_item("item-1", "a.md")]))
    src = _src({"SHAREPOINT_DRIVES": "other-drive"})
    src.sync()
    assert [d.meta["drive_id"] for d in src.documents()] == ["other-drive"]


def test_drives_nextlink_followed_verbatim(monkeypatch):
    fake = _mount(monkeypatch, _FakeGraph())
    next_link = ("https://graph.microsoft.com/v1.0/sites/x/drives"
                 "?$skiptoken=abc%3D%3D")
    fake.route(f"/sites/{SITE_QUOTED}/drives",
               _drives_page([("drive-a", "A")], next_link=next_link))
    fake.route("skiptoken", _drives_page([("drive-b", "B")]))
    fake.route("/content", b"ok")
    fake.route("/children", _children_page([]))
    src = _src()
    src.sync()
    # the children URLs also contain "/drives": filter by the site path
    drive_urls = [c["url"] for c in fake.calls
                  if "/sites/" in c["url"] and "/drives" in c["url"]]
    assert drive_urls == [f"https://graph.microsoft.com/v1.0/sites/"
                          f"{SITE_QUOTED}/drives", next_link]


# =================================================================== walk

def test_bfs_walk_and_doc_fields(monkeypatch):
    fake = _mount(monkeypatch, _FakeGraph())
    _basic(fake, content=b"# Title\n\ntext")
    src = _src()
    src.sync()
    (doc,) = list(src.documents())
    assert doc.id == f"{DRIVE_ID}:item-1"
    assert doc.title == "notes.md"
    assert doc.url == "https://contoso.sharepoint.com/:x:/r/sites/notes.md"
    assert doc.space == "Documents"
    assert doc.kind == "document"
    assert doc.text == "# Title\n\ntext"
    assert doc.meta == {"drive_id": DRIVE_ID, "drive_name": "Documents",
                        "path": "notes.md", "size": 10,
                        "modified": "2026-01-02T03:04:05Z"}


def test_space_falls_back_to_drive_id(monkeypatch):
    fake = _mount(monkeypatch, _FakeGraph())
    fake.route(f"/sites/{SITE_QUOTED}/drives", _drives_page([(DRIVE_ID, "")]))
    fake.route("/content", b"x")
    fake.route("/children", _children_page([_item("item-1", "a.txt")]))
    src = _src()
    src.sync()
    (doc,) = list(src.documents())
    assert doc.space == DRIVE_ID


def test_folder_recursion_and_path_meta(monkeypatch):
    fake = _mount(monkeypatch, _FakeGraph())
    quoted_folder = urllib.parse.quote(FOLDER_ID, safe="")
    fake.route(f"/sites/{SITE_QUOTED}/drives",
               _drives_page([(DRIVE_ID, "Documents")]))
    fake.route("/content", b"sub content")
    # specific route first: the folder's own children
    fake.route(f"items/{quoted_folder}/children",
               _children_page([_item("item-2", "a.md")]))
    fake.route("/children",
               _children_page([_item(FOLDER_ID, "Sub", folder=True),
                               _item("item-1", "top.md")]))
    src = _src()
    src.sync()
    docs = sorted(src.documents(), key=lambda d: d.meta["path"])
    assert [d.meta["path"] for d in docs] == ["Sub/a.md", "top.md"]
    folder_call = next(c for c in fake.calls
                       if f"items/{quoted_folder}/children" in c["url"])
    assert folder_call is not None


def test_children_nextlink_followed_verbatim(monkeypatch):
    fake = _mount(monkeypatch, _FakeGraph())
    next_link = ("https://graph.microsoft.com/v1.0/drives/d/root/children"
                 "?$skiptoken=zz%3D")
    fake.route(f"/sites/{SITE_QUOTED}/drives",
               _drives_page([(DRIVE_ID, "Documents")]))
    fake.route("/content", b"ok")
    # specific route first: the nextLink URL also contains "/root/children"
    fake.route("skiptoken", _children_page([_item("item-2", "b.txt")]))
    fake.route("/root/children",
               _children_page([_item("item-1", "a.txt")], next_link=next_link))
    src = _src()
    src.sync()
    assert sorted(d.title for d in src.documents()) == ["a.txt", "b.txt"]
    children_urls = [c["url"] for c in fake.calls if "/children" in c["url"]]
    assert next_link in children_urls


def test_content_request_carries_bearer_and_ua(monkeypatch):
    fake = _mount(monkeypatch, _FakeGraph())
    _basic(fake)
    _src().sync()
    content_call = next(c for c in fake.calls if "/content" in c["url"])
    headers = {k.lower(): v for k, v in content_call["headers"].items()}
    assert headers["authorization"] == "Bearer fake-token"
    assert headers["user-agent"] == sharepoint.USER_AGENT
    assert f"/drives/{DRIVE_ID}/items/item-1/content" in content_call["url"]


# ============================================================ per-file caps

def test_size_cap_checked_before_download(monkeypatch, capsys):
    fake = _mount(monkeypatch, _FakeGraph())
    _basic(fake, root_children=[_item("big", "huge.bin", size=3 * 1024 * 1024)])
    src = _src({"SHAREPOINT_MAX_FILE_KB": "1"})
    src.sync()
    assert list(src.documents()) == []
    assert not [u for u in fake.paths() if "/content" in u]
    assert "larger than limit" in capsys.readouterr().out


def test_max_file_kb_invalid_falls_back_with_log(capsys):
    src = _src({"SHAREPOINT_MAX_FILE_KB": "abc"})
    assert src.max_kb == sharepoint.DEFAULT_MAX_FILE_KB
    out = capsys.readouterr().out
    assert "invalid SHAREPOINT_MAX_FILE_KB" in out


def test_text_doc_truncated(monkeypatch):
    monkeypatch.setattr(sharepoint, "MAX_DOC_CHARS", 10)
    fake = _mount(monkeypatch, _FakeGraph())
    _basic(fake, content=b"x" * 100)
    src = _src()
    src.sync()
    (doc,) = list(src.documents())
    assert doc.text == "x" * 10


def test_binary_content_skipped(monkeypatch):
    fake = _mount(monkeypatch, _FakeGraph())
    _basic(fake, content=b"hello\x00world")
    src = _src()
    src.sync()
    assert list(src.documents()) == []


def test_empty_file_skipped(monkeypatch):
    fake = _mount(monkeypatch, _FakeGraph())
    _basic(fake, content=b"   \n ")
    src = _src()
    src.sync()
    assert list(src.documents()) == []


def test_other_extension_skipped_without_download(monkeypatch, capsys):
    fake = _mount(monkeypatch, _FakeGraph())
    _basic(fake, root_children=[_item("zip", "arch.zip")])
    src = _src()
    src.sync()
    assert list(src.documents()) == []
    assert not [u for u in fake.paths() if "/content" in u]
    assert "skipped types: .zip" in capsys.readouterr().out


# ========================================================= doc extraction

def test_pdf_extraction_and_meta(monkeypatch):
    text = "extracted document text;" * 12   # over the default MIN_CHARS
    monkeypatch.setattr(sharepoint, "available_exts", lambda: {".pdf"})
    monkeypatch.setattr(sharepoint, "extract", lambda body, filename: text)
    fake = _mount(monkeypatch, _FakeGraph())
    _basic(fake, root_children=[_item("spec", "spec.pdf")], content=b"%PDF fake")
    src = _src()
    src.sync()
    (doc,) = list(src.documents())
    assert doc.title == "spec.pdf"
    assert doc.text == text
    assert doc.meta["extractor"] == "pdf"
    assert doc.meta["chars"] == len(text)


def test_pdf_without_library_skipped_without_download(monkeypatch):
    monkeypatch.setattr(sharepoint, "available_exts", lambda: set())
    fake = _mount(monkeypatch, _FakeGraph())
    _basic(fake, root_children=[_item("spec", "spec.pdf")])
    src = _src()
    src.sync()
    assert list(src.documents()) == []
    assert not [u for u in fake.paths() if "/content" in u]


def test_pdf_extractor_error_is_a_soft_skip(monkeypatch):
    def boom(body, filename):
        raise sharepoint.ExtractorError("corrupt file")
    monkeypatch.setattr(sharepoint, "available_exts", lambda: {".pdf"})
    monkeypatch.setattr(sharepoint, "extract", boom)
    fake = _mount(monkeypatch, _FakeGraph())
    _basic(fake, root_children=[_item("bad", "broken.pdf")], content=b"%PDF")
    src = _src()
    src.sync()  # must not raise
    assert list(src.documents()) == []


def test_pdf_shorter_than_min_chars_skipped(monkeypatch):
    monkeypatch.setattr(sharepoint, "available_exts", lambda: {".pdf"})
    monkeypatch.setattr(sharepoint, "extract", lambda body, filename: "too short")
    fake = _mount(monkeypatch, _FakeGraph())
    _basic(fake, root_children=[_item("thin", "thin.pdf")], content=b"%PDF")
    src = _src()
    src.sync()
    assert list(src.documents()) == []


def test_download_error_is_a_soft_skip(monkeypatch):
    # one unreachable file never blocks the cycle: the good file is indexed
    fake = _mount(monkeypatch, _FakeGraph())
    fake.route(f"/sites/{SITE_QUOTED}/drives",
               _drives_page([(DRIVE_ID, "Documents")]))
    fake.route("items/bad-id/content", RuntimeError("SharePoint: content HTTP 500"))
    fake.route("/children",
               _children_page([_item("bad-id", "bad.md"),
                               _item("good-id", "good.md")]))
    fake.route("/content", b"ok")
    src = _src()
    src.sync()  # must not raise
    assert [d.id for d in src.documents()] == [f"{DRIVE_ID}:good-id"]
    assert src._errors == []


def test_auth_error_mid_download_fails_the_cycle(monkeypatch):
    fake = _mount(monkeypatch, _FakeGraph())
    # the error route first: the first match wins over _basic's content route
    fake.route("/content", _http_error(401))
    _basic(fake)
    src = _src()
    with pytest.raises(sharepoint.SharePointAuthError,
                       match="SHAREPOINT_CLIENT_SECRET"):
        src.sync()


# ================================================================= errors

def test_auth_error_403_wrapped_with_env_names(monkeypatch):
    fake = _mount(monkeypatch, _FakeGraph())
    fake.route(f"/sites/{SITE_QUOTED}/drives", _http_error(403))
    with pytest.raises(sharepoint.SharePointAuthError) as excinfo:
        _src().sync()
    message = str(excinfo.value)
    assert "SHAREPOINT_TENANT_ID" in message
    assert "SHAREPOINT_CLIENT_SECRET" in message
    assert "Files.Read.All" in message


def test_404_site_skipped_with_log(monkeypatch, capsys):
    fake = _mount(monkeypatch, _FakeGraph())
    fake.route("/sites/bad-site/drives", _http_error(404))
    fake.route(f"/sites/{SITE_QUOTED}/drives",
               _drives_page([(DRIVE_ID, "Documents")]))
    fake.route("/content", b"ok")
    fake.route("/children", _children_page([_item("item-1", "a.txt")]))
    src = _src({"SHAREPOINT_SITES": "bad-site;" + SITE})
    src.sync()
    out = capsys.readouterr().out
    assert "skipping site" in out
    assert src._errors == []   # deterministic, not transient
    assert len(list(src.documents())) == 1


def test_404_folder_skipped(monkeypatch, capsys):
    fake = _mount(monkeypatch, _FakeGraph())
    quoted_folder = urllib.parse.quote(FOLDER_ID, safe="")
    fake.route(f"/sites/{SITE_QUOTED}/drives",
               _drives_page([(DRIVE_ID, "Documents")]))
    fake.route("/content", b"ok")
    fake.route(f"items/{quoted_folder}/children", _http_error(404))
    fake.route("/children",
               _children_page([_item(FOLDER_ID, "Gone", folder=True),
                               _item("item-1", "top.md")]))
    src = _src()
    src.sync()
    out = capsys.readouterr().out
    assert "skipping folder" in out
    assert src._errors == []
    assert [d.meta["path"] for d in src.documents()] == ["top.md"]


def test_transient_blocks_prune(monkeypatch):
    # the docs collected before the failure are yielded first, then the
    # prune-blocking raise
    fake = _mount(monkeypatch, _FakeGraph())
    fake.route(f"/sites/{SITE_QUOTED}/drives",
               _drives_page([(DRIVE_ID, "Documents")]))
    fake.route("/children", _http_error(500))
    src = _src()
    src.sync()  # must not raise here
    assert len(src._errors) == 1
    docs = []
    with pytest.raises(RuntimeError, match="listing failures"):
        for d in src.documents():
            docs.append(d)
    assert docs == []


def test_transient_keeps_other_sites_working():
    # a transient failure on one site does not discard the walk of the others;
    # the error is collected (prune-blocking) but the good site is indexed
    src = _src({"SHAREPOINT_SITES": "bad-site;" + SITE})

    def fake_list_drives(site):
        if site == "bad-site":
            raise RuntimeError("Microsoft Graph: HTTP 500")
        return [{"id": DRIVE_ID, "name": "Documents"}]

    src._list_drives = fake_list_drives
    walked = []
    src._walk = lambda drive_id, drive_name, *a, **k: walked.append(drive_id)
    src.sync()
    assert len(src._errors) == 1
    assert walked == [DRIVE_ID]   # the good site was walked


def test_secret_never_in_errors_or_logs(monkeypatch, capsys):
    fake = _mount(monkeypatch, _FakeGraph())
    fake.route(f"/sites/{SITE_QUOTED}/drives", _http_error(500))
    src = _src()
    src.sync()  # transient: collected
    assert all("fake-client-secret" not in e for e in src._errors)
    out = capsys.readouterr().out
    assert "fake-client-secret" not in out
    with pytest.raises(RuntimeError) as excinfo:
        list(src.documents())
    assert "fake-client-secret" not in str(excinfo.value)


# =================================================================== caps

def test_max_files_cap(monkeypatch, capsys):
    monkeypatch.setattr(sharepoint, "MAX_FILES", 2)
    fake = _mount(monkeypatch, _FakeGraph())
    _basic(fake, root_children=[_item("f1", "a.txt"), _item("f2", "b.txt"),
                                _item("f3", "c.txt")])
    src = _src()
    src.sync()
    assert len(list(src.documents())) == 2
    assert "file cap 2 reached" in capsys.readouterr().out


def test_max_folders_cap(monkeypatch, capsys):
    monkeypatch.setattr(sharepoint, "MAX_FOLDERS", 1)
    fake = _mount(monkeypatch, _FakeGraph())
    fake.route(f"/sites/{SITE_QUOTED}/drives",
               _drives_page([(DRIVE_ID, "Documents")]))
    fake.route("/content", b"ok")
    fake.route("/children",
               _children_page([_item(FOLDER_ID, "Sub", folder=True),
                               _item("item-1", "top.md")]))
    src = _src()
    src.sync()
    # only the root was listed: the subdirectory stayed unwalked
    assert [d.meta["path"] for d in src.documents()] == ["top.md"]
    children_calls = [u for u in fake.paths() if "/children" in u]
    assert len(children_calls) == 1
    assert "folder cap 1 reached" in capsys.readouterr().out


# ================================================================ summary

def test_sync_summary(monkeypatch, capsys):
    fake = _mount(monkeypatch, _FakeGraph())
    _basic(fake)
    src = _src()
    src.sync()
    out = capsys.readouterr().out
    assert ("[sharepoint:sharepoint] sites 1, drives 1, files 1, docs 1, "
            "errors 0") in out


def test_sync_resets_previous_docs(monkeypatch):
    fake = _mount(monkeypatch, _FakeGraph())
    _basic(fake)
    src = _src()
    src.sync()
    src.sync()
    assert len(list(src.documents())) == 1