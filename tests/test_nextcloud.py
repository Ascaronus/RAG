"""Nextcloud connector (rag.indexer.sources.nextcloud).

Fully offline: a scripted WebDAV fake (PROPFIND listings + GET bodies) is
substituted for urlopen the same way test_loki/test_bitbucket stub theirs.
The extractor layer is monkeypatched on the nextcloud module itself (the
module imports available_exts/extract at the top level, like s3).
"""
import base64
import urllib.error
import urllib.parse

import pytest

from rag.indexer.sources import nextcloud

BASE = "https://cloud.example.com"
USER = "testuser"
_DAV_PATH = "/remote.php/dav/files/" + USER
_DAV_BASE = BASE + _DAV_PATH

NC_ENV = {"NEXTCLOUD_URL": BASE,
          "NEXTCLOUD_USER": USER,
          "NEXTCLOUD_APP_PASSWORD": "fake-app-password",
          "NEXTCLOUD_PATHS": "/"}


# ---------------------------------------------------------------- helpers

class _FakeResponse:
    def __init__(self, body: bytes = b""):
        self._body = body

    def read(self) -> bytes:
        return self._body

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def _http_err(url: str, code: int) -> urllib.error.HTTPError:
    return urllib.error.HTTPError(url, code, "err", {}, None)


def _tail(url: str) -> str:
    """The unquoted path after the user's WebDAV base ("" -> "/")."""
    tail = urllib.parse.unquote(url[len(_DAV_BASE):])
    return tail if tail else "/"


def _header(headers: dict, name: str) -> str:
    """Case-insensitive header lookup (urllib capitalizes the names)."""
    for key, value in headers.items():
        if key.lower() == name.lower():
            return value
    raise KeyError(name)


def _xml(entries: list[dict]) -> str:
    """A DAV:multistatus PROPFIND body.

    Entry: {href, coll (bool -> <d:collection/>), size, lm, etag}.
    """
    parts = ['<?xml version="1.0" encoding="UTF-8"?>',
             '<d:multistatus xmlns:d="DAV:">']
    for e in entries:
        parts.append(f"<d:response><d:href>{e['href']}</d:href>"
                     "<d:propstat><d:prop>")
        if e.get("coll"):
            parts.append("<d:resourcetype><d:collection/></d:resourcetype>")
        else:
            parts.append("<d:resourcetype/>")
        if e.get("size") is not None:
            parts.append(f"<d:getcontentlength>{e['size']}</d:getcontentlength>")
        if e.get("lm"):
            parts.append(f"<d:getlastmodified>{e['lm']}</d:getlastmodified>")
        if e.get("etag"):
            parts.append(f"<d:getetag>{e['etag']}</d:getetag>")
        parts.append("</d:prop><d:status>HTTP/1.1 200 OK</d:status>"
                     "</d:propstat></d:response>")
    parts.append("</d:multistatus>")
    return "".join(parts)


class _FakeNC:
    """Scripted WebDAV stub: PROPFIND listings and GET bodies, no network.

    `propfind`: path -> XML body (str) or Exception to raise.
    `bodies`: path -> bytes or Exception to raise (a missing path raises
    RuntimeError — like a 404 on download, a soft skip).
    """

    def __init__(self, propfind=None, bodies=None):
        self.propfind = dict(propfind or {})
        self.bodies = dict(bodies or {})
        self.calls: list[dict] = []

    def __call__(self, req, *a, **k):
        method = req.get_method()
        url = req.full_url
        body = req.data
        self.calls.append({
            "method": method,
            "url": url,
            "headers": dict(req.headers),
            "body": body.decode() if body else None,
        })
        path = _tail(url)
        if method == "PROPFIND":
            item = self.propfind.get(path, "")
            if isinstance(item, Exception):
                raise item
            return _FakeResponse(item.encode() if isinstance(item, str)
                                 else item)
        item = self.bodies.get(path)
        if item is None:
            raise RuntimeError(f"NoSuchFile: {path}")
        if isinstance(item, Exception):
            raise item
        return _FakeResponse(item)

    def gets(self) -> list[dict]:
        return [c for c in self.calls if c["method"] == "GET"]


def _src(env_extra=None) -> nextcloud.NextcloudSource:
    env = dict(NC_ENV)
    if env_extra:
        env.update(env_extra)
    src = nextcloud.create(env)
    assert src is not None
    return src


def _mount(monkeypatch, fake: _FakeNC):
    monkeypatch.setattr(nextcloud.urllib.request, "urlopen", fake)
    return fake


# =================================================================== gate

def test_gate_requires_all_four():
    assert nextcloud.create({}) is None
    assert nextcloud.create({"NEXTCLOUD_URL": BASE}) is None
    assert nextcloud.create({"NEXTCLOUD_URL": BASE, "NEXTCLOUD_USER": USER}) is None
    assert nextcloud.create({"NEXTCLOUD_URL": BASE, "NEXTCLOUD_USER": USER,
                             "NEXTCLOUD_APP_PASSWORD": "p"}) is None
    assert nextcloud.create({**NC_ENV, "NEXTCLOUD_PATHS": " , "}) is None


def test_factory_attributes():
    src = nextcloud.create({**NC_ENV, "NEXTCLOUD_PATHS": "/Documents,/Projects"})
    assert src.name == "nextcloud"
    assert src.kind == "document"
    assert src.slug == "cloud.example.com"
    assert src.user == USER
    assert src.paths == ["/Documents", "/Projects"]
    assert src.max_kb == nextcloud.DEFAULT_MAX_FILE_KB
    assert src.dav == _DAV_BASE


def test_paths_normalized_and_deduped():
    src = nextcloud.create({**NC_ENV,
                            "NEXTCLOUD_PATHS": " //Documents// ,, /Documents, Documents/ "})
    assert src.paths == ["/Documents"]


def test_registered_in_registry():
    from rag.indexer.sources import create_source, source_names
    assert "nextcloud" in source_names()
    assert create_source("nextcloud", {}) is None


# ============================================================== MAX_FILE_KB

def test_max_file_kb_valid():
    assert _src({"NEXTCLOUD_MAX_FILE_KB": "7"}).max_kb == 7


def test_invalid_max_file_kb_falls_back_with_log(capsys):
    src = _src({"NEXTCLOUD_MAX_FILE_KB": "abc"})
    assert src.max_kb == nextcloud.DEFAULT_MAX_FILE_KB
    out = capsys.readouterr().out
    assert "invalid NEXTCLOUD_MAX_FILE_KB" in out
    assert nextcloud._max_file_kb("0") == nextcloud.DEFAULT_MAX_FILE_KB


# ================================================================ PROPFIND

def test_propfind_request_shape(monkeypatch):
    fake = _mount(monkeypatch, _FakeNC(propfind={"/": _xml([])}))
    _src().sync()
    call = fake.calls[0]
    assert call["method"] == "PROPFIND"
    assert call["url"] == _DAV_BASE + "/"
    assert _header(call["headers"], "Depth") == "1"
    assert _header(call["headers"], "Content-type") == "application/xml"
    assert call["body"] == nextcloud.PROPFIND_BODY


def test_basic_auth_header(monkeypatch):
    fake = _mount(monkeypatch, _FakeNC(propfind={"/": _xml([])}))
    _src().sync()
    expected = "Basic " + base64.b64encode(
        f"{USER}:fake-app-password".encode()).decode()
    assert _header(fake.calls[0]["headers"], "Authorization") == expected


def test_own_directory_response_is_skipped(monkeypatch):
    # the first response is the directory itself — it must not become a doc
    xml = _xml([
        {"href": _DAV_PATH + "/", "coll": True},
        {"href": _DAV_PATH + "/readme.md", "size": 6, "lm": "Mon, 01 Jan "
         "2026 00:00:00 GMT", "etag": '"e1"'},
    ])
    fake = _mount(monkeypatch, _FakeNC(propfind={"/": xml},
                                       bodies={"/readme.md": b"# Hi\n"}))
    src = _src()
    src.sync()
    docs = list(src.documents())
    assert [d.id for d in docs] == ["/readme.md"]


def test_collection_by_resourcetype_is_walked(monkeypatch):
    # a collection href WITHOUT a trailing slash, marked by resourcetype
    root = _xml([{"href": _DAV_PATH + "/", "coll": True},
                 {"href": _DAV_PATH + "/Sub", "coll": True}])
    sub = _xml([{"href": _DAV_PATH + "/Sub/", "coll": True},
                {"href": _DAV_PATH + "/Sub/a.md", "size": 2}])
    fake = _mount(monkeypatch, _FakeNC(propfind={"/": root, "/Sub": sub},
                                       bodies={"/Sub/a.md": b"content"}))
    src = _src()
    src.sync()
    assert [d.id for d in src.documents()] == ["/Sub/a.md"]


def test_collection_by_trailing_slash_is_walked(monkeypatch):
    # a collection WITHOUT <d:collection/> but with a trailing-slash href
    root = _xml([{"href": _DAV_PATH + "/", "coll": True},
                 {"href": _DAV_PATH + "/Sub/", "coll": False}])
    sub = _xml([{"href": _DAV_PATH + "/Sub/", "coll": True},
                {"href": _DAV_PATH + "/Sub/b.md", "size": 2}])
    fake = _mount(monkeypatch, _FakeNC(propfind={"/": root, "/Sub": sub},
                                       bodies={"/Sub/b.md": b"content"}))
    src = _src()
    src.sync()
    assert [d.id for d in src.documents()] == ["/Sub/b.md"]


def test_href_is_percent_decoded(monkeypatch):
    # the response hrefs are percent-encoded — the parser unquotes them
    xml = _xml([
        {"href": _DAV_PATH + "/", "coll": True},
        {"href": _DAV_PATH + "/My%20Docs/My%20Notes.md", "size": 4},
    ])
    fake = _mount(monkeypatch, _FakeNC(
        propfind={"/": xml},
        bodies={"/My Docs/My Notes.md": b"note"}))
    src = _src()
    src.sync()
    (doc,) = list(src.documents())
    assert doc.id == "/My Docs/My Notes.md"
    assert doc.url == BASE + "/f/My%20Docs/My%20Notes.md"


def test_recursive_breadth_first_walk(monkeypatch):
    root = _xml([{"href": _DAV_PATH + "/", "coll": True},
                 {"href": _DAV_PATH + "/A/", "coll": True},
                 {"href": _DAV_PATH + "/B/", "coll": True},
                 {"href": _DAV_PATH + "/top.md", "size": 2}])
    dir_a = _xml([{"href": _DAV_PATH + "/A/", "coll": True},
                  {"href": _DAV_PATH + "/A/a.md", "size": 2}])
    dir_b = _xml([{"href": _DAV_PATH + "/B/", "coll": True},
                  {"href": _DAV_PATH + "/B/b.md", "size": 2}])
    fake = _mount(monkeypatch, _FakeNC(
        propfind={"/": root, "/A": dir_a, "/B": dir_b},
        bodies={"/top.md": b"t", "/A/a.md": b"a", "/B/b.md": b"b"}))
    src = _src()
    src.sync()
    assert sorted(d.id for d in src.documents()) == ["/A/a.md", "/B/b.md",
                                                     "/top.md"]
    propfinds = [c["url"] for c in fake.calls if c["method"] == "PROPFIND"]
    assert len(propfinds) == 3   # one per directory, no repeats


# =================================================================== caps

def test_max_files_cap(monkeypatch, capsys):
    monkeypatch.setattr(nextcloud, "MAX_FILES", 2)
    xml = _xml([{"href": _DAV_PATH + "/", "coll": True},
                {"href": _DAV_PATH + "/a.md", "size": 2},
                {"href": _DAV_PATH + "/b.md", "size": 2},
                {"href": _DAV_PATH + "/c.md", "size": 2}])
    fake = _mount(monkeypatch, _FakeNC(
        propfind={"/": xml},
        bodies={"/a.md": b"a", "/b.md": b"b", "/c.md": b"c"}))
    src = _src()
    src.sync()
    assert len(list(src.documents())) == 2
    assert "file cap 2 reached" in capsys.readouterr().out


def test_max_folders_cap(monkeypatch, capsys):
    monkeypatch.setattr(nextcloud, "MAX_FOLDERS", 1)
    xml = _xml([{"href": _DAV_PATH + "/", "coll": True},
                {"href": _DAV_PATH + "/A/", "coll": True},
                {"href": _DAV_PATH + "/B/", "coll": True},
                {"href": _DAV_PATH + "/top.md", "size": 2}])
    fake = _mount(monkeypatch, _FakeNC(
        propfind={"/": xml}, bodies={"/top.md": b"t"}))
    src = _src()
    src.sync()
    # only the root is listed; the subdirectories stay unwalked
    assert [d.id for d in src.documents()] == ["/top.md"]
    propfinds = [c for c in fake.calls if c["method"] == "PROPFIND"]
    assert len(propfinds) == 1
    assert "folder cap 1 reached" in capsys.readouterr().out


# =============================================================== text files

def test_text_doc_fields_and_meta(monkeypatch):
    xml = _xml([
        {"href": _DAV_PATH + "/", "coll": True},
        {"href": _DAV_PATH + "/Documents/notes.md", "size": 14,
         "lm": "Mon, 01 Jan 2026 00:00:00 GMT", "etag": '"abc"'},
    ])
    fake = _mount(monkeypatch, _FakeNC(
        propfind={"/": xml},
        bodies={"/Documents/notes.md": b"# Title\n\ntext"}))
    src = _src()
    src.sync()
    (doc,) = list(src.documents())
    assert doc.id == "/Documents/notes.md"
    assert doc.title == "notes.md"
    assert doc.url == BASE + "/f/Documents/notes.md"
    assert doc.space == USER   # the storage root: the s3 "bucket" analogy
    assert doc.kind == "document"
    assert doc.text == "# Title\n\ntext"
    assert doc.meta["size"] == 14
    assert doc.meta["last_modified"] == "Mon, 01 Jan 2026 00:00:00 GMT"
    assert doc.meta["etag"] == '"abc"'


def test_doc_text_truncated(monkeypatch):
    monkeypatch.setattr(nextcloud, "MAX_DOC_CHARS", 10)
    xml = _xml([{"href": _DAV_PATH + "/", "coll": True},
                {"href": _DAV_PATH + "/big.md", "size": 100}])
    fake = _mount(monkeypatch, _FakeNC(
        propfind={"/": xml}, bodies={"/big.md": b"x" * 100}))
    src = _src()
    src.sync()
    (doc,) = list(src.documents())
    assert doc.text == "x" * 10


def test_binary_content_skipped(monkeypatch):
    xml = _xml([{"href": _DAV_PATH + "/", "coll": True},
                {"href": _DAV_PATH + "/blob.md", "size": 11}])
    fake = _mount(monkeypatch, _FakeNC(
        propfind={"/": xml}, bodies={"/blob.md": b"hello\x00world"}))
    src = _src()
    src.sync()
    assert list(src.documents()) == []


def test_empty_file_skipped(monkeypatch):
    xml = _xml([{"href": _DAV_PATH + "/", "coll": True},
                {"href": _DAV_PATH + "/empty.md", "size": 4}])
    fake = _mount(monkeypatch, _FakeNC(
        propfind={"/": xml}, bodies={"/empty.md": b"   \n "}))
    src = _src()
    src.sync()
    assert list(src.documents()) == []


def test_size_cap_checked_before_download(monkeypatch, capsys):
    # no body scripted: a download attempt would fail — the size gate must
    # stop the file before GET is ever called
    xml = _xml([{"href": _DAV_PATH + "/", "coll": True},
                {"href": _DAV_PATH + "/big.md", "size": 2000}])
    fake = _mount(monkeypatch, _FakeNC(propfind={"/": xml}, bodies={}))
    src = _src({"NEXTCLOUD_MAX_FILE_KB": "1"})
    src.sync()
    assert list(src.documents()) == []
    assert fake.gets() == []
    assert "larger than limit" in capsys.readouterr().out


def test_other_extension_skipped_without_download(monkeypatch, capsys):
    xml = _xml([{"href": _DAV_PATH + "/", "coll": True},
                {"href": _DAV_PATH + "/arch.zip", "size": 4}])
    fake = _mount(monkeypatch, _FakeNC(propfind={"/": xml}, bodies={}))
    src = _src()
    src.sync()
    assert list(src.documents()) == []
    assert fake.gets() == []
    assert "skipped types: .zip×1" in capsys.readouterr().out


# =========================================================== doc extraction

def test_pdf_extraction_and_meta(monkeypatch):
    # no trailing whitespace: the source strips the extracted text
    text = "extracted document text;" * 12   # over the default MIN_CHARS
    monkeypatch.setattr(nextcloud, "available_exts", lambda: {".pdf"})
    monkeypatch.setattr(nextcloud, "extract", lambda body, filename: text)
    xml = _xml([{"href": _DAV_PATH + "/", "coll": True},
                {"href": _DAV_PATH + "/spec.pdf", "size": 4}])
    fake = _mount(monkeypatch, _FakeNC(
        propfind={"/": xml}, bodies={"/spec.pdf": b"%PDF-1.4 fake"}))
    src = _src()
    src.sync()
    (doc,) = list(src.documents())
    assert doc.title == "spec.pdf"
    assert doc.text == text
    assert doc.meta["extractor"] == "pdf"
    assert doc.meta["chars"] == len(text)
    assert doc.meta["size"] == 4


def test_pdf_without_library_skipped_without_download(monkeypatch):
    monkeypatch.setattr(nextcloud, "available_exts", lambda: set())
    xml = _xml([{"href": _DAV_PATH + "/", "coll": True},
                {"href": _DAV_PATH + "/spec.pdf", "size": 4}])
    fake = _mount(monkeypatch, _FakeNC(propfind={"/": xml}, bodies={}))
    src = _src()
    src.sync()
    assert list(src.documents()) == []
    assert fake.gets() == []


def test_pdf_extractor_error_is_a_soft_skip(monkeypatch):
    def boom(body, filename):
        raise nextcloud.ExtractorError("corrupt file")

    monkeypatch.setattr(nextcloud, "available_exts", lambda: {".pdf"})
    monkeypatch.setattr(nextcloud, "extract", boom)
    xml = _xml([{"href": _DAV_PATH + "/", "coll": True},
                {"href": _DAV_PATH + "/broken.pdf", "size": 4}])
    fake = _mount(monkeypatch, _FakeNC(
        propfind={"/": xml}, bodies={"/broken.pdf": b"%PDF"}))
    src = _src()
    src.sync()  # must not raise
    assert list(src.documents()) == []


def test_pdf_shorter_than_min_chars_skipped(monkeypatch):
    monkeypatch.setattr(nextcloud, "available_exts", lambda: {".pdf"})
    monkeypatch.setattr(nextcloud, "extract", lambda body, filename: "too short")
    xml = _xml([{"href": _DAV_PATH + "/", "coll": True},
                {"href": _DAV_PATH + "/thin.pdf", "size": 4}])
    fake = _mount(monkeypatch, _FakeNC(
        propfind={"/": xml}, bodies={"/thin.pdf": b"%PDF"}))
    src = _src()
    src.sync()
    assert list(src.documents()) == []


# ================================================================= errors

def test_download_error_is_a_soft_skip(monkeypatch):
    # one unreachable file never blocks the cycle: the good file is indexed
    xml = _xml([{"href": _DAV_PATH + "/", "coll": True},
                {"href": _DAV_PATH + "/good.md", "size": 2},
                {"href": _DAV_PATH + "/bad.md", "size": 2}])
    fake = _mount(monkeypatch, _FakeNC(
        propfind={"/": xml}, bodies={"/good.md": b"ok"}))
    src = _src()
    src.sync()  # must not raise
    assert [d.id for d in src.documents()] == ["/good.md"]
    assert src._errors == []


def test_transient_propfind_blocks_prune(monkeypatch):
    # a listing failure on one root does not discard the docs of the other;
    # they are yielded before the prune-blocking raise
    good = _xml([{"href": _DAV_PATH + "/good/", "coll": True},
                 {"href": _DAV_PATH + "/good/ok.md", "size": 2}])
    fake = _mount(monkeypatch, _FakeNC(
        propfind={"/bad": _http_err(_DAV_BASE, 500), "/good": good},
        bodies={"/good/ok.md": b"ok"}))
    src = _src({"NEXTCLOUD_PATHS": "/bad,/good"})
    src.sync()  # must not raise
    assert len(src._errors) == 1
    docs = []
    with pytest.raises(RuntimeError, match="listing failures"):
        for d in src.documents():
            docs.append(d)
    assert [d.id for d in docs] == ["/good/ok.md"]


def test_401_maps_to_auth_error(monkeypatch):
    fake = _mount(monkeypatch, _FakeNC(
        propfind={"/": _http_err(_DAV_BASE, 401)}))
    src = _src()
    with pytest.raises(nextcloud.NextcloudAuthError,
                       match="NEXTCLOUD_APP_PASSWORD"):
        src.sync()


def test_403_maps_to_auth_error(monkeypatch):
    _mount(monkeypatch, _FakeNC(
        propfind={"/": _http_err(_DAV_BASE, 403)}))
    src = _src()
    with pytest.raises(nextcloud.NextcloudAuthError):
        src.sync()


def test_auth_error_mid_download_fails_the_cycle(monkeypatch):
    # a credential failure that surfaces during a download is not a soft skip
    xml = _xml([{"href": _DAV_PATH + "/", "coll": True},
                {"href": _DAV_PATH + "/notes.md", "size": 4}])
    _mount(monkeypatch, _FakeNC(
        propfind={"/": xml},
        bodies={"/notes.md": _http_err(_DAV_BASE + "/notes.md", 401)}))
    src = _src()
    with pytest.raises(nextcloud.NextcloudAuthError):
        src.sync()


def test_404_directory_skipped_with_log(monkeypatch, capsys):
    good = _xml([{"href": _DAV_PATH + "/good/", "coll": True},
                 {"href": _DAV_PATH + "/good/ok.md", "size": 2}])
    _mount(monkeypatch, _FakeNC(
        propfind={"/Missing": _http_err(_DAV_BASE, 404), "/good": good},
        bodies={"/good/ok.md": b"ok"}))
    src = _src({"NEXTCLOUD_PATHS": "/Missing,/good"})
    src.sync()
    out = capsys.readouterr().out
    assert "skipping" in out
    assert src._errors == []   # deterministic, not transient
    assert [d.id for d in src.documents()] == ["/good/ok.md"]


def test_sync_summary(capsys, monkeypatch):
    xml = _xml([{"href": _DAV_PATH + "/", "coll": True},
                {"href": _DAV_PATH + "/a.md", "size": 2},
                {"href": _DAV_PATH + "/img.png", "size": 2}])
    _mount(monkeypatch, _FakeNC(
        propfind={"/": xml}, bodies={"/a.md": b"ok"}))
    src = _src()
    src.sync()
    out = capsys.readouterr().out
    assert ("[nextcloud:cloud.example.com] files seen: 2, folders: 1, "
            "indexed: 1") in out


def test_sync_resets_previous_docs(monkeypatch):
    xml = _xml([{"href": _DAV_PATH + "/", "coll": True},
                {"href": _DAV_PATH + "/a.md", "size": 2}])
    _mount(monkeypatch, _FakeNC(
        propfind={"/": xml}, bodies={"/a.md": b"ok"}))
    src = _src()
    src.sync()
    src.sync()
    assert len(list(src.documents())) == 1