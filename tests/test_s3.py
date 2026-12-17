"""S3/MinIO source (rag.indexer.sources.s3).

Fully offline: a scripted fake client (listing pages + object bodies) is
substituted for boto3, and the boto3 module itself is faked/removed via
sys.modules monkeypatching for the factory tests — the tests never need
the network and never assume whether the real boto3 is installed. The
extractor layer is monkeypatched on the s3 module itself (the module
imports available_exts/extract at the top level, like local_files).
"""
import io
import sys
import types
from datetime import datetime, timezone

import pytest

from rag.indexer.sources import s3

# ---------------------------------------------------------------- helpers


def _item(key: str, size: int, last_modified=None, etag: str | None = None) -> dict:
    if last_modified is None:
        last_modified = datetime(2026, 12, 1, 12, 0, 0, tzinfo=timezone.utc)
    return {"Key": key, "Size": size, "LastModified": last_modified,
            "ETag": etag if etag is not None else f'"{key}"'}


def _page(items: list[dict], truncated: bool = False,
          token: str | None = None) -> dict:
    page = {"Contents": items, "IsTruncated": truncated}
    if token is not None:
        page["NextContinuationToken"] = token
    return page


class FakeClient:
    """S3 client in the boto3 shape, scripted per call — no network.

    `pages`: one listing reply per list_objects_v2 call (in order); when
    exhausted the listing answers an empty page. `bodies`: key -> bytes or
    file-like for get_object. `listing_error`: raised on every list call.
    `get_errors`: keys whose get_object raises. All calls are recorded.
    """

    def __init__(self, pages=None, bodies=None, listing_error=None,
                 get_errors=(), loop: bool = False):
        self.pages = list(pages or [])
        self._initial_pages = list(self.pages)
        self.loop = loop
        self.bodies = dict(bodies or {})
        self.listing_error = listing_error
        self.get_errors = set(get_errors)
        self.list_calls: list[dict] = []
        self.get_calls: list[dict] = []

    def list_objects_v2(self, **kwargs):
        self.list_calls.append(kwargs)
        if self.listing_error is not None:
            raise self.listing_error
        if self.pages:
            return self.pages.pop(0)
        if self.loop and self._initial_pages:
            return self._initial_pages[0]  # idempotent listing for re-sync tests
        return {"Contents": [], "IsTruncated": False}

    def get_object(self, **kwargs):
        self.get_calls.append(kwargs)
        key = kwargs["Key"]
        if key in self.get_errors:
            raise RuntimeError(f"SlowDown: {key}")
        if key not in self.bodies:
            raise RuntimeError(f"NoSuchKey: {key}")
        return {"Body": self.bodies[key]}


def _src(client, targets=(("bkt", ""),), max_kb=None, max_objects=None):
    kwargs = {}
    if max_kb is not None:
        kwargs["max_kb"] = max_kb
    if max_objects is not None:
        kwargs["max_objects"] = max_objects
    return s3.S3Source(client, list(targets), **kwargs)


@pytest.fixture
def fake_boto3(monkeypatch):
    """A fake boto3 module in sys.modules: create() never touches the network.
    Works whether or not the real boto3 is installed (setitem restores it)."""
    module = types.ModuleType("boto3")
    module.calls: list[tuple[str, dict]] = []
    module.client_obj = FakeClient()

    def fake_client(service, **kwargs):
        module.calls.append((service, kwargs))
        return module.client_obj

    module.client = fake_client
    monkeypatch.setitem(sys.modules, "boto3", module)
    return module


# =================================================================== gate


def test_gate_without_buckets():
    assert s3.create({}) is None
    assert s3.create({"RAG_S3_BUCKETS": ""}) is None
    assert s3.create({"RAG_S3_BUCKETS": " , "}) is None


def test_gate_runs_before_the_boto3_import(monkeypatch):
    # no entry: the source is not created even when boto3 cannot be imported
    monkeypatch.setitem(sys.modules, "boto3", None)
    assert s3.create({}) is None


def test_parse_targets_normalizes_dedups_and_drops_junk():
    targets = s3._parse_targets(
        " bkt1/pre/ , bkt1 , , bkt1/pre, bkt2/pre2 ,bkt1,/bkt3/"
    )
    assert targets == [("bkt1", "pre"), ("bkt1", ""), ("bkt2", "pre2"),
                       ("bkt3", "")]


def test_registered_in_registry():
    # importing this module registered the factory (the package __init__ is
    # not touched by design: the s3 import stays opt-in until wired up)
    from rag.indexer.sources import registry
    assert "s3" in registry._REGISTRY


# =============================================================== factory


def test_factory_builds_source_with_fake_boto3(fake_boto3):
    src = s3.create({
        "RAG_S3_BUCKETS": "bkt/pre",
        "RAG_S3_ENDPOINT_URL": "https://minio.local:9000",
    })
    assert src is not None
    assert src.name == "s3"
    assert src.kind == "document"
    assert src.slug == "minio.local:9000"   # state key s3:<endpoint host>
    assert src.targets == [("bkt", "pre")]
    assert src.max_kb == s3.DEFAULT_MAX_FILE_KB
    assert src.max_objects == s3.DEFAULT_MAX_OBJECTS
    (service, kwargs), = fake_boto3.calls
    assert service == "s3"
    assert kwargs["endpoint_url"] == "https://minio.local:9000"
    assert "region_name" not in kwargs       # unset values are not passed
    assert "aws_access_key_id" not in kwargs
    assert "aws_secret_access_key" not in kwargs


def test_factory_slug_is_aws_without_endpoint(fake_boto3):
    src = s3.create({"RAG_S3_BUCKETS": "bkt"})
    assert src.slug == "aws"
    _, kwargs = fake_boto3.calls[0]
    assert "endpoint_url" not in kwargs


def test_factory_passes_region_and_credentials_when_set(fake_boto3):
    s3.create({
        "RAG_S3_BUCKETS": "bkt",
        "RAG_S3_REGION": "eu-central-1",
        "AWS_ACCESS_KEY_ID": "AK",
        "AWS_SECRET_ACCESS_KEY": "SK",
    })
    _, kwargs = fake_boto3.calls[0]
    assert kwargs["region_name"] == "eu-central-1"
    assert kwargs["aws_access_key_id"] == "AK"
    assert kwargs["aws_secret_access_key"] == "SK"


def test_factory_max_file_kb_parsed_and_invalid_falls_back(fake_boto3):
    assert s3.create({"RAG_S3_BUCKETS": "bkt", "RAG_S3_MAX_FILE_KB": "7"}).max_kb == 7
    assert s3.create({"RAG_S3_BUCKETS": "bkt",
                      "RAG_S3_MAX_FILE_KB": "abc"}).max_kb == s3.DEFAULT_MAX_FILE_KB
    assert s3.create({"RAG_S3_BUCKETS": "bkt",
                      "RAG_S3_MAX_FILE_KB": "0"}).max_kb == s3.DEFAULT_MAX_FILE_KB


def test_factory_max_objects_parsed_and_invalid_falls_back(fake_boto3):
    assert s3.create({"RAG_S3_BUCKETS": "bkt", "RAG_S3_MAX_OBJECTS": "10"}).max_objects == 10
    assert s3.create({"RAG_S3_BUCKETS": "bkt",
                      "RAG_S3_MAX_OBJECTS": "x"}).max_objects == s3.DEFAULT_MAX_OBJECTS


def test_factory_without_boto3_raises_clear_error(monkeypatch):
    # None in sys.modules makes `import boto3` raise ImportError even when
    # the real package is installed: the test works in both environments
    monkeypatch.setitem(sys.modules, "boto3", None)
    with pytest.raises(RuntimeError, match="boto3"):
        s3.create({"RAG_S3_BUCKETS": "bkt"})


# ============================================================== branching


def test_text_object_doc_fields():
    body = b"print('hello')\n"
    client = FakeClient(
        pages=[_page([_item("src/app.py", len(body))])],
        bodies={"src/app.py": body},
    )
    src = _src(client)
    src.sync()
    (doc,) = list(src.documents())
    assert doc.id == "s3://bkt/src/app.py"
    assert doc.title == "app.py"
    assert doc.url == doc.id          # S3 objects have no web URL
    assert doc.space == "bkt"
    assert doc.kind == "document"
    assert doc.text == "print('hello')\n"
    assert doc.meta["bucket"] == "bkt"
    assert doc.meta["key"] == "src/app.py"
    assert doc.meta["size"] == len(body)
    assert "T" in doc.meta["last_modified"]   # ISO-8601 UTC
    assert doc.meta["etag"] == '"src/app.py"'
    assert "extractor" not in doc.meta  # meta.extractor is documents only


def test_document_extraction_and_meta(monkeypatch):
    # no trailing whitespace: the source strips the extracted text
    text = "extracted document text;" * 12  # over the default MIN_CHARS
    monkeypatch.setattr(s3, "available_exts", lambda: {".pdf"})
    monkeypatch.setattr(s3, "extract", lambda body, filename: text)
    body = b"%PDF-1.4 fake bytes"
    client = FakeClient(
        pages=[_page([_item("docs/spec.pdf", len(body))])],
        bodies={"docs/spec.pdf": body},
    )
    src = _src(client)
    src.sync()
    (doc,) = list(src.documents())
    assert doc.title == "spec.pdf"
    assert doc.text == text
    assert doc.meta["extractor"] == "pdf"
    assert doc.meta["chars"] == len(text)
    assert doc.meta["size"] == len(body)


def test_document_without_library_skipped_without_download(monkeypatch):
    monkeypatch.setattr(s3, "available_exts", lambda: set())
    client = FakeClient(pages=[_page([_item("spec.pdf", 10)])])
    src = _src(client)
    src.sync()  # must not raise
    assert list(src.documents()) == []
    assert client.get_calls == []      # no download without a library


def test_document_shorter_than_min_chars_skipped(monkeypatch):
    monkeypatch.setattr(s3, "available_exts", lambda: {".pdf"})
    monkeypatch.setattr(s3, "extract", lambda body, filename: "too short")
    client = FakeClient(
        pages=[_page([_item("thin.pdf", 4)])],
        bodies={"thin.pdf": b"%PDF"},
    )
    src = _src(client)
    src.sync()
    assert list(src.documents()) == []


def test_document_extractor_error_skipped(monkeypatch):
    def boom(body, filename):
        raise s3.ExtractorError("corrupt file")

    monkeypatch.setattr(s3, "available_exts", lambda: {".pdf"})
    monkeypatch.setattr(s3, "extract", boom)
    client = FakeClient(
        pages=[_page([_item("broken.pdf", 4)])],
        bodies={"broken.pdf": b"%PDF"},
    )
    src = _src(client)
    src.sync()  # must not raise
    assert list(src.documents()) == []


def test_binary_content_skipped():
    client = FakeClient(
        pages=[_page([_item("blob.md", 11)])],
        bodies={"blob.md": b"hello\x00world"},
    )
    src = _src(client)
    src.sync()
    assert list(src.documents()) == []


def test_empty_object_skipped():
    client = FakeClient(
        pages=[_page([_item("empty.md", 4)])],
        bodies={"empty.md": b"   \n "},
    )
    src = _src(client)
    src.sync()
    assert list(src.documents()) == []


def test_oversized_skipped_before_download():
    # no body scripted: a download attempt would fail — the size gate must
    # stop the object before get_object is ever called
    client = FakeClient(pages=[_page([_item("big.md", 5000)])])
    src = _src(client, max_kb=1)
    src.sync()  # must not raise
    assert list(src.documents()) == []
    assert client.get_calls == []


def test_other_extension_skipped_without_download():
    client = FakeClient(pages=[_page([_item("img.png", 8), _item("arch.zip", 4)])])
    src = _src(client)
    src.sync()
    assert list(src.documents()) == []
    assert client.get_calls == []


def test_text_truncated_to_max_doc_chars(monkeypatch):
    monkeypatch.setattr(s3, "MAX_DOC_CHARS", 10)
    body = b"x" * 100
    client = FakeClient(
        pages=[_page([_item("big.md", len(body))])],
        bodies={"big.md": body},
    )
    src = _src(client)
    src.sync()
    (doc,) = list(src.documents())
    assert doc.text == "x" * 10


def test_body_file_like_is_read():
    body = b"content here"
    client = FakeClient(
        pages=[_page([_item("a.txt", len(body))])],
        bodies={"a.txt": io.BytesIO(body)},
    )
    src = _src(client)
    src.sync()
    (doc,) = list(src.documents())
    assert doc.text == "content here"


def test_last_modified_string_passthrough():
    client = FakeClient(
        pages=[_page([
            _item("a.md", 1, last_modified="2026-12-01T00:00:00Z", etag="etag-1"),
        ])],
        bodies={"a.md": b"x"},
    )
    src = _src(client)
    src.sync()
    (doc,) = list(src.documents())
    assert doc.meta["last_modified"] == "2026-12-01T00:00:00Z"
    assert doc.meta["etag"] == "etag-1"


# ============================================== listing: pages / caps / keys


def test_listing_pagination_two_pages():
    p1 = _page([_item("a.md", 1)], truncated=True, token="t1")
    p2 = _page([_item("b.md", 1)])
    client = FakeClient(pages=[p1, p2], bodies={"a.md": b"a", "b.md": b"b"})
    src = _src(client)
    src.sync()
    assert {d.title for d in src.documents()} == {"a.md", "b.md"}
    assert len(client.list_calls) == 2
    assert client.list_calls[0]["MaxKeys"] == 1000
    assert "ContinuationToken" not in client.list_calls[0]
    assert client.list_calls[1]["ContinuationToken"] == "t1"


def test_listing_passes_bucket_and_prefix():
    client = FakeClient(pages=[_page([])])
    src = _src(client, targets=[("bkt", "docs/specs")])
    src.sync()
    assert client.list_calls[0]["Bucket"] == "bkt"
    assert client.list_calls[0]["Prefix"] == "docs/specs"


def test_max_objects_stops_pagination():
    p1 = _page([_item("a.md", 1)], truncated=True, token="t1")
    p2 = _page([_item("b.md", 1)])
    client = FakeClient(pages=[p1, p2], bodies={"a.md": b"a"})
    src = _src(client, max_objects=1)
    src.sync()
    assert len(list(src.documents())) == 1
    assert len(client.list_calls) == 1   # cap reached: no second page


def test_max_objects_truncates_oversized_page():
    entries = [_item(f"f{i}.md", 1) for i in range(10)]
    client = FakeClient(
        pages=[_page(entries)],
        bodies={f"f{i}.md": b"x" for i in range(10)},
    )
    src = _src(client, max_objects=3)
    src.sync()
    assert len(list(src.documents())) == 3


def test_folder_keys_are_skipped():
    client = FakeClient(
        pages=[_page([_item("dir/", 0), _item("dir/a.md", 2)])],
        bodies={"dir/a.md": b"ok"},
    )
    src = _src(client)
    src.sync()
    assert [d.title for d in src.documents()] == ["a.md"]
    assert client.get_calls == [{"Bucket": "bkt", "Key": "dir/a.md"}]


def test_multiple_targets_are_listed():
    # with a prefix the listing returns full keys ("pre/b.md"), so the id
    # carries the prefix as part of the key
    client = FakeClient(
        pages=[_page([_item("a.md", 1)]), _page([_item("pre/b.md", 1)])],
        bodies={"a.md": b"a", "pre/b.md": b"b"},
    )
    src = _src(client, targets=[("bkt1", ""), ("bkt2", "pre")])
    src.sync()
    docs = list(src.documents())
    assert {d.id for d in docs} == {"s3://bkt1/a.md", "s3://bkt2/pre/b.md"}
    assert client.list_calls[0]["Bucket"] == "bkt1"
    assert client.list_calls[1]["Bucket"] == "bkt2"
    assert client.list_calls[1]["Prefix"] == "pre"


# ================================================================= errors


def test_listing_error_blocks_prune():
    client = FakeClient(listing_error=RuntimeError("connection refused"))
    src = _src(client)
    src.sync()  # must not raise: the failure is collected
    with pytest.raises(RuntimeError, match="listing failures"):
        list(src.documents())


def test_listing_error_keeps_docs_of_other_targets():
    class TwoTargetsClient(FakeClient):
        def list_objects_v2(self, **kwargs):
            self.list_calls.append(kwargs)
            if kwargs["Bucket"] == "bad":
                raise RuntimeError("connection refused")
            return {"Contents": [_item("a.md", 1)], "IsTruncated": False}

    client = TwoTargetsClient(bodies={"a.md": b"a"})
    src = _src(client, targets=[("bad", ""), ("good", "")])
    src.sync()
    # the good target's docs are yielded before the prune-blocking raise
    docs = []
    with pytest.raises(RuntimeError, match="listing failures"):
        for d in src.documents():
            docs.append(d)
    assert [d.id for d in docs] == ["s3://good/a.md"]


def test_get_object_error_skips_object_without_raising():
    client = FakeClient(
        pages=[_page([_item("good.md", 2), _item("bad.md", 2)])],
        bodies={"good.md": b"ok"},
        get_errors=["bad.md"],
    )
    src = _src(client)
    src.sync()
    docs = list(src.documents())  # must not raise: objects are soft skips
    assert [d.title for d in docs] == ["good.md"]


def test_sync_resets_previous_docs():
    client = FakeClient(
        pages=[_page([_item("a.md", 1)])],
        bodies={"a.md": b"a"},
        loop=True,
    )
    src = _src(client)
    src.sync()
    src.sync()
    assert len(list(src.documents())) == 1
