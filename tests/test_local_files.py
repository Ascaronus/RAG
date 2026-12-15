"""Local files source (rag.indexer.sources.local_files).

Runs on temporary files (tmp_path), no network. The extractor layer is
monkeypatched on the local_files module itself (the module imports
available_exts/extract/MIN_CHARS/SUPPORTED_EXTS at the top level, like
youtrack_att), so the tests never need the real PDF/Office libraries.
"""
import os

from rag.indexer.sources import local_files

# =================================================================== gate


def test_gate_without_paths():
    assert local_files.create({}) is None
    assert local_files.create({"RAG_LOCAL_PATHS": " , "}) is None
    assert local_files.create({"RAG_LOCAL_PATHS": ""}) is None


def test_gate_creates_source_with_fields(tmp_path):
    src = local_files.create({"RAG_LOCAL_PATHS": str(tmp_path)})
    assert src is not None
    assert src.name == "local"
    assert src.kind == "document"
    assert src.slug == "local"
    assert src.paths == [str(tmp_path)]
    assert src.max_kb == local_files.DEFAULT_MAX_FILE_KB


def test_invalid_max_file_kb_falls_back_to_default():
    src = local_files.create({
        "RAG_LOCAL_PATHS": "/nowhere",
        "RAG_LOCAL_MAX_FILE_KB": "abc",
    })
    assert src is not None
    assert src.max_kb == local_files.DEFAULT_MAX_FILE_KB


def test_max_file_kb_parsed_from_env(tmp_path):
    src = local_files.create({
        "RAG_LOCAL_PATHS": str(tmp_path),
        "RAG_LOCAL_MAX_FILE_KB": "7",
    })
    assert src.max_kb == 7


# ============================================================== text files


def test_text_file_doc_fields(tmp_path):
    body = "# Hello\n\nworld"
    path = tmp_path / "readme.md"
    path.write_text(body, encoding="utf-8")
    src = local_files.create({"RAG_LOCAL_PATHS": str(path)})
    src.sync()
    (doc,) = list(src.documents())
    abspath = os.path.abspath(str(path))
    assert doc.id == abspath          # stable state key
    assert doc.title == "readme.md"
    assert doc.url == abspath         # local files have no web URL
    assert doc.text == body           # as-is, no headers prepended
    assert doc.space == ""
    assert doc.kind == "document"
    assert doc.meta["file"] == abspath
    assert doc.meta["size"] == len(body.encode("utf-8"))
    assert "T" in doc.meta["mtime"]   # ISO-8601 UTC
    assert "extractor" not in doc.meta  # meta.extractor is documents only


def test_text_truncated_to_max_doc_chars(tmp_path, monkeypatch):
    monkeypatch.setattr(local_files, "MAX_DOC_CHARS", 10)
    path = tmp_path / "big.md"
    path.write_text("x" * 100, encoding="utf-8")
    src = local_files.create({"RAG_LOCAL_PATHS": str(path)})
    src.sync()
    (doc,) = list(src.documents())
    assert doc.text == "x" * 10


def test_directory_walk_is_recursive_and_skips_noise(tmp_path):
    (tmp_path / "a.md").write_text("a", encoding="utf-8")
    sub = tmp_path / "sub"
    sub.mkdir()
    (sub / "b.py").write_text("print(1)", encoding="utf-8")
    for noise in ("node_modules", ".git", "__pycache__", ".hidden", "dist", ".venv"):
        d = tmp_path / noise
        d.mkdir()
        (d / "x.md").write_text("noise", encoding="utf-8")
    src = local_files.create({"RAG_LOCAL_PATHS": str(tmp_path)})
    src.sync()
    assert {d.title for d in src.documents()} == {"a.md", "b.py"}


def test_extension_filter_skips_other_types(tmp_path):
    (tmp_path / "a.md").write_text("doc", encoding="utf-8")
    (tmp_path / "b.py").write_text("code", encoding="utf-8")
    (tmp_path / "img.png").write_bytes(b"\x89PNG\r\n\x1a\n")
    (tmp_path / "arch.zip").write_bytes(b"PK\x03\x04")
    src = local_files.create({"RAG_LOCAL_PATHS": str(tmp_path)})
    src.sync()
    assert {d.title for d in src.documents()} == {"a.md", "b.py"}


def test_exclude_matches_path_and_basename(tmp_path):
    (tmp_path / "keep.md").write_text("k", encoding="utf-8")
    (tmp_path / "skip_me.md").write_text("s", encoding="utf-8")
    vendor = tmp_path / "vendor"
    vendor.mkdir()
    (vendor / "gen.md").write_text("g", encoding="utf-8")
    src = local_files.create({
        "RAG_LOCAL_PATHS": str(tmp_path),
        # full-path mask (forward slashes) and a basename mask
        "RAG_LOCAL_EXCLUDE": "*/vendor/*,skip_me.md",
    })
    src.sync()
    assert {d.title for d in src.documents()} == {"keep.md"}


def test_max_file_kb_skips_oversized(tmp_path):
    (tmp_path / "small.md").write_text("ok", encoding="utf-8")
    (tmp_path / "large.md").write_text("x" * 5000, encoding="utf-8")
    src = local_files.create({
        "RAG_LOCAL_PATHS": str(tmp_path),
        "RAG_LOCAL_MAX_FILE_KB": "1",
    })
    src.sync()  # must not raise
    assert [d.title for d in src.documents()] == ["small.md"]


def test_unreadable_file_skipped_without_exception(tmp_path, monkeypatch):
    (tmp_path / "good.md").write_text("ok", encoding="utf-8")
    (tmp_path / "bad.md").write_text("bad", encoding="utf-8")
    real_open = open

    def fake_open(file, *a, **k):
        if str(file).endswith("bad.md"):
            raise OSError("permission denied")
        return real_open(file, *a, **k)

    monkeypatch.setattr("builtins.open", fake_open)
    src = local_files.create({"RAG_LOCAL_PATHS": str(tmp_path)})
    src.sync()  # must not raise
    docs = list(src.documents())
    assert len(docs) == 1
    assert docs[0].title == "good.md"


def test_nul_bytes_skipped_as_binary(tmp_path):
    path = tmp_path / "blob.md"
    path.write_bytes(b"hello\x00world")
    src = local_files.create({"RAG_LOCAL_PATHS": str(path)})
    src.sync()
    assert list(src.documents()) == []


def test_empty_file_skipped(tmp_path):
    (tmp_path / "empty.md").write_text("   \n  ", encoding="utf-8")
    src = local_files.create({"RAG_LOCAL_PATHS": str(tmp_path)})
    src.sync()
    assert list(src.documents()) == []


# ============================================================ documents


def test_document_extraction_and_meta(monkeypatch, tmp_path):
    # no trailing whitespace: the source strips the extracted text
    text = "extracted document text;" * 12  # over the default MIN_CHARS
    monkeypatch.setattr(local_files, "available_exts", lambda: {".pdf"})
    monkeypatch.setattr(local_files, "extract", lambda body, filename: text)
    path = tmp_path / "spec.pdf"
    path.write_bytes(b"%PDF-1.4 fake bytes")
    src = local_files.create({"RAG_LOCAL_PATHS": str(path)})
    src.sync()
    (doc,) = list(src.documents())
    assert doc.title == "spec.pdf"
    assert doc.text == text
    assert doc.kind == "document"
    assert doc.meta["extractor"] == "pdf"
    assert doc.meta["chars"] == len(text)
    assert doc.meta["file"] == os.path.abspath(str(path))
    assert doc.meta["size"] == len(b"%PDF-1.4 fake bytes")


def test_document_shorter_than_min_chars_skipped(monkeypatch, tmp_path):
    monkeypatch.setattr(local_files, "available_exts", lambda: {".pdf"})
    monkeypatch.setattr(local_files, "extract", lambda body, filename: "too short")
    path = tmp_path / "thin.pdf"
    path.write_bytes(b"%PDF")
    src = local_files.create({"RAG_LOCAL_PATHS": str(path)})
    src.sync()
    assert list(src.documents()) == []


def test_document_without_library_skipped(monkeypatch, tmp_path):
    monkeypatch.setattr(local_files, "available_exts", lambda: set())
    path = tmp_path / "spec.pdf"
    path.write_bytes(b"%PDF")
    src = local_files.create({"RAG_LOCAL_PATHS": str(path)})
    src.sync()  # must not raise
    assert list(src.documents()) == []


def test_document_extractor_error_skipped(monkeypatch, tmp_path):
    def boom(body, filename):
        raise local_files.ExtractorError("corrupt file")

    monkeypatch.setattr(local_files, "available_exts", lambda: {".pdf"})
    monkeypatch.setattr(local_files, "extract", boom)
    path = tmp_path / "broken.pdf"
    path.write_bytes(b"%PDF")
    src = local_files.create({"RAG_LOCAL_PATHS": str(path)})
    src.sync()  # must not raise
    assert list(src.documents()) == []


# ============================================================ glob / dedup


def test_glob_expansion_and_dedup(tmp_path):
    (tmp_path / "a.md").write_text("a", encoding="utf-8")
    (tmp_path / "b.txt").write_text("b", encoding="utf-8")
    # overlapping entries: a glob and a literal file the glob already covers
    src = local_files.create({
        "RAG_LOCAL_PATHS": f"{tmp_path}/*.md,{tmp_path / 'a.md'}",
    })
    src.sync()
    docs = list(src.documents())
    assert len(docs) == 1
    assert docs[0].title == "a.md"


def test_recursive_glob_expansion(tmp_path):
    deep = tmp_path / "one" / "two"
    deep.mkdir(parents=True)
    (deep / "x.md").write_text("x", encoding="utf-8")
    (tmp_path / "y.md").write_text("y", encoding="utf-8")
    src = local_files.create({"RAG_LOCAL_PATHS": str(tmp_path / "**" / "*.md")})
    src.sync()
    assert {d.title for d in src.documents()} == {"x.md", "y.md"}


def test_missing_glob_yields_no_docs(tmp_path):
    src = local_files.create({"RAG_LOCAL_PATHS": str(tmp_path / "*.nomatch")})
    src.sync()  # must not raise
    assert list(src.documents()) == []


def test_sync_resets_previous_docs(tmp_path):
    (tmp_path / "a.md").write_text("a", encoding="utf-8")
    src = local_files.create({"RAG_LOCAL_PATHS": str(tmp_path)})
    src.sync()
    src.sync()
    assert len(list(src.documents())) == 1
