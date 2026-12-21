"""Obsidian connector (rag.indexer.sources.obsidian).

Runs on temporary files (tmp_path), no network — the same pattern as
test_local_files. The extractor layer is monkeypatched on the local_files
module itself: the obsidian connector subclasses LocalFilesSource and does
not re-import the extractor helpers.
"""
import os

from rag.indexer.sources import local_files
from rag.indexer.sources import obsidian


# =================================================================== gate

def test_gate_without_paths():
    assert obsidian.create({}) is None
    assert obsidian.create({"OBSIDIAN_PATHS": " , "}) is None
    assert obsidian.create({"OBSIDIAN_PATHS": ""}) is None


def test_gate_creates_source_with_fields(tmp_path):
    src = obsidian.create({"OBSIDIAN_PATHS": str(tmp_path)})
    assert src is not None
    assert src.name == "obsidian"
    assert src.kind == "document"
    assert src.slug == "obsidian"
    assert src.paths == [str(tmp_path)]
    assert src.max_kb == local_files.DEFAULT_MAX_FILE_KB == 2048


def test_invalid_max_file_kb_falls_back_to_default():
    src = obsidian.create({
        "OBSIDIAN_PATHS": "/nowhere",
        "OBSIDIAN_MAX_FILE_KB": "abc",
    })
    assert src is not None
    assert src.max_kb == local_files.DEFAULT_MAX_FILE_KB


def test_max_file_kb_parsed_from_env(tmp_path):
    src = obsidian.create({
        "OBSIDIAN_PATHS": str(tmp_path),
        "OBSIDIAN_MAX_FILE_KB": "7",
    })
    assert src.max_kb == 7


def test_registered_in_registry():
    from rag.indexer.sources import create_source, source_names
    assert "obsidian" in source_names()
    assert create_source("obsidian", {}) is None


# ==================================================== local files reuse

def test_markdown_doc_fields(tmp_path):
    body = "# Hello\n\nworld"
    path = tmp_path / "note.md"
    path.write_text(body, encoding="utf-8")
    src = obsidian.create({"OBSIDIAN_PATHS": str(tmp_path)})
    src.sync()
    (doc,) = list(src.documents())
    abspath = os.path.abspath(str(path))
    assert doc.id == abspath          # the local files convention
    assert doc.title == "note.md"
    assert doc.url == abspath         # no web URL
    assert doc.text == body
    assert doc.kind == "document"
    assert doc.meta["file"] == abspath
    assert doc.meta["size"] == len(body.encode("utf-8"))
    assert "T" in doc.meta["mtime"]   # ISO-8601 UTC


def test_directory_walk_skips_noise_and_obsidian_dir(tmp_path):
    (tmp_path / "a.md").write_text("a", encoding="utf-8")
    sub = tmp_path / "sub"
    sub.mkdir()
    (sub / "b.py").write_text("print(1)", encoding="utf-8")
    # .obsidian/ is a hidden directory: never walked into (local files rule)
    obs_dir = tmp_path / ".obsidian"
    obs_dir.mkdir()
    (obs_dir / "config.json").write_text("{}", encoding="utf-8")
    src = obsidian.create({"OBSIDIAN_PATHS": str(tmp_path)})
    src.sync()
    assert {d.title for d in src.documents()} == {"a.md", "b.py"}


def test_extension_branching_other_types_skipped(tmp_path):
    (tmp_path / "a.md").write_text("doc", encoding="utf-8")
    (tmp_path / "img.png").write_bytes(b"\x89PNG\r\n\x1a\n")
    src = obsidian.create({"OBSIDIAN_PATHS": str(tmp_path)})
    src.sync()
    assert {d.title for d in src.documents()} == {"a.md"}


def test_missing_vault_is_a_silent_skip(tmp_path):
    src = obsidian.create({"OBSIDIAN_PATHS": str(tmp_path / "ghost")})
    src.sync()  # must not raise: an absent path is not a transient failure
    assert list(src.documents()) == []


def test_max_file_kb_skips_oversized(tmp_path):
    (tmp_path / "small.md").write_text("ok", encoding="utf-8")
    (tmp_path / "large.md").write_text("x" * 5000, encoding="utf-8")
    src = obsidian.create({
        "OBSIDIAN_PATHS": str(tmp_path),
        "OBSIDIAN_MAX_FILE_KB": "1",
    })
    src.sync()
    assert [d.title for d in src.documents()] == ["small.md"]


def test_empty_note_skipped(tmp_path):
    (tmp_path / "empty.md").write_text("   \n  ", encoding="utf-8")
    src = obsidian.create({"OBSIDIAN_PATHS": str(tmp_path)})
    src.sync()
    assert list(src.documents()) == []


def test_document_extraction_via_local_files_layer(monkeypatch, tmp_path):
    text = "extracted document text;" * 12  # over the default MIN_CHARS
    monkeypatch.setattr(local_files, "available_exts", lambda: {".pdf"})
    monkeypatch.setattr(local_files, "extract", lambda body, filename: text)
    (tmp_path / "spec.pdf").write_bytes(b"%PDF-1.4 fake bytes")
    src = obsidian.create({"OBSIDIAN_PATHS": str(tmp_path)})
    src.sync()
    (doc,) = list(src.documents())
    assert doc.text == text
    assert doc.meta["extractor"] == "pdf"
    assert "wikilinks" not in doc.meta  # documents carry no wikilinks


# ============================================================== wikilinks

def test_wikilink_plain(tmp_path):
    (tmp_path / "n.md").write_text("see [[Other Note]] here", encoding="utf-8")
    src = obsidian.create({"OBSIDIAN_PATHS": str(tmp_path)})
    src.sync()
    (doc,) = list(src.documents())
    assert doc.meta["wikilinks"] == ["Other Note"]


def test_wikilink_alias_anchor_embed(tmp_path):
    body = ("[[Plain]], [[With|Alias]], [[Anchored#heading]], "
            "and [[Anchored#heading|Aliased]] plus ![[Image.png]]")
    (tmp_path / "n.md").write_text(body, encoding="utf-8")
    src = obsidian.create({"OBSIDIAN_PATHS": str(tmp_path)})
    src.sync()
    (doc,) = list(src.documents())
    assert doc.meta["wikilinks"] == ["Anchored", "Image.png", "Plain", "With"]


def test_wikilinks_deduped_and_sorted(tmp_path):
    body = "[[zebra]], [[apple]], [[zebra]], [[Apple Pie]], [[apple]]"
    (tmp_path / "n.md").write_text(body, encoding="utf-8")
    src = obsidian.create({"OBSIDIAN_PATHS": str(tmp_path)})
    src.sync()
    (doc,) = list(src.documents())
    # unique and sorted (case-sensitive: "Apple Pie" before "apple")
    assert doc.meta["wikilinks"] == ["Apple Pie", "apple", "zebra"]


def test_wikilink_targets_stripped(tmp_path):
    (tmp_path / "n.md").write_text("[[  Spaced  ]] and [[Tight]]", encoding="utf-8")
    src = obsidian.create({"OBSIDIAN_PATHS": str(tmp_path)})
    src.sync()
    (doc,) = list(src.documents())
    assert doc.meta["wikilinks"] == ["Spaced", "Tight"]


def test_wikilink_empty_targets_dropped(tmp_path):
    body = "[[ ]], [[#anchor-only]], and [[Real]]"
    (tmp_path / "n.md").write_text(body, encoding="utf-8")
    src = obsidian.create({"OBSIDIAN_PATHS": str(tmp_path)})
    src.sync()
    (doc,) = list(src.documents())
    assert doc.meta["wikilinks"] == ["Real"]


def test_both_markdown_extensions(tmp_path):
    (tmp_path / "a.md").write_text("[[One]]", encoding="utf-8")
    (tmp_path / "b.markdown").write_text("[[Two]]", encoding="utf-8")
    src = obsidian.create({"OBSIDIAN_PATHS": str(tmp_path)})
    src.sync()
    docs = {d.title: d for d in src.documents()}
    assert docs["a.md"].meta["wikilinks"] == ["One"]
    assert docs["b.markdown"].meta["wikilinks"] == ["Two"]


def test_non_md_files_have_no_wikilinks_meta(tmp_path):
    (tmp_path / "code.py").write_text("x = '[[Not a link]]'", encoding="utf-8")
    src = obsidian.create({"OBSIDIAN_PATHS": str(tmp_path)})
    src.sync()
    (doc,) = list(src.documents())
    assert "wikilinks" not in doc.meta


def test_note_without_links_gets_empty_list(tmp_path):
    (tmp_path / "plain.md").write_text("no links here", encoding="utf-8")
    src = obsidian.create({"OBSIDIAN_PATHS": str(tmp_path)})
    src.sync()
    (doc,) = list(src.documents())
    assert doc.meta["wikilinks"] == []


def test_wikilinks_come_from_the_indexed_text(tmp_path, monkeypatch):
    # the targets are extracted from the indexed (cut) text: a link beyond
    # MAX_DOC_CHARS is not seen (documented behaviour)
    monkeypatch.setattr(local_files, "MAX_DOC_CHARS", 20)
    body = "x" * 25 + "[[Hidden]]"
    (tmp_path / "big.md").write_text(body, encoding="utf-8")
    src = obsidian.create({"OBSIDIAN_PATHS": str(tmp_path)})
    src.sync()
    (doc,) = list(src.documents())
    assert doc.meta["wikilinks"] == []


# ============================================================== lifecycle

def test_sync_resets_previous_docs(tmp_path):
    (tmp_path / "a.md").write_text("[[A]]", encoding="utf-8")
    src = obsidian.create({"OBSIDIAN_PATHS": str(tmp_path)})
    src.sync()
    src.sync()
    assert len(list(src.documents())) == 1


def test_summary_uses_the_local_walk_prefix(tmp_path, capsys):
    # the inherited summary keeps the local-files prefix with the obsidian
    # slug (the state key is `obsidian:obsidian`)
    (tmp_path / "a.md").write_text("a", encoding="utf-8")
    src = obsidian.create({"OBSIDIAN_PATHS": str(tmp_path)})
    src.sync()
    assert "[local:obsidian]" in capsys.readouterr().out