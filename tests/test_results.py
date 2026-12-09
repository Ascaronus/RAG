"""Result shaping: hit dicts, one-chunk-per-document dedup, hydration no-op."""
from rag.api.services.results import build_hit, dedupe, doc_key, hydrate_texts


def _item(pid: str, repo: str = "r", path: str = "p.py", text: str = "x") -> dict:
    it = build_hit(pid, {"text": text, "repo": repo, "path": path})
    return it


def test_build_hit_defaults():
    it = build_hit("42", None)
    assert it["id"] == "42"
    assert it["score"] == 0.0 and it["rrf"] == 0.0 and it["boost"] == 1.0
    assert it["dense_rank"] is None and it["lex_rank"] is None
    assert it["text"] == "" and it["path"] == ""


def test_doc_key_prefers_repo_path():
    assert doc_key(_item("1", repo="org/repo", path="a/b.py")) == "org/repo|a/b.py"
    # no repo/path -> the chunk id is the document key
    assert doc_key(_item("1", repo="", path="")) == "1"


def test_dedupe_one_chunk_per_document():
    items = [
        _item("1", repo="r", path="a.py"),
        _item("2", repo="r", path="a.py"),  # same document -> dropped
        _item("3", repo="r", path="b.py"),
        _item("4", repo="r", path=""),      # no path -> keyed by id
    ]
    out = dedupe(items, limit=10)
    assert [it["id"] for it in out] == ["1", "3", "4"]


def test_dedupe_respects_limit():
    items = [_item(str(i), path=f"p{i}.py") for i in range(10)]
    assert len(dedupe(items, limit=3)) == 3


def test_hydrate_noop_without_need():
    items = {"1": _item("1", text="already there")}
    assert hydrate_texts(items) == 0
