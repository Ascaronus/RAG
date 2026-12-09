"""Context budget: fits, truncation of the first chunk, skip-when-does-not-fit."""
from rag.api.services.budget import apply_budget
from rag.api.services.results import build_hit


def _hit(pid: str, text: str, repo: str = "r", path: str = "p.py") -> dict:
    it = build_hit(pid, {"text": text, "repo": repo, "path": path})
    return it


def test_budget_fills_up_to_top_k():
    # short chunks, distinct documents: every one fits, the first top_k are taken
    items = [_hit(str(i), "word " * 20, path=f"p{i}.py") for i in range(6)]
    out, used = apply_budget(items, top_k=3, budget=10_000)
    assert len(out) == 3
    assert used > 0
    assert all(h["token_count"] > 0 for h in out)


def test_budget_truncates_oversized_first_chunk():
    huge = _hit("1", "lorem ipsum " * 5000)
    out, used = apply_budget([huge], top_k=3, budget=50)
    assert len(out) == 1
    assert out[0].get("truncated") is True
    assert out[0]["token_count"] <= 50
    assert used <= 50


def test_budget_skips_chunk_that_does_not_fit():
    big = _hit("1", "word " * 200)     # ~200 tokens, over the budget
    small = _hit("2", "tiny")          # ~1 token
    out, used = apply_budget([big, small], top_k=2, budget=100)
    # the big one is first and "out" is empty: it is truncated to the budget;
    # the small one then does not fit anymore (used == budget) and is skipped
    assert len(out) == 1
    assert out[0]["id"] == "1"
    assert used <= 100


def test_budget_dedupes_documents():
    items = [
        _hit("1", "alpha " * 30, path="same.py"),
        _hit("2", "beta " * 30, path="same.py"),   # same (repo, path) -> dropped
        _hit("3", "gamma " * 30, path="other.py"),
    ]
    out, _ = apply_budget(items, top_k=3, budget=10_000)
    paths = [h["path"] for h in out]
    assert paths == ["same.py", "other.py"]


def test_budget_updates_token_count():
    items = [_hit("1", "some text here")]
    out, used = apply_budget(items, top_k=1, budget=1000)
    assert out[0]["token_count"] == used
