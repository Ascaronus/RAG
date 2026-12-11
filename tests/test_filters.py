"""Request filters -> Qdrant constraint (pure logic, no I/O).

TB-63: every filter set now carries a history scope clause by default:
absent or "current" excludes the history points, "history" selects only
them, "all" drops the clause. An invalid scope value or a non-integer
date bound raises ValueError (the API layer turns these into 400).
"""
import pytest

from rag.api.services.filters import build_filter

# the two history clauses the contract fixes
HIST_OFF = {"must_not": {"key": "is_history", "match": {"value": True}}}
HIST_ON = {"key": "is_history", "match": {"value": True}}


def test_default_excludes_history_points():
    # no filters at all: the history scope clause is still applied
    assert build_filter(None, []) == {"must": [HIST_OFF]}
    assert build_filter({}, []) == {"must": [HIST_OFF]}


def test_repo_allowlist_keeps_external_sources():
    flt = build_filter(None, ["repo1", "repo2"])
    (should, hist) = flt["must"]
    assert should["should"][0] == {"key": "repo", "match": {"any": ["repo1", "repo2"]}}
    # external points (youtrack/kiwi) have repo = host and source != git:
    # a bare "repo any [...]" would silently drop them
    assert should["should"][1] == {"must_not": {"key": "source", "match": {"value": "git"}}}
    assert hist == HIST_OFF


def test_explicit_repo_filter_skips_allowlist():
    flt = build_filter({"repo": "youtrack.example.com"}, ["repo1"])
    assert flt["must"] == [
        {"key": "repo", "match": {"any": ["youtrack.example.com"]}},
        HIST_OFF,
    ]


def test_repo_filter_accepts_list():
    flt = build_filter({"repo": ["a", "b"]}, [])
    assert flt["must"] == [
        {"key": "repo", "match": {"any": ["a", "b"]}},
        HIST_OFF,
    ]


def test_source_kind_and_path_prefix():
    flt = build_filter({"source": "kiwi", "kind": "test", "path_prefix": "tests/"}, [])
    # build_filter order: allowlist (n/a here), repo, path_prefix, source, kind,
    # history clause, commit, branch, date range, max_tokens
    keys = [m["key"] for m in flt["must"] if "key" in m]
    assert keys == ["path", "source", "kind"]
    assert flt["must"][1] == {"key": "source", "match": {"any": ["kiwi"]}}
    assert flt["must"][2] == {"key": "kind", "match": {"any": ["test"]}}
    # path is a keyword index: prefix = match(text), not a substring
    assert flt["must"][0] == {"key": "path", "match": {"text": "tests/"}}
    assert flt["must"][-1] == HIST_OFF


def test_max_tokens_range():
    flt = build_filter({"max_tokens": 100}, [])
    # the history clause precedes the token_count range
    assert flt["must"] == [HIST_OFF, {"key": "token_count", "range": {"lte": 100}}]


# --- history scope (TB-63) -------------------------------------------------------

def test_history_mode_current_is_the_same_as_absent():
    assert build_filter({"history": "current"}, []) == {"must": [HIST_OFF]}


def test_history_mode_history_selects_only_history():
    assert build_filter({"history": "history"}, []) == {"must": [HIST_ON]}


def test_history_mode_all_has_no_history_clause():
    # "all" alone: nothing else to filter -> None, no history clause anywhere
    assert build_filter({"history": "all"}, []) is None
    flt = build_filter({"history": "all", "source": "git"}, [])
    assert flt == {"must": [{"key": "source", "match": {"any": ["git"]}}]}


def test_history_mode_invalid_raises_value_error():
    with pytest.raises(ValueError):
        build_filter({"history": "bogus"}, [])


def test_history_scope_applies_together_with_repo_allowlist():
    flt = build_filter({"history": "history"}, ["repo1"])
    (should, hist) = flt["must"]
    assert "should" in should
    assert hist == HIST_ON


# --- commit / branch / date filters ------------------------------------------------

def test_commit_filter_any_shape():
    flt = build_filter({"history": "all", "commit": "abc123"}, [])
    assert flt["must"] == [{"key": "commit", "match": {"any": ["abc123"]}}]
    flt = build_filter({"history": "all", "commit": ["a1", "b2"]}, [])
    assert flt["must"] == [{"key": "commit", "match": {"any": ["a1", "b2"]}}]


def test_branch_filter_any_shape():
    flt = build_filter({"history": "all", "branch": "main"}, [])
    assert flt["must"] == [{"key": "branch", "match": {"any": ["main"]}}]
    flt = build_filter({"history": "all", "branch": ["main", "dev"]}, [])
    assert flt["must"] == [{"key": "branch", "match": {"any": ["main", "dev"]}}]


def test_date_range_filters():
    flt = build_filter({"history": "all", "date_from": 100, "date_to": 200}, [])
    assert flt["must"] == [{"key": "commit_ts", "range": {"gte": 100, "lte": 200}}]
    flt = build_filter({"history": "all", "date_from": 100}, [])
    assert flt["must"] == [{"key": "commit_ts", "range": {"gte": 100}}]
    flt = build_filter({"history": "all", "date_to": 200}, [])
    assert flt["must"] == [{"key": "commit_ts", "range": {"lte": 200}}]


def test_date_bounds_must_be_integer_timestamps():
    with pytest.raises(ValueError):
        build_filter({"date_from": "x"}, [])
    with pytest.raises(ValueError):
        build_filter({"date_to": "not-a-number"}, [])