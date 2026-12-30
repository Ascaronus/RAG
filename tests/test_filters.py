"""Request filters -> Qdrant constraint (pure logic, no I/O).

TB-63: every filter set now carries a history scope clause by default:
absent or "current" excludes the history points, "history" selects only
them, "all" drops the clause. An invalid scope value or a non-integer
date bound raises ValueError (the API layer turns these into 400).

TB-59 phase 1: an optional principal adds forced kb/source/repo clauses
first in the must list and raises ScopeError (the API layer turns it into
403) when an explicit filter value is outside the principal's scope. An
unscoped principal keeps the output byte-identical to the no-principal call.
"""
import pytest

from rag.acl import Principal, ScopeError, principal_clauses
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


# --- space / title / url and the external update window -----------------------------------

def test_space_filter_any_shape():
    flt = build_filter({"space": "PROJ"}, [])
    assert flt["must"] == [{"key": "space", "match": {"any": ["PROJ"]}}, HIST_OFF]
    flt = build_filter({"space": ["A", "B"]}, [])
    assert flt["must"][0] == {"key": "space", "match": {"any": ["A", "B"]}}


def test_title_filter_uses_the_match_text_contract():
    # the same match(text) shape as path_prefix: token/substring on Qdrant,
    # prefix on the sqlite backend (the documented duality)
    flt = build_filter({"title": "password reset"}, [])
    assert flt["must"] == [{"key": "title", "match": {"text": "password reset"}},
                           HIST_OFF]


def test_url_filter_any_shape():
    flt = build_filter({"url": "https://x.example/y"}, [])
    assert flt["must"] == [
        {"key": "url", "match": {"any": ["https://x.example/y"]}}, HIST_OFF]
    flt = build_filter({"url": ["https://a", "https://b"]}, [])
    assert flt["must"][0] == {"key": "url", "match": {"any": ["https://a", "https://b"]}}


def test_updated_window_filters():
    # the history clause precedes the date windows, like the commit_ts range
    flt = build_filter({"updated_from": 100, "updated_to": 200}, [])
    assert flt["must"] == [HIST_OFF,
                           {"key": "updated_ts", "range": {"gte": 100, "lte": 200}}]
    flt = build_filter({"updated_from": 100}, [])
    assert flt["must"] == [HIST_OFF, {"key": "updated_ts", "range": {"gte": 100}}]
    flt = build_filter({"updated_to": 200}, [])
    assert flt["must"] == [HIST_OFF, {"key": "updated_ts", "range": {"lte": 200}}]


def test_updated_bounds_must_be_integer_timestamps():
    with pytest.raises(ValueError):
        build_filter({"updated_from": "x"}, [])
    with pytest.raises(ValueError):
        build_filter({"updated_to": "not-a-number"}, [])


def test_new_keys_keep_the_clause_order():
    # the must order of build_filter: repo, path_prefix, source, kind, kb,
    # space, title, url, history, commit, branch, commit window, updated
    # window, max_tokens -- the new keys ride between kb and the history clause
    flt = build_filter({"source": "kiwi", "kb": "team-a", "space": "S",
                        "title": "T", "url": "U", "history": "all",
                        "date_from": 1, "updated_from": 5, "max_tokens": 9}, [])
    assert flt["must"] == [
        {"key": "source", "match": {"any": ["kiwi"]}},
        {"key": "kb", "match": {"any": ["team-a"]}},
        {"key": "space", "match": {"any": ["S"]}},
        {"key": "title", "match": {"text": "T"}},
        {"key": "url", "match": {"any": ["U"]}},
        {"key": "commit_ts", "range": {"gte": 1}},
        {"key": "updated_ts", "range": {"gte": 5}},
        {"key": "token_count", "range": {"lte": 9}},
    ]


# --- TB-59 phase 1: principal scope ------------------------------------------------

def _kb_clause(*values):
    return {"key": "kb", "match": {"any": list(values)}}


def test_scoped_principal_clauses_come_first_in_must():
    p = Principal(name="alpha", kb=("team-a",), source=("git",), repo=("org/repo",))
    flt = build_filter(None, [], p)
    assert flt == {"must": [
        _kb_clause("team-a"),
        {"key": "source", "match": {"any": ["git"]}},
        {"key": "repo", "match": {"any": ["org/repo"]}},
        HIST_OFF,
    ]}
    # the scope block is exactly principal_clauses, at the head of the list
    assert flt["must"][:3] == principal_clauses(p)


def test_scoped_principal_single_dimension_each():
    kb_only = Principal(name="p", kb=("team-a",))
    assert build_filter(None, [], kb_only) == {"must": [_kb_clause("team-a"), HIST_OFF]}
    src_only = Principal(name="p", source=("git",))
    assert build_filter(None, [], src_only) == {
        "must": [{"key": "source", "match": {"any": ["git"]}}, HIST_OFF]}
    repo_only = Principal(name="p", repo=("org/repo",))
    assert build_filter(None, [], repo_only) == {
        "must": [{"key": "repo", "match": {"any": ["org/repo"]}}, HIST_OFF]}


def test_in_scope_explicit_value_keeps_user_and_scope_clauses():
    # the intersection: the user's own kb clause AND the forced scope clause
    p = Principal(name="alpha", kb=("team-a",))
    flt = build_filter({"kb": "team-a"}, [], p)
    kb_clauses = [m for m in flt["must"] if m.get("key") == "kb"]
    assert kb_clauses == [_kb_clause("team-a"), _kb_clause("team-a")]
    assert flt["must"] == [_kb_clause("team-a"), _kb_clause("team-a"), HIST_OFF]


@pytest.mark.parametrize("dim,value", [
    ("kb", "team-b"), ("source", "youtrack"), ("repo", "org/other"),
])
def test_explicit_out_of_scope_string_raises(dim, value):
    p = Principal(name="alpha", **{dim: ("in-scope",)})
    with pytest.raises(ScopeError):
        build_filter({dim: value}, [], p)


@pytest.mark.parametrize("dim,value", [
    ("kb", ["team-b"]), ("source", ["youtrack"]), ("repo", ["org/other"]),
])
def test_explicit_out_of_scope_list_raises(dim, value):
    p = Principal(name="alpha", **{dim: ("in-scope",)})
    with pytest.raises(ScopeError):
        build_filter({dim: value}, [], p)


def test_partial_list_with_one_out_of_scope_raises():
    # strict 403: a partially out-of-scope list is rejected, never narrowed
    p = Principal(name="alpha", kb=("team-a", "team-b"))
    with pytest.raises(ScopeError):
        build_filter({"kb": ["team-a", "team-c"]}, [], p)


def test_scope_check_runs_before_other_filter_validation():
    # an out-of-scope value together with an invalid history value: the
    # scope boundary wins (check_scope is the first step of build_filter)
    p = Principal(name="alpha", kb=("team-a",))
    with pytest.raises(ScopeError):
        build_filter({"kb": "team-b", "history": "bogus"}, [], p)


def test_unscoped_principal_output_identical_to_no_principal():
    p = Principal(name="legacy")
    cases = [
        (None, []),
        ({}, ["r1"]),
        ({"source": "git"}, ["r1", "r2"]),
        ({"kb": "team-b", "repo": "org/x"}, ["r1"]),
        ({"history": "all"}, []),
        ({"history": "history", "commit": "abc"}, []),
        ({"date_from": 1, "date_to": 2, "max_tokens": 100}, []),
        ({"space": "s", "title": "t", "url": "u", "updated_from": 1}, []),
    ]
    for flt, repos in cases:
        assert build_filter(flt, repos, p) == build_filter(flt, repos)


def test_principal_and_repo_allowlist_coexist():
    # the scope clause comes first, then the allow-list should-clause
    p = Principal(name="alpha", source=("git",))
    flt = build_filter(None, ["r1"], p)
    assert flt["must"][0] == {"key": "source", "match": {"any": ["git"]}}
    assert "should" in flt["must"][1]
    assert flt["must"][1]["should"][0] == {"key": "repo", "match": {"any": ["r1"]}}
    assert flt["must"][2] == HIST_OFF


def test_principal_history_all_has_scope_clauses_but_no_history_clause():
    p = Principal(name="alpha", kb=("team-a",))
    assert build_filter({"history": "all"}, [], p) == {"must": [_kb_clause("team-a")]}


def test_principal_history_current_and_default_keep_must_not_is_history():
    p = Principal(name="alpha", repo=("org/repo",))
    repo_clause = {"key": "repo", "match": {"any": ["org/repo"]}}
    assert build_filter({"history": "current"}, [], p) == {
        "must": [repo_clause, HIST_OFF]}
    assert build_filter(None, [], p) == {"must": [repo_clause, HIST_OFF]}


def test_principal_history_history_flips_the_clause():
    p = Principal(name="alpha", repo=("org/repo",))
    repo_clause = {"key": "repo", "match": {"any": ["org/repo"]}}
    assert build_filter({"history": "history"}, [], p) == {
        "must": [repo_clause, HIST_ON]}


def test_principal_with_explicit_repo_filter_intersects_with_scope():
    # both clauses present: the forced one and the user's one
    p = Principal(name="alpha", repo=("org/repo",))
    flt = build_filter({"repo": "org/repo"}, [], p)
    assert flt["must"] == [
        {"key": "repo", "match": {"any": ["org/repo"]}},
        {"key": "repo", "match": {"any": ["org/repo"]}},
        HIST_OFF,
    ]