"""Request filters -> Qdrant constraint (pure logic, no I/O)."""
from rag.api.services.filters import build_filter


def test_no_filters_no_repos_is_none():
    assert build_filter(None, []) is None
    assert build_filter({}, []) is None


def test_repo_allowlist_keeps_external_sources():
    flt = build_filter(None, ["repo1", "repo2"])
    assert flt is not None
    (should,) = flt["must"]
    assert should["should"][0] == {"key": "repo", "match": {"any": ["repo1", "repo2"]}}
    # external points (youtrack/kiwi) have repo = host and source != git:
    # a bare "repo any [...]" would silently drop them
    assert should["should"][1] == {"must_not": {"key": "source", "match": {"value": "git"}}}


def test_explicit_repo_filter_skips_allowlist():
    flt = build_filter({"repo": "youtrack.example.com"}, ["repo1"])
    assert flt["must"] == [{"key": "repo", "match": {"any": ["youtrack.example.com"]}}]


def test_repo_filter_accepts_list():
    flt = build_filter({"repo": ["a", "b"]}, [])
    assert flt["must"] == [{"key": "repo", "match": {"any": ["a", "b"]}}]


def test_source_kind_and_path_prefix():
    flt = build_filter({"source": "kiwi", "kind": "test", "path_prefix": "tests/"}, [])
    # build_filter order: allowlist (n/a here), repo, path_prefix, source, kind, max_tokens
    keys = [m["key"] for m in flt["must"]]
    assert keys == ["path", "source", "kind"]
    assert flt["must"][1] == {"key": "source", "match": {"any": ["kiwi"]}}
    assert flt["must"][2] == {"key": "kind", "match": {"any": ["test"]}}
    # path is a keyword index: prefix = match(text), not a substring
    assert flt["must"][0] == {"key": "path", "match": {"text": "tests/"}}


def test_max_tokens_range():
    flt = build_filter({"max_tokens": 100}, [])
    assert flt["must"] == [{"key": "token_count", "range": {"lte": 100}}]
