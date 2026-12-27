"""Unit tests for rag.acl: named API keys with access scopes (TB-59 phase 1).

Covers the pure logic of the module: ACL file parsing and validation (every
AclError group), store assembly from env keys plus the optional file, the
legacy env principal name, and the scope helpers (principal_clauses,
scope_filter, check_scope) that the API filter builder and /status rely on.
No network and no services: only tmp_path for the file-backed cases.
"""
import dataclasses
import hashlib
import json

import pytest

from rag.acl import (
    SCOPES,
    AclError,
    AclStore,
    Principal,
    ScopeError,
    build_store,
    check_scope,
    env_principal_name,
    parse_acl_file,
    principal_clauses,
    scope_filter,
)


def _file_text(entries, version=1):
    """A well-formed ACL file body with the given entries."""
    return json.dumps({"version": version, "keys": entries})


# ---------------- parse / validate ------------------------------------------------

def test_scopes_tuple_is_kb_source_repo():
    assert SCOPES == ("kb", "source", "repo")


def test_parse_full_entry_keeps_all_dimensions():
    text = _file_text([
        {"name": "team-a", "key": "secret-a",
         "kb": ["kb1", "kb2"], "source": ["git"], "repo": ["org/app"]},
    ])
    (secret, principal) = parse_acl_file(text, "acl.json")[0]
    assert secret == "secret-a"
    assert principal == Principal(name="team-a", kb=("kb1", "kb2"),
                                  source=("git",), repo=("org/app",))
    assert principal.unscoped is False


def test_parse_minimal_entry_is_unscoped():
    (secret, principal) = parse_acl_file(
        _file_text([{"name": "full", "key": "secret-full"}]), "acl.json")[0]
    assert secret == "secret-full"
    assert principal == Principal(name="full")
    assert principal.kb is None and principal.source is None and principal.repo is None
    assert principal.unscoped is True


def test_parse_empty_scope_list_means_unrestricted():
    # an empty list is NOT an error: the dimension stays unrestricted (None)
    text = _file_text([
        {"name": "reader", "key": "s1", "kb": [], "source": [], "repo": []},
    ])
    (_secret, principal) = parse_acl_file(text, "acl.json")[0]
    assert principal.kb is None
    assert principal.source is None
    assert principal.repo is None
    assert principal.unscoped is True


def test_parse_missing_version_defaults_to_one():
    text = json.dumps({"keys": [{"name": "n", "key": "k"}]})
    (_secret, principal) = parse_acl_file(text, "acl.json")[0]
    assert principal.name == "n"


def test_parse_strips_whitespace():
    # (an empty scope element would be a config error, so use valid values)
    text = _file_text([
        {"name": "  team-a  ", "key": "  secret  ", "kb": [" kb1 ", "kb2"]},
    ])
    (secret, principal) = parse_acl_file(text, "acl.json")[0]
    assert secret == "secret"
    assert principal.name == "team-a"
    assert principal.kb == ("kb1", "kb2")


def test_parse_invalid_json_raises():
    with pytest.raises(AclError):
        parse_acl_file("{not json", "acl.json")


@pytest.mark.parametrize("text", ["[]", '"str"', "42", "null"])
def test_parse_non_object_raises(text):
    with pytest.raises(AclError):
        parse_acl_file(text, "acl.json")


@pytest.mark.parametrize("version", [2, "1", 0])
def test_parse_wrong_version_raises(version):
    with pytest.raises(AclError):
        parse_acl_file(json.dumps({"version": version, "keys": []}), "acl.json")


@pytest.mark.parametrize("keys", [None, {}, "kb1"])
def test_parse_keys_must_be_list(keys):
    data = {"version": 1}
    if keys is not None:
        data["keys"] = keys
    with pytest.raises(AclError):
        parse_acl_file(json.dumps(data), "acl.json")


def test_parse_entry_must_be_object():
    with pytest.raises(AclError):
        parse_acl_file(_file_text(["team-a"]), "acl.json")


@pytest.mark.parametrize("extra", [{"kbs": ["team-a"]}, {"owner": "x"}, {"KB": ["a"]}])
def test_parse_unknown_field_raises(extra):
    # a typo in a scope field name must fail the start, never widen access
    entry = {"name": "n", "key": "k"}
    entry.update(extra)
    with pytest.raises(AclError):
        parse_acl_file(_file_text([entry]), "acl.json")


@pytest.mark.parametrize("name", [None, "", "   ", 5])
def test_parse_name_required_non_empty(name):
    entry = {"key": "k"}
    if name is not None:
        entry["name"] = name
    with pytest.raises(AclError):
        parse_acl_file(_file_text([entry]), "acl.json")


@pytest.mark.parametrize("key", [None, "", "   ", 5])
def test_parse_key_required_non_empty(key):
    entry = {"name": "n"}
    if key is not None:
        entry["key"] = key
    with pytest.raises(AclError):
        parse_acl_file(_file_text([entry]), "acl.json")


def test_parse_duplicate_name_raises():
    text = _file_text([
        {"name": "dup", "key": "s1"},
        {"name": "dup", "key": "s2"},
    ])
    with pytest.raises(AclError):
        parse_acl_file(text, "acl.json")


def test_parse_duplicate_key_raises():
    text = _file_text([
        {"name": "a", "key": "same"},
        {"name": "b", "key": "same"},
    ])
    with pytest.raises(AclError):
        parse_acl_file(text, "acl.json")


@pytest.mark.parametrize("dim", list(SCOPES))
def test_parse_scope_scalar_string_raises(dim):
    text = _file_text([{"name": "n", "key": "k", dim: "one-value"}])
    with pytest.raises(AclError):
        parse_acl_file(text, "acl.json")


@pytest.mark.parametrize("dim", list(SCOPES))
@pytest.mark.parametrize("bad", [[123], [None], [""], ["   "], [{"a": 1}], [1, "ok"]])
def test_parse_scope_item_must_be_non_empty_string(dim, bad):
    text = _file_text([{"name": "n", "key": "k", dim: bad}])
    with pytest.raises(AclError):
        parse_acl_file(text, "acl.json")


@pytest.mark.parametrize("dim", list(SCOPES))
@pytest.mark.parametrize("bad", [{"a": "b"}, 5, True])
def test_parse_scope_must_be_a_list(dim, bad):
    text = _file_text([{"name": "n", "key": "k", dim: bad}])
    with pytest.raises(AclError):
        parse_acl_file(text, "acl.json")


# ---------------- build_store ------------------------------------------------------

def test_build_store_env_only_is_disabled_and_unscoped():
    store = build_store({"key-b", "key-a"})
    assert store.enabled is False
    assert store.file_path == ""
    # deterministic order: env keys sorted
    assert [p.name for p in store.principals()] == [
        env_principal_name("key-a"), env_principal_name("key-b")]
    assert all(p.unscoped for p in store.principals())
    assert [p.name for p in store.unscoped_principals()] == [
        env_principal_name("key-a"), env_principal_name("key-b")]


def test_build_store_merges_file_entries_after_env(tmp_path):
    path = tmp_path / "acl.json"
    path.write_text(_file_text([
        {"name": "alpha", "key": "secret-a", "kb": ["team-a"]},
        {"name": "beta", "key": "secret-b", "source": ["git"]},
    ]), encoding="utf-8")
    store = build_store({"env-key"}, str(path))
    assert store.enabled is True
    assert store.file_path == str(path)
    # env first (sorted), then the file order
    names = [p.name for p in store.principals()]
    assert names == [env_principal_name("env-key"), "alpha", "beta"]
    scoped = [p for p in store.principals() if not p.unscoped]
    assert len(scoped) == 2
    assert store.unscoped_principals()[0].name == env_principal_name("env-key")


def test_build_store_file_secret_duplicating_env_key_raises(tmp_path):
    path = tmp_path / "acl.json"
    path.write_text(_file_text([{"name": "alpha", "key": "env-key"}]),
                    encoding="utf-8")
    with pytest.raises(AclError):
        build_store({"env-key"}, str(path))


def test_build_store_missing_file_raises(tmp_path):
    with pytest.raises(AclError):
        build_store({"env-key"}, str(tmp_path / "no-such-acl.json"))


def test_build_store_file_only_without_env_keys(tmp_path):
    path = tmp_path / "acl.json"
    path.write_text(_file_text([{"name": "alpha", "key": "secret-a"}]),
                    encoding="utf-8")
    store = build_store(set(), str(path))
    assert store.enabled is True
    assert len(store.by_key) == 1
    assert store.authenticate("secret-a").name == "alpha"


def test_build_store_empty_env_without_file_is_empty():
    store = build_store(set())
    assert store.enabled is False
    assert store.by_key == {}
    assert store.principals() == []
    assert store.unscoped_principals() == []


def test_build_store_invalid_file_propagates_acl_error(tmp_path):
    path = tmp_path / "acl.json"
    path.write_text("{broken", encoding="utf-8")
    with pytest.raises(AclError):
        build_store(set(), str(path))


# ---------------- env_principal_name ------------------------------------------------

def test_env_principal_name_is_stable_and_deterministic():
    first = env_principal_name("some-key")
    second = env_principal_name("some-key")
    assert first == second
    assert first != env_principal_name("other-key")


def test_env_principal_name_matches_sha256_fingerprint():
    expected = "legacy-" + hashlib.sha256(b"some-key").hexdigest()[:8]
    assert env_principal_name("some-key") == expected


def test_env_principal_name_never_contains_the_secret():
    secret = "sup3r-s3cr3t-key"
    name = env_principal_name(secret)
    assert name.startswith("legacy-")
    assert len(name) == len("legacy-") + 8
    assert secret not in name
    # the fingerprint is hex only: no part of the secret can appear in it
    assert set(name[len("legacy-"):]) <= set("0123456789abcdef")


# ---------------- principal_clauses / scope_filter ---------------------------------

def test_principal_clauses_empty_for_unscoped():
    assert principal_clauses(Principal(name="legacy")) == []


def test_principal_clauses_one_per_restricted_dimension():
    kb = Principal(name="p", kb=("team-a", "team-b"))
    assert principal_clauses(kb) == [{"key": "kb", "match": {"any": ["team-a", "team-b"]}}]
    src = Principal(name="p", source=("git",))
    assert principal_clauses(src) == [{"key": "source", "match": {"any": ["git"]}}]
    repo = Principal(name="p", repo=("org/app",))
    assert principal_clauses(repo) == [{"key": "repo", "match": {"any": ["org/app"]}}]


def test_principal_clauses_order_is_kb_source_repo():
    p = Principal(name="p", kb=("k",), source=("s",), repo=("r",))
    clauses = principal_clauses(p)
    assert [c["key"] for c in clauses] == ["kb", "source", "repo"]
    assert clauses == [
        {"key": "kb", "match": {"any": ["k"]}},
        {"key": "source", "match": {"any": ["s"]}},
        {"key": "repo", "match": {"any": ["r"]}},
    ]


def test_scope_filter_wraps_clauses_in_must():
    p = Principal(name="p", kb=("team-a",))
    assert scope_filter(p) == {"must": [{"key": "kb", "match": {"any": ["team-a"]}}]}


def test_scope_filter_unscoped_is_none():
    assert scope_filter(Principal(name="legacy")) is None


# ---------------- check_scope --------------------------------------------------------

def test_check_scope_unscoped_passes_everything():
    p = Principal(name="legacy")
    check_scope(p, None)
    check_scope(p, {})
    check_scope(p, {"kb": "anything", "source": ["x", "y"], "repo": "r"})


def test_check_scope_none_filter_passes():
    p = Principal(name="p", kb=("team-a",))
    check_scope(p, None)
    check_scope(p, {})


def test_check_scope_in_scope_values_pass():
    p = Principal(name="p", kb=("team-a", "team-b"), source=("git",), repo=("org/app",))
    check_scope(p, {"kb": "team-a"})                      # string form
    check_scope(p, {"kb": ["team-a", "team-b"]})          # list form, all in scope
    check_scope(p, {"source": "git", "repo": ["org/app"]})
    check_scope(p, {"kb": "team-a", "source": "git", "repo": "org/app"})


def test_check_scope_absent_dimension_ignored():
    # only kb is restricted: source/repo filters are not scope checks here
    p = Principal(name="p", kb=("team-a",))
    check_scope(p, {"source": "youtrack", "repo": "any/repo"})


def test_check_scope_unrestricted_dimension_ignores_filter_value():
    p = Principal(name="p", kb=("team-a",))  # source unrestricted
    check_scope(p, {"source": "anything", "kb": "team-a"})


def test_check_scope_out_of_scope_string_raises_per_dimension():
    p = Principal(name="p", kb=("team-a",), source=("git",), repo=("org/app",))
    with pytest.raises(ScopeError):
        check_scope(p, {"kb": "team-b"})
    with pytest.raises(ScopeError):
        check_scope(p, {"source": "youtrack"})
    with pytest.raises(ScopeError):
        check_scope(p, {"repo": "org/other"})


def test_check_scope_out_of_scope_list_raises_per_dimension():
    p = Principal(name="p", kb=("team-a",), source=("git",), repo=("org/app",))
    with pytest.raises(ScopeError):
        check_scope(p, {"kb": ["team-b"]})
    with pytest.raises(ScopeError):
        check_scope(p, {"source": ["youtrack"]})
    with pytest.raises(ScopeError):
        check_scope(p, {"repo": ["org/other"]})


def test_check_scope_partial_list_with_one_out_of_scope_raises():
    # strict: a partially out-of-scope list is rejected, never narrowed silently
    p = Principal(name="p", kb=("team-a", "team-b"))
    with pytest.raises(ScopeError):
        check_scope(p, {"kb": ["team-a", "team-c"]})


def test_check_scope_error_message_names_the_dimension():
    p = Principal(name="p", kb=("team-a",))
    with pytest.raises(ScopeError) as excinfo:
        check_scope(p, {"kb": "team-b"})
    assert "kb" in str(excinfo.value)


@pytest.mark.parametrize("flt", [
    {"kb": {"nested": "shape"}},   # a dict value: odd shape, ignored
    {"kb": 42},                    # a number: odd shape, ignored
    {"kb": True},                  # a boolean: odd shape, ignored
])
def test_check_scope_odd_shapes_are_ignored(flt):
    p = Principal(name="p", kb=("team-a",))
    check_scope(p, flt)


# ---------------- store: authenticate and principal secrecy -------------------------

def test_authenticate_valid_and_invalid():
    store = AclStore(by_key={"secret-a": Principal(name="alpha", kb=("team-a",))},
                     enabled=True, file_path="acl.json")
    assert store.authenticate("secret-a") == Principal(name="alpha", kb=("team-a",))
    assert store.authenticate("secret-unknown") is None
    assert store.authenticate("") is None


def test_principal_fields_carry_no_secret():
    fields = {f.name for f in dataclasses.fields(Principal)}
    assert fields == {"name", "kb", "source", "repo", "rights"}
    p = Principal(name="alpha", kb=("team-a",))
    assert "secret-a" not in repr(p)
    assert "secret-a" not in str(p)


def test_principal_unscoped_property():
    assert Principal(name="a").unscoped is True
    assert Principal(name="a", kb=("k",)).unscoped is False
    assert Principal(name="a", source=("s",)).unscoped is False
    assert Principal(name="a", repo=("r",)).unscoped is False
    # an empty-but-present tuple is still a restriction
    assert Principal(name="a", kb=()).unscoped is False


def test_principal_scope_signature_is_hashable_deterministic_and_secret_free():
    p = Principal(name="alpha", kb=("team-a",), source=("git",), repo=("org/app",))
    sig = p.scope_signature()
    # the trailing None is the absent ``rights`` field (ADR-0004): every right
    assert sig == ("alpha", ("team-a",), ("git",), ("org/app",), None)
    # hashable: usable as a cache-key component
    assert {p.scope_signature(): p}[sig] is p
    # deterministic across equal principals
    same = Principal(name="alpha", kb=("team-a",), source=("git",), repo=("org/app",))
    assert p.scope_signature() == same.scope_signature()
    # a different scope (or name) changes the signature: no cache cross-talk
    other = Principal(name="alpha", kb=("team-b",), source=("git",), repo=("org/app",))
    assert p.scope_signature() != other.scope_signature()
    renamed = Principal(name="beta", kb=("team-a",), source=("git",), repo=("org/app",))
    assert p.scope_signature() != renamed.scope_signature()
    # the secret is not part of the principal, so it cannot be in the signature
    assert "secret-a" not in repr(sig)


def test_unscoped_principals_lists_only_full_access_keys():
    store = AclStore(by_key={
        "s1": Principal(name="legacy"),
        "s2": Principal(name="alpha", kb=("team-a",)),
        "s3": Principal(name="legacy2"),
    })
    assert [p.name for p in store.unscoped_principals()] == ["legacy", "legacy2"]
    assert [p.name for p in store.principals()] == ["legacy", "alpha", "legacy2"]