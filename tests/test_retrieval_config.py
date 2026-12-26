"""The retrieval contract, the registry, the plan parsing and the merge.

Offline unit tests: no server, no network. The orchestrator and the HTTP
adapter live in ``test_retrieval_orchestrator.py`` (they need a stub server);
the API-level routing lives in ``test_search_multi.py``.
"""
import json

import pytest

from rag import control, lexical
from rag.retrieval import merge
from rag.retrieval.config import (
    ProviderEntry,
    default_plan,
    parse_retrieval_plan,
)
from rag.retrieval.contract import (
    RETRIEVAL_CONTRACT_VERSION,
    ProviderCapabilities,
    ProviderHit,
    ProviderSearchError,
    RetrievalConfigError,
    RetrievalRequest,
)
from rag.retrieval.registry import (
    create_retriever,
    register_retriever,
    retriever_kinds,
)


# ---------------- contract -------------------------------------------------

def test_contract_version_is_one_and_supported():
    assert RETRIEVAL_CONTRACT_VERSION == 1


def test_failure_kinds_cover_transport_and_retrieval_layers():
    from rag.retrieval.contract import FAILURE_KINDS

    # the shared HTTP client's kinds (rag.http_client) ...
    for kind in ("config", "blocked", "dns", "network", "timeout", "status",
                 "size", "protocol", "deadline"):
        assert kind in FAILURE_KINDS
    # ... plus the retrieval-layer ones
    for kind in ("parse", "acl", "breaker", "internal"):
        assert kind in FAILURE_KINDS


def test_provider_search_error_carries_kind_message_status():
    err = ProviderSearchError("status", "upstream said no", status=503)
    assert err.kind == "status"
    assert err.message == "upstream said no"
    assert err.status == 503
    assert str(err) == "upstream said no"


def test_capabilities_as_dict_is_json_ready():
    caps = ProviderCapabilities(supports_filters=False, notes=("a", "b"))
    data = caps.as_dict()
    assert data["supports_filters"] is False
    assert data["supports_language"] is False  # the default
    assert data["notes"] == ["a", "b"]
    json.dumps(data)  # must serialize


def test_retrieval_request_defaults():
    req = RetrievalRequest(query="q")
    assert req.top_k == 3
    assert req.filters is None
    assert req.deadline is None
    assert req.context is None


# ---------------- registry ---------------------------------------------------

def test_builtin_kinds_are_registered():
    kinds = retriever_kinds()
    assert "local" in kinds
    assert "http_json" in kinds


def test_unknown_kind_lists_known_kinds():
    with pytest.raises(RetrievalConfigError) as excinfo:
        create_retriever("x", "no_such_kind", {})
    message = str(excinfo.value)
    assert "no_such_kind" in message
    assert "local" in message  # the known kinds are listed


def test_local_provider_rejects_config():
    with pytest.raises(RetrievalConfigError):
        create_retriever("local", "local", {"base_url": "http://x"})


def test_local_provider_notes_is_a_single_string_element():
    # regression: notes must be a tuple of strings — a bare parenthesized
    # string without a trailing comma would be split into characters by
    # list() in as_dict()
    adapter = create_retriever("local", "local", None)
    caps = adapter.capabilities()
    assert isinstance(caps.notes, tuple)
    assert len(caps.notes) == 1
    assert isinstance(caps.notes[0], str)
    assert caps.as_dict()["notes"] == [caps.notes[0]]


def test_duplicate_kind_registration_is_rejected():
    def _factory(**_kwargs):
        return None

    # "local" is registered at import: a second registration must fail fast
    with pytest.raises(RetrievalConfigError):
        register_retriever("local")(_factory)


def test_register_retriever_empty_kind_is_rejected():
    with pytest.raises(RetrievalConfigError):
        register_retriever("")(lambda **kw: None)


# ---------------- plan parsing ----------------------------------------------

def _entry(name="ext", kind="http_json", **overrides):
    data = {"name": name, "kind": kind}
    data.update(overrides)
    return data


def test_parse_minimal_plan():
    plan = parse_retrieval_plan({"providers": [_entry()]})
    assert len(plan.providers) == 1
    assert plan.providers[0].name == "ext"
    assert plan.providers[0].enabled is True
    assert plan.providers[0].contract == RETRIEVAL_CONTRACT_VERSION
    # no explicit selection: local when declared, else the first entry
    assert plan.defaults == ("ext",)


def test_parse_plan_with_local_defaults_to_local_selection():
    plan = parse_retrieval_plan({"providers": [_entry(), _entry(name="local", kind="local")]})
    assert plan.defaults == ("local",)


def test_parse_full_shape():
    plan = parse_retrieval_plan({
        "version": 1,
        "providers": [_entry(name="local", kind="local"),
                      _entry(name="txtai", weight=2.0, enforces_acl=True,
                             config={"base_url": "http://x:8090"})],
        "defaults": {"providers": ["local", "txtai"], "deadline_sec": 5,
                     "max_concurrent": 2, "breaker_failures": 2,
                     "breaker_cooldown_sec": 10, "rrf_k": 30},
    })
    assert plan.defaults == ("local", "txtai")
    assert plan.providers[1].weight == 2.0
    assert plan.providers[1].enforces_acl is True
    assert plan.deadline_sec == 5.0
    assert plan.max_concurrent == 2
    assert plan.breaker_failures == 2
    assert plan.breaker_cooldown_sec == 10.0
    assert plan.rrf_k == 30


def test_parse_rejects_unknown_top_level_key():
    with pytest.raises(RetrievalConfigError, match="unknown retrieval plan key"):
        parse_retrieval_plan({"providers": [_entry()], "oops": 1})


def test_parse_rejects_wrong_version():
    with pytest.raises(RetrievalConfigError, match="version must be 1"):
        parse_retrieval_plan({"version": 2, "providers": [_entry()]})


def test_parse_rejects_empty_providers():
    with pytest.raises(RetrievalConfigError, match="non-empty list"):
        parse_retrieval_plan({"providers": []})


def test_parse_rejects_bad_name():
    for name in ("Ext", "-ext", "", "ext ext", "экст"):
        with pytest.raises(RetrievalConfigError, match="name must be"):
            parse_retrieval_plan({"providers": [_entry(name=name)]})


def test_parse_rejects_duplicate_names():
    with pytest.raises(RetrievalConfigError, match="duplicate"):
        parse_retrieval_plan({"providers": [_entry(), _entry()]})


def test_parse_rejects_unsupported_contract():
    with pytest.raises(RetrievalConfigError, match="contract 2 is not supported"):
        parse_retrieval_plan({"providers": [_entry(contract=2)]})


def test_parse_rejects_bad_weight():
    for weight in (0, -1, True, "1"):
        with pytest.raises(RetrievalConfigError, match="weight must be"):
            parse_retrieval_plan({"providers": [_entry(weight=weight)]})


def test_parse_rejects_unknown_entry_key():
    with pytest.raises(RetrievalConfigError, match="unknown key"):
        parse_retrieval_plan({"providers": [{"name": "a", "kind": "local", "x": 1}]})


def test_parse_rejects_defaults_naming_unknown_provider():
    with pytest.raises(RetrievalConfigError, match="unknown or disabled"):
        parse_retrieval_plan({"providers": [_entry()],
                              "defaults": {"providers": ["nope"]}})


def test_parse_rejects_defaults_naming_disabled_provider():
    with pytest.raises(RetrievalConfigError, match="unknown or disabled"):
        parse_retrieval_plan({"providers": [_entry(enabled=False)],
                              "defaults": {"providers": ["ext"]}})


def test_parse_rejects_non_positive_limits():
    with pytest.raises(RetrievalConfigError, match="deadline_sec must be positive"):
        parse_retrieval_plan({"providers": [_entry()],
                              "defaults": {"deadline_sec": 0}})


def test_parse_rejects_bad_defaults_shape():
    with pytest.raises(RetrievalConfigError, match="defaults must be an object"):
        parse_retrieval_plan({"providers": [_entry()], "defaults": []})


def test_local_provider_always_enforces_acl():
    plan = parse_retrieval_plan({"providers": [_entry(name="local", kind="local")]})
    assert plan.providers[0].enforces_acl is True


def test_entry_as_dict_roundtrips():
    entry = ProviderEntry(name="ext", kind="http_json", config={"a": 1})
    data = entry.as_dict()
    assert data["name"] == "ext"
    assert data["config"] == {"a": 1}


def test_default_plan_is_local_only():
    plan = default_plan()
    assert [e.name for e in plan.providers] == ["local"]
    assert plan.providers[0].enforces_acl is True
    assert plan.defaults == ("local",)
    assert plan.source == "default"


# ---------------- resolution: control > env > default -----------------------

@pytest.fixture
def clean_plan_env(monkeypatch):
    """No control file, no env plan, fresh caches (the default state)."""
    from rag.retrieval import config as retrieval_config

    monkeypatch.delenv("RAG_RETRIEVAL_PROVIDERS", raising=False)
    monkeypatch.setattr(control, "get_retrieval_plan", lambda: None)
    retrieval_config.reset_cache()
    yield retrieval_config
    retrieval_config.reset_cache()


def test_active_plan_default(clean_plan_env):
    plan = clean_plan_env.active_retrieval_plan()
    assert plan.source == "default"
    assert [e.name for e in plan.providers] == ["local"]
    assert clean_plan_env.last_plan_error() == ""


def test_active_plan_from_env(clean_plan_env, monkeypatch):
    monkeypatch.setenv("RAG_RETRIEVAL_PROVIDERS", json.dumps(
        {"providers": [_entry(name="local", kind="local"), _entry()]}))
    plan = clean_plan_env.active_retrieval_plan()
    assert plan.source == "env"
    assert {e.name for e in plan.providers} == {"local", "ext"}


def test_active_plan_control_wins(clean_plan_env, monkeypatch):
    monkeypatch.setenv("RAG_RETRIEVAL_PROVIDERS", json.dumps({"providers": [_entry(name="envone")]}))
    monkeypatch.setattr(control, "get_retrieval_plan",
                        lambda: {"providers": [_entry(name="controlone")]})
    plan = clean_plan_env.active_retrieval_plan()
    assert plan.source == "control"
    assert [e.name for e in plan.providers] == ["controlone"]


def test_active_plan_broken_env_falls_back_to_default(clean_plan_env, monkeypatch):
    monkeypatch.setenv("RAG_RETRIEVAL_PROVIDERS", "{not json")
    plan = clean_plan_env.active_retrieval_plan()
    assert plan.source == "default"
    assert [e.name for e in plan.providers] == ["local"]
    assert "not valid JSON" in clean_plan_env.last_plan_error()


def test_active_plan_invalid_env_falls_back(clean_plan_env, monkeypatch):
    monkeypatch.setenv("RAG_RETRIEVAL_PROVIDERS", json.dumps({"providers": []}))
    plan = clean_plan_env.active_retrieval_plan()
    assert plan.source == "default"
    assert clean_plan_env.last_plan_error()


def test_active_plan_broken_control_falls_back_to_env(clean_plan_env, monkeypatch):
    monkeypatch.setenv("RAG_RETRIEVAL_PROVIDERS", json.dumps({"providers": [_entry(name="envone")]}))
    # the control file is present but its payload is invalid
    monkeypatch.setattr(control, "get_retrieval_plan",
                        lambda: {"providers": [{"name": "BAD NAME"}]})
    plan = clean_plan_env.active_retrieval_plan()
    assert plan.source == "env"
    assert [e.name for e in plan.providers] == ["envone"]
    # a broken panel file must not surface as an error (the env applies cleanly)
    assert clean_plan_env.last_plan_error() == ""


# ---------------- RRF generalization ----------------------------------------

def test_rrf_channels_matches_rrf_scores_for_the_pair():
    dense = ["a", "b", "c"]
    lex = ["b", "d"]
    # the historical pair function and the N-channel generalization agree
    pair = lexical.rrf_scores(dense, lex, k=60, weights=(1.0, 0.5))
    channels = lexical.rrf_channels([(dense, 1.0, 60), (lex, 0.5, 60)])
    assert pair == channels
    # a zero weight drops the channel
    zeroed = lexical.rrf_channels([(dense, 1.0, 60), (lex, 0.0, 60)])
    assert zeroed == {pid: 1.0 / (60 + i + 1) for i, pid in enumerate(dense)}


def test_rrf_channels_k_pair_semantics():
    dense = ["a"]
    lex = ["a"]
    pair = lexical.rrf_scores(dense, lex, k=(20, 60), weights=(1.0, 1.0))
    channels = lexical.rrf_channels([(dense, 1.0, 20), (lex, 1.0, 60)])
    assert pair == channels


# ---------------- merge ------------------------------------------------------

def _hit(provider, doc_id, text="", url="", score=None, rank=0, **meta):
    return ProviderHit(provider=provider, doc_id=doc_id, text=text, url=url,
                       score=score, rank=rank, meta=meta)


def test_merge_single_channel_ranks():
    hits = [_hit("p", "1", "one", rank=1), _hit("p", "2", "two", rank=2)]
    out = merge.merge_channels([("p", hits, 1.0)], rrf_k=60)
    assert [h["id"] for h in out] == ["p:1", "p:2"]
    # rank 1 -> 1/61, rank 2 -> 1/62
    assert out[0]["rrf"] == pytest.approx(1 / 61)
    assert out[1]["rrf"] == pytest.approx(1 / 62)
    assert out[0]["provider"] == "p"
    assert out[0]["sources"][0]["rank"] == 1


def test_merge_dedups_by_url_and_keeps_sources():
    a = _hit("p1", "doc-1", "same text", url="https://Example.com/x/", rank=1)
    b = _hit("p2", "other-id", "same text", url="https://example.com/x#frag", rank=1)
    out = merge.merge_channels([("p1", [a], 1.0), ("p2", [b], 1.0)], rrf_k=60)
    assert len(out) == 1
    hit = out[0]
    # both engines voted for the same document: the RRF sums both contributions
    assert hit["rrf"] == pytest.approx(2 / 61)
    assert len(hit["sources"]) == 2
    assert {s["provider"] for s in hit["sources"]} == {"p1", "p2"}


def test_merge_dedups_by_text_without_url():
    a = _hit("p1", "x", "the same fragment", rank=1)
    b = _hit("p2", "y", "the same fragment", rank=2)
    out = merge.merge_channels([("p1", [a], 1.0), ("p2", [b], 1.0)], rrf_k=60)
    assert len(out) == 1


def test_merge_text_does_not_merge_same_provider_entries():
    # same provider, same text, different ids: different documents (the
    # text key joins providers only, never entries of one engine)
    a = _hit("p1", "x", "boilerplate text", rank=1)
    b = _hit("p1", "y", "boilerplate text", rank=2)
    out = merge.merge_channels([("p1", [a, b], 1.0)], rrf_k=60)
    assert len(out) == 2
    assert {h["sources"][0]["doc_id"] for h in out} == {"x", "y"}


def test_merge_plain_ids_are_not_namespaced():
    a = _hit("local", "abc", "t", rank=1, plain_id=True)
    out = merge.merge_channels([("local", [a], 1.0)], rrf_k=60)
    assert out[0]["id"] == "abc"


def test_merge_is_deterministic():
    hits_a = [_hit("p1", "1", "t1", url="https://a/1", rank=1),
              _hit("p1", "2", "t2", url="https://a/2", rank=2)]
    hits_b = [_hit("p2", "1", "t2", url="https://a/2", rank=1)]
    first = merge.merge_channels([("p1", hits_a, 1.0), ("p2", hits_b, 1.0)])
    for _ in range(5):
        again = merge.merge_channels([("p1", hits_a, 1.0), ("p2", hits_b, 1.0)])
        assert [h["id"] for h in again] == [h["id"] for h in first]


def test_normalize_url():
    assert merge.normalize_url("HTTPS://Example.COM/a//") == "https://example.com/a"
    assert merge.normalize_url("https://x/y#z") == "https://x/y"
    assert merge.normalize_url("") == ""
    assert merge.normalize_url("not a url") == "not a url"
