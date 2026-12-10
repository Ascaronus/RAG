"""Deterministic query expansion (TB-58 item 42): pure logic + search wiring.

The pure tests pin the dictionary knobs on rag.api.settings (the expansion
module reads them dynamically, so attribute patches apply) and reset the
module cache between tests. The integration tests run the real run_search
pipeline with the model/Qdrant/lexical seams faked and assert that the
expanded text reaches both channels while the response keeps the original
query.
"""
import json
import types

import pytest

import rag.events as ev
from rag import query_expansion as qe
from rag.api import deps, settings
from rag.api.services import lexical_channel
from rag.api.services import search as search_svc


def _pin(monkeypatch, *, enabled=True, inline="", file=""):
    """Pin the expansion knobs (tests must not read the developer's env)."""
    monkeypatch.setattr(settings, "QUERY_EXPANSION", enabled)
    monkeypatch.setattr(settings, "SYNONYMS", inline)
    monkeypatch.setattr(settings, "SYNONYMS_FILE", file)
    qe._reset_cache()


@pytest.fixture(autouse=True)
def _clean_module_cache():
    """The dictionary cache is module state: isolate every test."""
    qe._reset_cache()
    yield
    qe._reset_cache()


# ---------------- pure logic: expand_query ----------------

def test_single_word_key_expansion(monkeypatch):
    _pin(monkeypatch, inline=json.dumps({"deploy": ["deployment", "rollout"]}))
    expanded, applied = qe.expand_query("how to deploy the service", True)
    assert expanded == "how to deploy the service deployment rollout"
    assert applied == ["deploy -> deployment, rollout"]


def test_multiword_key_expansion(monkeypatch):
    _pin(monkeypatch, inline=json.dumps({"rate limit": ["throttling", "rate limiting"]}))
    expanded, applied = qe.expand_query("rate limit in nginx", True)
    assert expanded == "rate limit in nginx throttling rate limiting"
    assert applied == ["rate limit -> throttling, rate limiting"]


def test_case_insensitive_matching(monkeypatch):
    _pin(monkeypatch, inline=json.dumps({"Deploy": ["deployment"]}))
    expanded, applied = qe.expand_query("DEPLOY the pipeline", True)
    assert expanded == "DEPLOY the pipeline deployment"
    assert applied == ["Deploy -> deployment"]


def test_existing_variants_are_not_duplicated(monkeypatch):
    _pin(monkeypatch, inline=json.dumps({"deploy": ["deployment", "rollout"]}))
    expanded, applied = qe.expand_query("deploy deployment", True)
    assert expanded == "deploy deployment rollout"
    assert applied == ["deploy -> rollout"]
    # every variant already present: nothing is appended, nothing is applied
    expanded, applied = qe.expand_query("deploy deployment rollout", True)
    assert (expanded, applied) == ("deploy deployment rollout", [])


def test_word_boundaries_protect_longer_words(monkeypatch):
    _pin(monkeypatch, inline=json.dumps({"deploy": ["deploys"]}))
    assert qe.expand_query("redeploy this", True) == ("redeploy this", [])
    assert qe.expand_query("deployment ready", True) == ("deployment ready", [])
    # a boundary at punctuation is fine
    expanded, applied = qe.expand_query("deploy:", True)
    assert expanded == "deploy: deploys"
    assert applied == ["deploy -> deploys"]


def test_entry_fires_through_a_variant(monkeypatch):
    _pin(monkeypatch, inline=json.dumps({"deployment": ["deploy", "rollout"]}))
    expanded, applied = qe.expand_query("rollout the service", True)
    assert expanded == "rollout the service deploy"
    assert applied == ["deployment -> deploy"]


def test_each_entry_recorded_once(monkeypatch):
    _pin(monkeypatch, inline=json.dumps({"deploy": ["deployment"]}))
    expanded, applied = qe.expand_query("deploy deploy deploy", True)
    assert applied == ["deploy -> deployment"]
    assert expanded == "deploy deploy deploy deployment"


def test_multiple_entries_apply_independently(monkeypatch):
    _pin(monkeypatch, inline=json.dumps({"deploy": ["deployment"], "ship": ["shipper"]}))
    expanded, applied = qe.expand_query("deploy and ship", True)
    assert expanded == "deploy and ship deployment shipper"
    assert applied == ["deploy -> deployment", "ship -> shipper"]


def test_disabled_passthrough(monkeypatch):
    _pin(monkeypatch, inline=json.dumps({"deploy": ["deployment"]}))
    assert qe.expand_query("deploy now", False) == ("deploy now", [])


def test_no_dictionary_passthrough(monkeypatch):
    _pin(monkeypatch)  # no file, no inline: enabled but a no-op
    assert qe.expand_query("anything goes", True) == ("anything goes", [])
    assert qe.expansions_configured() is False
    # the empty result is cached: still a passthrough, no reload
    assert qe.expand_query("anything goes", True) == ("anything goes", [])


def test_expansion_enabled_flag_values(monkeypatch):
    for raw in ("1", "true", "yes", "TRUE", " Yes "):
        monkeypatch.setattr(settings, "QUERY_EXPANSION", raw)
        assert qe.expansion_enabled() is True
    for raw in ("", "0", "no", "maybe", None):
        monkeypatch.setattr(settings, "QUERY_EXPANSION", raw)
        assert qe.expansion_enabled() is False
    monkeypatch.setattr(settings, "QUERY_EXPANSION", True)
    assert qe.expansion_enabled() is True


# ---------------- dictionary loading ----------------

def test_file_dictionary(monkeypatch, tmp_path):
    path = tmp_path / "syn.json"
    path.write_text(json.dumps({"deploy": ["deployment", "rollout"]}), encoding="utf-8")
    _pin(monkeypatch, file=str(path))
    expanded, applied = qe.expand_query("how to deploy", True)
    assert expanded == "how to deploy deployment rollout"
    assert applied == ["deploy -> deployment, rollout"]
    assert qe.expansions_configured() is True


def test_file_wins_over_inline(monkeypatch, tmp_path):
    path = tmp_path / "syn.json"
    path.write_text(json.dumps({"deploy": ["deployment"]}), encoding="utf-8")
    _pin(monkeypatch, file=str(path), inline=json.dumps({"deploy": ["INLINE-NEVER-USED"]}))
    expanded, applied = qe.expand_query("deploy", True)
    assert expanded == "deploy deployment"
    assert "INLINE-NEVER-USED" not in expanded


def test_broken_json_file_passthrough(monkeypatch, tmp_path, capsys):
    path = tmp_path / "syn.json"
    path.write_text("{not valid json", encoding="utf-8")
    _pin(monkeypatch, file=str(path))
    assert qe.expand_query("deploy", True) == ("deploy", [])
    err = capsys.readouterr().err
    assert "[query_expansion]" in err
    assert err.count("[query_expansion]") == 1  # warned once
    # the failure is cached: the next call is silent and still a passthrough
    assert qe.expand_query("deploy", True) == ("deploy", [])
    assert capsys.readouterr().err == ""


def test_broken_inline_json_passthrough(monkeypatch, capsys):
    _pin(monkeypatch, inline="{nope")
    assert qe.expand_query("deploy", True) == ("deploy", [])
    assert "[query_expansion]" in capsys.readouterr().err


def test_missing_file_passthrough(monkeypatch, tmp_path):
    _pin(monkeypatch, file=str(tmp_path / "does-not-exist.json"))
    assert qe.expand_query("deploy", True) == ("deploy", [])


def test_non_dict_json_passthrough(monkeypatch, tmp_path):
    path = tmp_path / "syn.json"
    path.write_text("[1, 2, 3]", encoding="utf-8")
    _pin(monkeypatch, file=str(path))
    assert qe.expand_query("deploy", True) == ("deploy", [])


def test_non_string_value_passthrough(monkeypatch):
    _pin(monkeypatch, inline='{"deploy": ["deployment", 42]}')
    assert qe.expand_query("deploy", True) == ("deploy", [])


def test_non_list_value_passthrough(monkeypatch):
    _pin(monkeypatch, inline='{"deploy": "deployment"}')  # the value must be a list
    assert qe.expand_query("deploy", True) == ("deploy", [])


# ---------------- integration with the real search pipeline ----------------

def _req(query, hybrid=True):
    return types.SimpleNamespace(query=query, top_k=3, max_tokens=None,
                                 filters=None, hybrid=hybrid)


def _wire_search(monkeypatch, tmp_path, inline=""):
    """Run the real pipeline against faked model/Qdrant/lexical seams.

    Returns the lists the fakes received: the texts sent to embedding and the
    texts sent to the lexical channel.
    """
    embedded: list[str] = []
    lex_queries: list[str] = []

    class FakeModel:
        def embed(self, texts):
            embedded.extend(texts)
            return [[0.1, 0.2, 0.3]]

    class FakeStore:
        def dense_search(self, collection, vector, flt=None, limit=10, with_payload=True):
            return {"result": []}

    def fake_lex_hits(query, flt, limit):
        lex_queries.append(query)
        return []

    monkeypatch.setattr(deps, "get_model", lambda: FakeModel())
    monkeypatch.setattr(deps, "STORE", FakeStore())
    monkeypatch.setattr(lexical_channel, "lex_available", lambda: True)
    monkeypatch.setattr(lexical_channel, "lexical_hits", fake_lex_hits)
    monkeypatch.setattr(ev, "EVENTS_DIR", tmp_path)
    # deterministic pipeline: no control-file rerank override, no query cache
    monkeypatch.setattr(search_svc.control, "resolve_rerank_mode", lambda default: "none")
    monkeypatch.setattr(settings, "SEARCH_CACHE_TTL", 0.0)
    _pin(monkeypatch, inline=inline)
    return embedded, lex_queries


def test_run_search_expands_query_for_both_channels(monkeypatch, tmp_path):
    embedded, lex_queries = _wire_search(
        monkeypatch, tmp_path, inline=json.dumps({"deploy": ["deployment", "rollout"]}))
    result = search_svc.run_search(_req("how to deploy"), channel="test")
    assert embedded == ["how to deploy deployment rollout"]
    assert lex_queries == ["how to deploy deployment rollout"]
    assert result["query"] == "how to deploy"  # the response keeps the original
    assert result["expanded"] == ["deploy -> deployment, rollout"]


def test_run_search_disabled_uses_original_query(monkeypatch, tmp_path):
    embedded, lex_queries = _wire_search(
        monkeypatch, tmp_path, inline=json.dumps({"deploy": ["deployment"]}))
    monkeypatch.setattr(settings, "QUERY_EXPANSION", False)
    result = search_svc.run_search(_req("how to deploy"), channel="test")
    assert embedded == ["how to deploy"]
    assert lex_queries == ["how to deploy"]
    assert "expanded" not in result
    assert result["query"] == "how to deploy"


def test_run_search_no_match_uses_original_query(monkeypatch, tmp_path):
    # a dictionary is configured but nothing matches: the response is unchanged
    embedded, lex_queries = _wire_search(
        monkeypatch, tmp_path, inline=json.dumps({"zebra": ["zebras"]}))
    result = search_svc.run_search(_req("how to deploy"), channel="test")
    assert embedded == ["how to deploy"]
    assert lex_queries == ["how to deploy"]
    assert "expanded" not in result


def test_run_search_expansion_seam_is_patchable(monkeypatch, tmp_path):
    # the search module resolves expand_query/expansions_configured at call
    # time, so the stage can be faked without any dictionary
    embedded, lex_queries = _wire_search(monkeypatch, tmp_path)
    monkeypatch.setattr(search_svc, "expand_query",
                        lambda q, enabled: (q + " deployment", ["fake -> expansion"]))
    monkeypatch.setattr(search_svc, "expansions_configured", lambda: True)
    result = search_svc.run_search(_req("how to deploy"), channel="test")
    assert embedded == ["how to deploy deployment"]
    assert lex_queries == ["how to deploy deployment"]
    assert result["expanded"] == ["fake -> expansion"]
