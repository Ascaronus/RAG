"""Multiple embedding models (plan item 34): RAG_EMBED_MODELS parsing, defaults
and the write-side ModelPlan (entries bound to their providers).

The empty-config path must stay byte-for-byte the historical behaviour: one
model (EMBED_MODEL/EMBED_DIM) on the RAG_COLLECTION collection.
"""
import pytest

from rag import config
from rag.indexer.models import (
    EmbedModelsError,
    ModelPlan,
    active_models,
    default_entry,
    parse_embed_models,
)

VALID = (
    '[{"name":"minilm","model":"m-mini","dim":384,"default":true},'
    '{"name":"bge","model":"m-bge","dim":768}]'
)


# --- parsing ----------------------------------------------------------------------

def test_empty_config_is_no_entries():
    assert parse_embed_models("") == []
    assert parse_embed_models("   ") == []


def test_parse_valid_list_normalizes_collections_and_default():
    entries = parse_embed_models(VALID)
    assert [e["name"] for e in entries] == ["minilm", "bge"]
    # collection = code_<name> unless the entry carries an explicit one
    assert entries[0]["collection"] == "code_minilm"
    assert entries[1]["collection"] == "code_bge"
    assert entries[0]["default"] is True
    assert entries[1]["default"] is False
    assert entries[0]["model"] == "m-mini"
    assert entries[0]["dim"] == 384


def test_default_resolved_to_first_entry_when_unmarked():
    entries = parse_embed_models('[{"name":"a","model":"m","dim":8}]')
    assert entries[0]["default"] is True


def test_explicit_collection_wins_over_code_name():
    entries = parse_embed_models(
        '[{"name":"a","model":"m","dim":8,"collection":"legacy_code"}]')
    assert entries[0]["collection"] == "legacy_code"


@pytest.mark.parametrize("raw", [
    "{not json",                                                    # malformed JSON
    '{"name":"a","model":"m","dim":8}',                             # not a list
    '[{"name":"a","model":"m","dim":8},"x"]',                       # non-object entry
    '[{"name":"","model":"m","dim":8}]',                            # empty name
    '[{"name":"bad name","model":"m","dim":8}]',                    # name chars
    '[{"name":"a","model":"","dim":8}]',                            # empty model
    '[{"name":"a","model":"m","dim":0}]',                           # zero dim
    '[{"name":"a","model":"m","dim":-4}]',                          # negative dim
    '[{"name":"a","model":"m","dim":"384"}]',                       # dim as string
    '[{"name":"a","model":"m","dim":true}]',                        # bool is not int
    '[{"name":"a","model":"m","dim":8,"collection":"x y"}]',        # bad collection
    # duplicate name
    '[{"name":"a","model":"m","dim":8},{"name":"a","model":"m2","dim":8}]',
    # duplicate collection (implicit and explicit collide)
    '[{"name":"b","model":"m","dim":8},{"name":"a","model":"m2","dim":8,"collection":"code_b"}]',
    # two defaults
    '[{"name":"a","model":"m","dim":8,"default":true},'
    '{"name":"b","model":"m2","dim":8,"default":true}]',
])
def test_invalid_configs_raise(raw):
    with pytest.raises(EmbedModelsError):
        parse_embed_models(raw)


def test_error_is_a_value_error():
    # callers may catch ValueError; the indexer fails fast at startup
    assert issubclass(EmbedModelsError, ValueError)


# --- fallback and env integration ----------------------------------------------------

def test_default_entry_matches_the_current_single_model_config():
    entry = default_entry()
    assert entry["model"] == config.EMBED_MODEL
    assert entry["dim"] == config.EMBED_DIM
    assert entry["collection"] == config.COLLECTION
    assert entry["default"] is True


def test_active_models_without_env_is_the_historical_behaviour(monkeypatch):
    monkeypatch.delenv("RAG_EMBED_MODELS", raising=False)
    assert active_models() == [default_entry()]


def test_active_models_reads_the_env(monkeypatch):
    monkeypatch.setenv("RAG_EMBED_MODELS", VALID)
    entries = active_models()
    assert [e["collection"] for e in entries] == ["code_minilm", "code_bge"]
    assert next(e for e in entries if e["default"])["name"] == "minilm"


def test_active_models_invalid_config_raises(monkeypatch):
    # a broken model plan must stop the indexer at startup, not silently
    # index with the wrong dimension
    monkeypatch.setenv("RAG_EMBED_MODELS", "[broken")
    with pytest.raises(EmbedModelsError):
        active_models()


# --- ModelPlan (the write-side resolution) ----------------------------------------

class FakeProvider:
    """Provider stand-in: identity only, the plan never calls into it here."""

    def __init__(self, name: str):
        self.name = name


def test_model_plan_binds_providers_to_entries():
    entries = parse_embed_models(VALID)
    providers = {e["name"]: FakeProvider(e["name"]) for e in entries}
    plan = ModelPlan(entries, providers)
    assert plan.entries == entries
    assert plan.providers is providers
    # per-entry lookup returns the registered provider instance
    assert plan.provider("minilm") is providers["minilm"]
    assert plan.provider("bge") is providers["bge"]
    # the default entry and its provider resolve through the same mapping
    assert plan.default["name"] == "minilm"
    assert plan.default_provider is providers["minilm"]


def test_model_plan_default_entry_may_carry_an_explicit_collection():
    # the default entry's collection drives the history writes; an explicit
    # "collection" key wins over the code_<name> default
    entries = parse_embed_models(
        '[{"name":"legacy","model":"m","dim":8,"default":true,"collection":"old_code"}]')
    plan = ModelPlan(entries, {"legacy": FakeProvider("legacy")})
    assert plan.default["collection"] == "old_code"


def test_model_plan_unknown_provider_name_raises():
    entries = parse_embed_models(VALID)
    plan = ModelPlan(entries, {e["name"]: FakeProvider(e["name"]) for e in entries})
    with pytest.raises(ValueError):
        plan.provider("nope")


def test_model_plan_missing_provider_fails_at_construction():
    # fail-fast: a half-bound plan must not reach the sync loop
    entries = parse_embed_models(VALID)
    with pytest.raises(ValueError):
        ModelPlan(entries, {"minilm": FakeProvider("minilm")})  # "bge" missing


def test_model_plan_empty_entries_rejected():
    # the write path indexes at least one entry; an empty plan is a bug
    with pytest.raises(ValueError):
        ModelPlan([], {})


def test_model_plan_over_the_single_model_fallback(monkeypatch):
    # empty RAG_EMBED_MODELS: the plan is the historical one-element shape
    monkeypatch.delenv("RAG_EMBED_MODELS", raising=False)
    entries = active_models()
    plan = ModelPlan(entries, {e["name"]: FakeProvider(e["name"]) for e in entries})
    assert plan.default["collection"] == config.COLLECTION
    assert plan.default["dim"] == config.EMBED_DIM
    assert plan.default["model"] == config.EMBED_MODEL
