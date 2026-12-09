"""Multiple embedding models (plan item 34): RAG_EMBED_MODELS parsing and defaults.

The empty-config path must stay byte-for-byte the historical behaviour: one
model (EMBED_MODEL/EMBED_DIM) on the RAG_COLLECTION collection.
"""
import pytest

from rag import config
from rag.indexer.models import (
    EmbedModelsError,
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
