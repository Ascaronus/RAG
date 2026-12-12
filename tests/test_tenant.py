"""Per-tenant index isolation (epic TB-64, ADR-0001): unit tests for rag.tenant.

Covers the pure logic of the module: tenant collection naming (canonical vs
hashed form, determinism, collision-freedom), the lexical mirror name, the
planned-kb list, the per-principal collection fan-out and the startup key
gate. The feature flag is patched on ``rag.config`` (module attribute, never
``os.environ``) exactly like every other test in this suite, and the functions
must honor the patched value live.
"""
import hashlib

import pytest

from rag import config
from rag import tenant
from rag.acl import AclError, AclStore, Principal


def _store(*principals):
    """An AclStore over the given principals (secrets are irrelevant here)."""
    return AclStore(
        by_key={f"secret-{i}": p for i, p in enumerate(principals)},
        enabled=True,
        file_path="acl.json",
    )


def _hash_form(kb: str) -> str:
    """The expected hashed name for a non-canonical kb (same formula)."""
    return "tenant_t" + hashlib.sha256(kb.encode("utf-8")).hexdigest()[:16]


# --- tenant_collection: naming ------------------------------------------------------

@pytest.mark.parametrize("kb", [
    "team-a",
    "default",
    "team_1-2",
    "a",
    "a" * 200,                      # the canonical length cap is inclusive
])
def test_tenant_collection_canonical_kb_uses_plain_form(kb):
    assert tenant.tenant_collection(kb) == f"tenant_{kb}"


@pytest.mark.parametrize("kb", [
    "Team-A",         # uppercase
    "team a",         # space
    "team.a",         # dot
    "team/a",         # slash
    "team-a ",        # trailing space
    "",               # empty string is never canonical
    "a" * 201,        # over the length cap
])
def test_tenant_collection_non_canonical_kb_uses_hash_form(kb):
    assert tenant.tenant_collection(kb) == _hash_form(kb)


def test_tenant_collection_hash_form_shape():
    name = tenant.tenant_collection("Team-A")
    assert name.startswith("tenant_t")
    assert len(name) == len("tenant_t") + 16
    # the suffix is hex only: no part of the input can appear in the name
    assert set(name[len("tenant_t"):]) <= set("0123456789abcdef")


def test_tenant_collection_canonical_length_is_prefix_plus_kb():
    for kb in ("team-a", "x" * 200):
        assert len(tenant.tenant_collection(kb)) == len("tenant_") + len(kb)


def test_tenant_collection_is_deterministic():
    assert tenant.tenant_collection("team-a") == tenant.tenant_collection("team-a")
    assert tenant.tenant_collection("Team-A") == tenant.tenant_collection("Team-A")


def test_tenant_collection_distinct_kbs_never_collide():
    kbs = ["team-a", "team-b", "Team-A", "team A", "team.a", "team/a",
           "TEAM-A", "team-a ", "", "a" * 200, "a" * 201]
    names = {tenant.tenant_collection(kb) for kb in kbs}
    assert len(names) == len(kbs)


# --- tenant_lex_collection ----------------------------------------------------------

def test_tenant_lex_collection_canonical():
    assert tenant.tenant_lex_collection("team-a") == "tenant_team-a_lex"


def test_tenant_lex_collection_non_canonical():
    assert tenant.tenant_lex_collection("Team-A") == _hash_form("Team-A") + "_lex"


def test_tenant_lex_collection_follows_dense_name():
    for kb in ("team-a", "Team-A"):
        assert tenant.tenant_lex_collection(kb) == tenant.tenant_collection(kb) + "_lex"


# --- planned_kbs --------------------------------------------------------------------

def test_planned_kbs_sorted_deduplicated(monkeypatch):
    monkeypatch.setattr(config, "KB_MAP", [
        ("git", "org/app", "team-a"),
        ("youtrack", None, "team-tickets"),
        ("git", None, "team-a"),          # duplicate kb from another entry
    ])
    monkeypatch.setattr(config, "KB_DEFAULT", "default")
    assert tenant.planned_kbs() == ["default", "team-a", "team-tickets"]


def test_planned_kbs_default_deduplicated_against_map(monkeypatch):
    monkeypatch.setattr(config, "KB_MAP", [("git", None, "team-a")])
    monkeypatch.setattr(config, "KB_DEFAULT", "team-a")  # same as a map value
    assert tenant.planned_kbs() == ["team-a"]


def test_planned_kbs_empty_map_is_just_the_default(monkeypatch):
    monkeypatch.setattr(config, "KB_MAP", [])
    monkeypatch.setattr(config, "KB_DEFAULT", "default")
    assert tenant.planned_kbs() == ["default"]


def test_planned_kbs_reads_config_at_call_time(monkeypatch):
    # the plan is built from the live config attributes, not an import snapshot
    monkeypatch.setattr(config, "KB_MAP", [("git", None, "zeta")])
    monkeypatch.setattr(config, "KB_DEFAULT", "alpha")
    assert tenant.planned_kbs() == ["alpha", "zeta"]
    monkeypatch.setattr(config, "KB_MAP", [("git", None, "beta")])
    monkeypatch.setattr(config, "KB_DEFAULT", "alpha")
    assert tenant.planned_kbs() == ["alpha", "beta"]


# --- principal_collections ----------------------------------------------------------

def test_principal_collections_off_is_the_shared_pair(monkeypatch):
    monkeypatch.setattr(config, "TENANT_ISOLATION", False)
    monkeypatch.setattr(config, "COLLECTION", "code")
    monkeypatch.setattr(config, "LEX_COLLECTION", "code_lex")
    p = Principal(name="team-a", kb=("team-a",))
    assert tenant.principal_collections(p) == [("code", "code_lex")]


def test_principal_collections_off_ignores_scope(monkeypatch):
    # with the feature off even an unscoped legacy key gets the shared pair
    monkeypatch.setattr(config, "TENANT_ISOLATION", False)
    monkeypatch.setattr(config, "COLLECTION", "main")
    monkeypatch.setattr(config, "LEX_COLLECTION", "main_lex")
    p = Principal(name="legacy")
    assert tenant.principal_collections(p) == [("main", "main_lex")]


def test_principal_collections_on_fans_out_per_kb(monkeypatch):
    monkeypatch.setattr(config, "TENANT_ISOLATION", True)
    p = Principal(name="team-a", kb=("team-a", "team-b"))
    assert tenant.principal_collections(p) == [
        ("tenant_team-a", "tenant_team-a_lex"),
        ("tenant_team-b", "tenant_team-b_lex"),
    ]


def test_principal_collections_on_keeps_scope_order(monkeypatch):
    monkeypatch.setattr(config, "TENANT_ISOLATION", True)
    p = Principal(name="p", kb=("zeta", "alpha"))
    assert tenant.principal_collections(p) == [
        ("tenant_zeta", "tenant_zeta_lex"),
        ("tenant_alpha", "tenant_alpha_lex"),
    ]


def test_principal_collections_on_uses_hash_form_for_non_canonical_kb(monkeypatch):
    monkeypatch.setattr(config, "TENANT_ISOLATION", True)
    p = Principal(name="p", kb=("Team-A",))
    assert tenant.principal_collections(p) == [
        (_hash_form("Team-A"), _hash_form("Team-A") + "_lex"),
    ]


def test_principal_collections_on_without_kb_scope_raises(monkeypatch):
    # defensive check: the startup gate rejects such keys, but the fan-out
    # must never silently return an empty pair list
    monkeypatch.setattr(config, "TENANT_ISOLATION", True)
    p = Principal(name="reader", source=("youtrack",))
    with pytest.raises(AclError) as exc:
        tenant.principal_collections(p)
    assert "reader" in str(exc.value)
    assert "kb scope" in str(exc.value)


def test_principal_collections_off_unscoped_key_is_fine(monkeypatch):
    monkeypatch.setattr(config, "TENANT_ISOLATION", False)
    monkeypatch.setattr(config, "COLLECTION", "code")
    monkeypatch.setattr(config, "LEX_COLLECTION", "code_lex")
    assert tenant.principal_collections(Principal(name="legacy")) == [
        ("code", "code_lex")]


# --- check_tenant_gate ---------------------------------------------------------------

def test_check_tenant_gate_off_is_noop(monkeypatch):
    monkeypatch.setattr(config, "TENANT_ISOLATION", False)
    store = _store(Principal(name="legacy"))  # unscoped: fine while off
    assert tenant.check_tenant_gate(store) is None


def test_check_tenant_gate_on_all_keys_scoped(monkeypatch):
    monkeypatch.setattr(config, "TENANT_ISOLATION", True)
    store = _store(
        Principal(name="team-a", kb=("team-a",)),
        Principal(name="team-b", kb=("team-b",), source=("git",)),
    )
    assert tenant.check_tenant_gate(store) is None


def test_check_tenant_gate_on_empty_store_is_ok(monkeypatch):
    monkeypatch.setattr(config, "TENANT_ISOLATION", True)
    assert tenant.check_tenant_gate(_store()) is None


def test_check_tenant_gate_on_unscoped_key_raises_with_name(monkeypatch):
    monkeypatch.setattr(config, "TENANT_ISOLATION", True)
    store = _store(
        Principal(name="team-a", kb=("team-a",)),
        Principal(name="legacy"),  # unscoped legacy key: gate violation
    )
    with pytest.raises(AclError) as exc:
        tenant.check_tenant_gate(store)
    message = str(exc.value)
    assert "legacy" in message
    # only the offending key is blamed; the scoped one is not
    assert "team-a" not in message


def test_check_tenant_gate_on_key_without_kb_scope_raises(monkeypatch):
    # a source-scoped key still has no tenant: it would read the shared pair
    monkeypatch.setattr(config, "TENANT_ISOLATION", True)
    store = _store(Principal(name="reader", source=("youtrack",)))
    with pytest.raises(AclError) as exc:
        tenant.check_tenant_gate(store)
    assert "reader" in str(exc.value)


def test_check_tenant_gate_on_empty_kb_tuple_raises(monkeypatch):
    monkeypatch.setattr(config, "TENANT_ISOLATION", True)
    store = _store(Principal(name="p", kb=()))
    with pytest.raises(AclError):
        tenant.check_tenant_gate(store)


def test_check_tenant_gate_on_lists_every_offender(monkeypatch):
    monkeypatch.setattr(config, "TENANT_ISOLATION", True)
    store = _store(
        Principal(name="ok", kb=("team-a",)),
        Principal(name="legacy"),
        Principal(name="reader", source=("youtrack",)),
    )
    with pytest.raises(AclError) as exc:
        tenant.check_tenant_gate(store)
    message = str(exc.value)
    assert "legacy" in message
    assert "reader" in message
    assert "ok" not in message


# --- module surface ------------------------------------------------------------------

def test_tenant_module_reexports_the_flag():
    # convenience re-export for `from rag.tenant import TENANT_ISOLATION`;
    # the functions consult rag.config.TENANT_ISOLATION live instead
    assert isinstance(tenant.TENANT_ISOLATION, bool)