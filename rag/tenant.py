"""Per-tenant index isolation (epic TB-64, ADR-0001): pure logic, no I/O.

A tenant is a knowledge base (``kb``): every tenant gets its own pair of
Qdrant collections -- a dense one and a lexical sparse mirror -- so one
tenant's points are physically unreachable from another tenant's queries
(the ADR decision: separate collections, not a shared collection with a
forced filter).

The feature is behind ``RAG_TENANT_ISOLATION`` (off by default: the system
keeps the historical single-collection behaviour byte-for-byte). When it is
on, indexing and search fan out over the tenant collections of the caller's
``Principal`` scope, and the startup gate (:func:`check_tenant_gate`)
rejects any key that cannot be scoped to a tenant (ADR-0001 item 8: with
isolation on there must be no unscoped keys in the config).

Collection naming (deterministic, collision-free):

- a canonical kb -- the exact string ``[a-z0-9_-]{1,200}`` with no padding --
  maps to ``tenant_<kb>``;
- anything else (uppercase, spaces, dots, more than 200 chars, ...) maps to
  ``tenant_t`` + the first 16 hex chars of the sha256 of the exact string,
  so two different kb names never share a collection name.

All functions read ``rag.config`` at call time through attribute access
(``config.TENANT_ISOLATION``, ``config.KB_MAP``, ...), never at import time:
tests patch the module attributes (``rag.config.TENANT_ISOLATION``, ``KB_MAP``,
``KB_DEFAULT``, ``COLLECTION``, ``LEX_COLLECTION``) and the flag must be
honored live. The module-level ``TENANT_ISOLATION`` re-export is only an
import convenience for callers; it is NOT what the functions consult.
"""
import hashlib
import re

from rag import config
from rag.acl import AclError, AclStore, Principal

# re-export for convenient imports (the functions read config.TENANT_ISOLATION
# live at call time -- patching rag.config is what flips the behaviour)
TENANT_ISOLATION = config.TENANT_ISOLATION

# a canonical kb: the exact string must be [a-z0-9_-]{1,200} with no padding
_KB_CANONICAL_RE = re.compile(r"[a-z0-9_-]{1,200}")


def tenant_collection(kb: str) -> str:
    """The dense collection name for one knowledge base (tenant).

    A canonical kb (``kb == kb.strip().lower()`` and a full match of
    ``[a-z0-9_-]{1,200}``) maps to ``tenant_<kb>``; any other string maps to
    ``tenant_t<sha256[:16]>``. The hash covers the exact input, so the
    mapping is deterministic and collision-free: two different kb names never
    produce the same collection name.
    """
    if kb == kb.strip().lower() and _KB_CANONICAL_RE.fullmatch(kb):
        return f"tenant_{kb}"
    return "tenant_t" + hashlib.sha256(kb.encode("utf-8")).hexdigest()[:16]


def tenant_lex_collection(kb: str) -> str:
    """The lexical sparse mirror collection name for one knowledge base.

    The mirror follows the dense collection: ``tenant_collection(kb) + "_lex"``,
    the same shape the shared ``code`` / ``code_lex`` pair uses.
    """
    return tenant_collection(kb) + "_lex"


def planned_kbs() -> list[str]:
    """Every kb name the indexer may plan: KB_MAP values plus KB_DEFAULT.

    The list is sorted and deduplicated, so it is a stable startup plan input
    (the ``RAG_EMBED_MODELS`` pattern: plan collections at startup). Canonical
    and hashed names never collide, so distinct kb names stay distinct here.
    """
    names = {kb for _source, _repo, kb in config.KB_MAP}
    names.add(config.KB_DEFAULT)
    return sorted(names)


def principal_collections(principal: Principal) -> list[tuple[str, str]]:
    """The (dense, lex) collection pairs one search request fans out over.

    Feature off: the historical pair ``(COLLECTION, LEX_COLLECTION)`` -- the
    single shared collection, whatever the principal's scope. Feature on: one
    pair per kb in the principal's kb scope. A scoped principal without a kb
    scope when the feature is on would silently search nothing, so the
    defensive ``AclError`` here makes the mistake impossible to ship: the
    startup gate rejects such keys before the service ever runs.
    """
    if not config.TENANT_ISOLATION:
        return [(config.COLLECTION, config.LEX_COLLECTION)]
    if principal.kb is None:
        raise AclError(
            f"RAG_TENANT_ISOLATION is on: principal {principal.name!r} has no kb scope; "
            "every key must be scoped to at least one knowledge base")
    return [(tenant_collection(kb), tenant_lex_collection(kb)) for kb in principal.kb]


def check_tenant_gate(acl_store: AclStore) -> None:
    """Fail fast at startup when the isolation feature is on and a key cannot
    be scoped to a tenant (ADR-0001, TB-64 key gate, phase item 8).

    Feature off: no-op -- the historical behaviour. Feature on: every key
    must carry a kb scope. An unscoped (legacy) key or one with an empty/absent
    kb scope would read and write the shared collection and break isolation,
    so the service must refuse to start. The ``AclError`` message lists the
    offending key names (names only, never secrets).
    """
    if not config.TENANT_ISOLATION:
        return
    offenders = sorted(
        p.name for p in acl_store.principals() if p.unscoped or not p.kb)
    if offenders:
        raise AclError(
            "RAG_TENANT_ISOLATION is on: every key must carry a kb scope; "
            "unscoped or kb-less keys would break tenant isolation: "
            + ", ".join(repr(name) for name in offenders))