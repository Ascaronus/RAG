"""Process-wide singletons: the Qdrant client, the embedding model, the reranker.

The lazy singletons (embedding model, reranker) are created under per-object
locks (RAG-7): concurrent first calls share one fully-initialized instance, a
failed creation leaves the global unset for a clean retry, and the warm path
stays a lock-free read.

Also the API-facing error helpers: Qdrant error texts may reach a response and
may contain URLs, so they are redacted against the known secret values
(``rag.settings.SECRET_ENV``) before leaving the process.

The API-key ACL store (TB-59 phase 1) lives here too: it is an api-service
singleton, deliberately NOT in settings.py, which the web panel imports for
the key contract alone (the web container does not mount the repos volume
where the ACL file lives).

TB-62 phase 3 adds hot reload: when RAG_ACL_FILE is set, the store built at
import stays as the fail-fast baseline, and :func:`get_acl_store` may rebuild
it in place when the file's mtime changes (panel edits take effect without a
restart). The startup behaviour is unchanged: a set-but-missing or invalid
file still raises at import.
"""
import os
import threading
import time

from rag import acl, config, tenant
from rag.api import settings
from rag.api.services import rerank as rerank_mod
from rag.qdrant import Qdrant, QdrantError
from rag.secrets import redact as _secret_redact
from rag.store import get_store

CLIENT = Qdrant(config.QDRANT_URL, config.QDRANT_API_KEY)
# Vector-store facade: the services go through STORE (step D2a), and since
# step D2b the backend is selected by RAG_VECTOR_BACKEND (qdrant default,
# sqlite optional - plan item 47); CLIENT stays as the raw client seam.
STORE = get_store()

# Named API keys with kb/source/repo scopes (TB-59 phase 1): env keys become
# legacy unscoped principals; RAG_ACL_FILE (optional) adds the file principals.
# Unset RAG_ACL_FILE = the feature is off, behaviour identical to before TB-59.
# A set but missing or invalid file raises at import: fail fast at startup
# instead of running with a silently wrong ACL (the RAG_KB_MAP pattern).
ACL_STORE = acl.build_store(settings.API_KEYS, os.environ.get("RAG_ACL_FILE", "").strip())

# TB-64 tenant isolation gate (ADR-0001, key gate item 8): with
# RAG_TENANT_ISOLATION on, every key must carry a kb scope -- an unscoped or
# kb-less key would read and write the shared collection and break isolation,
# so the service refuses to start. Same fail-fast pattern as a broken ACL
# file; the flag is off by default, so the gate is a no-op in the normal mode.
tenant.check_tenant_gate(ACL_STORE)

# ---------------- ACL hot reload (TB-62 phase 3) ----------------
#
# The panel writes acl.json on the shared volume; the api must see key edits
# without a restart. Same pattern as the link-graph cache in
# rag.api.services.search: stat the file at most once per ACL_RELOAD_TTL
# seconds and rebuild only when the mtime really changed. A missing file or
# a file that fails validation at reload time keeps the previous store (the
# startup fail-fast above already proved the file good once); the error is
# journaled best-effort, never logged with secrets and never fatal.

ACL_RELOAD_TTL = 5.0

# cache state: {"store": current store or None until first use,
#                "mtime": mtime of the file the store was built from,
#                "at": monotonic time of the last check}
_acl_cache: dict = {"store": None, "mtime": None, "at": 0.0}
_acl_cache_lock = threading.Lock()


def _stat_mtime(file_path: str) -> float | None:
    """The file mtime, or None when the stat fails (missing file, I/O error)."""
    try:
        return os.stat(file_path).st_mtime
    except OSError:
        return None


def _journal_acl_reload_error(file_path: str, e: acl.AclError) -> None:
    """Best-effort journal entry for a failed hot reload; never raises.

    The message carries the file path and the validation error text only --
    AclError messages are built from entry names and field names, and the
    text is additionally run through the secret redactor as defence in depth;
    key secrets never reach the journal.
    """
    try:
        from rag import events

        events.append_event("api", {
            "type": "acl_reload_error",
            "component": "api",
            "operation": "acl_reload",
            "source": None,
            "message": redact(
                f"ACL hot reload failed for {file_path}; "
                f"keeping the previous store: {e}"),
            "request_id": None,
        })
    except Exception:
        pass  # journaling must never break authentication


def _journal_acl_file_permissions(file_path: str) -> None:
    """Journal when the ACL file is readable by group/other (POSIX only).

    The ACL file carries key secrets in plain text, so mode & 0o077 on it is
    a misconfiguration worth exactly one journal event per store load: the
    startup hook in ``rag.api.main`` and every successful hot-reload rebuild
    in :func:`get_acl_store` call this. The event carries the path and the
    mode only -- never a secret value. On Windows there is no POSIX mode to
    check (the check is skipped by design); a stat failure is silent (a
    missing/unreadable file is an error path of its own). Journaling never
    raises.
    """
    if os.name != "posix" or not file_path:
        return
    try:
        mode = os.stat(file_path).st_mode
    except OSError:
        return
    if not mode & 0o077:
        return
    try:
        from rag import events

        events.append_event("api", {
            "type": "acl_file_permissions",
            "component": "api",
            "operation": "acl_load",
            "source": None,
            "message": (
                f"ACL file {file_path} is readable by group/other "
                f"(mode {oct(mode & 0o777)}): key secrets may be exposed to "
                f"other local users; tighten the file permissions"),
            "request_id": None,
        })
    except Exception:
        pass  # journaling must never break authentication


def get_acl_store() -> acl.AclStore:
    """The current ACL store, hot-reloaded when RAG_ACL_FILE changes (TB-62 p3).

    - Empty ``RAG_ACL_FILE`` (feature off): returns the module-level
      ``ACL_STORE`` as-is. This also keeps the test seam intact: tests that
      monkeypatch ``deps.ACL_STORE`` keep working because the patched
      attribute is read on every call.
    - Set: under a short lock, at most once per ``ACL_RELOAD_TTL`` seconds,
      stat the file; when the mtime changed, rebuild via ``acl.build_store``
      and swap the cached store. A missing file (stat failure) keeps the
      previous store; an ``AclError`` at rebuild time also keeps the previous
      store and is journaled best-effort -- a bad intermediate file must not
      take the running service down (the startup fail-fast already passed).

    The lock is held only for the stat and the rare rebuild; request latency
    is unaffected except on the TTL boundary.
    """
    file_path = os.environ.get("RAG_ACL_FILE", "").strip()
    if not file_path:
        return ACL_STORE
    now = time.monotonic()
    with _acl_cache_lock:
        if _acl_cache["store"] is None:
            # first call: seed from the import-time store (already validated
            # fail-fast). If the import-time store was built from a different
            # file path (RAG_ACL_FILE appeared or changed after import),
            # rebuild it right away instead of trusting the stale store.
            _acl_cache["store"] = ACL_STORE
            if ACL_STORE.file_path != file_path:
                try:
                    rebuilt = acl.build_store(settings.API_KEYS, file_path)
                    # TB-64: the reloaded keys must stay tenant-safe too; a
                    # store that would break isolation keeps the previous one
                    tenant.check_tenant_gate(rebuilt)
                    _acl_cache["store"] = rebuilt
                    _journal_acl_file_permissions(file_path)
                except acl.AclError as e:
                    _journal_acl_reload_error(file_path, e)
            _acl_cache["mtime"] = _stat_mtime(file_path)
            _acl_cache["at"] = now
            return _acl_cache["store"]
        if now - _acl_cache["at"] < ACL_RELOAD_TTL:
            return _acl_cache["store"]
        mtime = _stat_mtime(file_path)
        if mtime is not None and mtime != _acl_cache["mtime"]:
            try:
                rebuilt = acl.build_store(settings.API_KEYS, file_path)
                # TB-64: same gate as the startup one -- a hot reload that
                # introduces an unscoped or kb-less key keeps the previous
                # store instead of silently breaking tenant isolation
                tenant.check_tenant_gate(rebuilt)
                _acl_cache["store"] = rebuilt
                _acl_cache["mtime"] = mtime
                _journal_acl_file_permissions(file_path)
            except acl.AclError as e:
                _journal_acl_reload_error(file_path, e)
        _acl_cache["at"] = now
        return _acl_cache["store"]


_model = None
# Creation lock for the lazy default model (RAG-7): the warm path is a plain
# global read (requests to an already-loaded model must not serialize), only
# the first creation takes the lock -- with a re-check inside, so concurrent
# first calls share one instance and a failed creation leaves ``_model``
# unset (the next call retries). Lock order: ``get_model`` may hold this lock
# while ``get_embedding_provider`` takes the provider-cache lock (deps ->
# embeddings); the embeddings side never calls back into deps, so there is no
# reverse order and no deadlock.
_model_lock = threading.Lock()


def get_model(name: str | None = None):
    """Lazy embedding session (the model download/load happens on first search).

    Without a name: the historical lazy default — one provider for
    ``config.EMBED_MODEL``, created on first use and kept (``model_loaded()``
    reports it). With a name (the ``RAG_EMBED_MODELS`` plan, item 34): the
    entry is resolved through ``rag.indexer.models.active_models()`` — the
    same live plan read the indexer and the search validation use — and its
    cached provider is returned (``get_embedding_provider`` keeps one
    instance per model name). An unknown name raises ``ValueError`` listing
    the known names; the search service turns that into a 400 before any
    embedding. The imports stay inside the function: the provider layer is
    lazy like the model itself, and the indexer package is not required to
    import this module.

    Thread safety (RAG-7): the name-less branch creates the default provider
    under ``_model_lock`` with a re-check -- concurrent first calls share one
    fully-initialized instance; a failed creation propagates to the caller
    and leaves ``_model`` unset, so the next call retries. The warm path is a
    plain global read and takes no lock; the named branch delegates to the
    provider cache, which guards its own creation.
    """
    global _model
    if name is None:
        if _model is not None:
            return _model  # warm path: plain read, no lock
        with _model_lock:
            if _model is None:
                from rag.providers import get_embedding_provider

                _model = get_embedding_provider()
        return _model
    from rag.indexer.models import active_models
    from rag.providers import get_embedding_provider

    entries = active_models()
    for entry in entries:
        if entry["name"] == name:
            return get_embedding_provider(entry["model"], entry["dim"])
    known = ", ".join(entry["name"] for entry in entries)
    raise ValueError(f"unknown embedding model {name!r} (known: {known})")


_rerank_model: rerank_mod.CrossEncoder | None = None
# Creation lock for the lazy ONNX session (RAG-7): same double-checked
# pattern as ``_model_lock`` -- one session per process under a thread race,
# warm calls stay a plain global read, a failed construction leaves the
# global unset so the next call retries.
_rerank_lock = threading.Lock()


def get_reranker() -> rerank_mod.CrossEncoder:
    """Lazily created cross-encoder session (one per process).

    Thread-safe (RAG-7): concurrent first calls build exactly one ONNX
    session (lock + re-check inside); a failed construction propagates to
    the caller and leaves ``_rerank_model`` unset, so the next call retries.
    Warm calls are a plain global read and take no lock.
    """
    global _rerank_model
    if _rerank_model is not None:
        return _rerank_model  # warm path: plain read, no lock
    with _rerank_lock:
        if _rerank_model is None:
            _rerank_model = rerank_mod.CrossEncoder(max_length=settings.RERANK_MAXLEN)
    return _rerank_model


def model_loaded() -> bool:
    """Whether the embedding session is created (lazy: first search)."""
    return _model is not None


def rerank_loaded() -> bool:
    """Whether the reranker ONNX session is created (lazy: first rerank)."""
    return _rerank_model is not None and _rerank_model.loaded()


def redact(text) -> str:
    return _secret_redact(text, settings.SECRET_ENV)


def qdrant_error(e: QdrantError) -> str:
    return redact(f"qdrant {e.code}: {e.detail[:400]}")