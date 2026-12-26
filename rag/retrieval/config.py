"""The retrieval-provider configuration: strict parsing and resolution.

One JSON shape, two sources, one resolution rule (the ``RAG_EMBED_MODELS``
pattern):

- ``retrieval_providers.json`` on the control volume (written by the panel,
  ``control.get_retrieval_plan``) — wins when present and valid;
- the ``RAG_RETRIEVAL_PROVIDERS`` env variable (an inline JSON string) —
  the baseline;
- the built-in default: the local pipeline only.

Validation is strict and fails fast (:class:`RetrievalConfigError`): unknown
keys, bad names, an unsupported contract revision, duplicate names, default
selection naming an unknown/disabled provider. A broken CONTROL file falls
back to the env baseline (a broken panel file must never stop the API); a
broken ENV value falls back to the default plan and the error is kept for
the diagnostics (``last_plan_error``) — search degrades to local-only
instead of dying over a config typo.

The plan is read per search through a short TTL cache, so a panel change
applies without a restart (the control read is itself TTL-cached in
``rag.control``).
"""
import json
import os
import re
import threading
import time
from dataclasses import dataclass, field, replace

from rag import control
from rag.retrieval.contract import (
    RETRIEVAL_CONTRACT_VERSION,
    SUPPORTED_CONTRACT_VERSIONS,
    RetrievalConfigError,
)

_NAME_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{0,63}$")

_TOP_KEYS = frozenset({"version", "defaults", "providers"})
_DEFAULTS_KEYS = frozenset({
    "providers", "deadline_sec", "max_concurrent",
    "breaker_failures", "breaker_cooldown_sec", "rrf_k",
})
_ENTRY_KEYS = frozenset({
    "name", "kind", "enabled", "contract", "weight", "enforces_acl", "config",
})

DEFAULT_DEADLINE_SEC = 20.0
DEFAULT_MAX_CONCURRENT = 3
DEFAULT_BREAKER_FAILURES = 3
DEFAULT_BREAKER_COOLDOWN_SEC = 60.0
DEFAULT_RRF_K = 60

_CACHE_TTL = 5.0
_lock = threading.Lock()
_cache: dict = {"plan": None, "at": 0.0, "error": ""}


@dataclass(frozen=True)
class ProviderEntry:
    """One declared provider (a config entry, validated)."""

    name: str
    kind: str
    enabled: bool = True
    contract: int = RETRIEVAL_CONTRACT_VERSION
    weight: float = 1.0
    enforces_acl: bool = False
    config: dict = field(default_factory=dict)

    def as_dict(self) -> dict:
        return {
            "name": self.name,
            "kind": self.kind,
            "enabled": self.enabled,
            "contract": self.contract,
            "weight": self.weight,
            "enforces_acl": self.enforces_acl,
            "config": self.config,
        }


@dataclass(frozen=True)
class RetrievalPlan:
    """The resolved plan: providers, default selection, routing limits."""

    providers: tuple[ProviderEntry, ...] = ()
    defaults: tuple[str, ...] = ("local",)
    deadline_sec: float = DEFAULT_DEADLINE_SEC
    max_concurrent: int = DEFAULT_MAX_CONCURRENT
    breaker_failures: int = DEFAULT_BREAKER_FAILURES
    breaker_cooldown_sec: float = DEFAULT_BREAKER_COOLDOWN_SEC
    rrf_k: int = DEFAULT_RRF_K
    source: str = "default"  # control | env | default


def default_plan() -> RetrievalPlan:
    """The built-in plan: the local pipeline only (the historical behaviour)."""
    return RetrievalPlan(
        providers=(ProviderEntry(name="local", kind="local",
                                 enforces_acl=True),),
        defaults=("local",),
    )


def parse_retrieval_plan(data) -> RetrievalPlan:
    """Parse one plan payload (already JSON-decoded); raise on anything off.

    Accepts the full shape (``version`` optional, must be 1 when present) or
    the control-file payload (``providers`` + optional ``defaults``).
    """
    if not isinstance(data, dict):
        raise RetrievalConfigError("retrieval plan must be a JSON object")
    unknown = sorted(set(data) - _TOP_KEYS)
    if unknown:
        raise RetrievalConfigError(f"unknown retrieval plan key(s): {', '.join(unknown)}")
    version = data.get("version", 1)
    if not isinstance(version, int) or isinstance(version, bool) or version != 1:
        raise RetrievalConfigError("retrieval plan version must be 1")

    raw_providers = data.get("providers")
    if not isinstance(raw_providers, list) or not raw_providers:
        raise RetrievalConfigError("providers must be a non-empty list")
    entries: list[ProviderEntry] = []
    seen: set[str] = set()
    for i, item in enumerate(raw_providers):
        entries.append(_parse_entry(i, item, seen))

    defaults_raw = data.get("defaults")
    if defaults_raw is None:
        defaults_raw = {}
    if not isinstance(defaults_raw, dict):
        raise RetrievalConfigError("defaults must be an object")
    unknown = sorted(set(defaults_raw) - _DEFAULTS_KEYS)
    if unknown:
        raise RetrievalConfigError(f"unknown defaults key(s): {', '.join(unknown)}")

    by_name = {entry.name: entry for entry in entries}
    selection = defaults_raw.get("providers")
    if selection is None:
        # no explicit selection: local when declared and enabled, else the
        # first ENABLED entry (a plan whose only entry is disabled has no
        # sensible default -> the error below, fail fast)
        if "local" in by_name and by_name["local"].enabled:
            selection = ["local"]
        else:
            enabled = [entry.name for entry in entries if entry.enabled]
            if not enabled:
                raise RetrievalConfigError(
                    "no enabled provider to default to; set defaults.providers")
            selection = [enabled[0]]
    if not isinstance(selection, list) or not selection:
        raise RetrievalConfigError("defaults.providers must be a non-empty list")
    names: list[str] = []
    for item in selection:
        if not isinstance(item, str):
            raise RetrievalConfigError("defaults.providers entries must be strings")
        name = item.strip()
        if name and name not in names:
            names.append(name)
    bad = [name for name in names
           if name not in by_name or not by_name[name].enabled]
    if bad:
        raise RetrievalConfigError(
            f"defaults.providers names unknown or disabled providers: {', '.join(bad)}")

    def _positive_number(value, key, cast):
        if value is None:
            return None
        if isinstance(value, bool) or not isinstance(value, (int, float, str)):
            raise RetrievalConfigError(f"defaults.{key} must be a number")
        try:
            number = cast(value)
        except (TypeError, ValueError):
            raise RetrievalConfigError(f"defaults.{key} must be a number") from None
        if number <= 0:
            raise RetrievalConfigError(f"defaults.{key} must be positive")
        return number

    deadline = _positive_number(defaults_raw.get("deadline_sec"), "deadline_sec", float)
    concurrent = _positive_number(defaults_raw.get("max_concurrent"), "max_concurrent", int)
    breaker_failures = _positive_number(defaults_raw.get("breaker_failures"),
                                        "breaker_failures", int)
    cooldown = _positive_number(defaults_raw.get("breaker_cooldown_sec"),
                                "breaker_cooldown_sec", float)
    rrf_k = _positive_number(defaults_raw.get("rrf_k"), "rrf_k", int)

    return RetrievalPlan(
        providers=tuple(entries),
        defaults=tuple(names),
        deadline_sec=DEFAULT_DEADLINE_SEC if deadline is None else deadline,
        max_concurrent=DEFAULT_MAX_CONCURRENT if concurrent is None else int(concurrent),
        breaker_failures=DEFAULT_BREAKER_FAILURES if breaker_failures is None else int(breaker_failures),
        breaker_cooldown_sec=(DEFAULT_BREAKER_COOLDOWN_SEC if cooldown is None else cooldown),
        rrf_k=DEFAULT_RRF_K if rrf_k is None else int(rrf_k),
    )


def _parse_entry(index: int, item, seen: set[str]) -> ProviderEntry:
    if not isinstance(item, dict):
        raise RetrievalConfigError(f"provider #{index} must be an object")
    unknown = sorted(set(item) - _ENTRY_KEYS)
    if unknown:
        raise RetrievalConfigError(f"provider #{index}: unknown key(s): {', '.join(unknown)}")
    name = item.get("name")
    if not isinstance(name, str) or not _NAME_RE.match(name):
        raise RetrievalConfigError(
            f"provider #{index}: name must be a non-empty [a-z0-9_-] id")
    if name in seen:
        raise RetrievalConfigError(f"duplicate retrieval provider name {name!r}")
    seen.add(name)
    kind = item.get("kind")
    if not isinstance(kind, str) or not kind.strip():
        raise RetrievalConfigError(f"provider {name!r}: kind must be a non-empty string")
    kind = kind.strip()
    enabled = item.get("enabled", True)
    if not isinstance(enabled, bool):
        raise RetrievalConfigError(f"provider {name!r}: enabled must be a boolean")
    contract = item.get("contract", RETRIEVAL_CONTRACT_VERSION)
    if not isinstance(contract, int) or isinstance(contract, bool):
        raise RetrievalConfigError(f"provider {name!r}: contract must be an integer")
    if contract not in SUPPORTED_CONTRACT_VERSIONS:
        supported = ", ".join(str(v) for v in sorted(SUPPORTED_CONTRACT_VERSIONS))
        raise RetrievalConfigError(
            f"provider {name!r}: contract {contract} is not supported "
            f"(supported: {supported})")
    weight = item.get("weight", 1.0)
    if isinstance(weight, bool) or not isinstance(weight, (int, float)):
        raise RetrievalConfigError(f"provider {name!r}: weight must be a number")
    if float(weight) <= 0:
        raise RetrievalConfigError(f"provider {name!r}: weight must be positive")
    enforces_acl = item.get("enforces_acl", False)
    if not isinstance(enforces_acl, bool):
        raise RetrievalConfigError(f"provider {name!r}: enforces_acl must be a boolean")
    config = item.get("config", {})
    if not isinstance(config, dict):
        raise RetrievalConfigError(f"provider {name!r}: config must be an object")
    if kind == "local":
        if config:
            raise RetrievalConfigError(
                f"provider {name!r}: the local provider takes no config")
        # the built-in pipeline enforces the ACL by construction
        enforces_acl = True
    return ProviderEntry(name=name, kind=kind, enabled=enabled,
                         contract=contract, weight=float(weight),
                         enforces_acl=enforces_acl, config=config)


def active_retrieval_plan() -> RetrievalPlan:
    """The effective plan (TTL-cached): control file > env > default."""
    now = time.monotonic()
    with _lock:
        if _cache["plan"] is not None and now - _cache["at"] < _CACHE_TTL:
            return _cache["plan"]
    plan, error = _resolve_plan()
    with _lock:
        if error and error != _cache["error"]:
            print(f"[retrieval] config error, using the local-only default "
                  f"plan: {error}", flush=True)
        _cache["plan"] = plan
        _cache["at"] = time.monotonic()
        _cache["error"] = error
    return plan


def _resolve_plan() -> tuple[RetrievalPlan, str]:
    try:
        controlled = control.get_retrieval_plan()
    except Exception:
        controlled = None
    if controlled is not None:
        try:
            return replace(parse_retrieval_plan({"version": 1, **controlled}),
                           source="control"), ""
        except RetrievalConfigError as e:
            # a broken panel file must never stop the API: env applies
            controlled = None
    env_raw = (os.environ.get("RAG_RETRIEVAL_PROVIDERS") or "").strip()
    if not env_raw:
        return default_plan(), ""
    try:
        data = json.loads(env_raw)
    except ValueError as e:
        return default_plan(), f"RAG_RETRIEVAL_PROVIDERS is not valid JSON: {e}"
    try:
        return replace(parse_retrieval_plan(data), source="env"), ""
    except RetrievalConfigError as e:
        return default_plan(), f"RAG_RETRIEVAL_PROVIDERS: {e}"


def last_plan_error() -> str:
    """The most recent config error message ("" when the plan is clean)."""
    with _lock:
        return _cache["error"]


def reset_cache():
    """Drop the TTL cache (tests)."""
    with _lock:
        _cache["plan"] = None
        _cache["at"] = 0.0
        _cache["error"] = ""
