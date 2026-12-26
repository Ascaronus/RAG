"""Routing, the shared deadline, the circuit breaker and the merge.

One search fans out over the selected providers IN PARALLEL under ONE
deadline: every adapter receives the same absolute ``deadline`` and spends
the remainder (a slow provider cannot eat the budget of the others, and
switching providers never resets the clock). Retries inside one provider are
the shared HTTP client's job; the breaker here counts consecutive search
failures and temporarily excludes a provider from routing, restoring it
after a successful availability probe.

Access control happens BEFORE any outbound call (requirement: a provider
that cannot guarantee the mandatory access filter is excluded before the
request leaves):

- a scoped principal (an ACL key with kb/source/repo limits) or tenant
  isolation excludes every external provider that does not declare
  ``enforces_acl`` — an external engine cannot apply our principal's scope,
  so by default it is not asked at all;
- a request with filters excludes providers without filter support;
- the built-in local provider is never excluded: it enforces the ACL inside
  the pipeline.

The breaker state and the statistics are process-local; the routing audit
trail goes to the event journal as ``retrieval_route`` events carrying the
provider, the outcome and the timing — never the query text, never secrets.
"""
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field, replace

from rag import config as rag_config
from rag import events
from rag.retrieval import config as retrieval_config
from rag.retrieval import merge, stats
from rag.retrieval.contract import (
    RETRIEVAL_CONTRACT_VERSION,
    ProviderFailure,
    ProviderOutcome,
    ProviderSearchError,
    RetrievalConfigError,
    RetrievalRequest,
)
from rag.retrieval.registry import create_retriever, retriever_kinds


@dataclass
class RoutingPlan:
    """The resolved routing decision for one search."""

    requested: tuple[str, ...] = ()
    selected: tuple = ()  # ProviderEntry, in routing order
    skipped: tuple = ()   # (name, reason) — never reached the provider
    deadline_sec: float = 20.0
    max_concurrent: int = 3
    rrf_k: int = 60
    breaker_failures: int = 3
    breaker_cooldown_sec: float = 60.0
    source: str = "default"


@dataclass
class MergedResult:
    """What one multi-provider search produced (pre-budget candidates)."""

    candidates: list = field(default_factory=list)
    outcomes: list = field(default_factory=list)
    used: list = field(default_factory=list)
    failures: list = field(default_factory=list)
    skipped: list = field(default_factory=list)  # (name, reason)
    partial: bool = False
    options_dropped: list = field(default_factory=list)
    elapsed_ms: float = 0.0
    local_detail: dict = field(default_factory=dict)


class RetrievalOrchestrator:
    """The routing engine; one instance per API process (get_orchestrator)."""

    def __init__(self):
        self._lock = threading.Lock()
        self._instances: dict[str, tuple] = {}   # name -> (entry, provider)
        self._breaker: dict[str, dict] = {}      # name -> {"failures", "opened_at"}
        # the LIVE context dict handed to every adapter factory: the local
        # search function is bound by the API layer at startup
        self._context: dict = {}
        self._local_search_fn = None

    def set_local_search_fn(self, fn):
        """Bind the built-in pipeline callable (the API layer does this)."""
        self._local_search_fn = fn
        self._context["local_search_fn"] = fn

    # -- instances -------------------------------------------------------------

    def _instance(self, entry):
        with self._lock:
            cached = self._instances.get(entry.name)
            if cached is not None and cached[0] == entry:
                return cached[1]
        provider = create_retriever(entry.name, entry.kind, entry.config,
                                    context=self._context)
        with self._lock:
            self._instances[entry.name] = (entry, provider)
        return provider

    def _breaker_state(self, name: str) -> dict:
        with self._lock:
            return self._breaker.setdefault(
                name, {"failures": 0, "opened_at": None})

    # -- routing -----------------------------------------------------------------

    def plan(self, requested, principal=None,
             has_filters: bool = False) -> RoutingPlan:
        """Resolve the selection for one request (no outbound calls).

        ``requested`` is None (the plan's default selection) or the request's
        provider names. Raises :class:`RetrievalConfigError` for a name the
        configuration does not know or has disabled — the API layer maps it
        to a 400 before any search runs.
        """
        plan = retrieval_config.active_retrieval_plan()
        by_name = {entry.name: entry for entry in plan.providers}
        if requested is None:
            names = list(plan.defaults)
        else:
            names = list(dict.fromkeys(requested))
            unknown = [name for name in names if name not in by_name]
            if unknown:
                known = ", ".join(entry.name for entry in plan.providers)
                raise RetrievalConfigError(
                    f"unknown retrieval provider(s): {', '.join(unknown)} "
                    f"(configured: {known})")
            disabled = [name for name in names if not by_name[name].enabled]
            if disabled:
                raise RetrievalConfigError(
                    f"retrieval provider(s) disabled: {', '.join(disabled)}")
        scoped = principal is not None and not getattr(principal, "unscoped", True)
        tenant_on = bool(getattr(rag_config, "TENANT_ISOLATION", False))
        selected: list = []
        skipped: list[tuple[str, str]] = []
        for name in names:
            entry = by_name[name]
            if not entry.enabled:
                skipped.append((name, "disabled"))
                continue
            if (entry.kind != "local" and (scoped or tenant_on)
                    and not entry.enforces_acl):
                # an external engine cannot apply this principal's scope:
                # exclude it BEFORE the request leaves (no fallback around
                # an access decision either)
                skipped.append((name, "acl"))
                continue
            provider = self._instance(entry)
            if entry.kind != "local" and has_filters and not provider.capabilities().supports_filters:
                skipped.append((name, "filter_unsupported"))
                continue
            state = self._breaker_state(name)
            opened = state.get("opened_at")
            if opened is not None and time.monotonic() - opened < plan.breaker_cooldown_sec:
                skipped.append((name, "breaker"))
                continue
            selected.append(entry)
        return RoutingPlan(
            requested=tuple(names), selected=tuple(selected),
            skipped=tuple(skipped), deadline_sec=plan.deadline_sec,
            max_concurrent=plan.max_concurrent, rrf_k=plan.rrf_k,
            breaker_failures=plan.breaker_failures,
            breaker_cooldown_sec=plan.breaker_cooldown_sec,
            source=plan.source,
        )

    # -- execution ----------------------------------------------------------------

    def run(self, routing: RoutingPlan, req: RetrievalRequest) -> MergedResult:
        """Fan out over the selected providers, then merge (pre-budget)."""
        started = time.monotonic()
        if req.deadline is None:
            req = replace(req, deadline=started + routing.deadline_sec)
        outcomes: list[ProviderOutcome] = []
        if routing.selected:
            workers = max(1, min(routing.max_concurrent, len(routing.selected)))
            with ThreadPoolExecutor(max_workers=workers) as pool:
                futures = [pool.submit(self._invoke, entry, req)
                           for entry in routing.selected]
                for future in futures:  # selection order: deterministic merge
                    outcomes.append(future.result())
        kinds = {entry.name: entry.kind for entry in routing.selected}
        weights = {entry.name: entry.weight for entry in routing.selected}
        channels = []
        local_detail: dict = {}
        for outcome in outcomes:
            if outcome.status in ("ok", "empty"):
                channels.append((outcome.provider, outcome.hits,
                                 weights.get(outcome.provider, 1.0)))
                if kinds.get(outcome.provider) == "local":
                    local_detail = outcome.detail or {}
        candidates = (merge.merge_channels(channels, rrf_k=routing.rrf_k)
                      if channels else [])
        used = [o.provider for o in outcomes if o.status in ("ok", "empty")]
        failures = [o.failure for o in outcomes
                    if o.status == "error" and o.failure is not None]
        skipped = list(routing.skipped) + [
            (o.provider, o.reason) for o in outcomes if o.status == "skipped"]
        partial = any(o.status == "error" for o in outcomes)
        all_failed = bool(routing.selected) and not used
        dropped: list[str] = []
        if req.language:
            supported = any(
                self._instance(entry).capabilities().supports_language
                for entry in routing.selected)
            if not supported:
                dropped.append("language")
        for outcome in outcomes:
            stats.record_provider(outcome.provider, outcome.status,
                                  outcome.elapsed_ms)
            self._journal_route(req.request_id, outcome.provider,
                                outcome.status, outcome.reason,
                                outcome.failure.kind if outcome.failure else None,
                                outcome.elapsed_ms, len(outcome.hits))
        for name, reason in routing.skipped:
            self._journal_route(req.request_id, name, "skipped", reason,
                                None, 0.0, 0)
        stats.record_request(partial, all_failed)
        return MergedResult(
            candidates=candidates, outcomes=outcomes, used=used,
            failures=failures, skipped=skipped, partial=partial,
            options_dropped=dropped,
            elapsed_ms=round((time.monotonic() - started) * 1000, 1),
            local_detail=local_detail,
        )

    def _invoke(self, entry, req: RetrievalRequest) -> ProviderOutcome:
        """One provider's search: breaker probe, timing, failure mapping.

        Never raises — a provider failure is data (an outcome), not an
        exception for the routing layer.
        """
        provider = self._instance(entry)
        state = self._breaker_state(entry.name)
        opened = state.get("opened_at")
        if opened is not None:
            # the breaker is open; a probe after the cooldown decides
            if time.monotonic() - opened < self._cooldown_for(state):
                return ProviderOutcome(entry.name, "skipped", reason="breaker")
            health = self._safe_health(provider)
            if not health.get("healthy"):
                with self._lock:
                    state["opened_at"] = time.monotonic()  # restart the cooldown
                return ProviderOutcome(entry.name, "skipped", reason="breaker",
                                       detail={"health": health})
            with self._lock:
                state["failures"] = 0
                state["opened_at"] = None
            stats.record_breaker(entry.name, "restored")
        started = time.monotonic()
        try:
            result = provider.search(req)
        except ProviderSearchError as e:
            self._record_failure(entry.name)
            return ProviderOutcome(
                entry.name, "error",
                failure=ProviderFailure(entry.name, e.kind, e.message, e.status),
                elapsed_ms=round((time.monotonic() - started) * 1000, 1))
        except Exception as e:  # an adapter bug must not break the search
            self._record_failure(entry.name)
            return ProviderOutcome(
                entry.name, "error",
                failure=ProviderFailure(entry.name, "internal",
                                        f"{type(e).__name__}: {str(e)[:200]}"),
                elapsed_ms=round((time.monotonic() - started) * 1000, 1))
        with self._lock:
            state["failures"] = 0  # a success closes the breaker's counter
        status = "ok" if result.hits else "empty"
        return ProviderOutcome(
            entry.name, status, hits=list(result.hits),
            elapsed_ms=round((time.monotonic() - started) * 1000, 1),
            detail=dict(result.detail or {}))

    def _cooldown_for(self, state: dict) -> float:
        plan = retrieval_config.active_retrieval_plan()
        return plan.breaker_cooldown_sec

    def _record_failure(self, name: str):
        plan = retrieval_config.active_retrieval_plan()
        with self._lock:
            state = self._breaker.setdefault(
                name, {"failures": 0, "opened_at": None})
            state["failures"] += 1
            if state["opened_at"] is None and state["failures"] >= plan.breaker_failures:
                state["opened_at"] = time.monotonic()
                stats.record_breaker(name, "opened")

    def _safe_health(self, provider) -> dict:
        try:
            health = provider.health()
            return health if isinstance(health, dict) else {"healthy": False}
        except Exception as e:
            return {"healthy": False, "detail": f"{type(e).__name__}: {str(e)[:120]}"}

    @staticmethod
    def _journal_route(request_id: str, provider: str, status: str,
                       reason: str, failure_kind, elapsed_ms: float,
                       hits: int):
        """One routing audit record: who was asked, what answered, how long.

        No query text, no secrets, no URLs — the journal stays a telemetry
        stream like every other event.
        """
        try:
            events.append_event("api", {
                "type": "retrieval_route",
                "request_id": request_id,
                "provider": provider,
                "status": status,
                "reason": reason or None,
                "failure_kind": failure_kind,
                "elapsed_ms": elapsed_ms,
                "hits": hits,
            })
        except OSError:
            pass  # the audit write must never break the search

    # -- diagnostics ---------------------------------------------------------------

    def diagnostics(self, check: bool = False) -> dict:
        """The configured providers, their capabilities and state (GET
        /retrieval/providers). ``check`` runs an availability probe per
        provider; a broken probe is data, never a failure of the endpoint.

        A provider that cannot even be built (a missing bearer env variable,
        a bad policy) is reported per entry as an ``error``: one broken
        config entry must not take the whole diagnostics endpoint down."""
        plan = retrieval_config.active_retrieval_plan()
        snap = stats.snapshot()
        now = time.monotonic()
        entries = []
        for entry in plan.providers:
            info = {
                "name": entry.name,
                "kind": entry.kind,
                "enabled": entry.enabled,
                "contract": entry.contract,
                "weight": entry.weight,
                "enforces_acl": entry.enforces_acl,
                "breaker": {"failures": 0, "open": False, "opened_ago_sec": None},
                "stats": snap["providers"].get(entry.name),
            }
            try:
                provider = self._instance(entry)
                state = self._breaker_state(entry.name)
                opened = state.get("opened_at")
                info["capabilities"] = provider.capabilities().as_dict()
                info["breaker"] = {
                    "failures": state["failures"],
                    "open": opened is not None,
                    "opened_ago_sec": (round(now - opened, 1)
                                       if opened is not None else None),
                }
                if check:
                    info["health"] = self._safe_health(provider)
            except Exception as e:
                info["error"] = f"{type(e).__name__}: {str(e)[:200]}"
            entries.append(info)
        return {
            "contract": RETRIEVAL_CONTRACT_VERSION,
            "source": plan.source,
            "defaults": list(plan.defaults),
            "deadline_sec": plan.deadline_sec,
            "max_concurrent": plan.max_concurrent,
            "rrf_k": plan.rrf_k,
            "kinds": list(retriever_kinds()),
            "providers": entries,
            "requests": snap["requests"],
            "last_error": retrieval_config.last_plan_error(),
        }


_ORCHESTRATOR = None
_ORCH_LOCK = threading.Lock()


def get_orchestrator() -> RetrievalOrchestrator:
    """The process-wide orchestrator (breaker state must be shared)."""
    global _ORCHESTRATOR
    with _ORCH_LOCK:
        if _ORCHESTRATOR is None:
            _ORCHESTRATOR = RetrievalOrchestrator()
        return _ORCHESTRATOR


def reset_orchestrator():
    """Drop the process-wide instance (tests)."""
    global _ORCHESTRATOR
    with _ORCH_LOCK:
        _ORCHESTRATOR = None
