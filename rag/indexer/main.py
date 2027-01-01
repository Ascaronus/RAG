"""Git Indexer: GitHub -> chunks -> Qdrant. Incrementally, once per RAG_SYNC_INTERVAL_SEC.

Correctness model (see CHANGE-PLAN.md):
- the source of truth is the sha256 of the file content, not the git-diff; the commit only informs the payload;
- the chunk ID is content-addressed: uuid5(sha256(text)) — a retry does not spawn duplicates;
- the order is deliberate: first the embeddings and upsert, and only then the removal of the file's old
  chunks. On an embedding failure the file stays in the index in its previous state,
  its state is not updated, the next wave will retry;
- orphans (deleted files, filtered paths, vanished repos) are cleaned up by sweep
  over the state after a successful run.

This module is the entry point only (``python -m rag.indexer``): wait for
Qdrant, load the embedding model, load the state, then the poll loop. The
cycle logic lives in ``rag.indexer.sync``, the write path in
``rag.indexer.indexing``, the Qdrant layer in ``rag.indexer.store``.

Schedule (plan item 20): the cycle interval is ``RAG_SYNC_INTERVAL_SEC``
(falling back to the legacy ``RAG_POLL_SECONDS``). ``RAG_SYNC_WINDOW``
("HH:MM-HH:MM", local time) restricts indexing to an activity window — outside
it the loop sleeps until the window opens, reporting ``phase: window-paused``
with ``sleep_seconds`` until the next cycle; the heartbeat is refreshed in
chunks so the liveness signal never goes stale during a long sleep. A
control-plane pause always wins over the window (``sync_all`` skips paused
cycles). ``RAG_SYNC_ON_START=0`` defers the first cycle by one interval. The
window arithmetic is pure and lives in ``rag.indexer.schedule``. A
panel-managed ``schedule.json`` on the control volume overrides each field
(control file > env > code default, per field); the loop re-resolves the
effective values at the top of every iteration, so a panel edit applies from
the next cycle and a broken file fails safe to env.

Embedding models (plan item 34): ``RAG_EMBED_MODELS`` plans one collection per
model (``code_<name>`` or an explicit name); every planned collection is
ensured at startup, one embedding provider per entry is loaded, and the sync
loop writes every chunk into EVERY planned collection (one chunking pass, one
embedding pass per entry -- ``rag.indexer.indexing``). Multi-collection fusion
is a search-side concern. Changing the plan requires a full re-index (the
``full: true`` control trigger): state.json carries no model dimension. Two
combinations are refused at startup (fail fast): a multi-entry plan with
tenant isolation on (per-kb routing and the per-model fan-out are separate
plans) and a multi-entry plan with the single-model ``openai`` embedding
backend (``RAG_EMBED_API_MODEL`` serves exactly one model).

Blue-Green indexing (phase 3, ``RAG_BLUEGREEN``): the configured collection
names become Qdrant aliases and a full rebuild switches them atomically onto
freshly built physical collections (``rag/bluegreen.py``). Startup enforces
the compatibility gates (tenant isolation and distributed indexing are
refused, the sqlite backend falls back with a warning) and then bootstraps,
resumes or resets the alias state before the first cycle -- see
``_bluegreen_controller`` / ``_bluegreen_startup``.

Tenant isolation (epic TB-64, ADR-0001): with ``RAG_TENANT_ISOLATION`` on,
startup also guarantees every planned kb its dense/lex collection pair and
prints the kb -> collections map (the multi-model plan pattern); with the
feature off this is a no-op and the single collection behaviour is untouched.

Observability (TB-55): every cycle gets a ``run_id`` (printed to the log so
the error journal can be cross-referenced with the server log), the heartbeat
file is written at the cycle start and end, and stale event files are pruned
at startup.

Outbound notifications (TB-58 items 32/40): after every cycle the outcome is
announced via ``rag.notify`` (webhooks + telegram, both disabled by default:
the call is a no-op when neither channel is configured). The notification
never affects the loop: delivery failures are journaled as ``notify_error``.
"""
import json
import os
import sys
import time
from datetime import datetime

from rag import bluegreen, config, control, events, notify, plugins
from rag.indexer import models as embed_models
from rag.indexer import schedule
from rag.indexer.settings import DISTRIBUTED_ENABLED, RAG_REPOS, WORKER_ID
from rag.indexer.sources import source_names
from rag.indexer.state import load_state
from rag.indexer.store import ensure_collection, ensure_tenant_collections, tenant_enabled
from rag.indexer.sync import _safe_message, sync_all
from rag.providers import get_embedding_provider

# while window-paused the loop wakes this often: the heartbeat (the liveness
# signal) must not go stale during a sleep that can last hours
_WINDOW_WAKE_CHUNK_SEC = 60


def _bluegreen_controller():
    """The blue-green controller for startup, or None when the mode is off.

    Compatibility gates (phase 3 contract), evaluated in this order:

    - ``RAG_TENANT_ISOLATION`` on: refuse -- the alias scheme covers the
      shared plan collections, not per-kb pairs (fail fast);
    - ``RAG_DISTRIBUTED`` on: refuse -- the build cycle owns the whole
      indexer process, claim-workers cannot share it (fail fast);
    - a non-qdrant vector backend: no aliases exist there, so warn and fall
      back to the old behaviour (weak hardware keeps running).

    The flag and the backend are read live (module attributes) so tests can
    flip them; the controller itself is built per call from the shared
    indexer client, the state file next to state.json and ``RAG_BG_KEEP``.
    """
    if not getattr(config, "BLUEGREEN_ENABLED", False):
        return None
    if tenant_enabled():
        sys.exit("RAG_BLUEGREEN: tenant isolation (RAG_TENANT_ISOLATION) is not "
                 "compatible with blue-green indexing -- the alias scheme covers "
                 "the shared plan collections, not per-kb pairs; turn "
                 "RAG_TENANT_ISOLATION off")
    if DISTRIBUTED_ENABLED:
        sys.exit("RAG_BLUEGREEN: distributed indexing (RAG_DISTRIBUTED) is not "
                 "compatible with blue-green indexing -- one build cycle owns "
                 "the whole indexer process; turn RAG_DISTRIBUTED off")
    from rag.indexer import store as indexer_store
    if indexer_store.VECTOR_BACKEND not in ("", "qdrant"):
        print(f"[bluegreen] warning: the {indexer_store.VECTOR_BACKEND!r} vector "
              "backend has no aliases; blue-green indexing is DISABLED "
              "(old behaviour applies)", flush=True)
        return None
    return bluegreen.BlueGreen(indexer_store.CLIENT,
                               bluegreen.default_path(), config.BG_KEEP)


def _bluegreen_startup(entries, bg):
    """Blue-Green state at startup: resume, reset or bootstrap. True = resume.

    - ``phase=building``: the plan must match the recorded building map (the
      collection names are compared) and every building physical's vector
      size must match the plan (a silent Qdrant decline would otherwise eat
      the resumed cycle's writes). A match auto-resumes the interrupted
      cycle: state.json is partial, the next full reindex trigger continues
      it (skip-unchanged makes the repeat cheap) and the commit follows the
      successful sync. A mismatch refuses to start -- the built collections
      belong to a plan that no longer exists; the operator rolls back or
      removes the state file and rebuilds.
    - ``phase=failed``: warn and reset to idle. The aliases already point at
      committed versions and ``fail_cycle`` dropped the build collections;
      orphans (if the drop failed) are left alone with a warning.
    - idle / no state file: bootstrap every plan entry through
      ``ensure_entry`` (a legacy physical collection fails fast carrying the
      migrate command; a state/cluster disagreement exits the same way; an
      alias target or bootstrap leftover whose vector size differs from the
      plan fails fast too - Qdrant would silently decline its writes).

    Runs inside the startup retry loop, so a transient Qdrant failure during
    the bootstrap is retried; the ``sys.exit`` paths are deterministic and
    are not (SystemExit is not an ``Exception``).
    """
    from rag.bluegreen import BgState, BlueGreenError

    planned = {e["collection"] for e in entries}
    state = BgState.load(bg.bg_path)
    if state is not None and state.phase == "building":
        building = state.building or {}
        if set(building) == planned:
            # the interrupted cycle's physicals must still match the plan:
            # a size change since the cycle started would have Qdrant
            # silently decline every write of the resumed cycle
            try:
                for entry in entries:
                    bg.check_dim(building[entry["collection"]], entry["dim"],
                                 " in the interrupted build cycle")
            except BlueGreenError as e:
                sys.exit(str(e))
            print(f"[bluegreen] interrupted build cycle detected "
                  f"(phase=building, version {state.version + 1}): resuming -- "
                  "state.json is partial; a pending full reindex trigger "
                  "continues it, otherwise issue a new one", flush=True)
            return True
        sys.exit(
            "RAG_BLUEGREEN: a build cycle is in progress (phase=building) but "
            "the model plan changed since it started: built="
            f"{sorted(building)} planned={sorted(planned)}. Roll back with a "
            "control trigger (action=bg_rollback), or remove bluegreen.json "
            "and run a full reindex (full: true)")
    if state is not None and state.phase == "failed":
        print("[bluegreen] warning: the previous build cycle failed; resetting "
              "phase to idle (aliases point at the committed versions; build "
              "collections were dropped by the failure handler, any orphans "
              "are not touched)", flush=True)
        state.phase = "idle"
        state.building = None
        state.save(bg.bg_path)
    try:
        for entry in entries:
            target = bg.ensure_entry(entry["collection"], entry["dim"])
            print(f"[bluegreen] alias {entry['collection']} -> {target}",
                  flush=True)
    except BlueGreenError as e:
        # LegacyCollectionError (a subclass) carries the migrate command
        sys.exit(str(e))
    return False


def _write_heartbeat(info: dict):
    """Liveness signal for /status and /metrics.

    Distributed mode (plan item 46): one file per worker
    (``heartbeat.{WORKER_ID}.json``) so replicas never overwrite each
    other's liveness. Single-worker mode keeps the historical shared
    ``heartbeat.json`` (byte-for-byte the events.write_heartbeat call).
    """
    if not DISTRIBUTED_ENABLED:
        events.write_heartbeat(info)
        return
    try:
        events.EVENTS_DIR.mkdir(parents=True, exist_ok=True)
        path = events.EVENTS_DIR / f"heartbeat.{WORKER_ID}.json"
        tmp = path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps({"ts": events.utc_now(), **info}, ensure_ascii=False),
                       encoding="utf-8")
        tmp.replace(path)
    except OSError as e:
        print(f"[events] heartbeat write failed: {e}", file=sys.stderr, flush=True)


def _cycle_stats(state: dict, duration_sec: float) -> dict:
    """Cycle summary for the outbound notification (TB-58 items 32/40).

    ``sync.py`` stores a ``stats`` block per source (documents, chunks,
    skipped_unchanged, failed_files, duplicates); we aggregate the totals the
    notification reports. Missing keys are tolerated: a source that never
    completed a full cycle carries an empty stats block.
    """
    summary: dict = {"duration_sec": round(duration_sec, 1)}
    for entry in state.values():
        if not isinstance(entry, dict):
            continue
        stats = entry.get("stats") or {}
        for key in ("documents", "duplicates"):
            value = stats.get(key)
            if isinstance(value, int) and not isinstance(value, bool):
                summary[key] = summary.get(key, 0) + value
    return summary


def _effective_schedule() -> dict:
    """The effective schedule values: control file > env > code default.

    ``control.get_schedule()`` returns only the VALID override fields (a
    missing or broken file yields None; a broken field is dropped by the
    reader), so every layer is fail-safe: the env layer is
    ``schedule.resolve_schedule_env`` (mirrors ``rag.indexer.settings``),
    the code default (300 / no window / run on start) sits behind it. The
    poll loop re-resolves at the top of every iteration, so a panel edit
    applies from the next cycle.
    """
    env_values = schedule.resolve_schedule_env(os.environ)
    override = control.get_schedule() or {}
    out: dict = {}
    for field in ("interval_sec", "window", "sync_on_start"):
        out[field] = (override[field] if field in override
                      else env_values[field]["value"])
    return out


def main():
    # third-party plugins (entry points group "rag.plugins"): loaded before
    # the first source_names() print and the first sync cycle so plugin
    # sources participate in this process; a broken plugin only warns
    plugins.load_plugins()
    entries = embed_models.active_models()
    # fail-fast: the multi-model write fans out per plan entry, which the
    # tenant pair routing (per kb) and the single-model openai backend (one
    # RAG_EMBED_API_MODEL) cannot serve -- refuse the combinations at startup
    # instead of half-indexing (roadmap section 4 contracts)
    if len(entries) > 1:
        if tenant_enabled():
            sys.exit("RAG_EMBED_MODELS: multiple entries require RAG_TENANT_ISOLATION "
                     "to be off -- per-kb routing and the per-model write fan-out "
                     "are separate plans")
        if os.environ.get("RAG_EMBED_PROVIDER", "fastembed").strip().lower() == "openai":
            sys.exit("RAG_EMBED_MODELS: multiple entries require the fastembed backend "
                     "-- RAG_EMBED_PROVIDER=openai serves one configured model "
                     "(RAG_EMBED_API_MODEL)")
    default = next(e for e in entries if e["default"])
    plan = ", ".join(f"{e['name']}->{e['collection']}" for e in entries)
    # blue-green gates (phase 3): refuse incompatible combinations before any
    # collection work; None when the mode is off (or the backend has no aliases)
    bg = _bluegreen_controller()
    print(f"indexer start: repos={RAG_REPOS} model={default['model']} "
          f"models=[{plan}] sources={source_names()}", flush=True)
    for _ in range(60):
        try:
            if bg is not None:
                # blue-green mode: the alias bootstrap (or the resume/reset
                # decision) replaces the ensure_collection loop below --
                # ensure_entry already creates/verifies the physical collection
                # behind every plan alias; the lexical mirror is ensured per
                # cycle by sync_all exactly as before
                _bluegreen_startup(entries, bg)
            else:
                # every planned collection exists before the first cycle (item 34):
                # with the default single-model config this is exactly the old
                # ensure_collection() call
                for e in entries:
                    ensure_collection(e["collection"], e["dim"])
            # tenant isolation (ADR-0001): every planned kb pair (dense + lex
            # mirror) exists before the first cycle; the kb -> collections map
            # is printed inside. No-op when the feature is off.
            ensure_tenant_collections()
            break
        except Exception as e:
            print(f"qdrant wait: {e}", flush=True)
            time.sleep(5)
    else:
        sys.exit("Qdrant unavailable")
    # one provider per plan entry (loaded after the collections are ensured,
    # like the historical single model load); the cache keys on the model name,
    # so entries sharing a model share the instance
    providers = {e["name"]: get_embedding_provider(e["model"], e["dim"])
                 for e in entries}
    plan = embed_models.ModelPlan(entries, providers)
    print("model loaded", flush=True)
    events.prune_old()
    state = load_state()
    cycle = 0
    # RAG_SYNC_ON_START=0: the first cycle waits one interval instead of firing
    # immediately at startup (the window still has priority over this deferral).
    # The control-plane override wins when present (effective value).
    defer_first = not _effective_schedule()["sync_on_start"]
    while True:
        # schedule overrides (panel): control file > env > code default,
        # re-resolved every iteration -- a change applies from the next cycle
        sched = _effective_schedule()
        interval_sec = sched["interval_sec"]
        sync_window = sched["window"] or ""
        now = datetime.now()  # the activity window is local time
        if not schedule.window_allows(now, sync_window):
            wait = schedule.seconds_until_window_open(now, sync_window)
            _write_heartbeat({
                "cycle": cycle,
                "phase": "window-paused",
                "run_id": events.current_run(),
                "window": sync_window or None,
                "paused": control.is_paused(),  # the pause has priority over the window
                "sleep_seconds": wait,
            })
            time.sleep(min(wait, _WINDOW_WAKE_CHUNK_SEC))
            continue
        if defer_first:
            defer_first = False
            print("first cycle deferred (RAG_SYNC_ON_START=0)", flush=True)
            _write_heartbeat({
                "cycle": cycle,
                "phase": "idle",
                "run_id": events.current_run(),
                "sleep_seconds": interval_sec,
            })
            time.sleep(interval_sec)
            continue
        cycle += 1
        run_id = events.new_run_id()
        events.set_run(run_id)
        # the run_id in the log ties the error journal entries to the server log
        print(f"cycle {cycle} start run={run_id}", flush=True)
        _write_heartbeat({"cycle": cycle, "phase": "sync", "run_id": run_id})
        cycle_started = time.monotonic()
        try:
            sync_all(plan, state)
        except Exception as e:
            # ONE sanitized message for every sink (stdout, journal, notify):
            # the outermost handler must not re-print the raw exception text
            # (RAG-46; the inner handlers sanitize their own failures, this
            # one is the last net for the infrastructure-level errors)
            msg = _safe_message(e)
            print(f"cycle error: {msg}", flush=True)
            events.append_event("indexing", {
                "type": "error",
                "component": "indexer",
                "operation": "cycle",
                "source": None,
                "message": msg,
                "run_id": run_id,
            })
            notify.notify_cycle(False, None, msg)
        else:
            notify.notify_cycle(True, _cycle_stats(state, time.monotonic() - cycle_started))
        _write_heartbeat({
            "cycle": cycle,
            "phase": "idle",
            "run_id": run_id,
            "paused": control.is_paused(),  # the panel sees the pause in the liveness signal
            "sleep_seconds": interval_sec,
        })
        time.sleep(interval_sec)


if __name__ == "__main__":
    main()
