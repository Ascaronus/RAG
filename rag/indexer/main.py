"""Git Indexer: GitHub -> chunks -> Qdrant. Incrementally, once per RAG_POLL_SECONDS.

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

Observability (TB-55): every cycle gets a ``run_id`` (printed to the log so
the error journal can be cross-referenced with the server log), the heartbeat
file is written at the cycle start and end, and stale event files are pruned
at startup.
"""
import sys
import time

from fastembed import TextEmbedding

from rag import control, events
from rag.indexer.settings import MODEL, POLL_SECONDS, RAG_REPOS
from rag.indexer.sources import source_names
from rag.indexer.state import load_state
from rag.indexer.store import ensure_collection
from rag.indexer.sync import sync_all


def main():
    print(f"indexer start: repos={RAG_REPOS} model={MODEL} sources={source_names()}", flush=True)
    for _ in range(60):
        try:
            ensure_collection()
            break
        except Exception as e:
            print(f"qdrant wait: {e}", flush=True)
            time.sleep(5)
    else:
        sys.exit("Qdrant unavailable")
    model = TextEmbedding(MODEL)
    print("model loaded", flush=True)
    events.prune_old()
    state = load_state()
    cycle = 0
    while True:
        cycle += 1
        run_id = events.new_run_id()
        events.set_run(run_id)
        # the run_id in the log ties the error journal entries to the server log
        print(f"cycle {cycle} start run={run_id}", flush=True)
        events.write_heartbeat({"cycle": cycle, "phase": "sync", "run_id": run_id})
        try:
            sync_all(model, state)
        except Exception as e:
            print(f"cycle error: {e}", flush=True)
            events.append_event("indexing", {
                "type": "error",
                "component": "indexer",
                "operation": "cycle",
                "source": None,
                "message": str(e)[:300],
                "run_id": run_id,
            })
        events.write_heartbeat({
            "cycle": cycle,
            "phase": "idle",
            "run_id": run_id,
            "paused": control.is_paused(),  # the panel sees the pause in the liveness signal
            "sleep_seconds": POLL_SECONDS,
        })
        time.sleep(POLL_SECONDS)


if __name__ == "__main__":
    main()
