"""state.json persistence: the incremental-sync memory of the indexer.

The state maps a repository slug (git) or a ``name:slug`` key (external
sources) to ``{commit, files, failed, stats}``; ``files`` maps a path/doc id
to ``{hash, chunker, chunks, ids}``. Written atomically (tmp + replace) and
on a batch cadence during long re-chunking cycles — a container restart must
not reset what is already done. A corrupted file is not fatal: the indexer
starts from a clean state and the sweep restores the index.
"""
import json

from rag.indexer.settings import REPOS_DIR


def load_state() -> dict:
    sp = REPOS_DIR / "state.json"
    if sp.exists():
        try:
            return json.loads(sp.read_text())
        except json.JSONDecodeError:
            print("state.json corrupted — starting from a clean state (sweep will restore it)", flush=True)
            return {}
    return {}


def save_state(state: dict):
    sp = REPOS_DIR / "state.json"
    tmp = sp.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(state, indent=2))
    tmp.replace(sp)
