"""graph.json persistence: the per-repo file link graph (plan item 41, TB-58).

The indexer extracts file-to-file links (python imports and path-like strings,
see ``rag.graph.extract_links``) during indexing and writes them here; the API
search reads the same file (the repos volume is mounted read-only there) and
boosts hits whose files are linked (``rag.graph.graph_bonus``). Retrieval-only
contract: no LLM anywhere, static syntax only.

On-disk format - the logical view ``load_graph`` returns is the unwrapped
``files`` map:

    {"<repo slug>": {"commit": "<sha>", "files": {"<path>": ["<link>", ...]}}}

The ``commit`` stamp lets ``update_repo_graph`` drop the previous commit's
links when a repo moves to a new commit: otherwise the graph would keep dead
paths of the old revision forever. Written atomically (tmp + replace), the
same pattern as state.json. A corrupted file is not fatal: the warning is
printed once and the graph is treated as empty (the search bonus is simply
zero until the next cycle writes a good file).

Distributed indexing (plan item 46): graph.json is shared by all indexer
replicas, but a repo is claimed by a single worker per cycle (file claims), so
two replicas never write the same repo entry concurrently - a plain atomic
replace is sufficient here, no extra locking is needed.
"""
import json
from pathlib import Path

from rag.indexer.settings import REPOS_DIR


def graph_path() -> Path:
    """Location of the graph file: ``graph.json`` next to state.json."""
    return REPOS_DIR / "graph.json"


def _read_raw() -> dict:
    """graph.json as stored (with the commit stamps), or {} when missing.

    A corrupted file is not fatal: the warning is printed and the graph is
    treated as empty - the same policy as state.json.
    """
    gp = graph_path()
    if not gp.exists():
        return {}
    try:
        data = json.loads(gp.read_text())
    except (OSError, ValueError):
        print(f"{gp.name} corrupted - ignoring the link graph (bonus is zero)",
              flush=True)
        return {}
    return data if isinstance(data, dict) else {}


def load_graph() -> dict:
    """Logical view: ``{repo slug: {path: [links]}}``.

    The commit stamps are stripped and malformed entries are skipped. This is
    the shape ``rag.graph.graph_bonus`` consumes; a missing or corrupted file
    yields an empty dict (never raises).
    """
    out: dict = {}
    for slug, entry in _read_raw().items():
        if not isinstance(entry, dict):
            continue
        files = entry.get("files")
        if not isinstance(files, dict):
            continue
        out[slug] = {
            path: [link for link in links if isinstance(link, str)]
            for path, links in files.items()
            if isinstance(links, list)
        }
    return out


def update_repo_graph(slug: str, commit: str, file_links: dict[str, list[str]]):
    """Write the repo's file links; idempotent for the same (slug, commit).

    Same commit as the stored entry: each given path replaces its own link
    list (a changed file gets exactly its current links), untouched files keep
    theirs. A different commit (or no entry yet): the stored links are dropped
    first - the graph must not keep dead paths of the old commit.

    The repos volume missing (``REPOS_DIR`` is not a directory) is a silent
    skip: the graph is a best-effort side product of indexing, never a
    requirement, and tests/dev checkouts must not create stray directories.
    """
    if not REPOS_DIR.is_dir():
        return
    data = _read_raw()
    entry = data.get(slug)
    if (isinstance(entry, dict) and entry.get("commit") == commit
            and isinstance(entry.get("files"), dict)):
        files = dict(entry["files"])
    else:
        files = {}  # commit moved (or the first write): clear the old links
    for path, links in file_links.items():
        files[path] = sorted({link for link in links
                              if isinstance(link, str) and link})
    data[slug] = {"commit": commit, "files": files}
    gp = graph_path()
    tmp = gp.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(data, indent=2, sort_keys=True))
    tmp.replace(gp)