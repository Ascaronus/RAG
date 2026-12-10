"""Link graph between code files (plan item 41, TB-58): pure logic, no I/O.

The indexer runs ``extract_links`` over the text of every indexed git file and
stores the per-repo result in ``graph.json`` (``rag.indexer.graph_store``);
the API search adds a relevance bonus to hits whose files are linked by other
hits of the same repo (``graph_bonus``). Retrieval-only contract: no LLM, no
semantics - static imports and path-like strings only.

Everything here is deterministic and side-effect free: the same inputs always
produce the same outputs, and no function touches the filesystem or the
network.
"""
from __future__ import annotations

import posixpath
import re

# Extensions a quoted string path may carry to count as a code file link.
LINK_EXTS = ("py", "ts", "js", "tsx", "jsx", "go", "rs", "java", "rb", "md")

# "import a.b.c [as d]" (comma-separated names included). The tail stops at a
# comment or the line end so "import os  # comment" yields only "os".
_IMPORT_RE = re.compile(r"^[ \t]*import[ \t]+([^#\n]+)", re.MULTILINE)
# "from M import names" where M is an absolute module ("a.b.c") or a relative
# one (".", "..", ".mod", "..pkg.mod"). The names part is kept because the
# dot-only form ("from . import sibling") names submodules of the package.
_FROM_IMPORT_RE = re.compile(
    r"^[ \t]*from[ \t]+([.A-Za-z_][\w.]*)[ \t]+import[ \t]*([^#\n]*)",
    re.MULTILINE)
# A single- or double-quoted string without a quote or a newline inside.
_QUOTED_RE = re.compile(r"""['"]([^'"\n]+)['"]""")
# A dotted Python module name: a.b.c
_MODULE_RE = re.compile(r"[A-Za-z_][\w.]*")
# A quoted string ending in one of LINK_EXTS.
_EXT_RE = re.compile(r"\.(?:" + "|".join(LINK_EXTS) + r")$", re.IGNORECASE)


def _module_candidates(dotted: str) -> list[str]:
    """Candidate repo-relative paths of a dotted module: a.b.c -> two paths.

    A module is either a file (``a/b/c.py``) or a package (``a/b/c/__init__.py``);
    which one exists is NOT checked here (this module knows no filesystem), so
    both candidates are emitted and the storage layer / the bonus keep whichever
    appears in the search results.
    """
    base = dotted.replace(".", "/")
    return [base + ".py", base + "/__init__.py"]


def _import_names(tail: str) -> list[str]:
    """Module/name tokens of an import tail: "a.b.c as d, e" -> ["a.b.c", "e"].

    Parenthesised forms ("(a, b)") are trimmed; "*" and junk are dropped.
    """
    out: list[str] = []
    for part in tail.split(","):
        token = part.strip().strip("()").strip()
        if not token:
            continue
        name = token.split()[0]
        if name != "*" and _MODULE_RE.fullmatch(name):
            out.append(name)
    return out


def extract_links(text: str, path: str) -> list[str]:
    """Links to OTHER files carried by the text of the file at ``path``.

    Two deterministic pattern families (no semantics, no filesystem checks):

    1. Python imports. ``import a.b.c`` and ``from a.b.c import x`` yield the
       module candidates ``a/b/c.py`` and ``a/b/c/__init__.py``. Relative forms
       resolve against the file's directory: ``from .mod import y`` in
       ``pkg/a.py`` yields ``pkg/mod.py`` / ``pkg/mod/__init__.py``, and the
       dot-only ``from . import b`` treats each imported name as a submodule of
       the resolved package.
    2. Path-like quoted strings (``'./x/y.py'``, ``"../z/w.ts"``) ending in one
       of ``LINK_EXTS``, resolved against the directory of ``path``.

    Garbage is dropped by simple rules: empty, starts with ``http``, contains a
    space or a tab, carries a ``://`` scheme, is absolute (leading ``/``),
    escapes the repo root (normalises to ``..``) or equals the file's own path.
    Whether a target file actually exists is never checked here - a link to a
    missing file simply never matches a search hit. The result is deduplicated
    and sorted, so it is deterministic.
    """
    norm_path = posixpath.normpath(path.replace("\\", "/"))
    file_dir = posixpath.dirname(norm_path)
    links: set[str] = set()

    # 1) Python imports ------------------------------------------------------
    for m in _IMPORT_RE.finditer(text):
        for name in _import_names(m.group(1)):
            links.update(_module_candidates(name))
    for m in _FROM_IMPORT_RE.finditer(text):
        frm, names = m.group(1), m.group(2)
        if frm.startswith("."):
            # relative import: the package is the file's own directory; each
            # extra dot above the first goes one level up
            dots = len(frm) - len(frm.lstrip("."))
            module = frm[dots:]
            pkg_parts = [p for p in file_dir.split("/") if p]
            if dots - 1 > len(pkg_parts):
                continue  # escapes the repo root
            base = pkg_parts[: len(pkg_parts) - (dots - 1)]
            if module:
                if not _MODULE_RE.fullmatch(module):
                    continue
                base = base + module.split(".")
                if base:
                    links.update(_module_candidates(".".join(base)))
            else:
                # "from . import b": the names are submodules of the package
                for name in _import_names(names):
                    sub = base + [name]
                    if sub:
                        links.update(_module_candidates(".".join(sub)))
        else:
            if _MODULE_RE.fullmatch(frm):
                links.update(_module_candidates(frm))

    # 2) path-like quoted strings -------------------------------------------
    for m in _QUOTED_RE.finditer(text):
        s = m.group(1)
        if not s:
            continue
        if s.startswith("http") or "://" in s:
            continue
        if " " in s or "\t" in s:
            continue
        if s.startswith("/"):
            continue  # absolute: not a repo-relative link
        if not _EXT_RE.search(s):
            continue
        joined = posixpath.normpath(posixpath.join(file_dir, s))
        if joined == "." or joined == ".." or joined.startswith("../"):
            continue  # escapes the repo root
        links.add(joined)

    links.discard(norm_path)  # a file does not link to itself
    return sorted(links)


def build_graph(edges: dict[str, set[str]]) -> dict:
    """Merge per-file edges into the serialisable ``{path: sorted(links)}``.

    Every input path is kept (a file without links maps to an empty list), the
    link list of each file is deduplicated and sorted, so the result is
    deterministic and JSON-serialisable.
    """
    return {path: sorted(links) for path, links in edges.items()}


def graph_bonus(hits: list[dict], graph: dict, repo: str, bonus: float) -> list[dict]:
    """Add ``bonus`` to the score of hits whose file is linked by another hit.

    A hit participates when ``source == "git"`` and ``repo`` matches. For every
    distinct ordered file pair ``(source_path, target_path)`` both present in
    the hits, where the graph links ``source_path`` to ``target_path`` either
    directly or through one intermediate file (the intermediate is looked up in
    the graph and does NOT need to be in the hits), every hit of
    ``target_path`` gets ``+bonus`` on its ``score``.

    The bonus is charged to the TARGET hit (the one that is linked to) and each
    file pair is counted once: several chunks of the same file, or a direct and
    a 1-hop route to the same target, do not stack. A target linked from two
    different sources does stack (one bonus per source pair).

    Returns a NEW list of copied dicts - the input list and its dicts are never
    mutated. Hits that are not git, belong to another repo, or have no linked
    partner keep their score.
    """
    out = [dict(h) for h in hits]
    if bonus <= 0 or not graph:
        return out
    links_by_path = graph.get(repo)
    if not isinstance(links_by_path, dict) or not links_by_path:
        return out

    repo_hits = [h for h in hits
                 if h.get("source") == "git" and h.get("repo") == repo]
    if not repo_hits:
        return out
    result_paths = {h.get("path") for h in repo_hits if h.get("path")}

    # distinct source paths -> the set of target paths each one boosts
    boosted_from: dict[str, set[str]] = {}
    for h in repo_hits:
        src = h.get("path")
        if not src:
            continue
        targets = boosted_from.setdefault(src, set())
        for link in links_by_path.get(src, []):
            if not isinstance(link, str) or not link or link == src:
                continue
            if link in result_paths:
                targets.add(link)  # direct link
                continue
            # 1-hop: through one intermediate file (its own links come from the
            # graph; the intermediate itself need not be in the hits)
            for mid_target in links_by_path.get(link, []):
                if (isinstance(mid_target, str) and mid_target
                        and mid_target != src and mid_target in result_paths):
                    targets.add(mid_target)

    if not any(boosted_from.values()):
        return out

    # how many distinct source paths link to each target (the per-pair cap)
    counts: dict[str, int] = {}
    for targets in boosted_from.values():
        for target in targets:
            counts[target] = counts.get(target, 0) + 1

    for h in out:
        if h.get("source") != "git" or h.get("repo") != repo:
            continue
        path = h.get("path")
        if path in counts:
            h["score"] = h.get("score", 0.0) + bonus * counts[path]
    return out