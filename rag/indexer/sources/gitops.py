"""The git plumbing: clone/pull with depth, and the two facts the payload needs.

Git is the built-in source: ``sync.py`` walks ``RAG_REPOS`` and this module is
its machinery, so git is NOT a registered connector (no registry factory, no
env gate). It lives in ``sources/`` next to the connectors because it is the
git source's code.
"""
import subprocess
from pathlib import Path

from rag.indexer.settings import GITHUB_TOKEN, REPOS_DIR


def git(repo_dir: Path, *args: str) -> str:
    r = subprocess.run(
        ["git", *args], cwd=repo_dir, capture_output=True, text=True, timeout=600
    )
    if r.returncode != 0:
        raise RuntimeError(f"git {' '.join(args)}: {r.stderr.strip()[:500]}")
    return r.stdout.strip()


def repo_url(slug: str) -> str:
    return f"https://x-access-token:{GITHUB_TOKEN}@github.com/{slug}.git"


def git_bytes(repo_dir: Path, *args: str) -> bytes:
    """Like ``git()``, but returns raw stdout bytes.

    Used by the history backfill (TB-63): ``git show <sha>:<path>`` output is
    decoded by the caller with ``errors="ignore"``, exactly like the worktree
    read path (rag.indexer.files.read_file_chunks).
    """
    r = subprocess.run(
        ["git", *args], cwd=repo_dir, capture_output=True, timeout=600
    )
    if r.returncode != 0:
        err = r.stderr.decode("utf-8", errors="replace").strip()[:500]
        raise RuntimeError(f"git {' '.join(args)}: {err}")
    return r.stdout


def _ensure_wildcard_refspec(repo_dir: Path):
    """Widen remote.origin.fetch to all branches when a clone is single-branch.

    ``git clone --depth`` on some git builds sets a single-branch refspec
    (``+refs/heads/<default>:refs/remotes/origin/<default>``), so later fetches
    never see branches created after the clone. The history job (TB-63) may be
    configured to index every branch or an explicit list, so the refspec is
    widened to the standard wildcard before fetching.
    """
    current = git(repo_dir, "config", "--get-all", "remote.origin.fetch")
    if "+refs/heads/*:refs/remotes/origin/*" in current.splitlines():
        return
    git(repo_dir, "config", "--replace-all", "remote.origin.fetch",
        "+refs/heads/*:refs/remotes/origin/*")


def ensure_history_clone(slug: str, depth: int) -> Path:
    """Clone/fetch the repo with enough history for the backfill (TB-63).

    The current-state sync keeps its own shallow semantics (``sync_repo``,
    depth 50); this helper guarantees the on-disk repo carries at least
    ``depth`` commits per branch and refreshed remote-tracking refs (``--prune``
    makes deleted remote branches disappear from the refs the history job sees).
    """
    repo_dir = REPOS_DIR / slug.replace("/", "__")
    if not (repo_dir / ".git").exists():
        repo_dir.mkdir(parents=True, exist_ok=True)
        git(repo_dir.parent, "clone", "--depth", str(depth), repo_url(slug), str(repo_dir))
        _ensure_wildcard_refspec(repo_dir)
        # the clone itself may have fetched only the default branch (single-branch
        # refspec): fetch the rest now that the refspec is the wildcard
        git(repo_dir, "fetch", "--depth", str(depth), "--prune", "origin")
    else:
        git(repo_dir, "remote", "set-url", "origin", repo_url(slug))
        _ensure_wildcard_refspec(repo_dir)
        git(repo_dir, "fetch", "--depth", str(depth), "--prune", "origin")
    return repo_dir


def remote_branches(repo_dir: Path) -> list[str]:
    """Branch names known to origin (the origin/HEAD pseudo-ref is excluded).

    The full refname is used on purpose: ``%(refname:short)`` collapses
    ``refs/remotes/origin/HEAD`` to ``origin``, which would then be mistaken
    for a branch named "origin".
    """
    out = git(repo_dir, "for-each-ref", "--format=%(refname)", "refs/remotes/origin/")
    return [r.removeprefix("refs/remotes/origin/") for r in out.splitlines()
            if r and not r.endswith("/HEAD")]


def commit_timestamp(repo_dir: Path, sha: str) -> int:
    """Commit date in unix seconds (the ``commit_ts`` payload field)."""
    return int(git(repo_dir, "show", "-s", "--format=%ct", sha))


def is_ancestor(repo_dir: Path, older: str, newer: str) -> bool:
    """True when ``older`` is reachable from ``newer`` (false on force-push)."""
    r = subprocess.run(
        ["git", "merge-base", "--is-ancestor", older, newer],
        cwd=repo_dir, capture_output=True, timeout=60,
    )
    return r.returncode == 0


def sync_repo(slug: str) -> tuple[str, str]:
    """Clones or pulls the repo. Returns (branch, commit)."""
    repo_dir = REPOS_DIR / slug.replace("/", "__")
    if not (repo_dir / ".git").exists():
        repo_dir.mkdir(parents=True, exist_ok=True)
        git(repo_dir.parent, "clone", "--depth", "50", repo_url(slug), str(repo_dir))
    else:
        git(repo_dir, "remote", "set-url", "origin", repo_url(slug))
        git(repo_dir, "fetch", "--depth", "50", "origin")
        branch = git(repo_dir, "rev-parse", "--abbrev-ref", "HEAD")
        git(repo_dir, "reset", "--hard", f"origin/{branch}")
    branch = git(repo_dir, "rev-parse", "--abbrev-ref", "HEAD")
    commit = git(repo_dir, "rev-parse", "HEAD")
    return branch, commit
