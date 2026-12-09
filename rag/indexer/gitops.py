"""The git plumbing: clone/pull with depth, and the two facts the payload needs."""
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
