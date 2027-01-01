"""The git plumbing: clone/pull with depth, and the two facts the payload needs.

Git is the built-in source: ``sync.py`` walks ``RAG_REPOS`` and this module is
its machinery, so git is NOT a registered connector (no registry factory, no
env gate). It lives in ``sources/`` next to the connectors because it is the
git source's code.

Error hygiene (RAG-46): git echoes URLs and commands in its own stderr. The
errors raised here therefore keep only the OPERATION (the git subcommand),
the exit code and a SANITIZED reason - never the full argument list, never a
raw stderr, never a chained exception whose traceback would print the command
line (``TimeoutExpired`` carries the whole command).

Credential hygiene (RAG-45): the GitHub token never joins a git command line,
a saved remote or a file. ``repo_url`` is the clean HTTPS URL; private repos
are authenticated by a restricted credential helper (``_CREDENTIAL_HELPER``)
fed from the process environment only, and stale credentialed origins are
migrated to the clean URL before any fetch (``_migrate_origin``).
"""
import os
import subprocess
from pathlib import Path

from rag.indexer.settings import GITHUB_TOKEN, REPOS_DIR
from rag.secrets import scrub_diagnostic

# The restricted non-interactive git credential helper (RAG-45). For every
# credential request of a command started with ``-c credential.helper=!<helper>``
# git appends the action INSIDE the command string and runs it via the shell
# (``sh -c "<helper> <action>"``, verified with GIT_TRACE on git 2.55): inside
# the function ``$1`` is the action (get/store/erase). The helper answers ONLY
# for github.com ``get`` requests and reads the token from the process
# environment: the secret is never part of this string (command line), the
# git config, a file or a trace. Any other host or action gets no answer, so
# git fails fast (GIT_TERMINAL_PROMPT=0) instead of prompting or forwarding
# credentials to another host.
_CREDENTIAL_HELPER = (
    r"""f() { [ "$1" = get ] || exit 0; host=""; """
    r"""while IFS='=' read -r k v; do case "$k" in """
    r"""host) host="$v";; "") break;; esac; done; """
    r"""[ "$host" = github.com ] || exit 0; """
    r"""printf 'username=x-access-token\npassword=%s\n\n' "$GITHUB_TOKEN"; }; f"""
)


def _git_secret_values() -> tuple[str, ...]:
    """Known secret values of THIS process: the git token. The message may
    carry it even when the format patterns miss it (unknown token shape)."""
    tok = str(GITHUB_TOKEN or "")
    return (tok,) if len(tok) >= 4 else ()


def _safe_reason(text: str) -> str:
    """The sanitized diagnostic reason of a git failure (known values first)."""
    try:
        return scrub_diagnostic(str(text), _git_secret_values())
    except Exception:
        return "reason withheld (sanitization failed)"


def _operation(args: tuple) -> str:
    """The git subcommand only (clone/fetch/...): the remaining args may carry
    the remote URL with credentials, so they never enter an error message."""
    return str(args[0]) if args else "git"


def git(repo_dir: Path, *args: str, auth: bool = False) -> str:
    """Run git in ``repo_dir``. ``auth=True`` prepares network operations
    (clone/fetch) for token authentication and disables terminal prompts;
    without a token the command stays anonymous (public repos keep working).
    With a token, any inherited credential helper (GCM etc.) is reset first
    and the restricted one takes over, so the flow is deterministic. The
    token itself only travels in the helper's environment, never in ``args``
    (RAG-45)."""
    op = _operation(args)
    cmd = ["git", *args]
    env = None
    if auth:
        env = {**os.environ, "GIT_TERMINAL_PROMPT": "0"}
        tok = str(GITHUB_TOKEN or "")
        if tok:
            # the helper config is added ONLY with a token: an empty password
            # would break the anonymous clone of a public repo
            cmd = ["git", "-c", "credential.helper=",
                   "-c", f"credential.helper=!{_CREDENTIAL_HELPER}", *args]
            env["GITHUB_TOKEN"] = tok
    try:
        r = subprocess.run(
            cmd, cwd=repo_dir, capture_output=True, text=True, timeout=600,
            **({"env": env} if env is not None else {})
        )
    except subprocess.TimeoutExpired:
        # TimeoutExpired.__str__ carries the full command: never chain it,
        # the sanitized message is the whole story (RAG-46; since RAG-45 the
        # command carries no secret either, but the rule stays)
        raise RuntimeError(f"git {op}: timed out after 600s") from None
    except UnicodeDecodeError:
        raise RuntimeError(f"git {op}: output is not valid UTF-8") from None
    except OSError as e:
        # launch failure (git missing, bad cwd): no exit code, no stderr
        raise RuntimeError(f"git {op}: cannot start ({_safe_reason(e)})") from None
    if r.returncode != 0:
        reason = _safe_reason(r.stderr.strip())[:500]
        raise RuntimeError(f"git {op}: exit {r.returncode}: {reason}")
    return r.stdout.strip()


def repo_url(slug: str) -> str:
    """The clean HTTPS URL of the repo (RAG-45): credentials are NEVER part
    of the URL - not in the command line, not in the saved remote. Private
    repos authenticate through ``_CREDENTIAL_HELPER`` (environment-fed)."""
    return f"https://github.com/{slug}.git"


def _url_has_userinfo(url: str) -> bool:
    """True when the URL carries a userinfo part (``user[:password]@host``)."""
    head = url.split("://", 1)[-1].split("/", 1)[0]
    return "@" in head


def _migrate_origin(repo_dir: Path, slug: str) -> None:
    """Rewrite a stale origin to the clean HTTPS URL BEFORE any fetch (RAG-45).

    Clones made before RAG-45 carry the GitHub token inside the saved remote
    (the RAG-44 audit found three of them on the stage). ``set-url`` to the
    clean value is idempotent: an already-clean origin is rewritten to
    itself, branches and local data are untouched, so re-running the sync
    never changes anything. A separate push URL that still carries userinfo
    is fixed too; a credential-free push URL is a configuration and is kept.
    A failure aborts this clone with the sanitized git error: the cycle
    skips the repo (``sync_repo_index``/``sync_repo_history`` record the safe
    message) and keeps going.
    """
    clean = repo_url(slug)
    git(repo_dir, "remote", "set-url", "origin", clean)
    try:
        push = git(repo_dir, "remote", "get-url", "--push", "origin")
    except RuntimeError:
        push = clean  # no separate push URL: push follows the fetch URL
    if _url_has_userinfo(push) and push != clean:
        git(repo_dir, "remote", "set-url", "--push", "origin", clean)


def git_bytes(repo_dir: Path, *args: str) -> bytes:
    """Like ``git()``, but returns raw stdout bytes.

    Used by the history backfill (TB-63): ``git show <sha>:<path>`` output is
    decoded by the caller with ``errors="ignore"``, exactly like the worktree
    read path (rag.indexer.files.read_file_chunks).
    """
    op = _operation(args)
    try:
        r = subprocess.run(
            ["git", *args], cwd=repo_dir, capture_output=True, timeout=600
        )
    except subprocess.TimeoutExpired:
        raise RuntimeError(f"git {op}: timed out after 600s") from None
    except OSError as e:
        raise RuntimeError(f"git {op}: cannot start ({_safe_reason(e)})") from None
    if r.returncode != 0:
        err = _safe_reason(r.stderr.decode("utf-8", errors="replace").strip())[:500]
        raise RuntimeError(f"git {op}: exit {r.returncode}: {err}")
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
        git(repo_dir.parent, "clone", "--depth", str(depth), repo_url(slug),
            str(repo_dir), auth=True)
        _ensure_wildcard_refspec(repo_dir)
        # the clone itself may have fetched only the default branch (single-branch
        # refspec): fetch the rest now that the refspec is the wildcard
        git(repo_dir, "fetch", "--depth", str(depth), "--prune", "origin",
            auth=True)
    else:
        # RAG-45: migrate a stale (possibly credentialed) origin before fetch
        _migrate_origin(repo_dir, slug)
        _ensure_wildcard_refspec(repo_dir)
        git(repo_dir, "fetch", "--depth", str(depth), "--prune", "origin",
            auth=True)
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
    """True when ``older`` is reachable from ``newer`` (false on force-push).

    A timeout or a launch failure is reported as "not an ancestor" (RAG-46):
    the history job then takes the safe force-push path and re-backfills the
    window - the upserts are idempotent, so the duplicate work is harmless,
    while no raw exception (with its command line) escapes to the log.
    """
    try:
        r = subprocess.run(
            ["git", "merge-base", "--is-ancestor", older, newer],
            cwd=repo_dir, capture_output=True, timeout=60,
        )
    except (subprocess.TimeoutExpired, OSError):
        return False
    return r.returncode == 0


def sync_repo(slug: str) -> tuple[str, str]:
    """Clones or pulls the repo. Returns (branch, commit)."""
    repo_dir = REPOS_DIR / slug.replace("/", "__")
    if not (repo_dir / ".git").exists():
        repo_dir.mkdir(parents=True, exist_ok=True)
        git(repo_dir.parent, "clone", "--depth", "50", repo_url(slug),
            str(repo_dir), auth=True)
    else:
        # RAG-45: migrate a stale (possibly credentialed) origin before fetch
        _migrate_origin(repo_dir, slug)
        git(repo_dir, "fetch", "--depth", "50", "origin", auth=True)
        branch = git(repo_dir, "rev-parse", "--abbrev-ref", "HEAD")
        git(repo_dir, "reset", "--hard", f"origin/{branch}")
    branch = git(repo_dir, "rev-parse", "--abbrev-ref", "HEAD")
    commit = git(repo_dir, "rev-parse", "HEAD")
    return branch, commit
