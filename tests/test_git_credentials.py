"""Git credential hygiene (RAG-45): the GitHub token must never enter the
git command line, the saved remote (.git/config) or a file. Authentication
goes through a restricted non-interactive credential helper fed from the
process environment only; stale credentialed origins are migrated to the
clean HTTPS URL before any fetch.

Synthetic fixtures only - no real tokens, no real hosts.
"""
import os
import shutil
import subprocess

import pytest

from rag.indexer.sources import gitops

# synthetic fixtures: the marker stands for a leaked secret value
MARKER = "SYNTHMARKETPLACE-DO-NOT-LEAK-9f3a"
CLEAN_URL = "https://github.com/org/repo.git"
TOKEN_URL = f"https://x-access-token:{MARKER}@github.com/org/repo.git"
FRAGMENTS = ("SYNTH", "DO-NOT-LEAK", "9f3a")

HAS_SH = shutil.which("sh") is not None


def _assert_no_marker(text: str):
    """The marker and any of its distinctive fragments must be absent."""
    assert MARKER not in text
    for frag in FRAGMENTS:
        assert frag not in text


def _git(args: list, cwd=None, check=True):
    """A real local git call for the fixture setup (no network, no token)."""
    r = subprocess.run(["git", *args], cwd=cwd, capture_output=True,
                       text=True, timeout=60)
    if check and r.returncode != 0:
        raise AssertionError(f"git {args[0]} failed: {r.stderr.strip()[:200]}")
    return r.stdout.strip()


def _fake_repo(tmp_path):
    """A local clone of a local bare repo, with one local commit."""
    origin = tmp_path / "origin.git"
    _git(["init", "--bare", str(origin)])
    work = tmp_path / "work"
    _git(["clone", str(origin), str(work)])
    (work / "f.txt").write_text("x", encoding="utf-8")
    _git(["add", "f.txt"], cwd=work)
    _git(["-c", "user.email=t@example.invalid", "-c", "user.name=t",
          "commit", "-m", "init"], cwd=work)
    return work


class _Capture:
    """Records every (argv, env) pair; returns canned stdout per subcommand."""

    def __init__(self, stdout_by_op=None):
        self.calls = []  # list of ([str argv], env-or-None)
        self.stdout_by_op = stdout_by_op or {}

    def __call__(self, cmd, **kwargs):
        argv = [str(c) for c in cmd]
        self.calls.append((argv, kwargs.get("env")))
        # the subcommand sits after any "-c <value>" config pairs (RAG-45)
        i = 1
        while i < len(argv) and argv[i] == "-c":
            i += 2
        out = self.stdout_by_op.get(argv[i] if i < len(argv) else "", "")
        return subprocess.CompletedProcess(cmd, 0, out, "")


def _first_index(calls, predicate):
    """Index of the first call whose argv satisfies ``predicate``."""
    return next(i for i, (argv, _env) in enumerate(calls) if predicate(argv))


# ---------------- repo_url: clean by construction ----------------

def test_repo_url_has_no_credentials(monkeypatch):
    monkeypatch.setattr(gitops, "GITHUB_TOKEN", MARKER)
    url = gitops.repo_url("org/repo")
    assert url == CLEAN_URL
    assert "@" not in url
    _assert_no_marker(url)


# ---------------- the auth mechanism: env only, restricted host ----------------

def test_git_auth_keeps_token_out_of_argv(tmp_path, monkeypatch):
    monkeypatch.setattr(gitops, "GITHUB_TOKEN", MARKER)
    cap = _Capture()
    monkeypatch.setattr(subprocess, "run", cap)
    gitops.git(tmp_path, "clone", "--depth", "50", CLEAN_URL,
               str(tmp_path / "repo"), auth=True)
    assert len(cap.calls) == 1
    argv, env = cap.calls[0]
    cmdtext = " ".join(argv)
    _assert_no_marker(cmdtext)
    # the mechanism is wired: reset inherited helpers + restricted helper,
    # and no terminal prompt
    assert cmdtext.count("credential.helper=") == 2  # reset + ours
    assert "github.com" in cmdtext
    assert env is not None
    assert env.get("GIT_TERMINAL_PROMPT") == "0"
    # the process environment is the ONLY carrier of the token
    assert env.get("GITHUB_TOKEN") == MARKER


def test_git_without_token_stays_anonymous(tmp_path, monkeypatch):
    monkeypatch.setattr(gitops, "GITHUB_TOKEN", "")
    cap = _Capture()
    monkeypatch.setattr(subprocess, "run", cap)
    gitops.git(tmp_path, "fetch", "origin", auth=True)
    argv, env = cap.calls[0]
    cmdtext = " ".join(argv)
    assert "credential.helper" not in cmdtext
    _assert_no_marker(cmdtext)
    # prompts stay disabled even without a token (fail-fast, RAG-45 review)
    assert env is not None
    assert env.get("GIT_TERMINAL_PROMPT") == "0"


def test_git_local_ops_carry_no_auth_config(tmp_path, monkeypatch):
    monkeypatch.setattr(gitops, "GITHUB_TOKEN", MARKER)
    cap = _Capture(stdout_by_op={"rev-parse": "main"})
    monkeypatch.setattr(subprocess, "run", cap)
    gitops.git(tmp_path, "rev-parse", "HEAD")
    argv, env = cap.calls[0]
    assert "credential.helper" not in " ".join(argv)
    assert env is None


def test_credential_helper_string_is_inert():
    helper = gitops._CREDENTIAL_HELPER
    _assert_no_marker(helper)
    assert "github.com" in helper          # scoped to the right host
    assert "GITHUB_TOKEN" in helper        # fed from the environment
    assert "$1" in helper                  # honours the get/store action


@pytest.mark.skipif(not HAS_SH, reason="needs sh (Linux/CI)")
def test_credential_helper_answers_only_github_gets():
    env = {**os.environ, "GITHUB_TOKEN": MARKER}

    def ask(action: str, request: str) -> str:
        # git appends the action to the helper command string and runs it via
        # the shell (verified against the real git binary), so mimic exactly
        # that: sh -c "<helper> <action>"
        r = subprocess.run(["sh", "-c", gitops._CREDENTIAL_HELPER + " " + action],
                           input=request, capture_output=True, text=True,
                           timeout=30, env=env)
        assert r.returncode == 0
        return r.stdout

    github_get = "protocol=https\nhost=github.com\npath=org/repo.git\n\n"
    out = ask("get", github_get)
    assert "username=" in out
    assert f"password={MARKER}" in out

    # another host gets NO answer (no credential forwarding off-host)
    assert ask("get", "protocol=https\nhost=evil.example\npath=x.git\n\n") == ""
    # store/erase actions never answer with a credential
    assert ask("store", github_get) == ""
    assert ask("erase", github_get) == ""


def test_git_consumes_helper_response():
    """End-to-end with the real git binary: the config string works, git
    appends the action the way the helper expects, and the response is
    parsed into the credential fill output."""
    env = {**os.environ, "GITHUB_TOKEN": MARKER, "GIT_TERMINAL_PROMPT": "0"}
    request = "protocol=https\nhost=github.com\npath=org/repo.git\n\n"
    r = subprocess.run(
        ["git", "-c", "credential.helper=",
         "-c", f"credential.helper=!{gitops._CREDENTIAL_HELPER}",
         "credential", "fill"],
        input=request, capture_output=True, text=True, timeout=60, env=env)
    assert r.returncode == 0, r.stderr[:200]
    assert f"password={MARKER}" in r.stdout
    assert "username=" in r.stdout


# ---------------- migration of stale origins (real git, local) ----------------

def test_migrate_origin_clears_stale_fetch_and_push_urls(tmp_path):
    work = _fake_repo(tmp_path)
    head_before = _git(["rev-parse", "HEAD"], cwd=work)
    # the RAG-44 finding: token-bearing saved remote + push URL
    _git(["remote", "set-url", "origin", TOKEN_URL], cwd=work)
    _git(["remote", "set-url", "--push", "origin", TOKEN_URL], cwd=work)

    gitops._migrate_origin(work, "org/repo")

    assert _git(["remote", "get-url", "origin"], cwd=work) == CLEAN_URL
    assert _git(["remote", "get-url", "--push", "origin"], cwd=work) == CLEAN_URL
    _assert_no_marker((work / ".git" / "config").read_text(encoding="utf-8"))
    # local data untouched
    assert _git(["rev-parse", "HEAD"], cwd=work) == head_before
    assert (work / "f.txt").read_text(encoding="utf-8") == "x"

    # idempotent: a second run changes nothing (URLs, branch, local data)
    gitops._migrate_origin(work, "org/repo")
    gitops._migrate_origin(work, "org/repo")
    assert _git(["remote", "get-url", "origin"], cwd=work) == CLEAN_URL
    assert _git(["rev-parse", "HEAD"], cwd=work) == head_before
    _assert_no_marker((work / ".git" / "config").read_text(encoding="utf-8"))


def test_migrate_origin_keeps_legit_push_url_without_credentials(tmp_path):
    work = _fake_repo(tmp_path)
    _git(["remote", "set-url", "origin", TOKEN_URL], cwd=work)
    _git(["remote", "set-url", "--push", "origin",
          "https://github.com/org/repo-fork.git"], cwd=work)

    gitops._migrate_origin(work, "org/repo")

    assert _git(["remote", "get-url", "origin"], cwd=work) == CLEAN_URL
    # a credential-free push URL is a configuration, not a leak: kept
    assert _git(["remote", "get-url", "--push", "origin"], cwd=work) == \
        "https://github.com/org/repo-fork.git"


def test_migrate_origin_failure_is_sanitized(tmp_path, monkeypatch):
    monkeypatch.setattr(gitops, "GITHUB_TOKEN", MARKER)
    with pytest.raises(RuntimeError) as ei:
        gitops._migrate_origin(tmp_path / "not-a-repo", "org/repo")
    _assert_no_marker(str(ei.value))


# ---------------- sync paths: clean URL + auth, migration before fetch ----------------

def test_sync_repo_clone_path_uses_clean_url_and_auth(tmp_path, monkeypatch):
    monkeypatch.setattr(gitops, "GITHUB_TOKEN", MARKER)
    monkeypatch.setattr(gitops, "REPOS_DIR", tmp_path)
    cap = _Capture()
    monkeypatch.setattr(subprocess, "run", cap)
    gitops.sync_repo("org/repo")
    assert cap.calls, "no git calls recorded"
    for argv, env in cap.calls:
        cmdtext = " ".join(argv)
        _assert_no_marker(cmdtext)
    clone = [argv for argv, _ in cap.calls if "clone" in argv]
    assert len(clone) == 1
    assert CLEAN_URL in clone[0]
    assert any("credential.helper=" in a for a in clone[0])


def test_sync_repo_fetch_path_migrates_before_fetch(tmp_path, monkeypatch):
    monkeypatch.setattr(gitops, "GITHUB_TOKEN", MARKER)
    monkeypatch.setattr(gitops, "REPOS_DIR", tmp_path)
    repo = tmp_path / "org__repo"
    (repo / ".git").mkdir(parents=True)
    cap = _Capture(stdout_by_op={"rev-parse": "main", "fetch": ""})
    monkeypatch.setattr(subprocess, "run", cap)
    gitops.sync_repo("org/repo")
    for argv, env in cap.calls:
        _assert_no_marker(" ".join(argv))
    seturl = _first_index(cap.calls, lambda a: a[1:3] == ["remote", "set-url"])
    fetch = _first_index(cap.calls, lambda a: "fetch" in a)
    assert seturl < fetch  # the stale origin is fixed BEFORE any fetch
    fetch_cmd = cap.calls[fetch][0]
    assert any("credential.helper=" in a for a in fetch_cmd)


def test_ensure_history_clone_migrates_before_fetch(tmp_path, monkeypatch):
    monkeypatch.setattr(gitops, "GITHUB_TOKEN", MARKER)
    monkeypatch.setattr(gitops, "REPOS_DIR", tmp_path)
    repo = tmp_path / "org__repo"
    (repo / ".git").mkdir(parents=True)
    cap = _Capture(stdout_by_op={
        "config": "+refs/heads/*:refs/remotes/origin/*",  # already wildcard
    })
    monkeypatch.setattr(subprocess, "run", cap)
    gitops.ensure_history_clone("org/repo", 50)
    for argv, env in cap.calls:
        _assert_no_marker(" ".join(argv))
    seturl = _first_index(cap.calls, lambda a: a[1:3] == ["remote", "set-url"])
    fetch = _first_index(cap.calls, lambda a: "fetch" in a)
    assert seturl < fetch  # migration happens BEFORE the first fetch
    fetch_cmd = cap.calls[fetch][0]
    assert any("credential.helper=" in a for a in fetch_cmd)