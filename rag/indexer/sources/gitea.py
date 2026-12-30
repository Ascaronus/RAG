"""Gitea connector (self-hosted Gitea, REST API v1).

env: GITEA_URL — base URL of the instance (required; the trailing slash is
stripped); GITEA_TOKEN — API token (required; sent as the canonical Gitea
`Authorization: token <TOKEN>` header); GITEA_REPOS (optional) —
comma-separated "owner/repo" list; empty = every repository visible to the
token, walked through GET /api/v1/repos/search (limit=PAGE_SIZE, page=N).

Indexes issues and pull requests of every repository: the issues endpoint
returns both (items carrying a `pull_request` field are pull requests, the
rest are issues); the indexed text of a card is the "owner/repo#N — title"
header, the state/author/updated line, the body and the first MAX_COMMENTS
comments. Page-param pagination (limit=PAGE_SIZE, page=N), caps:
MAX_REPOS=50 repositories, MAX_ISSUES_PER_REPO=500 issues per repository.

A repository answering 404 (an explicit GITEA_REPOS entry that does not
exist, or a repository that vanished between the search and the walk) is
logged and skipped — the cycle continues and the prune is NOT blocked: an
explicit list is configuration, a missing repository is a configuration
error and retrying will not help. Auth errors (401/403) abort the cycle with
a clear message; everything else is transient and collected — documents()
raises at the end, the prune is blocked. Incrementality — on the indexer
side: sha256 of the document text (state.json key `gitea:<host>`).

Caps (module constants): MAX_REPOS=50, MAX_ISSUES_PER_REPO=500,
MAX_COMMENTS=20, MAX_DOC_CHARS=40000, PAGE_SIZE=50, MAX_PAGES=25.
"""
import json
import urllib.error
import urllib.parse
import urllib.request
from typing import Iterator

from .base import USER_AGENT, Doc, Source, to_unix_ts
from .registry import register_source

REQUEST_TIMEOUT = 30
PAGE_SIZE = 50                # limit= for the list endpoints
MAX_REPOS = 50                # insurance cap on the repository walk
MAX_ISSUES_PER_REPO = 500     # insurance cap per repository
MAX_COMMENTS = 20             # comments folded into the card text
MAX_DOC_CHARS = 40000         # state.json protection: same limit as gitlab/kiwi/web
MAX_PAGES = 25                # insurance: MAX_PAGES * PAGE_SIZE items per list


class GiteaAuthError(RuntimeError):
    """401/403: wrong GITEA_TOKEN — retrying is pointless, the source is down."""


class GiteaNotFound(RuntimeError):
    """404: the repository (or a comment thread) is gone — a deterministic
    skip: an explicit list is configuration, retrying will not help."""


def _repo_slug(item: dict) -> str:
    """One repository object -> "owner/repo" or "" when malformed."""
    owner = item.get("owner")
    login = str(owner.get("login") or "") if isinstance(owner, dict) else ""
    name = str(item.get("name") or "")
    if login and name:
        return f"{login}/{name}"
    full = str(item.get("full_name") or "")
    owner_part, _, name_part = full.partition("/")
    if owner_part and name_part and "/" not in name_part:
        return full
    return ""


def _number(item: dict) -> int:
    """Card number as int, 0 when absent or malformed (item skipped)."""
    try:
        return int(item.get("number") or 0)
    except (TypeError, ValueError):
        return 0


def _repo_batch(data) -> list[dict]:
    """The repos/search body as a list of repository dicts.

    Gitea answers with a plain JSON array; the {"data": [...]} wrapper seen
    on some deployments is accepted too, anything else is an error.
    """
    if isinstance(data, list):
        return [r for r in data if isinstance(r, dict)]
    if isinstance(data, dict):
        inner = data.get("data")
        if isinstance(inner, list):
            return [r for r in inner if isinstance(r, dict)]
    raise RuntimeError("Gitea repo search: unexpected response")


class GiteaSource(Source):
    name = "gitea"
    kind = "issue"   # class default; every Doc carries its own kind

    def __init__(self, base_url: str, token: str, repos: list[str]):
        self.base = base_url.rstrip("/")
        self.token = token  # memory only; never enters logs/exceptions
        self.repos = repos
        host = urllib.parse.urlparse(self.base).netloc
        if not host:
            # a scheme-less GITEA_URL still yields a usable slug
            host = urllib.parse.urlparse("https://" + self.base).netloc
        self.slug = host
        self._docs: list[Doc] = []
        self._errors: list[str] = []

    # ------------------------------------------------------------- HTTP

    def _request(self, path: str, params: dict | None = None) -> str:
        """GET <base>/api/v1<path>; returns the body text.

        Error — RuntimeError only with the code/reason (the server body may
        echo the request — we never print it). 401/403 — GiteaAuthError;
        404 — GiteaNotFound (deterministic skip).
        """
        url = f"{self.base}/api/v1{path}"
        if params:
            url = f"{url}?{urllib.parse.urlencode(params)}"
        req = urllib.request.Request(url, headers={
            # the canonical Gitea token header (not Bearer)
            "Authorization": f"token {self.token}",
            "Accept": "application/json",
            "User-Agent": USER_AGENT,
        })
        try:
            with urllib.request.urlopen(req, timeout=REQUEST_TIMEOUT) as r:
                body = r.read().decode(errors="replace")
        except urllib.error.HTTPError as e:
            if e.code in (401, 403):
                raise GiteaAuthError(
                    f"Gitea: HTTP {e.code} — access denied, check GITEA_TOKEN"
                ) from None
            if e.code == 404:
                raise GiteaNotFound(f"Gitea {path}: HTTP 404") from None
            raise RuntimeError(f"Gitea {path}: HTTP {e.code}") from None
        except (urllib.error.URLError, TimeoutError, OSError) as e:
            reason = getattr(e, "reason", e)
            raise RuntimeError(f"Gitea {path}: {reason}") from None
        return body

    def _get_json(self, path: str, params: dict | None = None):
        body = self._request(path, params)
        try:
            return json.loads(body) if body else {}
        except json.JSONDecodeError:
            raise RuntimeError(
                f"Gitea {path}: response is not JSON (len={len(body)})") from None

    # -------------------------------------------------------------- lists

    def _search_repos(self) -> list[str]:
        """Every repository visible to the token: /repos/search, page params.

        Guarded by MAX_PAGES: a server answering full pages of malformed
        entries must not spin forever.
        """
        repos: list[str] = []
        for page in range(1, MAX_PAGES + 1):
            batch = _repo_batch(self._get_json(
                "/repos/search", {"limit": PAGE_SIZE, "page": page}))
            for item in batch:
                slug = _repo_slug(item)
                if slug and slug not in repos:
                    repos.append(slug)
            if len(batch) < PAGE_SIZE or len(repos) >= MAX_REPOS:
                break
        if len(repos) > MAX_REPOS:
            print(f"[gitea:{self.slug}] repository cap {MAX_REPOS} reached "
                  f"({len(repos)} found)", flush=True)
            repos = repos[:MAX_REPOS]
        return repos

    def _repo_issues(self, owner: str, name: str) -> list[dict]:
        """The issues AND pull requests of one repository (state=all)."""
        issues: list[dict] = []
        for page in range(1, MAX_PAGES + 1):
            batch = self._get_json(f"/repos/{owner}/{name}/issues", {
                "state": "all", "limit": PAGE_SIZE, "page": page})
            if not isinstance(batch, list):
                raise RuntimeError(
                    f"Gitea {owner}/{name}: unexpected issues response")
            issues.extend(i for i in batch if isinstance(i, dict))
            if len(batch) < PAGE_SIZE or len(issues) >= MAX_ISSUES_PER_REPO:
                break
        if len(issues) > MAX_ISSUES_PER_REPO:
            print(f"[gitea:{self.slug}] {owner}/{name}: issue cap "
                  f"{MAX_ISSUES_PER_REPO} reached ({len(issues)} fetched)",
                  flush=True)
            issues = issues[:MAX_ISSUES_PER_REPO]
        return issues

    def _comments(self, owner: str, name: str, number: int) -> list[dict]:
        """The first MAX_COMMENTS comments of one issue (oldest first)."""
        batch = self._get_json(
            f"/repos/{owner}/{name}/issues/{number}/comments",
            {"limit": MAX_COMMENTS, "page": 1})
        if not isinstance(batch, list):
            raise RuntimeError(
                f"Gitea comments for {owner}/{name}#{number}: "
                f"unexpected response")
        return [c for c in batch if isinstance(c, dict)]

    # --------------------------------------------------------------- text

    @staticmethod
    def _author(item: dict) -> str:
        user = item.get("user")
        return str(user.get("login") or "") if isinstance(user, dict) else ""

    def _doc(self, owner: str, name: str, number: int, item: dict,
             raw_comments: list[dict]) -> Doc:
        comments = [c for c in raw_comments
                    if str(c.get("body") or "").strip()]
        is_pr = "pull_request" in item
        kind = "pull_request" if is_pr else "issue"
        slug = f"{owner}/{name}"
        title = str(item.get("title") or "").strip()
        state = str(item.get("state") or "")
        author = self._author(item)
        updated = str(item.get("updated_at") or "")

        head = f"{slug}#{number}" + (f" — {title}" if title else "")
        parts = [head]
        meta_bits = [bit for bit in (
            f"State: {state}" if state else "",
            f"Author: {author}" if author else "",
            f"Updated: {updated}" if updated else "",
        ) if bit]
        if meta_bits:
            parts += [" | ".join(meta_bits), ""]
        body = str(item.get("body") or "").strip()
        if body:
            parts += [body, ""]
        if comments:
            parts.append(f"## Comments ({len(comments)})")
            parts.append("")
            for c in comments:
                parts += [f"--- {self._author(c) or 'unknown'} @ "
                          f"{c.get('created_at') or ''} ---",
                          str(c.get("body") or "").strip(), ""]
        return Doc(
            id=f"{slug}#{number}",
            title=title or f"{slug}#{number}",
            url=(f"{self.base}/{owner}/{name}/"
                 f"{'pulls' if is_pr else 'issues'}/{number}"),
            text="\n".join(parts).strip()[:MAX_DOC_CHARS],
            space=slug,
            kind=kind,
            meta={
                "state": state,
                "author": author,
                "comments": len(comments),
                "updated_at": updated,
                "pull_request": is_pr,
            },
            updated_ts=to_unix_ts(updated),
        )

    # --------------------------------------------------------------- sync

    def sync(self) -> None:
        """Every repo: issues list (issues + PRs) + per-card comments.

        Auth errors propagate (the cycle is skipped with a clear message); a
        repository answering 404 is logged and skipped — the cycle continues
        and the prune is not blocked (an explicit GITEA_REPOS list is
        configuration: a missing repo is a configuration error, retrying will
        not help); transient failures are collected and block the prune at
        documents().
        """
        self._docs = []
        self._errors = []
        try:
            repos = self.repos or self._search_repos()
        except GiteaAuthError:
            raise  # wrong credentials: the whole source is down
        except RuntimeError as e:
            self._errors.append(f"repo search: {e}")
            print(f"[gitea:{self.slug}] repo search: {e} — temporary error",
                  flush=True)
            repos = []
        n_cards = 0
        for repo in repos:
            owner, _, name = repo.partition("/")
            try:
                issues = self._repo_issues(owner, name)
            except GiteaNotFound as e:
                print(f"[gitea:{self.slug}] {repo}: {e} — skipping", flush=True)
                continue
            except GiteaAuthError:
                raise
            except RuntimeError as e:
                self._errors.append(f"{repo}: {e}")
                print(f"[gitea:{self.slug}] {repo}: {e} — temporary error",
                      flush=True)
                continue
            for item in issues:
                number = _number(item)
                if not number:
                    continue
                try:
                    comments = self._comments(owner, name, number)
                except GiteaNotFound:
                    comments = []  # the comment thread is gone; the card stands
                except GiteaAuthError:
                    raise
                except RuntimeError as e:
                    comments = []
                    self._errors.append(
                        f"{owner}/{name}#{number} comments: {e}")
                    print(f"[gitea:{self.slug}] {owner}/{name}#{number}: "
                          f"comments: {e} — card indexed without comments",
                          flush=True)
                self._docs.append(
                    self._doc(owner, name, number, item, comments))
                n_cards += 1
        print(f"[gitea:{self.slug}] repos: {len(repos)}, cards: {n_cards}, "
              f"errors: {len(self._errors)}", flush=True)

    # ---------------------------------------------------------- documents

    def documents(self) -> Iterator[Doc]:
        yield from self._docs
        if self._errors:
            # transient failures block the cycle's prune (sync.py: the walk is
            # not complete), so a network blip does not remove already indexed
            # cards
            preview = "; ".join(self._errors[:10])
            raise RuntimeError(
                f"gitea: {len(self._errors)} card failures: {preview}")


@register_source("gitea")
def create(env: dict) -> GiteaSource | None:
    """Gate: no GITEA_URL or GITEA_TOKEN — no source. GITEA_REPOS is
    optional (empty = every repository visible to the token); invalid entries
    are skipped with a log, and a non-empty list without a single valid entry
    does not create the source — walking everything on a typo would index
    repositories the operator never asked for."""
    url = (env.get("GITEA_URL") or "").strip()
    token = (env.get("GITEA_TOKEN") or "").strip()
    if not url or not token:
        return None
    repos: list[str] = []
    for entry in (env.get("GITEA_REPOS") or "").split(","):
        entry = entry.strip()
        if not entry:
            continue
        owner, _, name = entry.partition("/")
        if owner and name and "/" not in name:
            if entry not in repos:
                repos.append(entry)
        else:
            print(f"[gitea] invalid GITEA_REPOS entry {entry!r} — skipped",
                  flush=True)
    if (env.get("GITEA_REPOS") or "").strip() and not repos:
        print("[gitea] GITEA_REPOS has no valid entry — source not created",
              flush=True)
        return None
    return GiteaSource(url, token, repos)
