"""GitHub connector (github.com or GitHub Enterprise, REST API, JSON).

env: GITHUB_REPOS — comma-separated list of "owner/repo" or full
https://github.com/owner/repo URLs (normalised to "owner/repo"); a source
without at least one valid entry is not created. GITHUB_TOKEN — the same
variable the git source uses for private clones; reused here for
authentication when present, optional: without it only public repositories
work, under the 60 requests/hour anonymous rate limit. GITHUB_URL — the API
base (default https://api.github.com; for GitHub Enterprise e.g.
https://ghe.example.com/api/v3).

Indexes issues and pull requests of every repo: the lists come from
GET /repos/{owner}/{repo}/issues and GET /repos/{owner}/{repo}/pulls
(state=all, sort=updated desc, per_page=100, page-param pagination, capped),
the indexed text of a card is the "#N title / state | labels | author |
updated" header, the body and the newest MAX_COMMENTS_PER_DOC comments
(oldest first). The issues endpoint also returns pull requests — those items
are skipped here (the pulls endpoint covers them). Authentication — the
`Authorization: Bearer <token>` header when a token is configured; 401
produces a clear message instead of a stack trace. Per-repo failures do not
stop the cycle: a missing repo (404/410) is skipped, transient failures are
collected and reported at the end of documents() so the indexer's prune of
the cycle is blocked. Incrementality — on the indexer side: sha256 of the
document text (state.json key `github:<host>`).
"""
import json
import urllib.error
import urllib.parse
import urllib.request
from typing import Iterator

from .base import USER_AGENT, Doc, Source, to_unix_ts
from .registry import register_source

DEFAULT_URL = "https://api.github.com"
REQUEST_TIMEOUT = 30
PER_PAGE = 100              # per_page for the list endpoints
MAX_PAGES = 5               # insurance: 5 * 100 items per list per repo
MAX_ITEMS_PER_REPO = 300    # insurance cap per list (issues / pulls)
MAX_COMMENTS_PER_DOC = 30   # newest comments folded into the card text
MAX_COMMENT_CHARS = 2000    # per-comment cut inside the card text
MAX_DOC_CHARS = 40000       # state.json protection: same limit as gitlab/kiwi/web


class GitHubAuthError(RuntimeError):
    """401: wrong GITHUB_TOKEN — retrying is pointless, the source is down."""


class GitHubNotFound(RuntimeError):
    """404/410: the repo (or a list) is gone — a deterministic skip."""


def _normalize_repo(entry: str) -> str:
    """One GITHUB_REPOS entry -> "owner/repo" or "" when malformed.

    Accepts "owner/repo" and full URLs (any host, optional scheme); the repo
    path must have exactly two non-empty segments.
    """
    entry = entry.strip()
    if "://" in entry:
        entry = urllib.parse.urlsplit(entry).path
    entry = entry.strip("/")
    parts = [p for p in entry.split("/") if p]
    if len(parts) != 2:
        return ""
    return f"{parts[0]}/{parts[1]}"


class GitHubSource(Source):
    name = "github"
    kind = "issue"   # class default; every Doc carries its own kind

    def __init__(self, base_url: str, token: str, repos: list[str]):
        self.base = base_url.rstrip("/")
        self.host = urllib.parse.urlparse(self.base).netloc
        self.slug = self.host
        self.token = token  # memory only; never enters logs/exceptions
        self.repos = repos
        self._docs: list[Doc] = []
        self._errors: list[str] = []

    # ------------------------------------------------------------- HTTP

    def _request(self, path: str, params: dict | None = None) -> tuple[str, dict]:
        """GET <base><path>; returns (body text, lowercase response headers).

        Error — RuntimeError only with the code/reason (the server body may
        echo the request — we never print it). 401 — GitHubAuthError with a
        clear message about the token; 403 — a transient error that mentions
        the rate limit when the headers say so; 404/410 — GitHubNotFound.
        """
        url = f"{self.base}{path}"
        if params:
            url = f"{url}?{urllib.parse.urlencode(params)}"
        headers = {
            "Accept": "application/vnd.github+json",
            "User-Agent": USER_AGENT,
        }
        if self.token:
            headers["Authorization"] = f"Bearer {self.token}"
        req = urllib.request.Request(url, headers=headers)
        try:
            with urllib.request.urlopen(req, timeout=REQUEST_TIMEOUT) as r:
                body = r.read().decode(errors="replace")
                resp_headers = {k.lower(): v for k, v in r.headers.items()}
        except urllib.error.HTTPError as e:
            resp_headers = {k.lower(): v for k, v in (e.headers or {}).items()}
            if e.code == 401:
                raise GitHubAuthError(
                    f"GitHub {path}: HTTP 401 — access denied, "
                    f"check GITHUB_TOKEN"
                ) from None
            if e.code in (404, 410):
                raise GitHubNotFound(f"GitHub {path}: HTTP {e.code}") from None
            if e.code == 403:
                # 403 is usually the anonymous/secondary rate limit, sometimes
                # a token scope problem — both are transient for the cycle.
                msg = f"GitHub {path}: HTTP 403 — rate limit or token scope"
                if resp_headers.get("x-ratelimit-remaining") == "0":
                    msg += f" (rate limit exhausted, reset in " \
                           f"{resp_headers.get('x-ratelimit-reset', '?')}s epoch)"
                elif resp_headers.get("retry-after"):
                    msg += f" (retry after {resp_headers['retry-after']}s)"
                raise RuntimeError(msg) from None
            raise RuntimeError(f"GitHub {path}: HTTP {e.code}") from None
        except (urllib.error.URLError, TimeoutError, OSError) as e:
            reason = getattr(e, "reason", e)
            raise RuntimeError(f"GitHub {path}: {reason}") from None
        return body, resp_headers

    def _get_json(self, path: str, params: dict | None = None):
        body, _ = self._request(path, params)
        try:
            return json.loads(body) if body else {}
        except json.JSONDecodeError:
            raise RuntimeError(f"GitHub {path}: response is not JSON (len={len(body)})") from None

    # -------------------------------------------------------------- lists

    def _paginate(self, path: str, params: dict, cap: int) -> list[dict]:
        """Page-param pagination (1..MAX_PAGES), stop on a short page, cap."""
        items: list[dict] = []
        for page in range(1, MAX_PAGES + 1):
            batch = self._get_json(path, {**params, "per_page": PER_PAGE, "page": page})
            if not isinstance(batch, list):
                msg = str(batch)[:200]
                raise RuntimeError(f"GitHub {path}: unexpected response ({msg})")
            items.extend(e for e in batch if isinstance(e, dict))
            if len(batch) < PER_PAGE:
                break
        if len(items) > cap:
            print(f"[github:{self.slug}] {path}: item cap {cap} reached "
                  f"({len(items)} fetched)", flush=True)
            items = items[:cap]
        return items

    def _comments(self, owner: str, name: str, number: int) -> list[dict]:
        """The newest MAX_COMMENTS_PER_DOC comments, returned oldest first."""
        batch = self._get_json(
            f"/repos/{owner}/{name}/issues/{number}/comments",
            {"per_page": MAX_COMMENTS_PER_DOC, "sort": "created", "direction": "desc"},
        )
        if not isinstance(batch, list):
            raise RuntimeError(f"GitHub comments for {owner}/{name}#{number}: "
                               f"unexpected response")
        return [c for c in reversed(batch) if isinstance(c, dict)]

    # --------------------------------------------------------------- text

    @staticmethod
    def _labels(item: dict) -> list[str]:
        return [str(l.get("name")) for l in item.get("labels") or []
                if isinstance(l, dict) and l.get("name")]

    @staticmethod
    def _author(item: dict) -> str:
        user = item.get("user")
        return str(user.get("login") or "") if isinstance(user, dict) else ""

    @staticmethod
    def _number(item: dict) -> int:
        """Card number as int, 0 when absent or malformed (item skipped)."""
        try:
            return int(item.get("number") or 0)
        except (TypeError, ValueError):
            return 0

    def _card_text(self, number: int, item: dict, kind: str,
                   comments: list[dict]) -> str:
        """Header + body + comments; the pulls variant adds base <- head."""
        title = str(item.get("title") or "").strip()
        state = str(item.get("state") or "") or "unknown"
        labels = ", ".join(self._labels(item))
        author = self._author(item) or "unknown"
        updated = str(item.get("updated_at") or "")
        head = f"#{number} {title}".strip()
        meta_line = f"State: {state} | Author: {author}"
        if labels:
            meta_line = f"State: {state} | Labels: {labels} | Author: {author}"
        if updated:
            meta_line += f" | Updated: {updated}"
        if kind == "pull_request":
            base_ref = str((item.get("base") or {}).get("ref") or "?")
            head_ref = str((item.get("head") or {}).get("ref") or "?")
            meta_line += f" | {head_ref} -> {base_ref}"
        parts = [head, meta_line, ""]
        body = str(item.get("body") or "").strip()
        if body:
            parts += [body, ""]
        if comments:
            parts.append(f"## Comments ({len(comments)})")
            parts.append("")
            for c in comments:
                cuser = self._author(c) or "unknown"
                cdate = str(c.get("created_at") or "")
                ctext = str(c.get("body") or "").strip()[:MAX_COMMENT_CHARS]
                parts += [f"--- {cuser} @ {cdate} ---", ctext, ""]
        return "\n".join(parts).strip()[:MAX_DOC_CHARS]

    # --------------------------------------------------------------- sync

    def sync(self) -> None:
        """Every repo: issues list + pulls list + per-card comments.

        Auth errors propagate (the cycle is skipped with a clear message); a
        missing repo (404/410) is logged and skipped; transient failures are
        collected and block the prune at documents().
        """
        self._docs = []
        self._errors = []
        if not self.token:
            print(f"[github:{self.slug}] no GITHUB_TOKEN — public repositories "
                  f"only, anonymous rate limit applies", flush=True)
        n_issues = n_pulls = 0
        for repo in self.repos:
            owner, _, name = repo.partition("/")
            try:
                n_issues += self._sync_issues(owner, name)
                n_pulls += self._sync_pulls(owner, name)
            except GitHubAuthError:
                raise  # wrong credentials: the whole source is down
            except GitHubNotFound as e:
                print(f"[github:{self.slug}] {repo}: {e} — skipping", flush=True)
            except RuntimeError as e:
                self._errors.append(f"{repo}: {e}")
                print(f"[github:{self.slug}] {repo}: {e} — temporary error", flush=True)
        print(f"[github:{self.slug}] repos: {len(self.repos)}, "
              f"issues: {n_issues}, pull requests: {n_pulls}, "
              f"errors: {len(self._errors)}", flush=True)

    def _sync_issues(self, owner: str, name: str) -> int:
        items = self._paginate(
            f"/repos/{owner}/{name}/issues",
            {"state": "all", "sort": "updated", "direction": "desc"},
            MAX_ITEMS_PER_REPO,
        )
        count = 0
        for item in items:
            if "pull_request" in item:
                continue  # the issues endpoint also returns PRs; pulls cover them
            number = GitHubSource._number(item)
            if not number:
                continue
            self._index_card(owner, name, number, item, "issue")
            count += 1
        return count

    def _sync_pulls(self, owner: str, name: str) -> int:
        items = self._paginate(
            f"/repos/{owner}/{name}/pulls",
            {"state": "all", "sort": "updated", "direction": "desc"},
            MAX_ITEMS_PER_REPO,
        )
        count = 0
        for item in items:
            number = GitHubSource._number(item)
            if not number:
                continue
            self._index_card(owner, name, number, item, "pull_request")
            count += 1
        return count

    def _index_card(self, owner: str, name: str, number: int,
                    item: dict, kind: str) -> None:
        """One card: comments first (a comment failure must not lose the card),
        then the Doc. The card URL falls back to the github.com shape."""
        try:
            comments = self._comments(owner, name, number)
        except GitHubNotFound:
            comments = []  # the comment thread is gone; the card still stands
        except GitHubAuthError:
            raise
        except RuntimeError as e:
            comments = []
            self._errors.append(f"{owner}/{name}#{number} comments: {e}")
            print(f"[github:{self.slug}] {owner}/{name}#{number}: comments: "
                  f"{e} — card indexed without comments", flush=True)
        space = f"{owner}/{name}"
        meta = {
            "repo": space,
            "number": number,
            "state": str(item.get("state") or ""),
            "labels": self._labels(item),
            "author": self._author(item),
            "updated_at": str(item.get("updated_at") or ""),
            "comments": len(comments),
        }
        if kind == "pull_request":
            meta["base"] = str((item.get("base") or {}).get("ref") or "")
            meta["head"] = str((item.get("head") or {}).get("ref") or "")
        self._docs.append(Doc(
            id=f"{space}/{'issues' if kind == 'issue' else 'pulls'}/{number}",
            title=f"#{number} {item.get('title') or ''}".strip(),
            url=str(item.get("html_url") or
                    f"https://github.com/{space}/{'issues' if kind == 'issue' else 'pull'}/{number}"),
            text=self._card_text(number, item, kind, comments),
            space=space,
            kind=kind,
            meta=meta,
            updated_ts=to_unix_ts(item.get("updated_at")),
        ))

    # ---------------------------------------------------------- documents

    def documents(self) -> Iterator[Doc]:
        yield from self._docs
        if self._errors:
            # transient failures block the cycle's prune (sync.py: the walk is
            # not complete), so a network blip does not remove already indexed
            # cards
            preview = "; ".join(self._errors[:10])
            raise RuntimeError(f"github: {len(self._errors)} card failures: {preview}")


@register_source("github")
def create(env: dict) -> GitHubSource | None:
    """Gate: no valid GITHUB_REPOS — no source. GITHUB_TOKEN is optional
    (public repositories work without it, under the anonymous rate limit)."""
    repos: list[str] = []
    for entry in (env.get("GITHUB_REPOS") or "").split(","):
        if not entry.strip():
            continue
        normalized = _normalize_repo(entry)
        if normalized:
            if normalized not in repos:
                repos.append(normalized)
        else:
            print(f"[github] invalid GITHUB_REPOS entry {entry.strip()!r} — skipped",
                  flush=True)
    if not repos:
        return None
    token = (env.get("GITHUB_TOKEN") or "").strip()
    url = (env.get("GITHUB_URL") or "").strip() or DEFAULT_URL
    return GitHubSource(url, token, repos)
