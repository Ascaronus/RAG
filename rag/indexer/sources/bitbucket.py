"""Bitbucket connector (Bitbucket Cloud, REST API 2.0, JSON).

env: BITBUCKET_TOKEN — an app password or an API token (secret), required;
without it the source is not created. BITBUCKET_WORKSPACES — comma-separated
list of scopes: "workspace" (every repository of the workspace) or
"workspace/repo" (a single repository); a source without at least one valid
entry is not created. BITBUCKET_USERNAME (optional) — when set, the token is
sent as HTTP Basic (username:token, the app-password style); without it as
`Authorization: Bearer <token>` (API token / OAuth). BITBUCKET_URL — the API
base (default https://api.bitbucket.org).

Indexes the text files of each repository's default branch (the tree comes
from the src endpoint — non-recursive, walked directory by directory; raw
file contents from the same endpoint) and the pull requests of states
open/merged/declined together with their comment threads. Bitbucket Cloud
issues are a deprecated feature and are NOT indexed. Only files whose
extension is in TEXT_EXTENSIONS (imported from the gitlab connector) are
fetched. Authentication — Bearer or Basic (see above); 401/403 produce a
clear message instead of a stack trace. Per-repo failures do not stop the
cycle: a missing repo (404/410) is skipped, transient failures are collected
and reported at the end of documents() so the indexer's prune of the cycle
is blocked. Incrementality — on the indexer side: sha256 of the document
text (state.json key `bitbucket:<host>`).

Caps (module constants): PAGE_SIZE=100 per listing, MAX_PAGES=10 per
paginated listing, MAX_FILES_PER_REPO=500, MAX_PRS_PER_REPO=300 (the sum
over the three states), MAX_DIR_LISTINGS=200 (directory listings per repo
walk), MAX_REPOS_PER_WORKSPACE=100, MAX_COMMENT_CHARS=2000 per PR comment
(one page of PAGE_SIZE comments per PR), MAX_DOC_CHARS=40000.
"""
import base64
import json
import urllib.error
import urllib.parse
import urllib.request
from typing import Iterator

from .base import USER_AGENT, Doc, Source, to_unix_ts
from .registry import register_source

DEFAULT_URL = "https://api.bitbucket.org"
REQUEST_TIMEOUT = 30
PAGE_SIZE = 100                # pagelen for the list endpoints
MAX_PAGES = 10                 # insurance: 10 * 100 entries per listing
MAX_FILES_PER_REPO = 500       # insurance against a huge tree of blobs
MAX_PRS_PER_REPO = 300         # insurance cap per repo (sum over the states)
MAX_DIR_LISTINGS = 200         # insurance: directory listings per repo walk
MAX_REPOS_PER_WORKSPACE = 100  # insurance cap on the repos of one workspace
MAX_COMMENT_CHARS = 2000       # per-comment cut inside the PR card text
MAX_DOC_CHARS = 40000          # state.json protection: same limit as gitlab/kiwi/web

# the pull request states walked per repo (Bitbucket Cloud issue feature is
# deprecated and is not indexed — see the module docstring)
PR_STATES = ("open", "merged", "declined")


class BitbucketAuthError(RuntimeError):
    """401/403: wrong or insufficient BITBUCKET_TOKEN — retrying is pointless."""


class BitbucketNotFound(RuntimeError):
    """404/410: the workspace/repo/file is gone — a deterministic skip."""


class BitbucketSource(Source):
    name = "bitbucket"
    kind = "code"   # class default; PR docs carry their own kind

    def __init__(self, base_url: str, token: str, username: str,
                 workspaces: list[tuple[str, str]]):
        self.base = base_url.rstrip("/")
        self.host = urllib.parse.urlparse(self.base).netloc
        self.slug = self.host
        self.token = token  # memory only; never enters logs/exceptions
        self.username = username
        self.workspaces = workspaces
        self._docs: list[Doc] = []
        self._errors: list[str] = []

    # ------------------------------------------------------------- HTTP

    def _request(self, path: str, params: dict | None = None) -> tuple[str, dict]:
        """GET <base><path>; returns (body text, lowercase response headers).

        Error — RuntimeError only with the code/reason (the server body may
        echo the request — we never print it). 401/403 — BitbucketAuthError
        with a clear message about the token; 404/410 — BitbucketNotFound.
        """
        url = f"{self.base}{path}"
        if params:
            url = f"{url}?{urllib.parse.urlencode(params)}"
        if self.username:
            # app-password style: HTTP Basic with the username and the token
            basic = base64.b64encode(
                f"{self.username}:{self.token}".encode()).decode()
            auth = f"Basic {basic}"
        else:
            # API token / OAuth: Bearer
            auth = f"Bearer {self.token}"
        req = urllib.request.Request(
            url,
            headers={
                "Authorization": auth,
                "Accept": "application/json",
                "User-Agent": USER_AGENT,
            },
        )
        try:
            with urllib.request.urlopen(req, timeout=REQUEST_TIMEOUT) as r:
                body = r.read().decode(errors="replace")
                resp_headers = {k.lower(): v for k, v in r.headers.items()}
        except urllib.error.HTTPError as e:
            if e.code in (401, 403):
                raise BitbucketAuthError(
                    f"Bitbucket {path}: HTTP {e.code} — access denied, "
                    f"check BITBUCKET_TOKEN"
                ) from None
            if e.code in (404, 410):
                raise BitbucketNotFound(f"Bitbucket {path}: HTTP {e.code}") from None
            raise RuntimeError(f"Bitbucket {path}: HTTP {e.code}") from None
        except (urllib.error.URLError, TimeoutError, OSError) as e:
            reason = getattr(e, "reason", e)
            raise RuntimeError(f"Bitbucket {path}: {reason}") from None
        return body, resp_headers

    def _get_json(self, path: str, params: dict | None = None):
        body, _ = self._request(path, params)
        try:
            return json.loads(body) if body else {}
        except json.JSONDecodeError:
            raise RuntimeError(f"Bitbucket {path}: response is not JSON (len={len(body)})") from None

    # ------------------------------------------------------------- tree

    @staticmethod
    def _quote_path(path: str) -> str:
        """Percent-encode a repo path for an API URL (segment by segment)."""
        return "/".join(urllib.parse.quote(seg, safe="") for seg in path.split("/") if seg)

    def _list_dir(self, ws: str, repo: str, ref: str, dirpath: str, page: int) -> list[dict]:
        """One page of a directory listing ([] for an empty dir).

        The root listing needs a trailing slash; a subdirectory listing does
        not. The endpoint is non-recursive — the walk drives the queue.
        """
        quoted_ref = urllib.parse.quote(ref, safe="")
        path = f"/2.0/repositories/{ws}/{repo}/src/{quoted_ref}/"
        if dirpath:
            path = f"/2.0/repositories/{ws}/{repo}/src/{quoted_ref}/{self._quote_path(dirpath)}"
        data = self._get_json(path, {"pagelen": PAGE_SIZE, "page": page})
        values = data.get("values") if isinstance(data, dict) else None
        if not isinstance(values, list):
            raise RuntimeError(f"Bitbucket tree for {ws}/{repo}: unexpected response")
        return [e for e in values if isinstance(e, dict)]

    def _tree_paths(self, ws: str, repo: str, ref: str) -> list[str]:
        """Blob paths with a text extension, in tree order, capped.

        Breadth-first walk of the directory tree (the src endpoint lists one
        directory per call); both the file cap and the directory-listing cap
        bound the work.
        """
        # lazy import: TEXT_EXTENSIONS lives in the gitlab connector (single
        # source of truth, never duplicated). A module-level import here
        # would register gitlab before bitbucket in the source registry
        # (the catalog drift guard requires the registration order to stay
        # sorted), so the import happens at the first walk instead.
        from .gitlab import TEXT_EXTENSIONS

        paths: list[str] = []
        queue: list[str] = [""]
        listings = 0
        while queue and len(paths) < MAX_FILES_PER_REPO:
            if listings >= MAX_DIR_LISTINGS:
                print(f"[bitbucket:{self.slug}] {ws}/{repo}: directory listing cap "
                      f"{MAX_DIR_LISTINGS} reached — walk stopped", flush=True)
                break
            dirpath = queue.pop(0)
            listings += 1
            page = 1
            while True:
                values = self._list_dir(ws, repo, ref, dirpath, page)
                for entry in values:
                    etype = str(entry.get("type") or "")
                    path = str(entry.get("path") or "")
                    if not path:
                        continue
                    if etype == "commit_file":
                        ext = path[path.rfind("."):] if "." in path.rsplit("/", 1)[-1] else ""
                        if ext.lower() not in TEXT_EXTENSIONS:
                            continue
                        paths.append(path)
                        if len(paths) >= MAX_FILES_PER_REPO:
                            print(f"[bitbucket:{self.slug}] {ws}/{repo}: file cap "
                                  f"{MAX_FILES_PER_REPO} reached", flush=True)
                            return paths
                    elif etype == "commit_directory":
                        queue.append(path)
                if len(values) < PAGE_SIZE:
                    break
                page += 1
        return paths

    # ------------------------------------------------------------- files

    def _file_url(self, ws: str, repo: str, ref: str, path: str) -> str:
        """Browsable web URL of the file:
        https://bitbucket.org/{ws}/{repo}/src/{ref}/{path}."""
        quoted_ref = urllib.parse.quote(ref, safe="")
        return (f"https://bitbucket.org/{ws}/{repo}/src/{quoted_ref}/"
                f"{self._quote_path(path)}")

    def _fetch_file(self, ws: str, repo: str, ref: str, path: str) -> Doc | None:
        """Raw contents of one file; None when skipped (gone) or failed."""
        try:
            body, _ = self._request(
                f"/2.0/repositories/{ws}/{repo}/src/{urllib.parse.quote(ref, safe='')}"
                f"/{self._quote_path(path)}"
            )
        except BitbucketAuthError:
            raise
        except BitbucketNotFound:
            print(f"[bitbucket:{self.slug}] {ws}/{repo}/{path}: gone — skipping",
                  flush=True)
            return None
        except RuntimeError as e:
            # transient: blocks the cycle's prune (documents() raises), the
            # file itself is retried on the next cycle
            self._errors.append(f"{ws}/{repo}/{path}: {e}")
            print(f"[bitbucket:{self.slug}] {ws}/{repo}/{path}: {e} — temporary error",
                  flush=True)
            return None
        return Doc(
            id=f"{ws}/{repo}/src/{path}",
            title=path,
            url=self._file_url(ws, repo, ref, path),
            text=body[:MAX_DOC_CHARS],
            space=ws,
            kind="code",
            meta={"repo": f"{ws}/{repo}", "branch": ref, "path": path,
                  "bytes": len(body.encode("utf-8", errors="ignore"))},
        )

    # ------------------------------------------------------ pull requests

    @staticmethod
    def _account_name(user) -> str:
        if not isinstance(user, dict):
            return ""
        return str(user.get("display_name") or user.get("nickname") or "")

    @staticmethod
    def _branch_name(side) -> str:
        """The branch name of a PR side (source/destination)."""
        if not isinstance(side, dict):
            return ""
        branch = side.get("branch")
        if isinstance(branch, dict) and branch.get("name"):
            return str(branch["name"])
        return str(side.get("name") or "")

    @staticmethod
    def _pr_description(pr: dict) -> str:
        """The raw markdown description; falls back to rendered.description.raw."""
        desc = pr.get("description")
        if isinstance(desc, str) and desc.strip():
            return desc.strip()
        rendered = pr.get("rendered")
        if isinstance(rendered, dict):
            content = rendered.get("description")
            if isinstance(content, dict):
                raw = content.get("raw")
                if isinstance(raw, str) and raw.strip():
                    return raw.strip()
        return ""

    def _prs(self, ws: str, repo: str) -> list[dict]:
        """PRs of the three states, deduplicated by id, capped by
        MAX_PRS_PER_REPO (the sum over the states)."""
        prs: list[dict] = []
        seen: set[int] = set()
        for state in PR_STATES:
            page = 1
            while page <= MAX_PAGES:
                data = self._get_json(
                    f"/2.0/repositories/{ws}/{repo}/pullrequests",
                    {"state": state, "pagelen": PAGE_SIZE, "page": page},
                )
                values = data.get("values") if isinstance(data, dict) else None
                if not isinstance(values, list):
                    raise RuntimeError(
                        f"Bitbucket pull requests for {ws}/{repo}: unexpected response")
                for pr in values:
                    if not isinstance(pr, dict):
                        continue
                    pid = pr.get("id")
                    if not isinstance(pid, int) or pid in seen:
                        continue
                    seen.add(pid)
                    prs.append(pr)
                    if len(prs) >= MAX_PRS_PER_REPO:
                        print(f"[bitbucket:{self.slug}] {ws}/{repo}: PR cap "
                              f"{MAX_PRS_PER_REPO} reached ({len(prs)} fetched)",
                              flush=True)
                        return prs
                if len(values) < PAGE_SIZE:
                    break
                page += 1
        return prs

    def _pr_comments(self, ws: str, repo: str, pid: int) -> list[dict]:
        """One page (PAGE_SIZE) of the PR's comments, oldest first, deleted
        ones dropped; each text cut at MAX_COMMENT_CHARS."""
        data = self._get_json(
            f"/2.0/repositories/{ws}/{repo}/pullrequests/{pid}/comments",
            {"pagelen": PAGE_SIZE},
        )
        values = data.get("values") if isinstance(data, dict) else None
        if not isinstance(values, list):
            raise RuntimeError(f"Bitbucket comments for PR {pid}: unexpected response")
        comments = []
        for c in values:
            if not isinstance(c, dict) or c.get("deleted"):
                continue
            content = c.get("content")
            raw = content.get("raw") if isinstance(content, dict) else None
            if not isinstance(raw, str) or not raw.strip():
                continue
            comments.append({
                "user": self._account_name(c.get("user")) or "unknown",
                "date": str(c.get("created_on") or ""),
                "text": raw.strip()[:MAX_COMMENT_CHARS],
            })
        return comments

    def _pr_text(self, pid: int, pr: dict, comments: list[dict]) -> str:
        """Header + branches + description + comments (github card style)."""
        title = str(pr.get("title") or "").strip()
        state = str(pr.get("state") or "") or "unknown"
        author = self._account_name(pr.get("author")) or "unknown"
        source = self._branch_name(pr.get("source")) or "?"
        target = self._branch_name(pr.get("destination")) or "?"
        updated = str(pr.get("updated_on") or "")
        meta_line = f"State: {state} | Author: {author}"
        if updated:
            meta_line += f" | Updated: {updated}"
        meta_line += f" | {source} -> {target}"
        parts = [f"#{pid} {title}".strip(), meta_line, ""]
        description = self._pr_description(pr)
        if description:
            parts += [description, ""]
        if comments:
            parts.append(f"## Comments ({len(comments)})")
            parts.append("")
            for c in comments:
                parts += [f"--- {c['user']} @ {c['date']} ---", c["text"], ""]
        return "\n".join(parts).strip()[:MAX_DOC_CHARS]

    def _index_pr(self, ws: str, repo: str, pr: dict) -> None:
        """One PR: comments first (a comment failure must not lose the PR),
        then the Doc."""
        pid = pr.get("id")
        if not isinstance(pid, int):
            return
        try:
            comments = self._pr_comments(ws, repo, pid)
        except BitbucketAuthError:
            raise
        except BitbucketNotFound:
            comments = []  # the comment thread is gone; the PR still stands
        except RuntimeError as e:
            comments = []
            self._errors.append(f"{ws}/{repo}#{pid} comments: {e}")
            print(f"[bitbucket:{self.slug}] {ws}/{repo}#{pid}: comments: {e} — "
                  f"PR indexed without comments", flush=True)
        html_link = ((pr.get("links") or {}).get("html") or {}).get("href")
        self._docs.append(Doc(
            id=f"{ws}/{repo}/pullrequests/{pid}",
            title=f"#{pid} {pr.get('title') or ''}".strip(),
            url=str(html_link or f"https://bitbucket.org/{ws}/{repo}/pull-requests/{pid}"),
            text=self._pr_text(pid, pr, comments),
            space=ws,
            kind="pull_request",
            meta={"repo": f"{ws}/{repo}",
                  "state": str(pr.get("state") or ""),
                  "author": self._account_name(pr.get("author")),
                  "source": self._branch_name(pr.get("source")),
                  "destination": self._branch_name(pr.get("destination")),
                  "updated_on": str(pr.get("updated_on") or ""),
                  "comments": len(comments)},
            # the PR update stamp (Bitbucket ISO, comma-decimal variant);
            # the file docs of this source carry no date (the /src API has none)
            updated_ts=to_unix_ts(pr.get("updated_on")),
        ))

    # ------------------------------------------------------------- sync

    def _workspace_repos(self, ws: str) -> list[tuple[str, str]]:
        """(repo slug, default branch) pairs of a workspace, paginated."""
        repos: list[tuple[str, str]] = []
        page = 1
        while page <= MAX_PAGES:
            data = self._get_json(
                f"/2.0/repositories/{ws}", {"pagelen": PAGE_SIZE, "page": page}
            )
            values = data.get("values") if isinstance(data, dict) else None
            if not isinstance(values, list):
                raise RuntimeError(f"Bitbucket repositories for {ws}: unexpected response")
            for repo in values:
                if not isinstance(repo, dict):
                    continue
                slug = str(repo.get("name") or "")
                if not slug:
                    continue
                branch = str((repo.get("mainbranch") or {}).get("name") or "master")
                repos.append((slug, branch))
            if len(values) < PAGE_SIZE:
                break
            page += 1
        return repos

    def _repo_branch(self, ws: str, repo: str) -> str:
        """The default branch of one repo (mainbranch.name)."""
        data = self._get_json(f"/2.0/repositories/{ws}/{repo}")
        if not isinstance(data, dict):
            raise RuntimeError(f"Bitbucket repo {ws}/{repo}: unexpected response")
        return str((data.get("mainbranch") or {}).get("name") or "master")

    def _sync_repo(self, ws: str, repo: str, branch: str) -> tuple[int, int]:
        """One repo: tree walk + raw files, then PRs + comments."""
        paths = self._tree_paths(ws, repo, branch)
        n_files = 0
        for path in paths:
            doc = self._fetch_file(ws, repo, branch, path)
            if doc is not None:
                self._docs.append(doc)
                n_files += 1
        n_prs = 0
        for pr in self._prs(ws, repo):
            self._index_pr(ws, repo, pr)
            n_prs += 1
        return n_files, n_prs

    def sync(self) -> None:
        """Every workspace entry: repo listing (or a single repo) + tree +
        files + PRs.

        Auth errors propagate (the cycle is skipped with a clear message); a
        missing scope (404/410) is logged and skipped; transient failures are
        collected and block the prune at documents().
        """
        self._docs = []
        self._errors = []
        n_files = n_prs = 0
        for ws, repo in self.workspaces:
            label = f"{ws}/{repo}" if repo else ws
            try:
                if repo:
                    branch = self._repo_branch(ws, repo)
                    nf, np_ = self._sync_repo(ws, repo, branch)
                    n_files += nf
                    n_prs += np_
                else:
                    nf, np_ = self._sync_workspace(ws)
                    n_files += nf
                    n_prs += np_
            except BitbucketAuthError:
                raise  # wrong credentials: the whole source is down
            except BitbucketNotFound as e:
                print(f"[bitbucket:{self.slug}] {label}: {e} — skipping", flush=True)
            except RuntimeError as e:
                self._errors.append(f"{label}: {e}")
                print(f"[bitbucket:{self.slug}] {label}: {e} — temporary error",
                      flush=True)
        print(f"[bitbucket:{self.slug}] entries: {len(self.workspaces)}, "
              f"files: {n_files}, pull requests: {n_prs}, "
              f"errors: {len(self._errors)}", flush=True)

    def _sync_workspace(self, ws: str) -> tuple[int, int]:
        """All repos of one workspace, each isolated: a failing repo does not
        stop the others."""
        repos = self._workspace_repos(ws)
        if len(repos) > MAX_REPOS_PER_WORKSPACE:
            print(f"[bitbucket:{self.slug}] {ws}: repo cap {MAX_REPOS_PER_WORKSPACE} "
                  f"reached ({len(repos)} fetched)", flush=True)
            repos = repos[:MAX_REPOS_PER_WORKSPACE]
        n_files = n_prs = 0
        for slug, branch in repos:
            try:
                nf, np_ = self._sync_repo(ws, slug, branch)
                n_files += nf
                n_prs += np_
            except BitbucketAuthError:
                raise
            except BitbucketNotFound as e:
                print(f"[bitbucket:{self.slug}] {ws}/{slug}: {e} — skipping", flush=True)
            except RuntimeError as e:
                self._errors.append(f"{ws}/{slug}: {e}")
                print(f"[bitbucket:{self.slug}] {ws}/{slug}: {e} — temporary error",
                      flush=True)
        return n_files, n_prs

    # ---------------------------------------------------------- documents

    def documents(self) -> Iterator[Doc]:
        yield from self._docs
        if self._errors:
            # transient failures block the cycle's prune (sync.py: the walk
            # is not complete), so a network blip does not remove already
            # indexed files
            preview = "; ".join(self._errors[:10])
            raise RuntimeError(f"bitbucket: {len(self._errors)} failures: {preview}")


@register_source("bitbucket")
def create(env: dict) -> BitbucketSource | None:
    """Gate: no BITBUCKET_TOKEN or no valid BITBUCKET_WORKSPACES — no source."""
    token = (env.get("BITBUCKET_TOKEN") or "").strip()
    if not token:
        return None
    workspaces: list[tuple[str, str]] = []
    for entry in (env.get("BITBUCKET_WORKSPACES") or "").split(","):
        entry = entry.strip().strip("/")
        if not entry:
            continue
        parts = [p for p in entry.split("/") if p]
        if len(parts) == 1:
            item = (parts[0], "")
        elif len(parts) == 2:
            item = (parts[0], parts[1])
        else:
            print(f"[bitbucket] invalid BITBUCKET_WORKSPACES entry {entry!r} — skipped",
                  flush=True)
            continue
        if item not in workspaces:
            workspaces.append(item)
    if not workspaces:
        return None
    url = (env.get("BITBUCKET_URL") or "").strip() or DEFAULT_URL
    username = (env.get("BITBUCKET_USERNAME") or "").strip()
    return BitbucketSource(url, token, username, workspaces)