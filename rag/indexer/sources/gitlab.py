"""GitLab connector (gitlab.com or self-hosted, REST API v4, JSON).

env: GITLAB_URL (e.g. https://gitlab.com or a self-hosted base), GITLAB_TOKEN —
a personal access token (read_api scope), ONLY from the environment; without a
token the source is not created. GITLAB_PROJECTS — comma-separated list of
project ids (numeric) or URL-encoded paths (group%2Frepo); a source without a
project scope is not created either. Entries are passed to the API as-is, so
paths must already be URL-encoded.

Indexes text files of each project's default branch: the tree comes from
GET /api/v4/projects/{id}/repository/tree?recursive=true (paginated via the
X-Next-Page header, per_page=100), file contents from
GET /api/v4/projects/{id}/repository/files/{path}/raw. Only files whose
extension is in TEXT_EXTENSIONS are fetched. Authentication — the
`Authorization: Bearer <token>` header; 401/403 produce a clear message
instead of a stack trace. Per-file download failures do not stop the cycle:
the file is skipped and counted (transient failures are reported at the end
of documents() so the indexer's prune of the cycle is blocked).
Incrementality — on the indexer side: sha256 of the file text (state.json
key `gitlab:<host>`).
"""
import json
import urllib.error
import urllib.parse
import urllib.request
from typing import Iterator

from .base import USER_AGENT, Doc, Source
from .registry import register_source

DEFAULT_URL = "https://gitlab.com"
REQUEST_TIMEOUT = 30
PAGE_SIZE = 100            # per_page for the tree endpoint
MAX_PAGES = 50             # insurance: 50 * 100 tree entries per project
MAX_FILES_PER_PROJECT = 500  # insurance against a huge tree of blobs
MAX_DOC_CHARS = 40000      # state.json protection: same limit as kiwi/web

# Only text-ish files are indexed; binaries (images, archives, fonts) are noise
# for retrieval. Extension-only matching, no shebang sniffing.
TEXT_EXTENSIONS = frozenset({
    ".py", ".md", ".rst", ".txt", ".yml", ".yaml", ".json", ".toml",
    ".ini", ".cfg", ".conf", ".sh", ".bash", ".js", ".mjs", ".ts", ".jsx",
    ".tsx", ".go", ".rs", ".java", ".kt", ".rb", ".php", ".cs", ".c", ".h",
    ".cpp", ".hpp", ".sql", ".html", ".css", ".scss", ".xml", ".gradle",
})


class GitLabAuthError(RuntimeError):
    """401/403: wrong or insufficient GITLAB_TOKEN — retrying is pointless."""


class GitLabSource(Source):
    name = "gitlab"
    kind = "code"

    def __init__(self, base_url: str, token: str, projects: list[str]):
        self.base = base_url.rstrip("/")
        self.host = urllib.parse.urlparse(self.base).netloc
        self.slug = self.host
        self.token = token  # memory only; never enters logs/exceptions
        self.projects = projects
        self._docs: list[Doc] = []
        self._errors: list[str] = []

    # ------------------------------------------------------------- HTTP

    def _request(self, path: str, params: dict | None = None) -> tuple[str, dict]:
        """GET /api/v4<path>; returns (body text, lowercase response headers).

        Error — RuntimeError only with the code/reason (the server body may
        echo the request — we never print it). 401/403 — GitLabAuthError with
        a clear message about the token.
        """
        url = f"{self.base}/api/v4{path}"
        if params:
            url = f"{url}?{urllib.parse.urlencode(params)}"
        req = urllib.request.Request(
            url,
            headers={
                "Authorization": f"Bearer {self.token}",
                "Accept": "application/json",
                "User-Agent": USER_AGENT,
            },
        )
        try:
            with urllib.request.urlopen(req, timeout=REQUEST_TIMEOUT) as r:
                body = r.read().decode(errors="replace")
                headers = {k.lower(): v for k, v in r.headers.items()}
        except urllib.error.HTTPError as e:
            if e.code in (401, 403):
                raise GitLabAuthError(
                    f"GitLab {path}: HTTP {e.code} — access denied, "
                    f"check GITLAB_TOKEN (read_api scope is required)"
                ) from None
            raise RuntimeError(f"GitLab {path}: HTTP {e.code}") from None
        except (urllib.error.URLError, TimeoutError, OSError) as e:
            reason = getattr(e, "reason", e)
            raise RuntimeError(f"GitLab {path}: {reason}") from None
        return body, headers

    def _get_json(self, path: str, params: dict | None = None):
        body, _ = self._request(path, params)
        try:
            return json.loads(body) if body else {}
        except json.JSONDecodeError:
            raise RuntimeError(f"GitLab {path}: response is not JSON (len={len(body)})") from None

    # -------------------------------------------------------------- tree

    def _tree(self, project: str, ref: str) -> list[dict]:
        """Recursive repository tree, paginated via the X-Next-Page header."""
        entries: list[dict] = []
        params = {"recursive": "true", "per_page": PAGE_SIZE, "ref": ref}
        for _ in range(MAX_PAGES):
            body, headers = self._request(
                f"/projects/{project}/repository/tree", params
            )
            try:
                page = json.loads(body) if body else []
            except json.JSONDecodeError:
                raise RuntimeError(f"GitLab tree for {project}: response is not JSON") from None
            if not isinstance(page, list):
                msg = str(page)[:200]
                raise RuntimeError(f"GitLab tree for {project}: unexpected response ({msg})")
            entries.extend(e for e in page if isinstance(e, dict))
            if not headers.get("x-next-page"):
                break
        return entries

    def _blob_paths(self, project: str, ref: str) -> list[str]:
        """Blob paths with a text extension, in tree order, capped."""
        paths: list[str] = []
        for entry in self._tree(project, ref):
            if entry.get("type") != "blob":
                continue
            path = str(entry.get("path") or "")
            if not path:
                continue
            ext = path[path.rfind("."):] if "." in path.rsplit("/", 1)[-1] else ""
            if ext.lower() not in TEXT_EXTENSIONS:
                continue
            paths.append(path)
            if len(paths) >= MAX_FILES_PER_PROJECT:
                print(f"[gitlab:{self.slug}] {project}: file cap {MAX_FILES_PER_PROJECT} reached",
                      flush=True)
                break
        return paths

    # ------------------------------------------------------------- sync

    def sync(self) -> None:
        """Project meta + tree + raw file contents. Auth errors propagate
        (the cycle is skipped with a clear message); a missing project
        (404) is logged and skipped; per-file failures are collected."""
        self._docs = []
        self._errors = []
        for project in self.projects:
            try:
                self._sync_project(project)
            except RuntimeError as e:
                if isinstance(e, GitLabAuthError):
                    raise  # wrong credentials: the whole source is down
                if "HTTP 404" in str(e):
                    print(f"[gitlab:{self.slug}] {project}: not found — skipping", flush=True)
                    continue
                raise
        print(f"[gitlab:{self.slug}] docs indexed: {len(self._docs)}, "
              f"file errors: {len(self._errors)}", flush=True)

    def _sync_project(self, project: str) -> None:
        meta = self._get_json(f"/projects/{project}")
        if not isinstance(meta, dict):
            raise RuntimeError(f"GitLab project {project}: unexpected response")
        ref = str(meta.get("default_branch") or "main")
        space = str(meta.get("path_with_namespace") or project)
        paths = self._blob_paths(project, ref)
        for path in paths:
            self._fetch_file(project, space, ref, path)

    def _fetch_file(self, project: str, space: str, ref: str, path: str) -> None:
        encoded = urllib.parse.quote(path, safe="")
        try:
            body, _ = self._request(
                f"/projects/{project}/repository/files/{encoded}/raw", {"ref": ref}
            )
        except GitLabAuthError:
            raise
        except RuntimeError as e:
            # 404/410 — the file is gone: a deterministic skip (its points will
            # be removed by the indexer); anything else — transient, blocks prune
            if "HTTP 404" in str(e) or "HTTP 410" in str(e):
                print(f"[gitlab:{self.slug}] {project}/{path}: gone — skipping", flush=True)
                return
            self._errors.append(f"{project}/{path}: {e}")
            print(f"[gitlab:{self.slug}] {project}/{path}: {e} — temporary error", flush=True)
            return
        self._docs.append(Doc(
            id=f"{project}/{path}",
            title=path,
            url=self._file_url(project, ref, path),
            text=body[:MAX_DOC_CHARS],
            space=space,
            kind=self.kind,
            meta={"project": space, "branch": ref, "bytes": len(body.encode("utf-8", errors="ignore"))},
        ))

    def _file_url(self, project: str, ref: str, path: str) -> str:
        """Browsable web URL of the file: {base}/{project}/-/blob/{ref}/{path}."""
        quoted_ref = urllib.parse.quote(ref, safe="")
        quoted_path = "/".join(urllib.parse.quote(seg, safe="") for seg in path.split("/"))
        return f"{self.base}/{project}/-/blob/{quoted_ref}/{quoted_path}"

    # ---------------------------------------------------------- documents

    def documents(self) -> Iterator[Doc]:
        yield from self._docs
        if self._errors:
            # transient file failures block the cycle's prune (sync.py: the
            # walk is not complete), so a network blip does not remove
            # already indexed files
            preview = "; ".join(self._errors[:10])
            raise RuntimeError(f"gitlab: {len(self._errors)} file download failures: {preview}")


@register_source("gitlab")
def create(env: dict) -> GitLabSource | None:
    """Gate: no GITLAB_TOKEN or no GITLAB_PROJECTS — no source."""
    token = (env.get("GITLAB_TOKEN") or "").strip()
    if not token:
        return None
    projects = [p.strip() for p in (env.get("GITLAB_PROJECTS") or "").split(",") if p.strip()]
    if not projects:
        return None
    url = (env.get("GITLAB_URL") or "").strip() or DEFAULT_URL
    return GitLabSource(url, token, projects)
