"""Azure DevOps connector (dev.azure.com, REST API, api-version 7.1).

env: AZURE_DEVOPS_TOKEN — a personal access token (PAT; secret), required;
without it the source is not created. AZURE_DEVOPS_ORG — the organization
name. AZURE_DEVOPS_PROJECTS — comma-separated project names (or ids); a
source without any of the three is not created. AZURE_DEVOPS_URL — the base
URL (default https://dev.azure.com).

Indexes the work items and the pull requests (with their comment threads)
of every project: the work item ids come from a WIQL query, the fields from
the batch work-items endpoint; the pull requests from the repositories +
pullrequests endpoints (the PR list has no server-side pagination — the
client cap applies). Source code is NOT indexed: the git repositories are
cloned through RAG_REPOS (same rationale as the github connector: issues +
PRs). Work item comments are NOT indexed either: the API serves them one
work item at a time (no batch endpoint), which is too expensive under the
caps — a deliberate, documented limitation. Authentication — HTTP Basic
with an empty username and the PAT as the password (the canonical PAT
form); 401/403 produce a clear message instead of a stack trace. Per-project
failures do not stop the cycle: a missing project or repo (404/410) is
skipped, transient failures are collected and reported at the end of
documents() so the indexer's prune of the cycle is blocked. Incrementality
— on the indexer side: sha256 of the document text (state.json key
`azure-devops:<host>`).

Caps (module constants): MAX_WORK_ITEMS=2000 per project (WIQL $top and the
client cap), WIQL_BATCH=200 (ids per batch request — the API limit),
MAX_PRS_PER_REPO=300, MAX_COMMENTS_PER_PR=100, MAX_COMMENT_CHARS=2000,
MAX_DOC_CHARS=40000.
"""
import base64
import html
import json
import re
import urllib.error
import urllib.parse
import urllib.request
from typing import Iterator

from .base import USER_AGENT, Doc, Source, to_unix_ts
from .registry import register_source

DEFAULT_URL = "https://dev.azure.com"
API_VERSION = "7.1"
REQUEST_TIMEOUT = 30
MAX_WORK_ITEMS = 2000        # per project: WIQL $top and the client cap
WIQL_BATCH = 200             # ids per batch work-items request (API limit)
MAX_PRS_PER_REPO = 300       # the PR list has no server-side pagination
MAX_COMMENTS_PER_PR = 100    # comment texts folded into the PR card
MAX_COMMENT_CHARS = 2000     # per-comment cut inside the card text
MAX_DOC_CHARS = 40000        # state.json protection: same limit as gitlab/kiwi/web

# the work item query: everything except the soft-deleted "Removed" state
WIQL_QUERY = "SELECT [System.Id] FROM WorkItems WHERE [System.State] <> 'Removed'"

_SCRIPT_STYLE_RE = re.compile(r"<(script|style)\b.*?</\1\s*>", re.IGNORECASE | re.DOTALL)
_TAG_RE = re.compile(r"<[^>]+>")


class AzureDevOpsAuthError(RuntimeError):
    """401/403: wrong or insufficient AZURE_DEVOPS_TOKEN — retrying is
    pointless, the source is down."""


class AzureDevOpsNotFound(RuntimeError):
    """404/410: the project or repository is gone — a deterministic skip."""


def _html_to_text(value) -> str:
    """HTML (work item descriptions) to plain text: script/style blocks and
    tags removed, entities unescaped, whitespace collapsed."""
    if not isinstance(value, str) or not value:
        return ""
    text = _SCRIPT_STYLE_RE.sub(" ", value)
    text = _TAG_RE.sub(" ", text)
    text = html.unescape(text)
    return " ".join(text.split())


def _ref_name(ref) -> str:
    """A git ref without the refs/heads/ prefix (for the card text)."""
    return str(ref or "").removeprefix("refs/heads/")


class AzureDevOpsSource(Source):
    name = "azure-devops"
    kind = "issue"   # class default; PR docs carry their own kind

    def __init__(self, base_url: str, token: str, org: str, projects: list[str]):
        self.base = base_url.rstrip("/")
        self.host = urllib.parse.urlparse(self.base).netloc
        self.slug = self.host
        self.token = token  # memory only; never enters logs/exceptions
        self.org = org
        self.projects = projects
        self._docs: list[Doc] = []
        self._errors: list[str] = []

    # ------------------------------------------------------------- HTTP

    def _api_path(self, project: str, *rest: str) -> str:
        """REST path scoped to one project; every segment percent-encoded
        (org/project names may contain spaces; ids are equally valid)."""
        segments = [urllib.parse.quote(self.org, safe=""),
                    urllib.parse.quote(project, safe=""), *rest]
        return "/" + "/".join(segments)

    def _request(self, method: str, path: str, params: dict | None = None,
                 payload: dict | None = None) -> tuple[str, dict]:
        """<method> <base><path>; returns (body text, lowercase response headers).

        Error — RuntimeError only with the code/reason (the server body may
        echo the request — we never print it). 401/403 — AzureDevOpsAuthError
        with a clear message about the PAT; 404/410 — AzureDevOpsNotFound.
        """
        url = f"{self.base}{path}"
        if params:
            url = f"{url}?{urllib.parse.urlencode(params)}"
        # canonical PAT form: Basic with an empty username, the PAT as password
        basic = base64.b64encode(f":{self.token}".encode()).decode()
        headers = {
            "Authorization": f"Basic {basic}",
            "Accept": "application/json",
            "User-Agent": USER_AGENT,
        }
        data = json.dumps(payload).encode() if payload is not None else None
        req = urllib.request.Request(url, data=data, headers=headers, method=method)
        try:
            with urllib.request.urlopen(req, timeout=REQUEST_TIMEOUT) as r:
                body = r.read().decode(errors="replace")
                resp_headers = {k.lower(): v for k, v in r.headers.items()}
        except urllib.error.HTTPError as e:
            if e.code in (401, 403):
                raise AzureDevOpsAuthError(
                    f"Azure DevOps {path}: HTTP {e.code} — access denied, "
                    f"check AZURE_DEVOPS_TOKEN"
                ) from None
            if e.code in (404, 410):
                raise AzureDevOpsNotFound(f"Azure DevOps {path}: HTTP {e.code}") from None
            raise RuntimeError(f"Azure DevOps {path}: HTTP {e.code}") from None
        except (urllib.error.URLError, TimeoutError, OSError) as e:
            reason = getattr(e, "reason", e)
            raise RuntimeError(f"Azure DevOps {path}: {reason}") from None
        return body, resp_headers

    def _get_json(self, path: str, params: dict | None = None):
        body, _ = self._request("GET", path, params)
        try:
            return json.loads(body) if body else {}
        except json.JSONDecodeError:
            raise RuntimeError(f"Azure DevOps {path}: response is not JSON (len={len(body)})") from None

    def _post_json(self, path: str, params: dict | None, payload: dict):
        body, _ = self._request("POST", path, params, payload)
        try:
            return json.loads(body) if body else {}
        except json.JSONDecodeError:
            raise RuntimeError(f"Azure DevOps {path}: response is not JSON (len={len(body)})") from None

    # ------------------------------------------------------- work items

    def _wiql_ids(self, project: str) -> list[int]:
        """WIQL query -> work item ids, capped by MAX_WORK_ITEMS."""
        data = self._post_json(
            self._api_path(project, "_apis", "wit", "wiql"),
            {"$top": MAX_WORK_ITEMS, "api-version": API_VERSION},
            {"query": WIQL_QUERY},
        )
        items = data.get("workItems") if isinstance(data, dict) else None
        if not isinstance(items, list):
            raise RuntimeError(f"Azure DevOps WIQL for {project}: unexpected response")
        ids: list[int] = []
        for item in items:
            if isinstance(item, dict):
                try:
                    ids.append(int(item.get("id")))
                except (TypeError, ValueError):
                    continue
        if len(ids) > MAX_WORK_ITEMS:
            print(f"[azure-devops:{self.slug}] {project}: work item cap "
                  f"{MAX_WORK_ITEMS} reached ({len(ids)} fetched)", flush=True)
            ids = ids[:MAX_WORK_ITEMS]
        return ids

    def _work_items(self, project: str, ids: list[int]) -> list[dict]:
        """Batch work-items endpoint in chunks of WIQL_BATCH ids."""
        items: list[dict] = []
        for start in range(0, len(ids), WIQL_BATCH):
            batch = ids[start:start + WIQL_BATCH]
            data = self._get_json(
                self._api_path(project, "_apis", "wit", "workitems"),
                {"ids": ",".join(str(i) for i in batch),
                 "$expand": "fields", "api-version": API_VERSION},
            )
            if not isinstance(data, list):
                raise RuntimeError(
                    f"Azure DevOps work items for {project}: unexpected response")
            items.extend(w for w in data if isinstance(w, dict))
        return items

    # ------------------------------------------------------ pull requests

    def _repositories(self, project: str) -> list[dict]:
        data = self._get_json(
            self._api_path(project, "_apis", "git", "repositories"),
            {"api-version": API_VERSION},
        )
        value = data.get("value") if isinstance(data, dict) else None
        if not isinstance(value, list):
            raise RuntimeError(
                f"Azure DevOps repositories for {project}: unexpected response")
        return [r for r in value if isinstance(r, dict) and r.get("id")]

    def _pull_requests(self, project: str, repo: dict) -> list[dict]:
        """PR list endpoint (no server-side pagination) — the client cap
        applies."""
        data = self._get_json(
            self._api_path(project, "_apis", "git", "repositories",
                           str(repo["id"]), "pullrequests"),
            {"api-version": API_VERSION},
        )
        value = data.get("value") if isinstance(data, dict) else None
        if not isinstance(value, list):
            raise RuntimeError(
                f"Azure DevOps pull requests for {project}/{repo.get('name')}: "
                f"unexpected response")
        prs = [p for p in value
               if isinstance(p, dict) and p.get("pullRequestId") is not None]
        if len(prs) > MAX_PRS_PER_REPO:
            print(f"[azure-devops:{self.slug}] {project}/{repo.get('name')}: "
                  f"PR cap {MAX_PRS_PER_REPO} reached ({len(prs)} fetched)",
                  flush=True)
            prs = prs[:MAX_PRS_PER_REPO]
        return prs

    def _pr_comments(self, project: str, repo: dict, pr_id: int) -> list[dict]:
        """Comment threads of one PR, flattened to {author, date, text} dicts.

        System comments (votes, reviewer updates, ...) and soft-deleted
        comments are dropped; the result is chronological and capped by
        MAX_COMMENTS_PER_PR.
        """
        data = self._get_json(
            self._api_path(project, "_apis", "git", "repositories",
                           str(repo["id"]), "pullRequests", str(pr_id), "threads"),
            {"api-version": API_VERSION},
        )
        threads = data.get("value") if isinstance(data, dict) else None
        if not isinstance(threads, list):
            raise RuntimeError(
                f"Azure DevOps threads for PR {pr_id}: unexpected response")
        comments: list[dict] = []
        for thread in threads:
            if not isinstance(thread, dict) or thread.get("isDeleted"):
                continue
            for c in thread.get("comments") or []:
                if not isinstance(c, dict) or c.get("isDeleted"):
                    continue
                if str(c.get("commentType") or "text") != "text":
                    continue
                content = str(c.get("content") or "").strip()
                if not content:
                    continue
                author = ((c.get("author") or {}).get("displayName")) or "unknown"
                comments.append({
                    "author": str(author),
                    "date": str(c.get("publishedDate") or ""),
                    "text": content[:MAX_COMMENT_CHARS],
                })
        comments.sort(key=lambda c: c["date"])
        if len(comments) > MAX_COMMENTS_PER_PR:
            comments = comments[-MAX_COMMENTS_PER_PR:]
        return comments

    # --------------------------------------------------------------- docs

    @staticmethod
    def _assigned_to(fields: dict) -> str:
        value = fields.get("System.AssignedTo")
        if isinstance(value, dict):
            value = value.get("displayName") or value.get("uniqueName") or ""
        return str(value or "")

    def _work_item_doc(self, project: str, item: dict) -> Doc | None:
        try:
            wi_id = int(item.get("id"))
        except (TypeError, ValueError):
            return None
        fields = item.get("fields")
        if not isinstance(fields, dict):
            fields = {}
        title = str(fields.get("System.Title") or "").strip() or f"#{wi_id}"
        state = str(fields.get("System.State") or "")
        wtype = str(fields.get("System.WorkItemType") or "")
        assigned = self._assigned_to(fields)
        changed = str(fields.get("System.ChangedDate") or "")
        meta_bits = [bit for bit in (
            f"Type: {wtype}" if wtype else "",
            f"State: {state}" if state else "",
            f"Assigned: {assigned}" if assigned else "",
            f"Changed: {changed}" if changed else "",
        ) if bit]
        parts = [f"#{wi_id} {title}".strip()]
        if meta_bits:
            parts += [" | ".join(meta_bits), ""]
        description = _html_to_text(fields.get("System.Description"))
        if description:
            parts += [description, ""]
        return Doc(
            id=f"{self.org}/{project}/workitems/{wi_id}",
            title=title,
            url=f"{self.base}/{self.org}/{project}/_workitems/edit/{wi_id}",
            text="\n".join(parts).strip()[:MAX_DOC_CHARS],
            space=project,
            kind="issue",
            meta={"work_item_type": wtype, "state": state,
                  "assigned_to": assigned, "changed_date": changed},
            updated_ts=to_unix_ts(changed),
        )

    def _pr_doc(self, project: str, repo: dict, pr: dict,
                comments: list[dict]) -> Doc | None:
        try:
            pr_id = int(pr.get("pullRequestId"))
        except (TypeError, ValueError):
            return None
        repo_name = str(repo.get("name") or "")
        title = str(pr.get("title") or "").strip()
        status = str(pr.get("status") or "") or "unknown"
        author = ((pr.get("createdBy") or {}).get("displayName")) or "unknown"
        source = _ref_name(pr.get("sourceRefName"))
        target = _ref_name(pr.get("targetRefName"))
        created = str(pr.get("creationDate") or "")
        meta_line = f"Status: {status} | Author: {author}"
        if source or target:
            meta_line += f" | {source} -> {target}"
        if created:
            meta_line += f" | Created: {created}"
        parts = [f"#{pr_id} {title}".strip(), meta_line, ""]
        description = str(pr.get("description") or "").strip()
        if description:
            parts += [description, ""]
        if comments:
            parts.append(f"## Comments ({len(comments)})")
            parts.append("")
            for c in comments:
                parts += [f"--- {c['author']} @ {c['date']} ---", c["text"], ""]
        return Doc(
            id=f"{self.org}/{project}/pullrequests/{pr_id}@{repo_name}",
            title=f"#{pr_id} {title}".strip(),
            url=(f"{self.base}/{self.org}/{project}/_git/{repo_name}"
                 f"/pullrequest/{pr_id}"),
            text="\n".join(parts).strip()[:MAX_DOC_CHARS],
            space=project,
            kind="pull_request",
            meta={"repo": repo_name, "status": status, "author": author,
                  "source": source, "target": target, "created_at": created,
                  "comments": len(comments)},
            # the PR API carries creationDate; the list endpoint has no
            # update stamp, so the creation time is the honest label
            updated_ts=to_unix_ts(created),
        )

    # ------------------------------------------------------------- sync

    def sync(self) -> None:
        """Every project: work items (WIQL + batch fields) and pull requests
        (repositories + PR list + comment threads).

        Auth errors propagate (the cycle is skipped with a clear message); a
        missing project (404/410) is logged and skipped; transient failures
        are collected and block the prune at documents().
        """
        self._docs = []
        self._errors = []
        n_items = n_prs = 0
        for project in self.projects:
            try:
                ni, np_ = self._sync_project(project)
                n_items += ni
                n_prs += np_
            except AzureDevOpsAuthError:
                raise  # wrong credentials: the whole source is down
            except AzureDevOpsNotFound as e:
                print(f"[azure-devops:{self.slug}] {project}: {e} — skipping",
                      flush=True)
            except RuntimeError as e:
                self._errors.append(f"{project}: {e}")
                print(f"[azure-devops:{self.slug}] {project}: {e} — temporary error",
                      flush=True)
        print(f"[azure-devops:{self.slug}] projects: {len(self.projects)}, "
              f"work items: {n_items}, pull requests: {n_prs}, "
              f"errors: {len(self._errors)}", flush=True)

    def _sync_project(self, project: str) -> tuple[int, int]:
        ids = self._wiql_ids(project)
        n_items = 0
        for item in self._work_items(project, ids):
            doc = self._work_item_doc(project, item)
            if doc is not None:
                self._docs.append(doc)
                n_items += 1
        n_prs = 0
        for repo in self._repositories(project):
            try:
                n_prs += self._sync_repo_prs(project, repo)
            except AzureDevOpsAuthError:
                raise
            except AzureDevOpsNotFound as e:
                print(f"[azure-devops:{self.slug}] {project}/{repo.get('name')}: "
                      f"{e} — skipping", flush=True)
            except RuntimeError as e:
                self._errors.append(f"{project}/{repo.get('name')}: {e}")
                print(f"[azure-devops:{self.slug}] {project}/{repo.get('name')}: "
                      f"{e} — temporary error", flush=True)
        return n_items, n_prs

    def _sync_repo_prs(self, project: str, repo: dict) -> int:
        count = 0
        for pr in self._pull_requests(project, repo):
            try:
                pr_id = int(pr.get("pullRequestId"))
            except (TypeError, ValueError):
                continue
            try:
                comments = self._pr_comments(project, repo, pr_id)
            except AzureDevOpsAuthError:
                raise
            except AzureDevOpsNotFound:
                comments = []  # the thread is gone; the PR still stands
            except RuntimeError as e:
                comments = []
                self._errors.append(
                    f"{project}/{repo.get('name')}#{pr_id} comments: {e}")
                print(f"[azure-devops:{self.slug}] {project}/{repo.get('name')}"
                      f"#{pr_id}: comments: {e} — PR indexed without comments",
                      flush=True)
            doc = self._pr_doc(project, repo, pr, comments)
            if doc is not None:
                self._docs.append(doc)
                count += 1
        return count

    # ---------------------------------------------------------- documents

    def documents(self) -> Iterator[Doc]:
        yield from self._docs
        if self._errors:
            # transient failures block the cycle's prune (sync.py: the walk
            # is not complete), so a network blip does not remove already
            # indexed cards
            preview = "; ".join(self._errors[:10])
            raise RuntimeError(
                f"azure-devops: {len(self._errors)} failures: {preview}")


@register_source("azure-devops")
def create(env: dict) -> AzureDevOpsSource | None:
    """Gate: no AZURE_DEVOPS_TOKEN, AZURE_DEVOPS_ORG or AZURE_DEVOPS_PROJECTS
    — no source."""
    token = (env.get("AZURE_DEVOPS_TOKEN") or "").strip()
    org = (env.get("AZURE_DEVOPS_ORG") or "").strip()
    projects = [p.strip()
                for p in (env.get("AZURE_DEVOPS_PROJECTS") or "").split(",")
                if p.strip()]
    if not token or not org or not projects:
        return None
    url = (env.get("AZURE_DEVOPS_URL") or "").strip() or DEFAULT_URL
    return AzureDevOpsSource(url, token, org, projects)