"""Jira connector (Jira Server/Data Center or Cloud, REST API v2, JSON).

env: JIRA_URL (base of the instance), JIRA_TOKEN — a Bearer token (PAT or API
token), ONLY from the environment; without a token the source is not created.
Scope: JIRA_JQL (a raw JQL query) or JIRA_PROJECTS (comma-separated project
keys — the source builds `project in (KEY1, KEY2)` itself). A source without
a scope is not created either: an unscoped search is never sent.

Issues come from POST /rest/api/2/search (startAt/maxResults pagination,
maxResults=50 per request). Fields: summary, description, comment (with
author — every comment is prefixed with its author), status, labels. A Cloud
description/comment may arrive as an Atlassian Document Format object — its
text nodes are flattened to plain text. Doc text = summary + status/labels +
description + comments; space = the project key; 401/403 produce a clear
message. Incrementality — on the indexer side: sha256 of the issue text
(state.json key `jira:<host>`).
"""
import json
import urllib.error
import urllib.parse
import urllib.request
from typing import Any, Iterator

from .base import USER_AGENT, Doc, Source, to_unix_ts
from .registry import register_source

REQUEST_TIMEOUT = 30
PAGE_SIZE = 50             # maxResults per search request
MAX_ISSUES = 2000          # insurance against infinite pagination
MAX_COMMENTS = 20          # recent comments kept in the issue text
MAX_DOC_CHARS = 40000      # state.json protection: same limit as kiwi/web

FIELDS = ("summary", "description", "comment", "status", "labels", "updated")


class JiraSource(Source):
    name = "jira"
    kind = "issue"

    def __init__(self, base_url: str, token: str, jql: str):
        self.base = base_url.rstrip("/")
        self.host = urllib.parse.urlparse(self.base).netloc
        self.slug = self.host
        self.token = token  # memory only; never enters logs/exceptions
        self.jql = jql
        self._issues: list[dict] = []

    # ------------------------------------------------------------- HTTP

    def _search(self, payload: dict) -> dict:
        """POST /rest/api/2/search. Error — RuntimeError with the code only
        (the server body may echo the query — we never print it); on 400 the
        errorMessages are extracted (an invalid JQL must be diagnosable)."""
        req = urllib.request.Request(
            f"{self.base}/rest/api/2/search",
            data=json.dumps(payload).encode(),
            headers={
                "Authorization": f"Bearer {self.token}",
                "Content-Type": "application/json",
                "Accept": "application/json",
                "User-Agent": USER_AGENT,
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=REQUEST_TIMEOUT) as r:
                raw = r.read().decode(errors="replace")
        except urllib.error.HTTPError as e:
            if e.code in (401, 403):
                raise RuntimeError(
                    f"Jira /rest/api/2/search: HTTP {e.code} — access denied, "
                    f"check JIRA_TOKEN"
                ) from None
            if e.code == 400:
                try:
                    err = json.loads(e.read().decode(errors="replace"))
                    msgs = err.get("errorMessages") or []
                    if msgs:
                        raise RuntimeError(f"Jira /rest/api/2/search: HTTP 400: {'; '.join(msgs)[:300]}") from None
                except (json.JSONDecodeError, OSError, AttributeError):
                    pass
            raise RuntimeError(f"Jira /rest/api/2/search: HTTP {e.code}") from None
        except (urllib.error.URLError, TimeoutError, OSError) as e:
            reason = getattr(e, "reason", e)
            raise RuntimeError(f"Jira /rest/api/2/search: {reason}") from None
        try:
            return json.loads(raw) if raw else {}
        except json.JSONDecodeError:
            raise RuntimeError(f"Jira /rest/api/2/search: response is not JSON (len={len(raw)})") from None

    # ------------------------------------------------------------- sync

    def sync(self) -> None:
        """Issue search with startAt/maxResults pagination."""
        issues: list[dict] = []
        start_at = 0
        while start_at < MAX_ISSUES:
            data = self._search({
                "jql": self.jql,
                "fields": list(FIELDS),
                "startAt": start_at,
                "maxResults": PAGE_SIZE,
            })
            page = [i for i in (data.get("issues") or []) if isinstance(i, dict)]
            issues.extend(page)
            total = data.get("total")
            start_at += len(page)
            if not page or len(page) < PAGE_SIZE:
                break
            if isinstance(total, (int, float)) and start_at >= total:
                break
        self._issues = issues
        print(f"[jira:{self.slug}] issues fetched: {len(self._issues)}", flush=True)

    # ---------------------------------------------------------- documents

    def documents(self) -> Iterator[Doc]:
        for issue in self._issues:
            doc = self._doc(issue)
            if doc is not None:
                yield doc

    def _doc(self, issue: dict) -> Doc | None:
        key = str(issue.get("key") or "")
        if not key:
            return None
        fields = issue.get("fields") or {}
        summary = str(fields.get("summary") or "").strip() or key
        status = ((fields.get("status") or {}).get("name")) or ""
        labels = [str(x) for x in (fields.get("labels") or []) if x]
        project = ((fields.get("project") or {}).get("key")) or key.rsplit("-", 1)[0]

        parts = [
            f"{key} — {summary}",
            f"Status: {status or '—'} | Labels: {', '.join(labels) if labels else '—'}",
        ]
        description = _plain(fields.get("description"))
        if description:
            parts.append("Description:\n" + description)

        comment = fields.get("comment")
        comments = comment.get("comments") if isinstance(comment, dict) else comment
        lines = []
        for c in comments or []:
            if not isinstance(c, dict):
                continue
            author = ((c.get("author") or {}).get("displayName")) \
                or ((c.get("author") or {}).get("name")) or "?"
            body = _plain(c.get("body"))
            if body:
                lines.append(f"[{author}] {body}")
        if lines:
            parts.append(f"Comments (last {len(lines[-MAX_COMMENTS:])}):\n"
                         + "\n".join(lines[-MAX_COMMENTS:]))

        return Doc(
            id=key,
            title=summary,
            url=f"{self.base}/browse/{key}",
            text="\n\n".join(parts)[:MAX_DOC_CHARS],
            space=project,
            kind=self.kind,
            meta={
                "status": status,
                "labels": labels,
                "updated": str(fields.get("updated") or ""),
            },
            # Jira hands the stamp over as ISO 8601 with a "+0300"-style offset
            updated_ts=to_unix_ts(fields.get("updated")),
        )


def _plain(value: Any) -> str:
    """A field value to plain text: a string as-is, an Atlassian Document
    Format object — the concatenation of its text nodes; anything else — ''."""
    if isinstance(value, str):
        return " ".join(value.split())
    if isinstance(value, dict):
        pieces: list[str] = []
        _collect_adf(value, pieces)
        return " ".join(" ".join(p.split()) for p in pieces if p and p.strip())
    return ""


def _collect_adf(node: Any, out: list[str]) -> None:
    """Depth-first walk of an ADF document: collect text node values."""
    if isinstance(node, dict):
        if node.get("type") == "text" and isinstance(node.get("text"), str):
            out.append(node["text"])
        for child in node.get("content") or []:
            _collect_adf(child, out)
    elif isinstance(node, list):
        for child in node:
            _collect_adf(child, out)


@register_source("jira")
def create(env: dict) -> JiraSource | None:
    """Gate: no JIRA_URL/JIRA_TOKEN, or no scope (JQL nor projects) — no source."""
    url = (env.get("JIRA_URL") or "").strip()
    token = (env.get("JIRA_TOKEN") or "").strip()
    if not url or not token:
        return None
    jql = (env.get("JIRA_JQL") or "").strip()
    if not jql:
        projects = [p.strip() for p in (env.get("JIRA_PROJECTS") or "").split(",") if p.strip()]
        if not projects:
            return None
        jql = f"project in ({', '.join(projects)})"
    return JiraSource(url, token, jql)
