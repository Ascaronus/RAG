"""Linear connector (Linear GraphQL API, api.linear.app).

env: LINEAR_API_KEY — a personal API key (secret), required; without it the
source is not created. LINEAR_TEAMS (optional) — comma-separated team keys;
they go into the GraphQL filter variable, empty = the whole workspace.
LINEAR_URL — the GraphQL endpoint (default https://api.linear.app/graphql).

Indexes the issues of the (optionally team-filtered) workspace: identifier,
title, description, state name, priority, url and the newest comments of
each issue. One POST per page: {"query": ..., "variables": ...} with cursor
pagination (first=PAGE_SIZE, after=$cursor), capped by MAX_ISSUES. The
personal API key is sent as the WHOLE Authorization header value — without
a Bearer prefix (the canonical form for personal keys; Bearer belongs to
OAuth tokens, which this connector does not use). GraphQL errors arrive in
the body's `errors` array at HTTP 200: UNAUTHORIZED maps to a clear auth
message, everything else is transient. HTTP 401/403 — the same clear auth
message. Incrementality — on the indexer side: sha256 of the issue text
(state.json key `linear:linear`).

Caps (module constants): MAX_ISSUES=2000, PAGE_SIZE=50, MAX_COMMENTS=20,
MAX_DOC_CHARS=40000.
"""
import json
import urllib.error
import urllib.request
from typing import Iterator

from .base import USER_AGENT, Doc, Source, to_unix_ts
from .registry import register_source

DEFAULT_URL = "https://api.linear.app/graphql"
REQUEST_TIMEOUT = 30
MAX_ISSUES = 2000          # insurance against infinite pagination
PAGE_SIZE = 50             # issues per GraphQL page (first: N)
MAX_COMMENTS = 20          # comments folded into the issue text
MAX_DOC_CHARS = 40000      # state.json protection: same limit as gitlab/kiwi/web

# Linear priority values -> readable labels (0 = not set)
PRIORITY_LABELS = {0: "none", 1: "urgent", 2: "high", 3: "medium", 4: "low"}


class LinearAuthError(RuntimeError):
    """401/403 or GraphQL UNAUTHORIZED: wrong LINEAR_API_KEY — retrying is
    pointless, the source is down."""


def _issues_query(teams: list[str]) -> str:
    """The issues query: cursor pagination + the optional team filter.

    The team filter goes into the request when LINEAR_TEAMS is set; without
    it the whole workspace is walked.
    """
    filter_arg = ", filter: {team: {key: {in: $teamKeys}}}" if teams else ""
    return (
        "query Issues($after: String, $teamKeys: [String!]) {\n"
        f"  issues(first: {PAGE_SIZE}, after: $after{filter_arg}) {{\n"
        "    nodes {\n"
        "      id\n"
        "      identifier\n"
        "      title\n"
        "      description\n"
        "      url\n"
        "      priority\n"
        "      updatedAt\n"
        "      state { name }\n"
        "      team { key }\n"
        f"      comments(first: {MAX_COMMENTS}) {{\n"
        "        nodes { body createdAt user { name } }\n"
        "      }\n"
        "    }\n"
        "    pageInfo { hasNextPage endCursor }\n"
        "  }\n"
        "}\n"
    )


class LinearSource(Source):
    name = "linear"
    kind = "issue"
    slug = "linear"   # fixed: the whole workspace is one source

    def __init__(self, url: str, api_key: str, teams: list[str]):
        self.url = url
        self.api_key = api_key  # memory only; never enters logs/exceptions
        self.teams = teams
        self._issues: list[dict] = []
        self._errors: list[str] = []

    # ------------------------------------------------------------- HTTP

    def _request(self, query: str, variables: dict) -> dict:
        """POST the GraphQL endpoint; returns the body's issues connection.

        Error — RuntimeError only with the code/reason (the server body may
        echo the request — we never print it). 401/403 — LinearAuthError;
        GraphQL `errors` at HTTP 200: UNAUTHORIZED — LinearAuthError,
        anything else — transient RuntimeError.
        """
        payload = json.dumps({"query": query, "variables": variables}).encode()
        req = urllib.request.Request(
            self.url,
            data=payload,
            headers={
                # the personal API key is the WHOLE header value (no Bearer):
                # Bearer belongs to OAuth tokens, not to personal keys
                "Authorization": self.api_key,
                "Content-Type": "application/json",
                "Accept": "application/json",
                "User-Agent": USER_AGENT,
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=REQUEST_TIMEOUT) as r:
                body = r.read().decode(errors="replace")
        except urllib.error.HTTPError as e:
            if e.code in (401, 403):
                raise LinearAuthError(
                    f"Linear GraphQL: HTTP {e.code} — access denied, "
                    f"check LINEAR_API_KEY"
                ) from None
            raise RuntimeError(f"Linear GraphQL: HTTP {e.code}") from None
        except (urllib.error.URLError, TimeoutError, OSError) as e:
            reason = getattr(e, "reason", e)
            raise RuntimeError(f"Linear GraphQL: {reason}") from None
        try:
            data = json.loads(body) if body else {}
        except json.JSONDecodeError:
            raise RuntimeError(f"Linear GraphQL: response is not JSON (len={len(body)})") from None
        if not isinstance(data, dict):
            raise RuntimeError("Linear GraphQL: unexpected response")
        errors = data.get("errors")
        if isinstance(errors, list) and errors:
            # GraphQL errors arrive at HTTP 200 — map the auth ones
            for err in errors:
                code = ""
                if isinstance(err, dict):
                    ext = err.get("extensions")
                    if isinstance(ext, dict):
                        code = str(ext.get("code") or "")
                if code.upper() == "UNAUTHORIZED":
                    raise LinearAuthError(
                        "Linear GraphQL: UNAUTHORIZED — access denied, "
                        "check LINEAR_API_KEY"
                    ) from None
            first = errors[0] if isinstance(errors[0], dict) else {}
            msg = str(first.get("message") or "")[:200]
            raise RuntimeError(f"Linear GraphQL: query failed: {msg}") from None
        result = data.get("data")
        if not isinstance(result, dict) or not isinstance(result.get("issues"), dict):
            raise RuntimeError("Linear GraphQL: response has no issues data")
        return result["issues"]

    # ------------------------------------------------------------- sync

    def sync(self) -> None:
        """Cursor-paginated issues walk (optional team filter).

        Auth errors propagate (the cycle is skipped with a clear message); a
        transient page failure is collected and blocks the prune at
        documents() — the partial walk result is kept.
        """
        self._issues = []
        self._errors = []
        query = _issues_query(self.teams)
        cursor = ""
        try:
            while True:
                connection = self._request(
                    query, {"after": cursor, "teamKeys": self.teams})
                nodes = connection.get("nodes")
                if not isinstance(nodes, list):
                    raise RuntimeError("Linear issues: unexpected response")
                self._issues.extend(i for i in nodes if isinstance(i, dict))
                if len(self._issues) >= MAX_ISSUES:
                    print(f"[linear:{self.slug}] issue cap {MAX_ISSUES} reached "
                          f"({len(self._issues)} fetched)", flush=True)
                    self._issues = self._issues[:MAX_ISSUES]
                    break
                page_info = connection.get("pageInfo")
                if not isinstance(page_info, dict) or not page_info.get("hasNextPage"):
                    break
                cursor = str(page_info.get("endCursor") or "")
                if not cursor:
                    break
        except LinearAuthError:
            raise  # wrong credentials: the whole source is down
        except RuntimeError as e:
            self._errors.append(f"issues walk: {e}")
            print(f"[linear:{self.slug}] {e} — temporary error", flush=True)
        print(f"[linear:{self.slug}] issues fetched: {len(self._issues)}, "
              f"errors: {len(self._errors)}", flush=True)

    # ---------------------------------------------------------- documents

    def _doc(self, issue: dict) -> Doc | None:
        identifier = str(issue.get("identifier") or "").strip()
        uuid = str(issue.get("id") or "").strip()
        if not identifier and not uuid:
            return None
        title = str(issue.get("title") or "").strip() or identifier or uuid
        state = str((issue.get("state") or {}).get("name") or "")
        priority = issue.get("priority")
        priority_label = ""
        if isinstance(priority, int) and not isinstance(priority, bool):
            priority_label = PRIORITY_LABELS.get(priority, "")
        team = str((issue.get("team") or {}).get("key") or "")
        if not team and identifier:
            team = identifier.rsplit("-", 1)[0]  # fallback: the identifier prefix
        updated = str(issue.get("updatedAt") or "")
        url = str(issue.get("url") or "").strip()
        if not url:
            url = f"https://linear.app/issue/{identifier or uuid}"
        raw_comments = (issue.get("comments") or {}).get("nodes")
        comments: list[dict] = []
        for c in raw_comments if isinstance(raw_comments, list) else []:
            if not isinstance(c, dict):
                continue
            body = str(c.get("body") or "").strip()
            if not body:
                continue
            comments.append({
                "author": str(((c.get("user") or {}).get("name")) or "unknown"),
                "date": str(c.get("createdAt") or ""),
                "text": body,
            })
        parts = [f"{identifier or uuid} — {title}".strip()]
        meta_bits = [bit for bit in (
            f"State: {state}" if state else "",
            f"Priority: {priority_label}" if priority_label else "",
            f"Updated: {updated}" if updated else "",
        ) if bit]
        if meta_bits:
            parts += [" | ".join(meta_bits), ""]
        description = str(issue.get("description") or "").strip()
        if description:
            parts += [description, ""]
        if comments:
            parts.append(f"## Comments ({len(comments)})")
            parts.append("")
            for c in comments:
                parts += [f"--- {c['author']} @ {c['date']} ---", c["text"], ""]
        return Doc(
            id=identifier or uuid,
            title=title,
            url=url,
            text="\n".join(parts).strip()[:MAX_DOC_CHARS],
            space=team,
            kind="issue",
            meta={"state": state, "priority": priority, "team": team,
                  "comments": len(comments), "updated_at": updated},
            updated_ts=to_unix_ts(updated),
        )

    def documents(self) -> Iterator[Doc]:
        for issue in self._issues:
            doc = self._doc(issue)
            if doc is not None:
                yield doc
        if self._errors:
            # a transient page failure blocks the cycle's prune (sync.py: the
            # walk is not complete), so a network blip does not remove
            # already indexed issues
            preview = "; ".join(self._errors[:10])
            raise RuntimeError(
                f"linear: {len(self._errors)} issue failures: {preview}")


@register_source("linear")
def create(env: dict) -> LinearSource | None:
    """Gate: no LINEAR_API_KEY — no source. LINEAR_TEAMS is optional
    (empty = the whole workspace)."""
    api_key = (env.get("LINEAR_API_KEY") or "").strip()
    if not api_key:
        return None
    teams: list[str] = []
    for entry in (env.get("LINEAR_TEAMS") or "").split(","):
        entry = entry.strip()
        if entry and entry not in teams:
            teams.append(entry)
    url = (env.get("LINEAR_URL") or "").strip() or DEFAULT_URL
    return LinearSource(url, api_key, teams)