"""YouTrack connector (youtrack.example.com, REST API 2023.1+, JSON with `$` references).

env: YOUTRACK_URL (default https://youtrack.example.com), YOUTRACK_TOKEN —
a permanent token, ONLY from the environment; without a token the source is not created.
The scope: YOUTRACK_PROJECTS (comma-separated shortNames — several projects of one
instance are indexed as one source, e.g. `RAG,TB`), YOUTRACK_PROJECT (a single
shortName, e.g. `PROJ`) or YOUTRACK_QUERY (a raw search query that replaces the
project selection). A source without a scope (no projects, no query) is not created
either — the placeholder query is never sent, it fails with HTTP 400 invalid_query
on every cycle.
Authentication — the `Authorization: Bearer <token>` header
(on this build X-YouTrack-Access-Token does not work).

A single issue list is loaded (`GET /api/issues` with `fields`+`format=json`,
comments — immediately in the same fields), plus parsing customFields by values.
Incrementality — on the indexer side: state.json key
`youtrack:<host>`, sha256 of the issue text.
"""
import json
import re
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from typing import Iterator

from .base import USER_AGENT, Doc, Source, to_unix_ts
from .registry import register_source

DEFAULT_URL = "https://youtrack.example.com"
REQUEST_TIMEOUT = 30
PAGE_SIZE = 50          # max per REST v1 request
MAX_ISSUES = 2000       # insurance against infinite pagination
MAX_COMMENTS = 10       # recent comments in the issue text

# We expand exactly what is needed for payload/meta; YouTrack does not return more.
# The `updated`/`created`/`numberInProject` fields are official REST v1 names; on this
# build `updatedAt`/`createdAt`/`number`/`readableNumber` are not expanded in fields.
FIELDS = (
    "id,numberInProject,summary,description,updated,created,"
    "project(name,shortName),projectCustomFields(value(name)),"
    "tags(name),state(name),"
    "comments(text,createdAt,updatedAt,author(login)),"
    "customFields(name,value(name,localization,presentation),$type)"
)

HTML_TAG_RE = re.compile(r"<[^>]+>")
WS_RE = re.compile(r"[ \t\u00a0]+")

# A YouTrack shortName: letters, digits, '-' and '_' (no spaces or punctuation —
# the name goes straight into a `project:<name>` query string).
_SCOPE_NAME_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}\Z")


def parse_youtrack_scope(env: dict) -> tuple[list[str], str]:
    """The youtrack scope from env: (projects, raw_query).

    Precedence: YOUTRACK_QUERY (a raw search query, replaces the project
    selection) > YOUTRACK_PROJECTS (comma-separated shortNames — several
    projects of one instance indexed as one source) > YOUTRACK_PROJECT (a
    single shortName, kept for compatibility). Entries that are not valid
    shortNames are dropped with a warning; the caller gates on an empty
    result (no scope — no source, a placeholder query is never sent).
    Shared with the youtrack-att connector: the same scope selects both.
    """
    query = (env.get("YOUTRACK_QUERY") or "").strip()
    raw = ((env.get("YOUTRACK_PROJECTS") or "").strip()
           or (env.get("YOUTRACK_PROJECT") or "").strip())
    projects: list[str] = []
    for part in raw.split(","):
        name = part.strip()
        if not name:
            continue
        if not _SCOPE_NAME_RE.fullmatch(name):
            print(f"[youtrack] dropping invalid project name {name!r} "
                  f"(letters, digits, '-' and '_' only)", flush=True)
            continue
        if name not in projects:
            projects.append(name)
    return projects, query


def _iso(ts) -> str:
    """unix-ms to ISO8601 UTC for humans-readable lines and meta."""
    if not isinstance(ts, (int, float)):
        return ""
    return datetime.fromtimestamp(ts / 1000, tz=timezone.utc).strftime("%Y-%m-%d %H:%M UTC")


def _ts(issue: dict, camel: str, lower: str) -> int:
    """The issue's timestamp: on this build fields expands `updated`/`created`,
    while `updatedAt`/`createdAt` — only inside comments."""
    for key in (camel, lower):
        val = issue.get(key)
        if isinstance(val, (int, float)):
            return int(val)
    return 0


def _clean(text: str) -> str:
    """YouTrack description/comments arrive HTML-ish: we cut tags and \u00a0."""
    text = HTML_TAG_RE.sub(" ", text or "")
    text = text.replace("\u00a0", " ").replace("&nbsp;", " ")
    text = text.replace("&lt;", "<").replace("&gt;", ">").replace("&amp;", "&")
    lines = [WS_RE.sub(" ", ln).strip() for ln in text.splitlines()]
    return "\n".join(ln for ln in lines if ln)


def _values(field_val) -> list[str]:
    """A customField value -> a list of humans-readable strings.

    YouTrack's JSON returns either an object with `$type`, or a list, or a `$link`
    reference `{"$type": "$link", "$value": "<id>"}` — we do not expand it (therefore
    name/localization/presentation are requested in fields).
    """
    if field_val is None:
        return []
    vals = field_val if isinstance(field_val, list) else [field_val]
    out = []
    for v in vals:
        if isinstance(v, dict):
            if v.get("$type") == "$link":
                continue  # an unexpanded link — we do not expose the id in payload
            s = v.get("localization") or v.get("name") or v.get("presentation") or ""
        else:
            s = str(v)
        if s:
            out.append(s)
    return out


class YouTrackSource(Source):
    name = "youtrack"
    kind = "issue"
    # A tracker selection that comes back empty means a scope/token/API
    # anomaly, not "the project emptied": keep the indexed coverage (RAG-72).
    empty_cycle_protected = True

    def __init__(self, base_url: str, token: str, projects, query: str = ""):
        self.base = base_url.rstrip("/")
        self.host = urllib.parse.urlparse(self.base).netloc
        self.slug = self.host
        # Several projects of one instance are indexed as one source; a single
        # shortName is accepted too (compatibility). `project` stays as the
        # first shortName for the payload fallbacks.
        if isinstance(projects, str):
            projects = [projects]
        self.projects = [str(p).strip() for p in (projects or []) if str(p).strip()]
        self.project = self.projects[0] if self.projects else ""
        self.token = token  # memory only; never enters logs/exceptions
        # The raw query (YOUTRACK_QUERY) replaces the per-project selection;
        # without it every project is fetched as `project:<shortName>`. This
        # YouTrack build does not accept sorting in the query ("sort by ..."
        # gives an empty selection without an error), so we take the server's
        # default order; incrementality — by sha256 on the indexer.
        self.query = (query or "").strip()
        self._issues: list[dict] = []

    # ------------------------------------------------------------- HTTP

    def _get(self, path: str, params: dict) -> dict:
        url = f"{self.base}{path}?{urllib.parse.urlencode(params)}"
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
                raw = r.read().decode(errors="replace")
        except urllib.error.HTTPError as e:
            # YouTrack's body sometimes contains an echo of the request — we do not print it at all
            raise RuntimeError(f"YouTrack {path}: HTTP {e.code}") from None
        except (urllib.error.URLError, TimeoutError, OSError) as e:
            reason = getattr(e, "reason", e)
            raise RuntimeError(f"YouTrack {path}: {reason}") from None
        try:
            return json.loads(raw) if raw else {}
        except json.JSONDecodeError:
            raise RuntimeError(f"YouTrack {path}: response is not JSON (len={len(raw)})") from None

    # ------------------------------------------------------------- sync

    def _fetch_all(self, query: str) -> list[dict]:
        """One selection, paginated with $skip/$top, with the identical-page stop."""
        issues: list[dict] = []
        skip = 0
        prev_ids: set[str] | None = None
        while skip < MAX_ISSUES:
            # This build does not paginate by start/max — it ignores them and returns the
            # whole selection on every request (verified); real pagination is $skip/$top.
            page = self._get(
                "/api/issues",
                {"query": query, "fields": FIELDS, "format": "json",
                 "$skip": skip, "$top": PAGE_SIZE},
            )
            if not isinstance(page, list):
                # YouTrack responds with an object with a message when the request is invalid
                msg = page.get("error") or page.get("message") or str(page)[:200]
                raise RuntimeError(f"YouTrack /api/issues: {msg}")
            # Safety net (same as youtrack-att): if the server still repeats an identical
            # page it ignores $skip too — the selection is already complete, spinning
            # pagination further is pointless (previously 40 identical requests per cycle
            # for a 55-issue project).
            ids = {str(i.get("id")) for i in page if isinstance(i, dict)}
            if prev_ids is not None and ids == prev_ids and page:
                print(f"[youtrack:{self.slug}] server returned an identical page "
                      f"— pagination not supported by the build, stopping", flush=True)
                break
            prev_ids = ids
            issues.extend(page)
            if len(page) < PAGE_SIZE:
                break
            skip += PAGE_SIZE
        return issues

    def sync(self) -> None:
        """Fetch the selection: the raw query once, or every project in turn.

        The issues are merged and deduplicated by id. The log line carries the
        per-project breakdown: a narrowed or empty scope must be visible at a
        glance in the cycle log, not only missing from the index (RAG-72).
        """
        if self.query:
            issues = self._fetch_all(self.query)
            detail = f"query: {self.query}"
        else:
            issues = []
            seen_ids: set[str] = set()
            parts: list[str] = []
            for project in self.projects:
                fetched = self._fetch_all(f"project:{project}")
                fresh = 0
                for issue in fetched:
                    iid = str(issue.get("id"))
                    if iid not in seen_ids:
                        seen_ids.add(iid)
                        issues.append(issue)
                        fresh += 1
                parts.append(f"{project}={fresh}")
            detail = ("projects: " + ", ".join(parts)) if parts else "no scope"
        self._issues = issues
        print(f"[youtrack:{self.slug}] issues fetched: {len(self._issues)} ({detail})",
              flush=True)

    # ---------------------------------------------------------- documents

    def documents(self) -> Iterator[Doc]:
        for issue in self._issues:
            number = issue.get("readableNumber") or ""
            if not number:  # on this build readableNumber is not expanded in fields
                project = issue.get("project") or {}
                short = project.get("shortName") or self.project
                num = issue.get("numberInProject") or issue.get("number") or "?"
                number = f"{short}-{num}"
            yield self._doc(number, issue)

    def _doc(self, number: str, issue: dict) -> Doc:
        project = issue.get("project") or {}
        space = project.get("shortName") or self.project
        summary = _clean(issue.get("summary", "")) or number

        cf = {}
        for c in issue.get("customFields") or []:
            if isinstance(c, dict) and c.get("name"):
                cf[c["name"]] = _values(c.get("value"))

        # State in this YouTrack build lives in customFields ("State"), the `state`
        # field is not expanded in fields — we take both.
        state_name = ((issue.get("state") or {}).get("name")) or (cf.get("State") or [""])[0]
        tags = [t.get("name", "") for t in issue.get("tags") or [] if isinstance(t, dict)]
        tags = [t for t in tags if t]

        comments = [c for c in issue.get("comments") or [] if isinstance(c, dict)]
        comments.sort(key=lambda c: c.get("updatedAt") or c.get("createdAt") or 0)
        comments = comments[-MAX_COMMENTS:]

        parts = [
            f"{number} — {summary}",
            (
                f"Status: {state_name or '—'} | Priority: {', '.join(cf.get('Priority', [])) or '—'}"
                f" | Severity: {', '.join(cf.get('Severity', [])) or '—'}"
            ),
            f"Tags: {', '.join(tags) if tags else '—'}",
            f"Created: {_iso(_ts(issue, 'createdAt', 'created')) or '—'}"
            f" | Updated: {_iso(_ts(issue, 'updatedAt', 'updated')) or '—'}",
        ]
        description = _clean(issue.get("description", ""))
        if description:
            parts.append("Description:\n" + description)
        if comments:
            lines = []
            for c in comments:
                author = ((c.get("author") or {}).get("login")) or "?"
                when = _iso(c.get("updatedAt") or c.get("createdAt"))
                text = _clean(c.get("text", ""))
                if text:
                    lines.append(f"[{when} {author}] {text}")
            if lines:
                parts.append(f"Comments (last {len(lines)}):\n" + "\n".join(lines))
        text = "\n\n".join(parts)

        meta = {
            "status": state_name,
            "priority": cf.get("Priority", []),
            "severity": cf.get("Severity", []),
            "tags": tags,
            "updated": _ts(issue, "updatedAt", "updated"),
            "created": _ts(issue, "createdAt", "created"),
            "custom": {k: v for k, v in cf.items() if v},
        }
        return Doc(
            id=number,
            title=summary,
            url=f"{self.base}/{number}",
            text=text,
            space=space,
            kind=self.kind,
            meta=meta,
            # the issue's update time: YouTrack hands it over as unix millis
            updated_ts=to_unix_ts(meta["updated"]),
        )


@register_source("youtrack")
def create(env: dict) -> YouTrackSource | None:
    """Gate: no YOUTRACK_TOKEN, or no scope to select by — no source."""
    token = (env.get("YOUTRACK_TOKEN") or "").strip()
    if not token:
        return None
    projects, query = parse_youtrack_scope(env)
    if not projects and not query:
        # without a scope the factory used to fall back to a placeholder project
        # and send the literal `project:SHORTNAME` query: HTTP 400 invalid_query
        # on every cycle; an unscoped source is simply not created instead
        return None
    url = (env.get("YOUTRACK_URL") or "").strip() or DEFAULT_URL
    return YouTrackSource(url, token, projects, query)