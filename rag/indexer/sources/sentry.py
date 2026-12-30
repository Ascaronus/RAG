"""Sentry connector (Sentry REST API, organizations/{org}/issues, JSON).

env: SENTRY_TOKEN — an auth token (secret), required; without it the source
is not created. SENTRY_ORG — the organization slug, required. SENTRY_URL
(optional, default https://sentry.io) — the regional endpoints
(https://us.sentry.io / https://de.sentry.io) and self-hosted installs are
supported. SENTRY_PROJECTS (optional) — comma-separated project slugs/ids;
they become the repeating `project=` filter parameters. SENTRY_QUERY
(optional) — an issue search query; the default is an EMPTY query passed
explicitly (`query=`), which returns every issue regardless of status —
without the parameter the server applies its own default
(`is:unresolved`); the parameter is sent explicitly for determinism
(documented).

Authentication — `Authorization: Bearer <token>` (the canonical form,
verified against the Sentry docs).

Indexes the issues of the organization (optionally project-filtered,
optionally query-filtered): the issue id, title, culprit, level, project,
event count and the first/last seen timestamps; the url is the `permalink`
the API provides (always the canonical link — the "link to the source" is
done by the API itself). Comments are NOT indexed: the comments endpoint
is not part of the stable public API surface — an honest, documented
limitation (the same rationale as the work item comments of the
azure-devops connector). Pagination follows the RFC 5988 `Link` header
(`rel="next"` + its `results` flag), capped by MAX_PAGES. The
`X-Sentry-Rate-Limit-Reset` header is deliberately NOT honoured: transient
failures are collected and block the cycle's prune, and the next cycle
retries them (a fixed cycle-granular cadence — the same decision as the
batch-1 connectors). A missing organization (404) skips the source for this
cycle (deterministic). Incrementality — on the indexer side: sha256 of the
document text (state.json key `sentry:sentry`).

Caps (module constants): MAX_ISSUES=2000, PAGE_SIZE=100 (the API maximum),
MAX_PAGES=25, MAX_DOC_CHARS=40000.
"""
import json
import re
import urllib.error
import urllib.parse
import urllib.request
from typing import Iterator

from .base import USER_AGENT, Doc, Source, to_unix_ts
from .registry import register_source

DEFAULT_URL = "https://sentry.io"
REQUEST_TIMEOUT = 30
PAGE_SIZE = 100           # the API maximum per page
MAX_ISSUES = 2000         # insurance cap on the issues
MAX_PAGES = 25            # insurance cap on the paginated walk
MAX_DOC_CHARS = 40000     # state.json protection: same limit as gitlab/kiwi/web


class SentryAuthError(RuntimeError):
    """401/403: wrong or insufficient SENTRY_TOKEN — retrying is pointless,
    the source is down."""


class SentryNotFound(RuntimeError):
    """404: the organization does not exist — a deterministic skip of the
    source for this cycle."""


# An RFC 5988 Link segment: <url>; params. The params run until the next
# ",<" or the end — a regex instead of a naive split(",") because a URL may
# itself carry commas (the server echoes our `query=` parameter in the
# next link, e.g. query=level:error,count:[1,100]).
_LINK_SEGMENT_RE = re.compile(r"<([^>]*)>\s*;\s*([^<]+?)(?=\s*,\s*<|$)")


def _parse_link(link: str) -> tuple[str, bool]:
    """Parse an RFC 5988 Link header into (next_url, has_more_results).

    The real Sentry header carries two segments, each with its OWN rel and
    results parameters: `<prev>; rel="previous"; results="false", <next>;
    rel="next"; results="true"`. The flag that matters for the walk belongs
    to the rel="next" segment: a results="false" on the PREVIOUS segment is
    the normal first-page shape (no previous results exist) and says nothing
    about more pages — reading it as a stop signal would end the walk after
    the first page. We follow the rel="next" URL verbatim (absolute) and
    report has_more=False only when the NEXT segment carries results="false"
    (the documented stop condition); a missing flag on the next segment keeps
    the walk going (bounded by MAX_PAGES).
    """
    next_url = ""
    stop = False
    for url, param_str in _LINK_SEGMENT_RE.findall(link):
        params: dict[str, str] = {}
        for pair in param_str.split(";"):
            if "=" in pair:
                key, _, value = pair.partition("=")
                params[key.strip().lower()] = value.strip().strip('"')
        if params.get("rel") == "next" and url:
            next_url = url
            if params.get("results") == "false":
                stop = True
    return next_url, not stop


class SentrySource(Source):
    name = "sentry"
    kind = "issue"
    slug = "sentry"   # fixed: one organization per source instance

    def __init__(self, base_url: str, token: str, org: str,
                 projects: list[str], query: str):
        self.base = base_url.rstrip("/")
        self.token = token  # memory only; never enters logs/exceptions
        self.org = org
        self.projects = projects
        self.query = query
        self._docs: list[Doc] = []
        self._errors: list[str] = []

    # ---------------------------------------------------------------- HTTP

    def _request(self, url: str) -> tuple[str, dict]:
        """GET url; returns (body text, lowercase response headers).

        Error — RuntimeError only with the code/reason (the server body may
        echo the request — we never print it). 401/403 — SentryAuthError;
        404 — SentryNotFound.
        """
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
                resp_headers = {k.lower(): v for k, v in r.headers.items()}
        except urllib.error.HTTPError as e:
            if e.code in (401, 403):
                raise SentryAuthError(
                    f"Sentry {url}: HTTP {e.code} — access denied, "
                    f"check SENTRY_TOKEN"
                ) from None
            if e.code == 404:
                raise SentryNotFound(f"Sentry {url}: HTTP {e.code}") from None
            raise RuntimeError(f"Sentry {url}: HTTP {e.code}") from None
        except (urllib.error.URLError, TimeoutError, OSError) as e:
            reason = getattr(e, "reason", e)
            raise RuntimeError(f"Sentry {url}: {reason}") from None
        return body, resp_headers

    # ------------------------------------------------------------- issues

    def _params(self, cursor: str) -> dict:
        params: dict = {
            # the query is sent explicitly even when empty: without it the
            # server applies its own default (is:unresolved)
            "query": self.query,
            "sort": "date",   # by last seen
            "limit": PAGE_SIZE,
        }
        if self.projects:
            # a list value + doseq: the repeating project= parameters
            params["project"] = self.projects
        if cursor:
            params["cursor"] = cursor
        return params

    def _issues_url(self, cursor: str = "") -> str:
        return (f"{self.base}/api/0/organizations/"
                f"{urllib.parse.quote(self.org, safe='')}/issues/"
                f"?{urllib.parse.urlencode(self._params(cursor), doseq=True)}")

    def _walk(self) -> None:
        """The paginated issues walk: the Link header drives the cursors,
        the next URL is followed verbatim."""
        url = self._issues_url()
        for _page in range(MAX_PAGES):
            body, headers = self._request(url)
            try:
                issues = json.loads(body) if body else []
            except json.JSONDecodeError:
                raise RuntimeError(
                    f"Sentry issues: response is not JSON (len={len(body)})") from None
            if not isinstance(issues, list):
                raise RuntimeError("Sentry issues: unexpected response")
            for issue in issues:
                if not isinstance(issue, dict):
                    continue
                doc = self._doc(issue)
                if doc is not None:
                    self._docs.append(doc)
            if len(self._docs) >= MAX_ISSUES:
                print(f"[sentry:{self.slug}] issue cap {MAX_ISSUES} reached "
                      f"({len(self._docs)} fetched)", flush=True)
                self._docs = self._docs[:MAX_ISSUES]
                break
            next_url, has_more = _parse_link(headers.get("link", ""))
            if not has_more or not next_url:
                break
            url = next_url   # follow verbatim (absolute)
        else:
            # the walk ran to its last page: the page cap was hit
            print(f"[sentry:{self.slug}] page cap {MAX_PAGES} reached "
                  f"({len(self._docs)} issues fetched)", flush=True)

    # ------------------------------------------------------------ documents

    def _doc(self, issue: dict) -> Doc | None:
        issue_id = issue.get("id")
        if not isinstance(issue_id, int):
            return None
        title = str(issue.get("title") or "").strip() or f"SEN-{issue_id}"
        short_id = str(issue.get("shortId") or "").strip()
        culprit = str(issue.get("culprit") or "").strip()
        level = str(issue.get("level") or "").strip()
        count = issue.get("count")
        first_seen = str(issue.get("firstSeen") or "")
        last_seen = str(issue.get("lastSeen") or "")
        project = issue.get("project")
        project = project if isinstance(project, dict) else {}
        project_name = str(project.get("name") or "").strip()
        project_slug = str(project.get("slug") or "").strip()
        space = project_name or project_slug or self.org
        header = f"SEN-{issue_id} — {title}"
        if short_id:
            header += f" ({short_id})"
        parts = [header]
        meta_bits = [bit for bit in (
            f"Culprit: {culprit}" if culprit else "",
            f"Level: {level}" if level else "",
            f"Project: {project_name or project_slug}"
            if (project_name or project_slug) else "",
            f"Events: {count}" if isinstance(count, int) else "",
            f"First seen: {first_seen}" if first_seen else "",
            f"Last seen: {last_seen}" if last_seen else "",
        ) if bit]
        if meta_bits:
            parts += [" | ".join(meta_bits), ""]
        return Doc(
            id=f"SEN-{issue_id}",
            title=title,
            url=str(issue.get("permalink") or "").strip(),
            text="\n".join(parts).strip()[:MAX_DOC_CHARS],
            space=space,
            kind="issue",
            meta={"shortId": short_id, "level": level,
                  "project": project_slug, "count": count,
                  "firstSeen": first_seen, "lastSeen": last_seen},
            # last activity, not first: the issue's update time
            updated_ts=to_unix_ts(last_seen),
        )

    # --------------------------------------------------------------- sync

    def sync(self) -> None:
        """The paginated issues walk (Link header cursors).

        Auth errors propagate (the cycle is skipped with a clear message); a
        missing organization (404) is logged and the source is skipped for
        this cycle; transient failures are collected and block the prune at
        documents().
        """
        self._docs = []
        self._errors = []
        try:
            self._walk()
        except SentryAuthError:
            raise
        except SentryNotFound as e:
            print(f"[sentry:{self.slug}] {e} — organization missing, "
                  f"skipping the source for this cycle", flush=True)
        except RuntimeError as e:
            self._errors.append(f"issues walk: {e}")
            print(f"[sentry:{self.slug}] {e} — temporary error", flush=True)
        print(f"[sentry:{self.slug}] issues fetched: {len(self._docs)}, "
              f"errors: {len(self._errors)}", flush=True)

    def documents(self) -> Iterator[Doc]:
        yield from self._docs
        if self._errors:
            # transient failures block the cycle's prune (sync.py: the walk
            # is not complete), so a network blip does not remove already
            # indexed issues
            preview = "; ".join(self._errors[:10])
            raise RuntimeError(
                f"sentry: {len(self._errors)} issue failures: {preview}")


@register_source("sentry")
def create(env: dict) -> SentrySource | None:
    """Gate: no SENTRY_TOKEN or no SENTRY_ORG — no source. SENTRY_PROJECTS
    and SENTRY_QUERY are optional."""
    token = (env.get("SENTRY_TOKEN") or "").strip()
    org = (env.get("SENTRY_ORG") or "").strip()
    if not token or not org:
        return None
    projects: list[str] = []
    for entry in (env.get("SENTRY_PROJECTS") or "").split(","):
        entry = entry.strip()
        if entry and entry not in projects:
            projects.append(entry)
    query = (env.get("SENTRY_QUERY") or "").strip()
    url = (env.get("SENTRY_URL") or "").strip() or DEFAULT_URL
    return SentrySource(url, token, org, projects, query)