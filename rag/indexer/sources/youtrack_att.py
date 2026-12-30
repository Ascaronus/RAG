"""YouTrack attachments connector: issue files -> text -> Doc (source "youtrack-att").

Downloads PDF/Office documents (specs, specifications, contracts,
test spreadsheets) from issue attachments and hands them to the indexer as text. Other types (PNG screenshots, etc.)
are skipped: OCR of scans and images — out of scope for this task.

- Gate: RAG_YT_ATTACHMENTS (1/on/true/yes) + YOUTRACK_TOKEN + a scope
  (YOUTRACK_PROJECTS, YOUTRACK_PROJECT or YOUTRACK_QUERY) — without them the
  source is not created (like youtrack/kiwi/web). YOUTRACK_URL and the scope
  variables — the same as the youtrack connector (same API, same selection).
- Extraction — the `extractors` layer (pypdf/python-docx/openpyxl/python-pptx,
  a separate image layer): a PDF without a text layer (scan) — a deterministic
  skip with a log; a corrupt file — skip with a log; a missing library
  degrades softly (skip + summary log, lazy import inside the extractor).
- Attachment URLs are signed and do not live long: they are downloaded immediately in the cycle and NOT
  saved into payload and logs (logs contain only the issue number and file name).
- Incrementality — on the indexer side: sha256 of the extracted text
  (state.json key `youtrack-att:<host>`). Temporary failures (network, 5xx during
  download) raise an exception at the end of documents() — the cycle's prune
  is blocked, a transient error does not remove already indexed attachments;
  404/410 — the attachment is intentionally not returned, its points are removed.
- The sweep in app.py filters by source too: the source's slug = host and matches the
  youtrack connector, without a source filter one sweep would remove the other's points.
- Secrets are scrubbed by the indexer (scrub_secrets in app.py) before chunking.

env: RAG_YT_ATTACHMENTS (empty — source disabled), YOUTRACK_URL,
YOUTRACK_TOKEN, YOUTRACK_PROJECTS, YOUTRACK_PROJECT, YOUTRACK_QUERY.
"""
import json
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from typing import Iterator

from rag.indexer.extractors import (
    MIN_CHARS,
    SUPPORTED_EXTS,
    ExtractorError,
    ExtractorUnavailable,
    NoTextLayer,
    available_exts,
    extract,
)

from .base import USER_AGENT, Doc, Source
from .registry import register_source
from .youtrack import DEFAULT_URL, parse_youtrack_scope

REQUEST_TIMEOUT = 30         # API issue selection
DOWNLOAD_TIMEOUT = 60        # file download
MAX_DOC_CHARS = 40000        # state.json protection: same limit as kiwi/web
MAX_ATT_BYTES = 8 * 1024 * 1024  # sane attachment limit (like the web connector)
ATTEMPTS = 3
RETRY_BACKOFF_SECONDS = (1.0, 3.0)   # same as kiwi/web
RETRYABLE_STATUS = (502, 503, 504)   # dropped gateway
GONE_STATUS = (404, 410)             # attachment removed — its points will be removed by the indexer
PAGE_SIZE = 50                # max per REST v1 request (like in youtrack.py)
MAX_ISSUES = 2000             # insurance against infinite pagination (like in youtrack.py)
ENABLE_VALUES = {"1", "on", "true", "yes"}

# We expand exactly what is needed: issue number, project, and attachments
# (id/name/mime/size/url — url is signed, does not live long, not put into payload).
FIELDS_ATT = (
    "id,numberInProject,project(name,shortName),"
    "attachments(id,name,mimeType,size,url)"
)


class _Gone(Exception):
    """Attachment removed (404/410) — deterministic skip."""


class _TooBig(Exception):
    """File larger than the limit — deterministic skip."""


class _Transient(Exception):
    """Temporary download failure (network/5xx after retries) — blocks prune."""


class YouTrackAttSource(Source):
    name = "youtrack-att"
    kind = "attachment"
    # same protection as the youtrack connector (RAG-72): an empty selection
    # means a scope/token/API anomaly, not "every attachment vanished"
    empty_cycle_protected = True

    def __init__(self, base_url: str, token: str, projects, query: str = ""):
        self.base = base_url.rstrip("/")
        self.host = urllib.parse.urlparse(self.base).netloc
        # slug = host, the same as the youtrack connector: app.py's sweep distinguishes
        # sources by the payload.source pair (the filter is added there too).
        self.slug = self.host
        # several projects of one instance, like the youtrack connector; a single
        # shortName is accepted too. `project` stays as the first shortName for
        # the number/space fallbacks.
        if isinstance(projects, str):
            projects = [projects]
        self.projects = [str(p).strip() for p in (projects or []) if str(p).strip()]
        self.project = self.projects[0] if self.projects else ""
        self.token = token  # memory only; never enters logs/exceptions/payload
        # the raw query (YOUTRACK_QUERY) replaces the per-project selection
        self.query = (query or "").strip()
        self._items: list[tuple[str, str, dict]] = []  # (number, space, attachment)
        self._docs: list[Doc] = []
        self._errors: list[str] = []

    # ------------------------------------------------------------- HTTP

    def _get(self, path: str, params: dict):
        """GET to the issues REST API; error — RuntimeError only with code/reason
        (YouTrack's body sometimes contains an echo of the request — we do not print it at all)."""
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
            raise RuntimeError(f"YouTrack {path}: HTTP {e.code}") from None
        except (urllib.error.URLError, TimeoutError, OSError) as e:
            reason = getattr(e, "reason", e)
            raise RuntimeError(f"YouTrack {path}: {reason}") from None
        try:
            return json.loads(raw) if raw else {}
        except json.JSONDecodeError:
            raise RuntimeError(f"YouTrack {path}: response is not JSON (len={len(raw)})") from None

    def _retry_log(self, item: str, attempt: int, reason) -> None:
        delay = RETRY_BACKOFF_SECONDS[min(attempt - 1, len(RETRY_BACKOFF_SECONDS) - 1)]
        print(f"[youtrack-att:{self.slug}] {item}: {reason} — retry {attempt + 1}/{ATTEMPTS} in {delay:.0f}s", flush=True)
        time.sleep(delay)

    def _download(self, item: str, url: str) -> bytes:
        """Download the attachment body. The URL is signed — it does not enter logs:
        we log only the `item` label (issue number/file name)."""
        attempt = 0
        while True:
            attempt += 1
            req = urllib.request.Request(url, headers={
                "Authorization": f"Bearer {self.token}",
                "User-Agent": USER_AGENT,
            })
            try:
                with urllib.request.urlopen(req, timeout=DOWNLOAD_TIMEOUT) as r:
                    body = r.read(MAX_ATT_BYTES + 1)
                if len(body) > MAX_ATT_BYTES:
                    raise _TooBig(f"larger than limit {MAX_ATT_BYTES // (1024 * 1024)} MiB")
                return body
            except _TooBig:
                raise
            except urllib.error.HTTPError as e:
                # we do not read the body: it may contain an echo of the params — only the code matters
                if e.code in GONE_STATUS:
                    raise _Gone(f"HTTP {e.code} — attachment removed") from None
                if e.code in RETRYABLE_STATUS and attempt < ATTEMPTS:
                    self._retry_log(item, attempt, f"HTTP {e.code}")
                    continue
                raise _Transient(f"HTTP {e.code}") from None
            except (urllib.error.URLError, TimeoutError, OSError) as e:
                if attempt < ATTEMPTS:
                    self._retry_log(item, attempt, getattr(e, "reason", e))
                    continue
                raise _Transient(f"network failure: {getattr(e, 'reason', e)}") from None

    # -------------------------------------------------------------- sync

    def _number(self, issue: dict) -> str:
        """Human-readable issue number: on this build readableNumber is not expanded
        in fields — we build it like in youtrack.py (<shortName>-<number>)."""
        number = issue.get("readableNumber") or ""
        if not number:
            project = issue.get("project") or {}
            short = project.get("shortName") or self.project
            num = issue.get("numberInProject") or issue.get("number") or "?"
            number = f"{short}-{num}"
        return number

    def _att_url(self, att: dict) -> str:
        url = str(att.get("url") or "").strip()
        if not url:
            return ""
        if url.startswith("/"):
            return self.base + url
        return url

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
                {"query": query, "fields": FIELDS_ATT, "format": "json",
                 "$skip": skip, "$top": PAGE_SIZE},
            )
            if not isinstance(page, list):
                msg = page.get("error") or page.get("message") or str(page)[:200]
                raise RuntimeError(f"YouTrack /api/issues: {msg}")
            # Safety net: if the server still repeats an identical page it ignores $skip
            # too — the selection is already complete, spinning pagination further is
            # pointless (previously 40 identical requests per cycle for a 55-issue project).
            ids = {str(i.get("id")) for i in page if isinstance(i, dict)}
            if prev_ids is not None and ids == prev_ids and page:
                print(f"[youtrack-att:{self.slug}] server returned an identical page "
                      f"— pagination not supported by the build, stopping", flush=True)
                break
            prev_ids = ids
            issues.extend(page)
            if len(page) < PAGE_SIZE:
                break
            skip += PAGE_SIZE
        return issues

    def sync(self) -> None:
        """Selecting issues with attachments, downloading and extraction — all in one call
        (like the web connector: documents() only returns prepared docs)."""
        self._items = []
        self._docs = []
        self._errors = []

        # the same scope as the youtrack connector (RAG-72): the raw query once,
        # or every project in turn; merged and deduplicated by issue id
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
        print(f"[youtrack-att:{self.slug}] issues fetched: {len(issues)} ({detail})",
              flush=True)

        seen: set[tuple[str, str]] = set()  # (number, attachment id) — pagination may overlap
        for issue in issues:
            if not isinstance(issue, dict):
                continue
            number = self._number(issue)
            project = issue.get("project") or {}
            space = project.get("shortName") or self.project
            for att in issue.get("attachments") or []:
                if not isinstance(att, dict) or not att.get("name"):
                    continue
                key = (number, str(att.get("id") or att.get("name")))
                if key in seen:
                    continue
                seen.add(key)
                self._items.append((number, space, att))
        with_att = len({n for n, _, _ in self._items})
        print(f"[youtrack-att:{self.slug}] issues with attachments: {with_att}, files: {len(self._items)}", flush=True)

        counts = {"ok": 0, "scan": 0, "empty": 0, "gone": 0, "big": 0,
                  "unreadable": 0, "unsupported": 0, "noextractor": 0, "error": 0}
        skipped_types: dict[str, int] = {}
        noextractor: dict[str, int] = {}
        avail = available_exts()

        for number, space, att in self._items:
            name = str(att.get("name") or "")
            item = f"{number}/{name}"
            ext = ("." + name.rsplit(".", 1)[-1].lower()) if "." in name else ""
            if ext not in SUPPORTED_EXTS:
                counts["unsupported"] += 1
                skipped_types[ext or "(no extension)"] = skipped_types.get(ext or "(no extension)", 0) + 1
                continue
            if ext not in avail:
                counts["noextractor"] += 1
                noextractor[ext] = noextractor.get(ext, 0) + 1
                continue
            size = att.get("size")
            if isinstance(size, (int, float)) and size > MAX_ATT_BYTES:
                counts["big"] += 1
                print(f"[youtrack-att:{self.slug}] {item}: larger than limit {MAX_ATT_BYTES // (1024 * 1024)} MiB — skipping", flush=True)
                continue

            url = self._att_url(att)
            if not url:
                counts["unreadable"] += 1
                print(f"[youtrack-att:{self.slug}] {item}: attachment has no url — skipping", flush=True)
                continue
            try:
                body = self._download(item, url)
            except _Gone as e:
                counts["gone"] += 1
                print(f"[youtrack-att:{self.slug}] {item}: {e}, points will be removed", flush=True)
                continue
            except _TooBig as e:
                counts["big"] += 1
                print(f"[youtrack-att:{self.slug}] {item}: {e} — skipping", flush=True)
                continue
            except _Transient as e:
                counts["error"] += 1
                self._errors.append(f"{item}: {e}")
                print(f"[youtrack-att:{self.slug}] {item}: {e} — temporary error", flush=True)
                continue

            try:
                text = extract(body, name).strip()
            except NoTextLayer as e:
                counts["scan"] += 1
                print(f"[youtrack-att:{self.slug}] {item}: {e} — skipping", flush=True)
                continue
            except ExtractorUnavailable as e:
                counts["noextractor"] += 1
                noextractor[ext] = noextractor.get(ext, 0) + 1
                print(f"[youtrack-att:{self.slug}] {item}: {e}", flush=True)
                continue
            except ExtractorError as e:
                counts["unreadable"] += 1
                print(f"[youtrack-att:{self.slug}] {item}: file unreadable ({e}) — skipping", flush=True)
                continue
            if len(text) < MIN_CHARS:
                counts["empty"] += 1
                print(f"[youtrack-att:{self.slug}] {item}: empty document — skipping", flush=True)
                continue

            parts = [f"{number} — {name}", text]
            self._docs.append(Doc(
                id=f"{number}/{att.get('id')}",
                title=name,
                url=f"{self.base}/{number}",
                text="\n\n".join(parts)[:MAX_DOC_CHARS],
                space=space,
                kind=self.kind,
                meta={
                    "issue": number,
                    "attachment_id": att.get("id"),
                    "name": name,
                    "mime": att.get("mimeType") or "",
                    "size": att.get("size"),
                    "extractor": ext.lstrip("."),
                    "chars": len(text),
                    "fetched": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                },
            ))
            counts["ok"] += 1

        summary = (
            f"[youtrack-att:{self.slug}] indexed {counts['ok']}, scans {counts['scan']}, "
            f"empty {counts['empty']}, removed {counts['gone']}, oversized {counts['big']}, "
            f"unreadable {counts['unreadable']}, other types {counts['unsupported']}, "
            f"no extractor {counts['noextractor']}, errors {counts['error']}"
        )
        print(summary, flush=True)
        if skipped_types:
            detail = ", ".join(f"{k}×{v}" for k, v in sorted(skipped_types.items()))
            print(f"[youtrack-att:{self.slug}] skipped types (OCR out of scope): {detail}", flush=True)
        if noextractor:
            detail = ", ".join(f"{k}×{v}" for k, v in sorted(noextractor.items()))
            print(f"[youtrack-att:{self.slug}] no extractor library: {detail} — soft degradation", flush=True)

    def documents(self) -> Iterator[Doc]:
        yield from self._docs
        if self._errors:
            # temporary failures block the cycle's prune (app.py: complete=False), so
            # a network failure or expired session does not remove already indexed attachments.
            # 404/410 are not counted as errors: their points are intentionally removed.
            preview = "; ".join(self._errors[:10])
            raise RuntimeError(
                f"transient attachment download failures: {len(self._errors)} ({preview})"
            )


@register_source("youtrack-att")
def create(env: dict) -> YouTrackAttSource | None:
    """Gate: RAG_YT_ATTACHMENTS not enabled, no YOUTRACK_TOKEN, or no scope — no source."""
    toggle = (env.get("RAG_YT_ATTACHMENTS") or "").strip().lower()
    if toggle not in ENABLE_VALUES:
        return None
    token = (env.get("YOUTRACK_TOKEN") or "").strip()
    if not token:
        return None
    projects, query = parse_youtrack_scope(env)
    if not projects and not query:
        # same scope gate as youtrack: without a selection the source would
        # fail with HTTP 400 invalid_query on every cycle
        return None
    url = (env.get("YOUTRACK_URL") or "").strip() or DEFAULT_URL
    return YouTrackAttSource(url, token, projects, query)