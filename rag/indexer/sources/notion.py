"""Notion connector (api.notion.com, REST API v1, JSON).

env: NOTION_TOKEN — a Notion integration token (secret; it never enters
logs/exceptions); a source without it is not created. NOTION_PAGES —
comma-separated Notion pages in any of these forms: a bare 32-hex id, a
UUID with dashes, or a full notion.so URL (https://www.notion.so/<workspace>/
<Slug>-<32hex> or https://www.notion.so/<32hex>); every entry is normalised
to the 32-hex page id, invalid ones are skipped with a warning, and a source
without at least one valid page is not created. NOTION_MAX_BLOCKS (optional,
default 300) — insurance cap on the blocks fetched per page per cycle.

Indexes one document per page: the page object (GET /v1/pages/{id}) provides
the title, url and last_edited_time, the body comes from a recursive walk of
GET /v1/blocks/{id}/children (page_size=100, start_cursor pagination) rendered
to markdown-ish text — headings, lists, to-dos, quotes, code fences, dividers;
child_page and toggle blocks are followed recursively (the cap bounds the
walk). Authentication — the `Authorization: Bearer <token>` header plus
`Notion-Version`; 401 produces a clear message instead of a stack trace.
Per-page failures do not stop the cycle: a missing page (404/410) is skipped,
HTTP 429 is retried after the Retry-After delay (capped at 30 s), transient
failures are collected and reported at the end of documents() so the indexer's
prune of the cycle is blocked. Incrementality — on the indexer side: sha256
of the document text (state.json key `notion:notion`).
"""
import json
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from typing import Iterator

from .base import USER_AGENT, Doc, Source, to_unix_ts
from .registry import register_source

NOTION_API = "https://api.notion.com"
NOTION_VERSION = "2022-06-28"
REQUEST_TIMEOUT = 30
PAGE_SIZE = 100                # page_size for the children endpoint
DEFAULT_MAX_BLOCKS = 300       # NOTION_MAX_BLOCKS fallback and invalid values
MAX_ATTEMPTS = 3               # total HTTP attempts per request on 429
RETRY_AFTER_CAP = 30           # seconds; a larger Retry-After is clamped
MIN_TEXT_CHARS = 200           # less text than this — an empty page (skipped)
MAX_DOC_CHARS = 40000          # state.json protection: same limit as gitlab/kiwi/web

# the 32-hex page id inside a notion.so URL segment or a bare/UUID entry
_HEX32_RE = re.compile(r"[0-9a-fA-F]{32}")


class NotionAuthError(RuntimeError):
    """401: wrong NOTION_TOKEN — retrying is pointless, the source is down."""


class NotionNotFound(RuntimeError):
    """404/410: the page is gone or not shared with the integration — a
    deterministic skip."""


def _normalize_page_id(entry: str) -> str:
    """One NOTION_PAGES entry -> 32-hex page id or "" when malformed.

    Accepts a bare 32-hex id, a dashed UUID and full notion.so URLs (any
    path); the id is the first 32-hex run found in the last path segment
    (URL segments carry a slug prefix, e.g. "My-Page-<32hex>").
    """
    entry = entry.strip()
    if "://" in entry:
        entry = urllib.parse.urlsplit(entry).path
    segments = [s for s in entry.split("/") if s]
    if not segments:
        return ""
    segment = segments[-1]
    match = _HEX32_RE.search(segment)
    if match:
        return match.group(0).lower()
    candidate = segment.replace("-", "").lower()
    if _HEX32_RE.fullmatch(candidate):
        return candidate
    return ""


def _max_blocks_from(env: dict) -> int:
    """NOTION_MAX_BLOCKS as a positive int; absent or invalid — the default."""
    raw = (env.get("NOTION_MAX_BLOCKS") or "").strip()
    if not raw:
        return DEFAULT_MAX_BLOCKS
    try:
        value = int(raw)
    except ValueError:
        return DEFAULT_MAX_BLOCKS
    return value if value > 0 else DEFAULT_MAX_BLOCKS


def _rich_text(rich) -> str:
    """Concatenated plain_text of a rich_text array (malformed items skipped)."""
    if not isinstance(rich, list):
        return ""
    parts = []
    for el in rich:
        if isinstance(el, dict):
            text = el.get("plain_text")
            if text:
                parts.append(str(text))
    return "".join(parts)


_HEADING_PREFIX = {"heading_1": "#", "heading_2": "##", "heading_3": "###"}


def _block_text(block: dict) -> str:
    """One block -> its markdown-ish line; "" when it adds no text.

    Blocks without a textual representation (image, video, file, table,
    equation, ...) return "" — they are skipped, not an error.
    """
    btype = str(block.get("type") or "")
    data = block.get(btype)
    if not isinstance(data, dict):
        data = {}
    text = _rich_text(data.get("rich_text"))
    if btype in ("paragraph", "callout", "toggle"):
        return text
    if btype == "bulleted_list_item":
        return f"- {text}" if text else ""
    if btype == "numbered_list_item":
        return f"1. {text}" if text else ""
    if btype == "to_do":
        return f"{'- [x]' if data.get('checked') else '- [ ]'} {text}" if text else ""
    if btype == "quote":
        return f"> {text}" if text else ""
    if btype in _HEADING_PREFIX:
        return f"{_HEADING_PREFIX[btype]} {text}" if text else ""
    if btype == "code":
        if not text:
            return ""
        lang = str(data.get("language") or "")
        return f"```{lang}\n{text}\n```"
    if btype == "divider":
        return "---"
    if btype == "child_page":
        title = str(data.get("title") or "").strip() or "(untitled)"
        return f"## {title}"
    if btype == "bookmark":
        url = str(data.get("url") or "").strip()
        if text and url:
            return f"{text}: {url}"
        return text or url
    return ""


def _page_title(page: dict) -> str:
    """The first title property of the page, "(untitled)" when there is none."""
    properties = page.get("properties")
    if isinstance(properties, dict):
        for prop in properties.values():
            if isinstance(prop, dict) and prop.get("type") == "title":
                return _rich_text(prop.get("title")) or "(untitled)"
    return "(untitled)"


class NotionSource(Source):
    name = "notion"
    kind = "page"
    slug = "notion"

    def __init__(self, token: str, page_ids: list[str],
                 max_blocks: int = DEFAULT_MAX_BLOCKS):
        self.token = token  # memory only; never enters logs/exceptions
        self.page_ids = page_ids
        self.max_blocks = max_blocks
        self._sleep = time.sleep
        self._docs: list[Doc] = []
        self._errors: list[str] = []
        self._blocks_seen = 0
        self._cap_logged = False

    # ------------------------------------------------------------- HTTP

    def _request(self, path: str, params: dict | None = None) -> tuple[str, dict]:
        """GET <api><path>; returns (body text, lowercase response headers).

        Error — RuntimeError only with the code/reason (the server body may
        echo the request — we never print it). 401 — NotionAuthError with a
        clear message about the token; 404/410 — NotionNotFound; 429 — sleep
        for the Retry-After delay (capped) and retry, up to MAX_ATTEMPTS
        attempts in total, then a transient RuntimeError.
        """
        url = f"{NOTION_API}{path}"
        if params:
            url = f"{url}?{urllib.parse.urlencode(params)}"
        headers = {
            "Authorization": f"Bearer {self.token}",
            "Notion-Version": NOTION_VERSION,
            "Accept": "application/json",
            "User-Agent": USER_AGENT,
        }
        attempt = 0
        while True:
            attempt += 1
            req = urllib.request.Request(url, headers=headers)
            try:
                with urllib.request.urlopen(req, timeout=REQUEST_TIMEOUT) as r:
                    body = r.read().decode(errors="replace")
                    resp_headers = {k.lower(): v for k, v in r.headers.items()}
                return body, resp_headers
            except urllib.error.HTTPError as e:
                resp_headers = {k.lower(): v for k, v in (e.headers or {}).items()}
                if e.code == 401:
                    raise NotionAuthError(
                        f"Notion {path}: HTTP 401 — access denied, "
                        f"check NOTION_TOKEN"
                    ) from None
                if e.code in (404, 410):
                    raise NotionNotFound(f"Notion {path}: HTTP {e.code}") from None
                if e.code == 429 and attempt < MAX_ATTEMPTS:
                    wait = self._retry_wait(resp_headers)
                    print(f"[notion:{self.slug}] {path}: HTTP 429 — rate limited, "
                          f"retrying in {wait}s (attempt {attempt}/{MAX_ATTEMPTS})",
                          flush=True)
                    self._sleep(wait)
                    continue
                if e.code == 429:
                    raise RuntimeError(
                        f"Notion {path}: HTTP 429 — rate limit, "
                        f"{MAX_ATTEMPTS} attempts exhausted"
                    ) from None
                raise RuntimeError(f"Notion {path}: HTTP {e.code}") from None
            except (urllib.error.URLError, TimeoutError, OSError) as e:
                reason = getattr(e, "reason", e)
                raise RuntimeError(f"Notion {path}: {reason}") from None

    @staticmethod
    def _retry_wait(headers: dict) -> float:
        """The Retry-After delay in seconds, clamped to RETRY_AFTER_CAP."""
        try:
            wait = float(headers.get("retry-after") or "")
        except ValueError:
            return 1.0
        return min(max(wait, 0.0), float(RETRY_AFTER_CAP))

    def _get_json(self, path: str, params: dict | None = None):
        body, _ = self._request(path, params)
        try:
            return json.loads(body) if body else {}
        except json.JSONDecodeError:
            raise RuntimeError(f"Notion {path}: response is not JSON (len={len(body)})") from None

    # ------------------------------------------------------ block walk

    def _fetch_children(self, block_id: str) -> list[dict]:
        """All children of one block: page_size=100, start_cursor pagination,
        bounded by the max_blocks cap (counted across the whole page walk)."""
        children: list[dict] = []
        cursor = ""
        while True:
            params: dict = {"page_size": PAGE_SIZE}
            if cursor:
                params["start_cursor"] = cursor
            data = self._get_json(f"/v1/blocks/{block_id}/children", params)
            results = data.get("results") if isinstance(data, dict) else None
            if not isinstance(results, list):
                raise RuntimeError(f"Notion blocks {block_id}: unexpected response")
            batch = [b for b in results if isinstance(b, dict)]
            children.extend(batch)
            self._blocks_seen += len(batch)
            if self._blocks_seen >= self.max_blocks:
                self._log_cap()
                break
            if not data.get("has_more"):
                break
            cursor = str(data.get("next_cursor") or "")
            if not cursor:
                break
        return children

    def _log_cap(self) -> None:
        if not self._cap_logged:
            self._cap_logged = True
            print(f"[notion:{self.slug}] block cap {self.max_blocks} reached — "
                  f"walk stopped", flush=True)

    def _collect_lines(self, blocks: list[dict]) -> list[str]:
        """Render blocks to text lines in document order, descending into
        child_page and toggle blocks (the recursion is bounded by the cap)."""
        lines: list[str] = []
        for block in blocks:
            line = _block_text(block)
            if line:
                lines.append(line)
            btype = str(block.get("type") or "")
            if btype not in ("child_page", "toggle"):
                continue
            block_id = str(block.get("id") or "")
            if not block_id:
                continue
            if self._blocks_seen >= self.max_blocks:
                self._log_cap()
                continue
            lines.extend(self._collect_lines(self._fetch_children(block_id)))
        return lines

    # --------------------------------------------------------------- sync

    def _sync_page(self, page_id: str) -> bool:
        """One page -> a Doc appended to self._docs; False when the page has
        no meaningful text (too short — skipped as empty)."""
        page = self._get_json(f"/v1/pages/{page_id}")
        if not isinstance(page, dict):
            raise RuntimeError(f"Notion page {page_id}: unexpected response")
        self._blocks_seen = 0
        self._cap_logged = False
        lines = self._collect_lines(self._fetch_children(page_id))
        text = "\n\n".join(lines).strip()[:MAX_DOC_CHARS]
        if len(text) < MIN_TEXT_CHARS:
            return False
        url = str(page.get("url") or "").strip() or f"https://www.notion.so/{page_id}"
        self._docs.append(Doc(
            id=page_id,
            title=_page_title(page),
            url=url,
            text=text,
            space="notion",
            kind="page",
            meta={
                "page_id": page_id,
                "blocks": self._blocks_seen,
                "last_edited_time": str(page.get("last_edited_time") or ""),
            },
            updated_ts=to_unix_ts(page.get("last_edited_time")),
        ))
        return True

    def sync(self) -> None:
        """Every page: object + recursive block walk.

        Auth errors propagate (the cycle is skipped with a clear message); a
        missing page (404/410) is logged and skipped; transient failures are
        collected and block the prune at documents().
        """
        self._docs = []
        self._errors = []
        n_indexed = n_empty = 0
        for page_id in self.page_ids:
            try:
                if self._sync_page(page_id):
                    n_indexed += 1
                else:
                    n_empty += 1
            except NotionAuthError:
                raise  # wrong credentials: the whole source is down
            except NotionNotFound as e:
                print(f"[notion:{self.slug}] {page_id}: {e} — skipping", flush=True)
            except RuntimeError as e:
                self._errors.append(f"{page_id}: {e}")
                print(f"[notion:{self.slug}] {page_id}: {e} — temporary error", flush=True)
        print(f"[notion:{self.slug}] pages: {len(self.page_ids)}, "
              f"indexed: {n_indexed}, empty: {n_empty}, "
              f"errors: {len(self._errors)}", flush=True)

    # ---------------------------------------------------------- documents

    def documents(self) -> Iterator[Doc]:
        yield from self._docs
        if self._errors:
            # transient failures block the cycle's prune (sync.py: the walk is
            # not complete), so a network blip does not remove already indexed
            # pages
            preview = "; ".join(self._errors[:10])
            raise RuntimeError(f"notion: {len(self._errors)} page failures: {preview}")


@register_source("notion")
def create(env: dict) -> NotionSource | None:
    """Gate: no NOTION_TOKEN or no valid NOTION_PAGES — no source."""
    token = (env.get("NOTION_TOKEN") or "").strip()
    if not token:
        return None
    page_ids: list[str] = []
    for entry in (env.get("NOTION_PAGES") or "").split(","):
        if not entry.strip():
            continue
        normalized = _normalize_page_id(entry)
        if normalized:
            if normalized not in page_ids:
                page_ids.append(normalized)
        else:
            print(f"[notion] invalid NOTION_PAGES entry {entry.strip()!r} — skipped",
                  flush=True)
    if not page_ids:
        return None
    return NotionSource(token, page_ids, _max_blocks_from(env))
