"""Confluence connector (Cloud or Server, REST API, JSON).

env: CONFLUENCE_URL (base of the instance), CONFLUENCE_TOKEN — a Bearer token
(PAT), ONLY from the environment; without a token the source is not created.
Scope: CONFLUENCE_SPACES (comma-separated space keys — the source builds
`type = page AND space in (KEY1, KEY2)` itself) or CONFLUENCE_CQL (a raw CQL
query, takes precedence). A source without a scope is not created either.

Pages come from GET /rest/api/content with the CQL and expand=body.storage;
pagination follows the `_links.next` link until it runs out. The page text is
extracted from the storage XHTML with html.parser (stdlib): block elements
become line breaks, script/style contents are dropped, entities are decoded.
Doc: id = page id, url = the browsable {_links.webui} under the instance base
(or {base}/pages/{id}-{slug} when webui is absent), space = the space key.
401/403 produce a clear message. Incrementality — on the indexer side:
sha256 of the extracted text (state.json key `confluence:<host>`).
"""
import json
import urllib.error
import urllib.parse
import urllib.request
from html.parser import HTMLParser
from typing import Iterator

from .base import USER_AGENT, Doc, Source, to_unix_ts
from .registry import register_source

REQUEST_TIMEOUT = 30
PAGE_SIZE = 100            # limit per content request
MAX_PAGES = 50             # insurance against endless _links.next
MAX_DOC_CHARS = 40000      # state.json protection: same limit as kiwi/web
# version rides the expand so every page carries its update stamp (version.when)
EXPAND = "body.storage,space,version"


class ConfluenceSource(Source):
    name = "confluence"
    kind = "page"

    def __init__(self, base_url: str, token: str, cql: str):
        self.base = base_url.rstrip("/")
        self.host = urllib.parse.urlparse(self.base).netloc
        self.slug = self.host
        self.token = token  # memory only; never enters logs/exceptions
        self.cql = cql
        self._pages: list[dict] = []

    # ------------------------------------------------------------- HTTP

    def _get(self, path: str, params: dict | None = None) -> dict:
        """GET a JSON endpoint. Error — RuntimeError with the code only (the
        server body may echo the query — we never print it); 401/403 — a clear
        message about the token."""
        url = f"{self.base}{path}"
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
                raw = r.read().decode(errors="replace")
        except urllib.error.HTTPError as e:
            if e.code in (401, 403):
                raise RuntimeError(
                    f"Confluence {path}: HTTP {e.code} — access denied, "
                    f"check CONFLUENCE_TOKEN"
                ) from None
            raise RuntimeError(f"Confluence {path}: HTTP {e.code}") from None
        except (urllib.error.URLError, TimeoutError, OSError) as e:
            reason = getattr(e, "reason", e)
            raise RuntimeError(f"Confluence {path}: {reason}") from None
        try:
            return json.loads(raw) if raw else {}
        except json.JSONDecodeError:
            raise RuntimeError(f"Confluence {path}: response is not JSON (len={len(raw)})") from None

    # -------------------------------------------------------------- sync

    def sync(self) -> None:
        """CQL search, following _links.next until the last page."""
        pages: list[dict] = []
        first = True
        next_path: str | None = None
        for _ in range(MAX_PAGES):
            if first:
                data = self._get("/rest/api/content", {
                    "cql": self.cql, "limit": PAGE_SIZE, "expand": EXPAND,
                })
            else:
                parts = urllib.parse.urlsplit(next_path or "")
                query = {k: v[0] for k, v in urllib.parse.parse_qs(parts.query).items()}
                data = self._get(parts.path or "/rest/api/content", query or None)
            first = False
            pages.extend(p for p in (data.get("results") or []) if isinstance(p, dict))
            next_path = (data.get("_links") or {}).get("next") or ""
            if not next_path:
                break
        self._pages = pages
        print(f"[confluence:{self.slug}] pages fetched: {len(self._pages)}", flush=True)

    # ---------------------------------------------------------- documents

    def documents(self) -> Iterator[Doc]:
        for page in self._pages:
            doc = self._doc(page)
            if doc is not None:
                yield doc

    def _doc(self, page: dict) -> Doc | None:
        page_id = str(page.get("id") or "")
        if not page_id:
            return None
        title = str(page.get("title") or "").strip() or page_id
        space = ((page.get("space") or {}).get("key")) or ""
        storage = ((page.get("body") or {}).get("storage") or {}).get("value") or ""
        text = storage_to_text(storage)
        if not text:
            # an empty shell carries no retrieval value (same idea as web's min-chars)
            print(f"[confluence:{self.slug}] page {page_id}: no text — skipping", flush=True)
            return None
        links = page.get("_links") or {}
        webui = str(links.get("webui") or "")
        if webui.startswith("/"):
            url = f"{self.base}{webui}"
        else:
            slug = str(page.get("slug") or "")
            url = f"{self.base}/pages/{page_id}-{slug}" if slug else f"{self.base}/pages/{page_id}"
        return Doc(
            id=page_id,
            title=title,
            url=url,
            text=text[:MAX_DOC_CHARS],
            space=space,
            kind=self.kind,
            meta={"space": space, "slug": str(page.get("slug") or "")},
            # the page's version stamp (expand=version; ISO 8601 from the API)
            updated_ts=to_unix_ts((page.get("version") or {}).get("when")),
        )


class _StorageText(HTMLParser):
    """Storage XHTML -> plain text: block tags become line breaks, script and
    style contents are dropped, entities are decoded (convert_charrefs)."""

    SKIP_TAGS = {"script", "style"}
    BLOCK_TAGS = {
        "p", "div", "br", "li", "tr", "ul", "ol", "table", "blockquote",
        "pre", "h1", "h2", "h3", "h4", "h5", "h6", "section", "article",
    }

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self._pieces: list[str] = []
        self._skip_depth = 0

    def handle_starttag(self, tag, attrs):
        if tag in self.SKIP_TAGS:
            self._skip_depth += 1
        elif tag in self.BLOCK_TAGS:
            self._pieces.append("\n")

    def handle_startendtag(self, tag, attrs):
        if tag in self.BLOCK_TAGS:
            self._pieces.append("\n")

    def handle_endtag(self, tag):
        if tag in self.SKIP_TAGS:
            self._skip_depth = max(0, self._skip_depth - 1)
        elif tag in self.BLOCK_TAGS:
            self._pieces.append("\n")

    def handle_data(self, data):
        if not self._skip_depth:
            self._pieces.append(data)

    def text(self) -> str:
        raw = "".join(self._pieces)
        lines = [" ".join(line.split()) for line in raw.splitlines()]
        return "\n".join(line for line in lines if line)


def storage_to_text(xhtml: str) -> str:
    """Public helper: Confluence storage XHTML -> plain text."""
    parser = _StorageText()
    try:
        parser.feed(xhtml or "")
        parser.close()
    except AssertionError:
        # a malformed tag must not kill the cycle — return what was parsed
        pass
    return parser.text()


@register_source("confluence")
def create(env: dict) -> ConfluenceSource | None:
    """Gate: no CONFLUENCE_URL/CONFLUENCE_TOKEN, or no scope (spaces nor CQL) — no source."""
    url = (env.get("CONFLUENCE_URL") or "").strip()
    token = (env.get("CONFLUENCE_TOKEN") or "").strip()
    if not url or not token:
        return None
    cql = (env.get("CONFLUENCE_CQL") or "").strip()
    if not cql:
        spaces = [s.strip() for s in (env.get("CONFLUENCE_SPACES") or "").split(",") if s.strip()]
        if not spaces:
            return None
        cql = f"type = page AND space in ({', '.join(spaces)})"
    return ConfluenceSource(url, token, cql)
