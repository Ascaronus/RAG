"""Web pages connector: URL whitelist -> main text -> Doc.

Crawling principle (source extension plan): only the whitelist (RAG_WEB_URLS, comma-
separated) and only within the host/path prefix from the list — arbitrary
crawling is forbidden. The main text is extracted by trafilatura (a separate image
layer; without it the source degrades softly — skip + log, see sync()).

- robots.txt is respected (Disallow from User-agent: * blocks); if robots.txt
  is unavailable (401/403/404/network) — crawling is allowed with a warning: these
  are our own services, many behind auth.
- HTTP Basic-auth is supported: RAG_WEB_USER/RAG_WEB_PASSWORD are only sent
  as the Authorization header and never enter logs, exceptions, or the index
  (credentials in the URL are trimmed on input).
- SPA shells behind a login (admin panels like Portainer/pgAdmin) return
  an empty shell: a page with extracted text shorter than RAG_WEB_MIN_CHARS
  is logged as "empty page" and skipped — junk does not enter the corpus.
- Incrementality — on the indexer side: sha256 of the extracted text
  (state.json). Temporary failures (5xx, timeouts, wrong credentials) block prune
  of the cycle so that a transient error does not remove already indexed pages;
  404/410 are intentionally not returned — their points are removed.
- Secrets are scrubbed by the indexer (scrub_secrets in app.py) before chunking.

env: RAG_WEB_URLS (empty — source disabled), RAG_WEB_USER, RAG_WEB_PASSWORD,
RAG_WEB_MIN_CHARS (default 200). Example whitelist:
https://example.com/docs/page,https://example.com/faq
"""
import base64
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from typing import Iterator

from .base import USER_AGENT, Doc, Source
from .registry import register_source

REQUEST_TIMEOUT = 30
MAX_DOC_CHARS = 40000           # protection against a bloated state.json: text beyond this — not stored
MAX_BODY_BYTES = 8 * 1024 * 1024  # sane limit: more is a log file, not a page
ATTEMPTS = 3
RETRY_BACKOFF_SECONDS = (1.0, 3.0)   # same as kiwi
RETRYABLE_STATUS = (502, 503, 504)   # dropped gateway
GONE_STATUS = (404, 410)             # page removed — its points will be removed by the indexer
TITLE_RE = re.compile(rb"<title[^>]*>(.*?)</title>", re.IGNORECASE | re.DOTALL)


class WebPageError(RuntimeError):
    """Temporary page load failure (network, timeout, response too large)."""


class WebPagesSource(Source):
    name = "web"
    kind = "page"

    def __init__(self, urls: list[str], user: str, password: str, min_chars: int = 200):
        self.user = user
        self.password = password  # memory only; never enters logs/exceptions/payload
        self.min_chars = min_chars
        self.seeds: list[str] = []
        seen: set[str] = set()
        for raw in urls:
            url = raw.strip().split("#", 1)[0].strip()  # a fragment is never in a request
            parts = urllib.parse.urlsplit(url)
            if parts.scheme not in ("http", "https"):
                print(f"[web] {raw}: unsupported scheme, skipping", flush=True)
                continue
            if parts.username or parts.password:
                # credentials in the URL would leak into payload.url and logs — we trim them, auth only via header.
                # In the log we print the netloc WITHOUT userinfo and the URL only after cleaning.
                hostport = parts.netloc.rsplit("@", 1)[-1]
                print(f"[web] {hostport}{parts.path}: userinfo in URL truncated (credentials — header only)", flush=True)
                url = urllib.parse.urlunsplit((parts.scheme, hostport, parts.path, parts.query, ""))
            if url not in seen:
                seen.add(url)
                self.seeds.append(url)
        if not self.seeds:
            raise ValueError("no valid http(s) URLs in RAG_WEB_URLS")
        # slug — the netloc of the first seed: the state.json key and payload.repo (youtrack/kiwi pattern).
        # When the host in the list changes, the source re-indexes entirely, old points are removed by sweep.
        self.slug = urllib.parse.urlparse(self.seeds[0]).netloc
        self._docs: list[Doc] = []
        self._errors: list[str] = []             # temporary failures: url + reason (without response bodies)
        self._robots: dict[str, list[str]] = {}  # host -> Disallow prefixes

    # ----------------------------------------------------------- transport

    def _headers(self) -> dict[str, str]:
        headers = {"User-Agent": USER_AGENT}
        if self.user and self.password:
            token = base64.b64encode(f"{self.user}:{self.password}".encode()).decode()
            headers["Authorization"] = f"Basic {token}"
        return headers

    def _retry_log(self, url: str, attempt: int, reason: str) -> None:
        delay = RETRY_BACKOFF_SECONDS[min(attempt - 1, len(RETRY_BACKOFF_SECONDS) - 1)]
        print(f"[web:{self.slug}] {url}: {reason} — retry {attempt + 1}/{ATTEMPTS} in {delay:.0f}s", flush=True)
        time.sleep(delay)

    def _get(self, url: str) -> tuple[int, str, bytes]:
        """GET with retries; returns (status, final_url, body). Exception — only network failure."""
        attempt = 0
        while True:
            attempt += 1
            try:
                req = urllib.request.Request(url, headers=self._headers())
                with urllib.request.urlopen(req, timeout=REQUEST_TIMEOUT) as r:
                    body = r.read(MAX_BODY_BYTES + 1)
                    if len(body) > MAX_BODY_BYTES:
                        raise WebPageError(f"page larger than limit {MAX_BODY_BYTES // (1024 * 1024)} MiB")
                    return r.status, r.geturl(), body
            except urllib.error.HTTPError as e:
                # we do not read the body: it may contain an echo of the params — only the code matters
                if e.code in RETRYABLE_STATUS and attempt < ATTEMPTS:
                    self._retry_log(url, attempt, f"HTTP {e.code}")
                    continue
                return e.code, url, b""
            except (urllib.error.URLError, TimeoutError, OSError) as e:
                if attempt < ATTEMPTS:
                    self._retry_log(url, attempt, getattr(e, "reason", e))
                    continue
                raise WebPageError(f"network failure: {getattr(e, 'reason', e)}") from None

    # -------------------------------------------------------------- robots

    @staticmethod
    def _parse_robots(text: str) -> list[str]:
        """Disallow prefixes from User-agent: * blocks (simplified RFC 9309:
        prefix match on path, without stars and $). Empty Disallow = everything allowed."""
        disallows: list[str] = []
        in_star = False
        for line in text.splitlines():
            line = line.split("#", 1)[0].strip()
            if ":" not in line:
                continue
            field, _, value = line.partition(":")
            field = field.strip().lower()
            if field == "user-agent":
                in_star = value.strip() == "*"
            elif field == "disallow" and in_star and value.strip():
                disallows.append(value.strip())
        return disallows

    def _robots_disallow(self, url: str) -> bool:
        parts = urllib.parse.urlsplit(url)
        host = parts.netloc.lower()
        if host not in self._robots:
            rules: list[str] = []
            try:
                req = urllib.request.Request(
                    f"{parts.scheme}://{parts.netloc}/robots.txt", headers={"User-Agent": USER_AGENT}
                )
                with urllib.request.urlopen(req, timeout=REQUEST_TIMEOUT) as r:
                    rules = self._parse_robots(r.read().decode("utf-8", errors="replace"))
            except Exception:
                # 401/403/404/network — robots.txt unavailable: allow crawling, but log it (our own services)
                print(f"[web:{self.slug}] {host}: robots.txt unavailable — crawling allowed (warning)", flush=True)
            self._robots[host] = rules
        path = parts.path or "/"
        return any(path.startswith(rule) for rule in self._robots[host])

    # --------------------------------------------------------------- scope

    @staticmethod
    def _in_scope(seed: str, final_url: str) -> bool:
        """Final URL inside the seed's perimeter: same host and seed path prefix.
        Seed path "/docs" allows "/docs", "/docs/...", but not "/docsx"; root — the whole host."""
        s = urllib.parse.urlsplit(seed)
        f = urllib.parse.urlsplit(final_url)
        if f.netloc.lower() != s.netloc.lower():
            return False
        prefix = s.path.rstrip("/")
        return not prefix or f.path == prefix or f.path.startswith(prefix + "/")

    # ------------------------------------------------------------ extraction

    @staticmethod
    def _title(trafilatura, body: bytes) -> str:
        title = ""
        try:
            metadata = trafilatura.extract_metadata(body)
            title = (getattr(metadata, "title", "") or "").strip()
        except Exception:
            pass
        if not title:
            m = TITLE_RE.search(body)
            if m:
                title = m.group(1).decode("utf-8", errors="replace")
        return " ".join(title.split())

    def _process_seed(self, seed: str, trafilatura) -> str:
        """Process one seed; returns a category: ok|empty|robots|gone|error."""
        if self._robots_disallow(seed):
            print(f"[web:{self.slug}] {seed}: robots.txt disallowed, skipping", flush=True)
            return "robots"
        try:
            status, final_url, body = self._get(seed)
        except WebPageError as e:
            self._errors.append(f"{seed}: {e}")
            print(f"[web:{self.slug}] {seed}: {e}", flush=True)
            return "error"
        if status in GONE_STATUS:
            print(f"[web:{self.slug}] {seed}: HTTP {status} — page removed, points will be removed", flush=True)
            return "gone"
        if status != 200:
            # 401/403 (wrong credentials) and other codes — temporary: the cycle's prune is blocked
            self._errors.append(f"{seed}: HTTP {status}")
            print(f"[web:{self.slug}] {seed}: HTTP {status} — temporary error", flush=True)
            return "error"
        if not self._in_scope(seed, final_url):
            # a redirect took it outside the whitelist perimeter: we neither index nor remove old points
            f = urllib.parse.urlsplit(final_url)
            self._errors.append(f"{seed}: redirect outside whitelist ({f.netloc}{f.path})")
            print(f"[web:{self.slug}] {seed}: redirect outside whitelist ({f.netloc}{f.path}), skipping", flush=True)
            return "error"
        extracted = (trafilatura.extract(body, url=final_url) or "").strip()
        if len(extracted) < self.min_chars:
            # the connector's anti-goal: SPA shells and admin panels return an empty wrapper
            print(f"[web:{self.slug}] {final_url}: empty page (probably an SPA shell), skipping", flush=True)
            return "empty"
        title = self._title(trafilatura, body)
        page = urllib.parse.urlsplit(final_url)
        parts = [title, extracted] if title else [extracted]
        doc_id = final_url.split("#", 1)[0]
        self._docs.append(Doc(
            id=doc_id,
            title=title or f"{page.netloc}{page.path}",
            url=doc_id,
            text="\n\n".join(parts)[:MAX_DOC_CHARS],
            kind=self.kind,
            meta={
                "fetched": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                "http_status": status,
                "bytes": len(body),
            },
        ))
        return "ok"

    # ------------------------------------------------------------------ sync

    def sync(self) -> None:
        # LAZY import: the sources package is imported at indexer startup, and
        # missing trafilatura must not crash the whole indexer — the source
        # degrades softly (app.py catches the sync() exception and skips the cycle).
        try:
            import trafilatura
        except ImportError:
            raise RuntimeError(
                "trafilatura is not installed — web source skipped (separate image layer, see indexer/Dockerfile)"
            ) from None
        self._docs = []
        self._errors = []
        self._robots = {}
        counts = {"ok": 0, "empty": 0, "robots": 0, "gone": 0, "error": 0}
        for seed in self.seeds:
            counts[self._process_seed(seed, trafilatura)] += 1
        print(
            f"[web:{self.slug}] fetched {counts['ok']}, empty {counts['empty']}, "
            f"robots {counts['robots']}, removed {counts['gone']}, errors {counts['error']}",
            flush=True,
        )

    def documents(self) -> Iterator[Doc]:
        yield from self._docs
        if self._errors:
            # temporary failures block the cycle's prune (app.py: complete=False), so
            # 5xx or expired credentials do not remove already indexed pages.
            # 404/410 are not counted as errors: their pages are intentionally not returned.
            preview = "; ".join(self._errors[:10])
            more = f"; and {len(self._errors) - 10} more" if len(self._errors) > 10 else ""
            raise RuntimeError(f"web: {len(self._errors)} pages with temporary errors: {preview}{more}")


@register_source("web")
def create(env: dict) -> WebPagesSource | None:
    """Gate: no RAG_WEB_URLS — no source."""
    urls = [u.strip() for u in (env.get("RAG_WEB_URLS") or "").split(",") if u.strip()]
    if not urls:
        return None
    user = (env.get("RAG_WEB_USER") or "").strip()
    password = (env.get("RAG_WEB_PASSWORD") or "").strip()
    min_chars = 200
    try:
        min_chars = int((env.get("RAG_WEB_MIN_CHARS") or "").strip() or 200)
    except ValueError:
        pass  # junk value — default
    return WebPagesSource(urls, user, password, min_chars)