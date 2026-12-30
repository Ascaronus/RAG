"""RSS/Atom feed connector (source "rss").

Indexes public RSS 2.0 and Atom feeds with the standard library only:
``xml.etree.ElementTree`` parses the bytes (the XML encoding declaration is
honoured), ``email.utils.parsedate_to_datetime`` reads the RFC 822 dates,
and the HTML of the descriptions is flattened with ``_html_to_text`` (the
azure_devops helper, the qase/testrail/teams precedent).

env:
- RAG_RSS_FEEDS (required) — comma-separated feed URLs (the RAG_ prefix,
  like RAG_WEB_URLS/RAG_LOCAL_PATHS/RAG_S3_BUCKETS). Only http(s) URLs with
  a host count; invalid entries are skipped with a log, deduplicated in
  order. Without at least one valid URL the source is not created.

One Doc per feed item:
- the format is auto-detected by the root element: ``rss`` — RSS 2.0
  (channel > item: title, link, description, pubDate, guid); ``feed`` —
  Atom (entry: title, link — rel=alternate or the first with href, summary
  or content — content preferred, updated or published, id). Any other root
  or a parse error is a deterministic skip with a log (the content is
  stable; HTTP errors are caught earlier).
- id: guid (RSS) / id (Atom) -> fallback link -> fallback
  ``sha1(feed_url + title + date)`` (stable for the indexer's dedup: the
  same article in two feeds sharing one guid collapses into one doc — that
  is correct).
- title: the item title (fallback "(no title)"); url: the item link (the
  real permalink); space: the feed host (netloc); kind "page" (like
  web_pages).
- text: "[published] title\\n\\ncontent" where content is the flattened
  HTML of description/summary/content; the published string is empty when
  the date does not parse (a broken date does NOT kill the item — the
  prefix is then omitted). An item without content is skipped (title-only
  is not knowledge). Text is cut to MAX_DOC_CHARS keeping the HEAD (the
  lead of an article matters most).
- cap: MAX_ITEMS_PER_FEED=100 items per feed (feeds serve fresh items
  anyway; on reaching the cap — a log and the feed walk stops).

Errors (feeds are public — there are no credentials to fix):
- HTTP 401/403/404 — deterministic skip with a log (the URL is simply
  gone/protected);
- 429/5xx/network/timeout — transient (collected, the cycle's prune is
  blocked); the retry happens on the cadence of the next cycle (no
  Retry-After handling — the contract of batches 1-3);
- parse errors / unsupported roots — deterministic skip with a log.
Feeds are isolated: one broken feed never touches the others; when every
feed failed with a transient error the errors block the prune.

state key ``rss:rss``; incrementality — on the indexer side: sha256 of the
document text. Only the items the feed serves are indexed: a feed without
history exposes no past articles (honest limitation, also in the docs).
"""
import hashlib
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from typing import Iterator

from .azure_devops import _html_to_text
from .base import USER_AGENT, Doc, Source, to_unix_ts
from .registry import register_source

REQUEST_TIMEOUT = 30         # per feed
MAX_ITEMS_PER_FEED = 100     # insurance cap: feeds serve fresh items anyway
MAX_DOC_CHARS = 40000        # state.json protection: same limit as slack/web


class _FeedGone(RuntimeError):
    """A deterministic feed skip (401/403/404, XML parse error, unsupported
    root): the content is stable, retrying this cycle is pointless."""


def _local_name(tag) -> str:
    """The element name without its namespace ({uri}name -> name)."""
    if not isinstance(tag, str):
        return ""
    return tag.rsplit("}", 1)[-1]


def _find_local(element, name: str):
    """The first child element with the given local name (namespace-agnostic)."""
    for child in element:
        if _local_name(child.tag) == name:
            return child
    return None


def _iter_local(element, name: str):
    """Every child element with the given local name (namespace-agnostic)."""
    for child in element:
        if _local_name(child.tag) == name:
            yield child


def _text(element) -> str:
    """The stripped text of an element ("" when it is absent or empty)."""
    if element is None:
        return ""
    return (element.text or "").strip()


def _parse_date(fmt: str, raw: str) -> datetime | None:
    """The feed date as a UTC-aware datetime; None when absent or broken.

    RSS 2.0: RFC 822 (email.utils.parsedate_to_datetime); Atom: ISO 8601
    ("Z" normalised to "+00:00"). A naive result is assumed UTC.
    """
    if not raw:
        return None
    try:
        if fmt == "rss":
            when = parsedate_to_datetime(raw)
        else:
            when = datetime.fromisoformat(raw.replace("Z", "+00:00"))
    except (ValueError, TypeError):
        return None  # a broken date does not kill the item
    if when is None:
        return None
    if when.tzinfo is None:
        when = when.replace(tzinfo=timezone.utc)
    return when.astimezone(timezone.utc)


class RssSource(Source):
    name = "rss"
    kind = "page"
    slug = "rss"   # state key `rss:rss`

    def __init__(self, feeds: list[str]):
        self.feeds = feeds
        self._docs: list[Doc] = []
        self._errors: list[str] = []

    # -------------------------------------------------------------- fetch

    def _fetch_items(self, feed_url: str) -> list[dict]:
        """One feed: GET -> parse. A deterministic problem (401/403/404,
        parse error, unsupported root) raises _FeedGone; a transient one
        (429/5xx/network) raises RuntimeError."""
        req = urllib.request.Request(feed_url, headers={"User-Agent": USER_AGENT})
        try:
            with urllib.request.urlopen(req, timeout=REQUEST_TIMEOUT) as r:
                raw = r.read()
        except urllib.error.HTTPError as e:
            if e.code in (401, 403, 404):
                # feeds are public: there is nothing to authenticate, the
                # URL is simply gone or protected behind a login
                raise _FeedGone(f"HTTP {e.code}") from None
            raise RuntimeError(f"HTTP {e.code}") from None
        except (urllib.error.URLError, TimeoutError, OSError) as e:
            raise RuntimeError(str(getattr(e, "reason", e))) from None
        return self._parse_feed(raw)

    def _parse_feed(self, raw: bytes) -> list[dict]:
        """Root-element dispatch: rss -> RSS 2.0, feed -> Atom."""
        try:
            root = ET.fromstring(raw)
        except ET.ParseError as e:
            raise _FeedGone(f"XML parse error: {e}") from None
        kind = _local_name(root.tag)
        if kind == "rss":
            return self._parse_rss_items(root)
        if kind == "feed":
            return self._parse_atom_items(root)
        raise _FeedGone(f"unsupported feed format (root <{kind or '?'}>)")

    def _parse_rss_items(self, root) -> list[dict]:
        channel = _find_local(root, "channel")
        if channel is None:
            return []
        items: list[dict] = []
        for item in _iter_local(channel, "item"):
            if len(items) >= MAX_ITEMS_PER_FEED:
                print(f"[rss:{self.slug}] item cap {MAX_ITEMS_PER_FEED} reached "
                      f"— feed walk stopped", flush=True)
                break
            items.append({
                "format": "rss",
                "id_raw": _text(_find_local(item, "guid")),
                "title": _text(_find_local(item, "title")),
                "link": _text(_find_local(item, "link")),
                "content_raw": _text(_find_local(item, "description")),
                "date_raw": _text(_find_local(item, "pubDate")),
            })
        return items

    def _parse_atom_items(self, root) -> list[dict]:
        items: list[dict] = []
        for entry in _iter_local(root, "entry"):
            if len(items) >= MAX_ITEMS_PER_FEED:
                print(f"[rss:{self.slug}] item cap {MAX_ITEMS_PER_FEED} reached "
                      f"— feed walk stopped", flush=True)
                break
            # rel=alternate (the default rel per the Atom spec) wins;
            # otherwise the first link that carries an href
            link = ""
            for el in _iter_local(entry, "link"):
                href = (el.get("href") or "").strip()
                if not href:
                    continue
                if (el.get("rel") or "alternate") == "alternate":
                    link = href
                    break
                if not link:
                    link = href
            items.append({
                "format": "atom",
                "id_raw": _text(_find_local(entry, "id")),
                "title": _text(_find_local(entry, "title")),
                "link": link,
                "content_raw": _text(_find_local(entry, "content"))
                or _text(_find_local(entry, "summary")),
                "date_raw": _text(_find_local(entry, "updated"))
                or _text(_find_local(entry, "published")),
            })
        return items

    # -------------------------------------------------------------- docs

    def _build_doc(self, feed_url: str, item: dict, space: str) -> Doc | None:
        """One item -> Doc, or None when the item carries no content."""
        title = item["title"] or "(no title)"
        content = _html_to_text(item["content_raw"]).strip()
        if not content:
            return None  # a title-only item is not knowledge
        when = _parse_date(item["format"], item["date_raw"])
        published = when.strftime("%Y-%m-%d %H:%M") if when else ""
        item_id = (item["id_raw"] or item["link"]
                   or hashlib.sha1(f"{feed_url}{title}{published}".encode("utf-8")).hexdigest())
        prefix = f"[{published}] " if published else ""
        text = f"{prefix}{title}\n\n{content}"
        if len(text) > MAX_DOC_CHARS:
            text = text[:MAX_DOC_CHARS]  # keep the head: the lead matters most
        return Doc(
            id=item_id,
            title=title,
            url=item["link"],
            text=text,
            space=space,
            kind="page",
            meta={"feed": feed_url, "published": published, "format": item["format"]},
            # the parsed pubDate/updated stamp (UTC); None when unparseable
            updated_ts=to_unix_ts(when),
        )

    # ---------------------------------------------------------------- sync

    def sync(self) -> None:
        """Every feed in isolation: fetch -> parse -> docs. A deterministic
        problem is logged and skipped; transient failures are collected and
        block the prune at documents()."""
        self._docs = []
        self._errors = []
        n_items = 0
        empty = 0
        gone = 0
        for feed_url in self.feeds:
            space = urllib.parse.urlsplit(feed_url).netloc
            try:
                items = self._fetch_items(feed_url)
            except _FeedGone as e:
                gone += 1
                print(f"[rss:{self.slug}] {feed_url}: {e} — skipped", flush=True)
                continue
            except RuntimeError as e:
                self._errors.append(f"{feed_url}: {e}")
                print(f"[rss:{self.slug}] {feed_url}: {e} — temporary error",
                      flush=True)
                continue
            n_items += len(items)
            for item in items:
                doc = self._build_doc(feed_url, item, space)
                if doc is None:
                    empty += 1
                    continue
                self._docs.append(doc)
        print(f"[rss:{self.slug}] feeds: {len(self.feeds)}, items: {n_items}, "
              f"docs: {len(self._docs)}, errors: {len(self._errors)}", flush=True)
        if gone or empty:
            print(f"[rss:{self.slug}] feeds skipped: {gone}, "
                  f"items without content: {empty}", flush=True)

    # ------------------------------------------------------------ documents

    def documents(self) -> Iterator[Doc]:
        yield from self._docs
        if self._errors:
            # transient failures block the cycle's prune (sync.py: the walk is
            # not complete), so a server blip does not remove already indexed
            # articles
            preview = "; ".join(self._errors[:10])
            raise RuntimeError(f"rss: {len(self._errors)} feed failure(s): {preview}")


@register_source("rss")
def create(env: dict) -> RssSource | None:
    """Gate: no valid http(s) URL in RAG_RSS_FEEDS — no source. Invalid
    entries are skipped with a log (like SLACK_CHANNELS)."""
    feeds: list[str] = []
    for entry in (env.get("RAG_RSS_FEEDS") or "").split(","):
        entry = entry.strip()
        if not entry:
            continue
        parts = urllib.parse.urlsplit(entry)
        if parts.scheme in ("http", "https") and parts.netloc:
            if entry not in feeds:
                feeds.append(entry)
        else:
            print(f"[rss] invalid RAG_RSS_FEEDS entry {entry!r} — skipped",
                  flush=True)
    if not feeds:
        return None
    return RssSource(feeds)