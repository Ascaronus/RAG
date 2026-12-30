"""Grafana Loki connector (Loki query_range API, JSON).

env: LOKI_URL — the Loki base URL, required. LOKI_QUERIES — LogQL
selectors separated by SEMICOLONS (a comma inside a label matcher
`{a="1",b="2"}` makes the comma unsafe as a separator; a `;` inside a
string literal of a query is NOT supported — a documented limitation).
Both required; a source without any of them is not created.
LOKI_SINCE (optional, default 24h) — the lookback window: integer seconds
or <N>s/m/h/d (e.g. 30m, 24h, 7d); an invalid value is logged and the
default is used. LOKI_USERNAME / LOKI_PASSWORD (optional) — HTTP Basic
(the Basic header is sent when LOKI_USERNAME is set); LOKI_TENANT
(optional) — the `X-Scope-OrgID` header for a multi-tenant Loki.

Indexes the log lines matching every query over the lookback window:
GET {url}/loki/api/v1/query_range?query=...&start=...&limit=1000&
direction=forward (start = now - LOKI_SINCE; no end = now).

Document model (deterministic): per query -> per stream -> the lines are
cut into documents of MAX_LINES_PER_DOC=500 lines by the counter only
(Loki timestamps are authoritative — the gap heuristic of the local logs
connector is not needed here). A stream with more lines than
STREAM_LINE_LIMIT=1000 keeps its first 1000 lines (the `limit` parameter
with direction=forward returns the oldest first — the truncation is
documented). Doc id `{qi}:{stream_key}:{first_ts_ns}`: qi — the 1-based
query index in LOKI_QUERIES, stream_key — the first 12 hex chars of sha1
over the sorted `k=v` pairs of the stream labels joined with commas
(deterministic and stable across cycles while the lines do not change —
logs are immutable), first_ts_ns — the nanosecond timestamp of the first
line. The title carries the label summary and the window range (UTC ISO);
the text renders every line as `YYYY-MM-DD HH:MM:SS.mmm <line>` (UTC from
the nanoseconds), capped at MAX_DOC_CHARS. Kind "log" and an empty space —
like the local logs source. There is no per-document web URL (a log line
is identified by its id and query), so the url field is left empty.
Rate-limit headers are deliberately NOT honoured: transient failures are
collected and block the cycle's prune, and the next cycle retries them (a
fixed cycle-granular cadence — the same decision as the batch-1
connectors). A broken query (400) is skipped with a log — the other
queries still run. Incrementality — on the indexer side: sha256 of the
document text (state.json key `loki:loki`).

Caps (module constants): STREAM_LINE_LIMIT=1000 (the `limit` parameter),
MAX_LINES_PER_DOC=500, MAX_DOCS_PER_QUERY=200 (excess chunks are dropped
with a log), MAX_DOC_CHARS=40000.
"""
import base64
import hashlib
import json
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from typing import Iterator

from .base import USER_AGENT, Doc, Source, to_unix_ts
from .registry import register_source

REQUEST_TIMEOUT = 30
DEFAULT_SINCE = "24h"
DEFAULT_SINCE_SECONDS = 24 * 3600
STREAM_LINE_LIMIT = 1000    # the `limit` parameter: lines kept per stream
MAX_LINES_PER_DOC = 500     # lines per document (counter-only boundaries)
MAX_DOCS_PER_QUERY = 200    # insurance: excess chunks dropped with a log
MAX_DOC_CHARS = 40000       # state.json protection: same limit as gitlab/kiwi/web

_SINCE_RE = re.compile(r"^(\d+)([smhd])$")
_SUFFIX_SECONDS = {"s": 1, "m": 60, "h": 3600, "d": 86400}


class LokiAuthError(RuntimeError):
    """401/403: wrong LOKI_USERNAME / LOKI_PASSWORD or tenant — retrying is
    pointless, the source is down."""


class LokiBadRequest(RuntimeError):
    """400: a broken LogQL selector — a deterministic skip for that query
    (the other queries still run)."""


def _since_seconds(value: str) -> int:
    """LOKI_SINCE to seconds: integer seconds or <N>s/m/h/d (30m, 24h, 7d).

    An invalid value — the default (24h) with a log line.
    """
    value = (value or "").strip()
    if value:
        try:
            seconds = int(value)
            if seconds > 0:
                return seconds
        except ValueError:
            pass
        match = _SINCE_RE.match(value)
        if match:
            return int(match.group(1)) * _SUFFIX_SECONDS[match.group(2)]
        print(f"[loki] invalid LOKI_SINCE {value!r} — using default "
              f"{DEFAULT_SINCE}", flush=True)
    return DEFAULT_SINCE_SECONDS


def _stream_key(labels: dict) -> str:
    """The deterministic stream key: the first 12 hex chars of sha1 over
    the sorted `k=v` pairs joined with commas (stable across cycles while
    the stream's labels do not change)."""
    pairs = sorted(f"{key}={value}" for key, value in labels.items())
    return hashlib.sha1(",".join(pairs).encode()).hexdigest()[:12]


def _format_ns(ns_str: str) -> str:
    """`YYYY-MM-DD HH:MM:SS.mmm` (UTC) from a nanosecond timestamp string;
    unparsable — ""."""
    try:
        ns = int(ns_str)
    except (TypeError, ValueError):
        return ""
    dt = datetime.fromtimestamp(ns / 1_000_000_000, tz=timezone.utc)
    return dt.strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]


def _format_iso(ns_str: str) -> str:
    """UTC ISO `YYYY-MM-DDTHH:MM:SSZ` from a nanosecond timestamp string;
    unparsable — ""."""
    try:
        ns = int(ns_str)
    except (TypeError, ValueError):
        return ""
    return datetime.fromtimestamp(ns / 1_000_000_000, tz=timezone.utc) \
        .strftime("%Y-%m-%dT%H:%M:%SZ")


class LokiSource(Source):
    name = "loki"
    kind = "log"
    slug = "loki"   # fixed: the queries are one source

    def __init__(self, base_url: str, queries: list[str], since_seconds: int,
                 username: str = "", password: str = "", tenant: str = ""):
        self.base = base_url.rstrip("/")
        self.queries = queries
        self.since_seconds = since_seconds
        self.username = username
        self.password = password  # memory only; never enters logs/exceptions
        self.tenant = tenant
        self._docs: list[Doc] = []
        self._errors: list[str] = []

    # ---------------------------------------------------------------- HTTP

    def _request(self, logql: str, start_ns: int) -> list[dict]:
        """One query_range request; returns the stream entries.

        Error — RuntimeError only with the code/reason (the server body may
        echo the request — we never print it). 401/403 — LokiAuthError; 400
        (a broken LogQL) — LokiBadRequest; everything else — transient.
        """
        params = {
            "query": logql,
            "start": str(start_ns),
            "limit": str(STREAM_LINE_LIMIT),
            "direction": "forward",
        }
        url = (f"{self.base}/loki/api/v1/query_range"
               f"?{urllib.parse.urlencode(params)}")
        headers = {
            "Accept": "application/json",
            "User-Agent": USER_AGENT,
        }
        if self.username:
            # HTTP Basic (the canonical form when LOKI_USERNAME is set)
            basic = base64.b64encode(
                f"{self.username}:{self.password}".encode()).decode()
            headers["Authorization"] = f"Basic {basic}"
        if self.tenant:
            headers["X-Scope-OrgID"] = self.tenant
        req = urllib.request.Request(url, headers=headers)
        try:
            with urllib.request.urlopen(req, timeout=REQUEST_TIMEOUT) as r:
                body = r.read().decode(errors="replace")
        except urllib.error.HTTPError as e:
            if e.code in (401, 403):
                raise LokiAuthError(
                    f"Loki: HTTP {e.code} — access denied, check "
                    f"LOKI_USERNAME / LOKI_PASSWORD / LOKI_TENANT"
                ) from None
            if e.code == 400:
                raise LokiBadRequest(
                    f"Loki: HTTP {e.code} — the query was rejected") from None
            raise RuntimeError(f"Loki: HTTP {e.code}") from None
        except (urllib.error.URLError, TimeoutError, OSError) as e:
            reason = getattr(e, "reason", e)
            raise RuntimeError(f"Loki: {reason}") from None
        try:
            data = json.loads(body) if body else {}
        except json.JSONDecodeError:
            raise RuntimeError(
                f"Loki: response is not JSON (len={len(body)})") from None
        if not isinstance(data, dict):
            raise RuntimeError("Loki: unexpected response")
        if data.get("status") == "error":
            message = str(data.get("message") or "unknown error")[:200]
            raise RuntimeError(f"Loki: query failed: {message}")
        if data.get("status") != "success":
            raise RuntimeError("Loki: unexpected response status")
        result = data.get("data")
        if not isinstance(result, dict) or result.get("resultType") != "streams":
            raise RuntimeError("Loki: unexpected response (no streams data)")
        streams = result.get("result")
        if not isinstance(streams, list):
            raise RuntimeError("Loki: unexpected response (streams missing)")
        return [s for s in streams if isinstance(s, dict)]

    # ------------------------------------------------------------ documents

    def _doc(self, qi: int, stream_key: str, labels: dict,
             chunk: list[tuple[str, str]]) -> Doc:
        first_ts, last_ts = chunk[0][0], chunk[-1][0]
        label_summary = ", ".join(f"{k}={v}" for k, v in sorted(labels.items()))
        title = "{" + label_summary + "}"
        first_iso = _format_iso(first_ts)
        last_iso = _format_iso(last_ts)
        if first_iso and last_iso and first_iso != last_iso:
            title += f" {first_iso} – {last_iso}"
        elif first_iso:
            title += f" {first_iso}"
        text = "\n".join(
            f"{_format_ns(ts)} {line}" for ts, line in chunk
        )[:MAX_DOC_CHARS]
        return Doc(
            id=f"{qi}:{stream_key}:{first_ts}",
            title=title,
            url="",   # no per-document web URL (see the module docstring)
            text=text,
            space="",   # like the local logs source
            kind="log",
            meta={"query_index": qi, "stream_key": stream_key,
                  "lines": len(chunk), "first_ts_ns": first_ts,
                  "last_ts_ns": last_ts},
            # the last line's nanosecond stamp (the helper scales ns -> s)
            updated_ts=to_unix_ts(last_ts),
        )

    def _index_query(self, qi: int, logql: str) -> tuple[int, int]:
        """One query: (streams seen, docs built). The docs cap is per query
        (excess chunks are dropped with a single log line)."""
        start_ns = time.time_ns() - self.since_seconds * 1_000_000_000
        streams = self._request(logql, start_ns)
        n_docs = 0
        capped = False
        for stream in streams:
            if not isinstance(stream, dict):
                continue
            labels = stream.get("stream")
            labels = labels if isinstance(labels, dict) else {}
            raw_values = stream.get("values")
            if not isinstance(raw_values, list):
                continue
            lines: list[tuple[str, str]] = []
            for value in raw_values:
                if not isinstance(value, list) or len(value) < 2:
                    continue
                ts = value[0]
                if isinstance(ts, bool) or not isinstance(ts, (str, int)):
                    continue
                try:
                    int(ts)
                except (TypeError, ValueError):
                    continue
                lines.append((str(ts), str(value[1])))
            lines = lines[:STREAM_LINE_LIMIT]
            if not lines:
                continue
            stream_key = _stream_key(labels)
            for chunk_start in range(0, len(lines), MAX_LINES_PER_DOC):
                if n_docs >= MAX_DOCS_PER_QUERY:
                    if not capped:
                        print(f"[loki:{self.slug}] query {qi}: doc cap "
                              f"{MAX_DOCS_PER_QUERY} reached — excess chunks "
                              f"dropped", flush=True)
                        capped = True
                    break
                chunk = lines[chunk_start:chunk_start + MAX_LINES_PER_DOC]
                self._docs.append(self._doc(qi, stream_key, labels, chunk))
                n_docs += 1
        return len(streams), n_docs

    # --------------------------------------------------------------- sync

    def sync(self) -> None:
        """Every query in order; per query the streams are turned into
        documents.

        Auth errors propagate (the cycle is skipped with a clear message); a
        broken query (400) is logged and skipped; transient failures are
        collected and block the prune at documents().
        """
        self._docs = []
        self._errors = []
        n_streams = 0
        for qi, logql in enumerate(self.queries, 1):
            try:
                seen, _built = self._index_query(qi, logql)
                n_streams += seen
            except LokiAuthError:
                raise  # wrong credentials: the whole source is down
            except LokiBadRequest as e:
                print(f"[loki:{self.slug}] query {qi}: {e} — skipping",
                      flush=True)
                continue
            except RuntimeError as e:
                self._errors.append(f"query {qi}: {e}")
                print(f"[loki:{self.slug}] query {qi}: {e} — temporary error",
                      flush=True)
                continue
        print(f"[loki:{self.slug}] queries {len(self.queries)}, "
              f"streams {n_streams}, docs {len(self._docs)}", flush=True)

    def documents(self) -> Iterator[Doc]:
        yield from self._docs
        if self._errors:
            # transient failures block the cycle's prune (sync.py: the walk
            # is not complete), so a network blip does not remove already
            # indexed log documents
            preview = "; ".join(self._errors[:10])
            raise RuntimeError(f"loki: {len(self._errors)} failures: {preview}")


@register_source("loki")
def create(env: dict) -> LokiSource | None:
    """Gate: no LOKI_URL or no valid LOKI_QUERIES — no source."""
    url = (env.get("LOKI_URL") or "").strip()
    if not url:
        return None
    # semicolon separator: a comma inside a label matcher would be unsafe
    queries = [q.strip() for q in (env.get("LOKI_QUERIES") or "").split(";")
               if q.strip()]
    if not queries:
        return None
    since = _since_seconds(env.get("LOKI_SINCE") or "")
    return LokiSource(url, queries, since,
                      (env.get("LOKI_USERNAME") or "").strip(),
                      (env.get("LOKI_PASSWORD") or "").strip(),
                      (env.get("LOKI_TENANT") or "").strip())