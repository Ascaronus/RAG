"""Slack connector (Slack Web API, JSON responses over HTTP POST).

env: SLACK_BOT_TOKEN (required) — a bot token (`xoxb-...`); without it the
source is not created. The token is memory only: it never enters logs or
exceptions. SLACK_CHANNELS (required) — comma-separated channel references:
a channel id (`C0123456789`), a name (`#general` or `general`) or a
https://<workspace>.slack.com/archives/<ID>[/p<ts>] URL (the id is the path
segment after "archives", or the last segment); a source without at least
one valid entry is not created. Names are resolved once per cycle through
conversations.list (public and private channels in one call); a name the bot
cannot see is skipped with a log. SLACK_LOOKBACK_DAYS (optional, default 30)
— how far back the cycle indexes: messages older than now - lookback are
never fetched (the `oldest` parameter of conversations.history).
SLACK_MAX_MESSAGES (optional, default 5000) — an insurance cap of the
messages fetched per channel per cycle.

Indexes the messages of every channel as one Doc per channel-day (UTC):
the history comes from conversations.history (limit=200, cursor pagination,
newest first), messages are sorted ascending and grouped by calendar day;
the doc text is the "[YYYY-MM-DD HH:MM] user: text" lines of the day, cut
to MAX_DOC_CHARS keeping the tail (the newest messages matter most). System
messages (any `subtype`: channel_purpose, channel_topic, joins, ...) and
empty/whitespace messages are skipped; an empty day produces no Doc.
Limitation: thread replies are NOT indexed in v1 — conversations.history
returns the channel-level messages only, expanding threads (conversations.replies)
is out of scope. Auth errors propagate (the cycle is skipped with a clear
message); a missing/archived/not-joined channel is a deterministic skip;
transient failures are collected and reported at the end of documents() so
the indexer's prune of the cycle is blocked. Incrementality — on the indexer
side: sha256 of the document text (state.json key `slack:slack`). A day Doc
is stable: only the current day's Doc changes as messages arrive, past days
never change.
"""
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

API_BASE = "https://slack.com/api"
REQUEST_TIMEOUT = 30
PAGE_SIZE = 200              # limit for conversations.list / conversations.history
MAX_CHANNELS = 2000          # insurance cap of the conversations.list walk
MAX_ATTEMPTS = 3             # total attempts per request on a rate limit
RETRY_AFTER_CAP = 30         # seconds; a larger Retry-After is clamped
DEFAULT_LOOKBACK_DAYS = 30   # SLACK_LOOKBACK_DAYS fallback and invalid values
DEFAULT_MAX_MESSAGES = 5000  # SLACK_MAX_MESSAGES fallback and invalid values
MAX_DOC_CHARS = 40000        # state.json protection: same limit as gitlab/kiwi/web

_AUTH_CODES = frozenset({"invalid_auth", "not_authed", "account_inactive", "token_revoked"})
_NOT_FOUND_CODES = frozenset({"channel_not_found", "not_in_channel", "is_archived"})

# a Slack channel name: lowercase letters, digits, hyphens, underscores
_NAME_RE = re.compile(r"[a-z0-9_-]+")


class SlackAuthError(RuntimeError):
    """invalid_auth / not_authed / account_inactive / token_revoked /
    missing_scope: the bot token is wrong or lacks scopes — retrying is
    pointless, the source is down."""


class SlackNotFound(RuntimeError):
    """channel_not_found / not_in_channel / is_archived: the channel is
    unavailable — a deterministic skip."""


def _looks_like_id(entry: str) -> bool:
    """A channel id: starts with C or W, at least 8 characters, alphanumeric
    (no "#" and no "://" — those forms are names and URLs)."""
    return entry[:1] in ("C", "W") and len(entry) >= 8 and entry.isalnum()


def _normalize_channel(entry: str) -> str:
    """One SLACK_CHANNELS entry -> channel id or lowercase name, "" when
    malformed.

    Accepts a channel id, "#name" or a bare name (lowercased) and a
    slack.com URL: the id is the segment after "archives" (a /p<ts> permalink
    segment is ignored), or the last path segment when there is no
    "archives".
    """
    entry = entry.strip()
    if "://" in entry:
        path = urllib.parse.urlsplit(entry).path
        segments = [s for s in path.split("/") if s]
        channel = ""
        if "archives" in segments:
            i = segments.index("archives")
            if i + 1 < len(segments):
                channel = segments[i + 1]
        if not channel and segments:
            channel = segments[-1]
        entry = channel
    if entry.startswith("#"):
        name = entry[1:].strip().lower()
        if not _NAME_RE.fullmatch(name):
            return ""
        return name
    if _looks_like_id(entry):
        return entry
    name = entry.lower()
    if _NAME_RE.fullmatch(name):
        return name
    return ""


def _positive_int(raw: str | None, default: int) -> int:
    """Env value as a positive int; absent, invalid or non-positive — default."""
    raw = (raw or "").strip()
    if not raw:
        return default
    try:
        value = int(raw)
    except ValueError:
        return default
    return value if value > 0 else default


def _message_ts(message: dict) -> float | None:
    """The message ts as a float (unix seconds); None when absent or malformed."""
    try:
        return float(str(message.get("ts") or ""))
    except ValueError:
        return None


class SlackSource(Source):
    name = "slack"
    kind = "message"
    slug = "slack"   # state key `slack:slack`

    def __init__(self, token: str, channels: list[str],
                 lookback_days: int = DEFAULT_LOOKBACK_DAYS,
                 max_messages: int = DEFAULT_MAX_MESSAGES):
        self.token = token  # memory only; never enters logs/exceptions
        self.channels = channels
        self.lookback_days = lookback_days
        self.max_messages = max_messages
        self._sleep = time.sleep  # tests replace it — no real waiting
        self._docs: list[Doc] = []
        self._errors: list[str] = []

    # ------------------------------------------------------------- HTTP

    def _call(self, method: str, params: dict) -> dict:
        """POST <api>/<method> with a form-encoded body; returns the response
        data on ok:true.

        Slack answers HTTP 200 even on errors ({ok: false, error: "<code>"}),
        so the error mapping lives here: invalid_auth/not_authed/
        account_inactive/token_revoked — SlackAuthError; missing_scope —
        SlackAuthError with the needed scopes; channel_not_found/
        not_in_channel/is_archived — SlackNotFound; ratelimited (or HTTP 429)
        — sleep for the Retry-After delay (header first, then the body field;
        capped) and retry, up to MAX_ATTEMPTS attempts in total, then a
        transient RuntimeError. Any other code or network failure — a
        RuntimeError with the code/reason only (the response body is never
        printed — it may echo the request).
        """
        url = f"{API_BASE}/{method}"
        body = urllib.parse.urlencode(params).encode()
        headers = {
            "Authorization": f"Bearer {self.token}",
            "Content-Type": "application/x-www-form-urlencoded; charset=utf-8",
            "User-Agent": USER_AGENT,
        }
        attempt = 0
        while True:
            attempt += 1
            req = urllib.request.Request(url, data=body, headers=headers, method="POST")
            try:
                with urllib.request.urlopen(req, timeout=REQUEST_TIMEOUT) as r:
                    raw = r.read().decode(errors="replace")
                    resp_headers = {k.lower(): v for k, v in r.headers.items()}
            except urllib.error.HTTPError as e:
                resp_headers = {k.lower(): v for k, v in (e.headers or {}).items()}
                if e.code == 429 and attempt < MAX_ATTEMPTS:
                    wait = self._retry_wait(resp_headers)
                    print(f"[slack:{self.slug}] {method}: HTTP 429 — rate limited, "
                          f"retrying in {wait}s (attempt {attempt}/{MAX_ATTEMPTS})",
                          flush=True)
                    self._sleep(wait)
                    continue
                if e.code == 429:
                    raise RuntimeError(
                        f"Slack {method}: HTTP 429 — rate limit, "
                        f"{MAX_ATTEMPTS} attempts exhausted"
                    ) from None
                raise RuntimeError(f"Slack {method}: HTTP {e.code}") from None
            except (urllib.error.URLError, TimeoutError, OSError) as e:
                reason = getattr(e, "reason", e)
                raise RuntimeError(f"Slack {method}: {reason}") from None
            try:
                payload = json.loads(raw) if raw else {}
            except json.JSONDecodeError:
                raise RuntimeError(
                    f"Slack {method}: response is not JSON (len={len(raw)})"
                ) from None
            if not isinstance(payload, dict):
                raise RuntimeError(f"Slack {method}: unexpected response")
            if payload.get("ok"):
                return payload
            code = str(payload.get("error") or "unknown_error")
            if code in _AUTH_CODES:
                raise SlackAuthError(
                    f"Slack {method}: {code} — check SLACK_BOT_TOKEN"
                ) from None
            if code == "missing_scope":
                raise SlackAuthError(
                    f"Slack {method}: missing_scope — the bot token needs "
                    f"channels:read (public), groups:read (private), "
                    f"channels:history / groups:history (messages)"
                ) from None
            if code in _NOT_FOUND_CODES:
                raise SlackNotFound(f"Slack {method}: {code}") from None
            if code == "ratelimited":
                if attempt < MAX_ATTEMPTS:
                    wait = self._retry_wait(resp_headers, payload)
                    print(f"[slack:{self.slug}] {method}: ratelimited — retrying "
                          f"in {wait}s (attempt {attempt}/{MAX_ATTEMPTS})", flush=True)
                    self._sleep(wait)
                    continue
                raise RuntimeError(
                    f"Slack {method}: ratelimited — {MAX_ATTEMPTS} attempts exhausted"
                ) from None
            raise RuntimeError(f"Slack {method}: {code}") from None

    @staticmethod
    def _retry_wait(headers: dict, payload: dict | None = None) -> float:
        """The Retry-After delay in seconds (header first, then the body
        field), clamped to RETRY_AFTER_CAP; missing or unparsable — 1s."""
        raw = headers.get("retry-after")
        if raw is None and isinstance(payload, dict):
            raw = payload.get("retry-after")
        try:
            wait = float(raw)
        except (TypeError, ValueError):
            return 1.0
        return min(max(wait, 0.0), float(RETRY_AFTER_CAP))

    # --------------------------------------------------- name resolution

    def _resolve_names(self) -> dict[str, str]:
        """lowercase name -> channel id, via conversations.list (public and
        private channels in one call), cursor pagination, capped at
        MAX_CHANNELS. Called lazily — once per sync, only when the channel
        list contains names."""
        name_by_id: dict[str, str] = {}
        cursor = ""
        seen = 0
        while True:
            params: dict = {"limit": PAGE_SIZE, "types": "public_channel,private_channel"}
            if cursor:
                params["cursor"] = cursor
            data = self._call("conversations.list", params)
            channels = data.get("channels") if isinstance(data.get("channels"), list) else []
            for ch in channels:
                if isinstance(ch, dict):
                    cid = str(ch.get("id") or "")
                    cname = str(ch.get("name") or "").lower()
                    if cid and cname:
                        name_by_id[cname] = cid
            seen += len(channels)
            if seen >= MAX_CHANNELS:
                print(f"[slack:{self.slug}] channel list cap {MAX_CHANNELS} reached "
                      f"({seen} fetched)", flush=True)
                break
            meta = data.get("response_metadata")
            cursor = str((meta or {}).get("next_cursor") or "") if isinstance(meta, dict) else ""
            if not cursor:
                break
        return name_by_id

    # -------------------------------------------------------------- history

    def _fetch_history(self, channel_id: str, oldest: float) -> list[dict]:
        """All messages of one channel since `oldest` (unix seconds), sorted
        ascending.

        conversations.history returns newest first; the walk stops at the
        first message older than `oldest` (ts < oldest), at the cursor
        exhaustion or at the max_messages cap (counted over the collected
        messages — the client is never called beyond it).
        """
        messages: list[dict] = []
        cursor = ""
        while True:
            params: dict = {
                "channel": channel_id,
                "oldest": f"{oldest:.6f}",
                "limit": PAGE_SIZE,
            }
            if cursor:
                params["cursor"] = cursor
            data = self._call("conversations.history", params)
            batch = [m for m in (data.get("messages") or []) if isinstance(m, dict)]
            stop = False
            for m in batch:
                ts = _message_ts(m)
                if ts is None:
                    continue  # a message without a parsable ts cannot be placed
                if ts < oldest:
                    stop = True
                    break
                messages.append(m)
                if len(messages) >= self.max_messages:
                    print(f"[slack:{self.slug}] {channel_id}: message cap "
                          f"{self.max_messages} reached — channel walk stopped",
                          flush=True)
                    stop = True
                    break
            if stop:
                break
            meta = data.get("response_metadata")
            cursor = str((meta or {}).get("next_cursor") or "") if isinstance(meta, dict) else ""
            if not cursor:
                break
        messages.sort(key=lambda m: (_message_ts(m) or 0.0))
        return messages

    # -------------------------------------------------------- day grouping

    def _day_docs(self, channel_id: str, display_name: str, messages: list[dict]) -> int:
        """Group the (ascending) messages by UTC calendar day; one Doc per
        non-empty day. Returns the number of Docs created."""
        by_day: dict[str, list[dict]] = {}
        for m in messages:
            text = str(m.get("text") or "").strip()
            if not text or m.get("subtype"):
                continue  # empty/whitespace or a system message (subtype noise)
            ts = _message_ts(m)
            if ts is None:
                continue
            day = datetime.fromtimestamp(ts, tz=timezone.utc).strftime("%Y-%m-%d")
            by_day.setdefault(day, []).append(m)
        count = 0
        for day in sorted(by_day):
            msgs = by_day[day]
            first_ts = str(msgs[0].get("ts") or "")
            last_ts = str(msgs[-1].get("ts") or "")
            lines = []
            for m in msgs:
                when = datetime.fromtimestamp(_message_ts(m) or 0.0, tz=timezone.utc)
                user = str(m.get("user") or "").strip() or "unknown"
                lines.append(f"[{day} {when.strftime('%H:%M')}] {user}: "
                             f"{str(m.get('text') or '').strip()}")
            text = "\n".join(lines)
            if len(text) > MAX_DOC_CHARS:
                text = text[-MAX_DOC_CHARS:]  # keep the tail: newer messages matter
            self._docs.append(Doc(
                id=f"{channel_id}:{day}",
                title=f"#{display_name or channel_id} {day}",
                url=f"https://slack.com/archives/{channel_id}/p{first_ts.replace('.', '')}",
                text=text,
                space=channel_id,
                kind="message",
                meta={
                    "channel_id": channel_id,
                    "channel_name": display_name,
                    "date": day,
                    "messages": len(msgs),
                    "first_ts": first_ts,
                    "last_ts": last_ts,
                },
                # the last message's Slack ts (epoch seconds with a fraction)
                updated_ts=to_unix_ts(last_ts),
            ))
            count += 1
        return count

    # ---------------------------------------------------------------- sync

    def sync(self) -> None:
        """Every channel: resolve (names) -> history -> day grouping -> docs.

        Auth errors propagate (the cycle is skipped with a clear message); a
        missing/archived channel is logged and skipped; transient failures are
        collected and block the prune at documents().
        """
        self._docs = []
        self._errors = []
        oldest = time.time() - self.lookback_days * 86400
        name_by_id: dict[str, str] = {}
        names = [e for e in self.channels if not _looks_like_id(e)]
        if names:
            try:
                name_by_id = self._resolve_names()
            except SlackAuthError:
                raise  # wrong credentials or scopes: the whole source is down
            except RuntimeError as e:
                self._errors.append(f"conversations.list: {e}")
                print(f"[slack:{self.slug}] conversations.list: {e} — "
                      f"channel names stay unresolved", flush=True)
        n_messages = 0
        skipped = 0
        indexed: set[str] = set()  # the same channel via two entries: indexed once
        for entry in self.channels:
            if _looks_like_id(entry):
                channel_id, display_name = entry, ""
            else:
                display_name = entry
                channel_id = name_by_id.get(entry, "")
                if not channel_id:
                    print(f"[slack:{self.slug}] channel name {entry!r} "
                          f"not resolved — skipping", flush=True)
                    skipped += 1
                    continue
            if channel_id in indexed:
                print(f"[slack:{self.slug}] {channel_id}: already indexed this "
                      f"cycle — skipped", flush=True)
                continue
            try:
                messages = self._fetch_history(channel_id, oldest)
                n_messages += len(messages)
                self._day_docs(channel_id, display_name, messages)
                indexed.add(channel_id)
            except SlackAuthError:
                raise  # wrong credentials or scopes: the whole source is down
            except SlackNotFound as e:
                print(f"[slack:{self.slug}] {channel_id}: {e} — skipping channel",
                      flush=True)
            except RuntimeError as e:
                self._errors.append(f"{channel_id}: {e}")
                print(f"[slack:{self.slug}] {channel_id}: {e} — temporary error",
                      flush=True)
        print(f"[slack:{self.slug}] channels: {len(self.channels)}, "
              f"messages: {n_messages}, docs: {len(self._docs)}, "
              f"skipped channels: {skipped}, errors: {len(self._errors)}",
              flush=True)

    # ------------------------------------------------------------ documents

    def documents(self) -> Iterator[Doc]:
        yield from self._docs
        if self._errors:
            # transient failures block the cycle's prune (sync.py: the walk is
            # not complete), so a network blip does not remove already indexed
            # channel-days
            preview = "; ".join(self._errors[:10])
            raise RuntimeError(f"slack: {len(self._errors)} channel failures: {preview}")


@register_source("slack")
def create(env: dict) -> SlackSource | None:
    """Gate: no SLACK_BOT_TOKEN or no valid SLACK_CHANNELS — no source.
    Invalid SLACK_LOOKBACK_DAYS / SLACK_MAX_MESSAGES fall back to the
    defaults without failing the cycle."""
    token = (env.get("SLACK_BOT_TOKEN") or "").strip()
    if not token:
        return None
    channels: list[str] = []
    for entry in (env.get("SLACK_CHANNELS") or "").split(","):
        if not entry.strip():
            continue
        normalized = _normalize_channel(entry)
        if normalized:
            if normalized not in channels:
                channels.append(normalized)
        else:
            print(f"[slack] invalid SLACK_CHANNELS entry {entry.strip()!r} — skipped",
                  flush=True)
    if not channels:
        return None
    lookback = _positive_int(env.get("SLACK_LOOKBACK_DAYS"), DEFAULT_LOOKBACK_DAYS)
    cap = _positive_int(env.get("SLACK_MAX_MESSAGES"), DEFAULT_MAX_MESSAGES)
    return SlackSource(token, channels, lookback, cap)