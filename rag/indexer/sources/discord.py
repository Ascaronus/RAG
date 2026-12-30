"""Discord connector: channel messages -> Doc (source "discord").

Indexes the messages of the configured Discord channels through the
Discord REST API v10 as one Doc per channel-day (UTC), mirroring the slack
/ teams connectors: messages are sorted ascending and grouped by calendar
day; the doc text is the "[YYYY-MM-DD HH:MM] author: text" lines of the
day, cut to MAX_DOC_CHARS keeping the tail (the newest messages matter
most).

Limitations (honest, documented):
- embeds and attachments are NOT indexed (message text only — an image
  link or an embed card carries no indexable text in v1);
- messages of other bots ARE indexed (no filtering by author).

env:
- DISCORD_BOT_TOKEN (required, secret): a bot token, sent as
  `Authorization: Bot <token>`; without it the source is not created. The
  token is memory only: it never enters logs or exceptions. The bot must
  have access to the channels (View Channel + Read Message History).
- DISCORD_CHANNELS (required) — channel ids (snowflakes), comma-separated;
  deduplicated preserving order. A source without at least one entry is
  not created.
- DISCORD_LOOKBACK_DAYS (optional, default 30 — like slack): messages
  older than now - lookback are never indexed (the walk stops at the first
  older message — the API ordering is reliable).
- DISCORD_MAX_MESSAGES (optional, default 5000) — insurance cap of the
  messages collected per channel per cycle.

Walk per channel:
1. GET /channels/{id} — the channel metadata (`name`, `guild_id`); 403/404
   -> skip with a log (no access / channel deleted);
2. GET /channels/{id}/messages?limit=100 — the API returns the NEWEST
   first; pagination walks back with `before=<the oldest message id of the
   page>`; stop: empty page / lookback (the message `timestamp`) /
   DISCORD_MAX_MESSAGES cap / MAX_PAGES=100;
3. message: `content` (empty -> skip), author = global_name || username
   (fallback "unknown"), `timestamp` (ISO with `+00:00`).

Errors (the batches 1-3 pattern):
- 401 -> DiscordAuthError: the token is wrong, retrying is pointless, the
  source is down (the cycle is skipped with a clear message);
- 403/404 (no access / channel deleted) — logged and skipped;
- 429/5xx/network/timeout — transient: collected and reported at the end
  of documents() so the indexer's prune of the cycle is blocked. Retry-After
  is NOT read (the decision of connectors 1-3): the retry happens on the
  cadence of the next cycle.

Caps: MAX_PAGES=100, DISCORD_MAX_MESSAGES (default 5000).

Doc: id `{channel_id}:{day}`; title `#{name} {day}`; url
`https://discord.com/channels/{guild_id}/{channel_id}/{first_message_id}`
(when the channel has a guild; empty for DM channels); space = the channel
id; kind "message"; text = the "[YYYY-MM-DD HH:MM] author: text" lines,
keep tail MAX_DOC_CHARS; meta: channel_id, channel_name, guild_id, date,
messages. Messages with empty content are skipped; an empty day produces no
Doc. slug "discord" -> state key `discord:discord`; incrementality — on the
indexer side: sha256 of the document text (a day Doc is stable: only the
current day's Doc changes as messages arrive).
"""
import json
import urllib.error
import urllib.request
from datetime import datetime, timedelta, timezone
from typing import Iterator

from .base import USER_AGENT, Doc, Source, to_unix_ts
from .registry import register_source

API_BASE = "https://discord.com/api/v10"
REQUEST_TIMEOUT = 30
PAGE_SIZE = 100                # the API's max messages per page
MAX_PAGES = 100                # hard page cap per channel (safety net)
DEFAULT_LOOKBACK_DAYS = 30     # DISCORD_LOOKBACK_DAYS fallback and invalid values
DEFAULT_MAX_MESSAGES = 5000    # DISCORD_MAX_MESSAGES fallback and invalid values
MAX_DOC_CHARS = 40000          # state.json protection: same limit as slack

_EPOCH = datetime(1970, 1, 1, tzinfo=timezone.utc)


class DiscordAuthError(RuntimeError):
    """401: the bot token is wrong — retrying is pointless, the source is
    down."""


class DiscordNotFound(RuntimeError):
    """403/404: no access to the channel or it is deleted — a deterministic
    skip."""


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


def _parse_ids(raw: str) -> list[str]:
    """A comma-separated id list (DISCORD_CHANNELS): deduplicated, order
    preserved."""
    ids: list[str] = []
    for entry in (raw or "").split(","):
        entry = entry.strip()
        if entry and entry not in ids:
            ids.append(entry)
    return ids


def _parse_dt(raw) -> datetime | None:
    """The message `timestamp` (ISO with `+00:00`) as an aware UTC datetime;
    None when absent or malformed."""
    if not isinstance(raw, str) or not raw:
        return None
    try:
        return datetime.fromisoformat(raw.replace("Z", "+00:00"))
    except ValueError:
        return None


def _author_name(message: dict) -> str:
    """author.global_name || author.username; "unknown" when both absent."""
    author = message.get("author")
    author = author if isinstance(author, dict) else {}
    return (str(author.get("global_name") or "").strip()
            or str(author.get("username") or "").strip()
            or "unknown")


class DiscordSource(Source):
    name = "discord"
    kind = "message"
    slug = "discord"   # state key `discord:discord`

    def __init__(self, token: str, channels: list[str],
                 lookback_days: int = DEFAULT_LOOKBACK_DAYS,
                 max_messages: int = DEFAULT_MAX_MESSAGES):
        self.token = token  # memory only; never enters logs/exceptions
        self.channels = channels
        self.lookback_days = lookback_days
        self.max_messages = max_messages
        self._docs: list[Doc] = []
        self._errors: list[str] = []

    # ---------------------------------------------------------------- HTTP

    def _get(self, url: str) -> dict | list:
        """GET one API URL with the `Bot` header; returns the parsed JSON
        (an object for the channel metadata, a list for the messages).

        401 -> DiscordAuthError; 403/404 -> DiscordNotFound; 429/5xx/network/
        timeout/non-JSON -> RuntimeError (transient). The response body is
        never printed (it may echo the request)."""
        req = urllib.request.Request(url, headers={
            "Authorization": f"Bot {self.token}",
            "Accept": "application/json",
            "User-Agent": USER_AGENT,
        })
        try:
            with urllib.request.urlopen(req, timeout=REQUEST_TIMEOUT) as r:
                raw = r.read().decode(errors="replace")
        except urllib.error.HTTPError as e:
            if e.code == 401:
                raise DiscordAuthError(
                    "Discord: HTTP 401 — invalid bot token, check "
                    "DISCORD_BOT_TOKEN") from None
            if e.code in (403, 404):
                raise DiscordNotFound(
                    f"Discord: HTTP {e.code} — no access or object not found") from None
            raise RuntimeError(f"Discord: HTTP {e.code}") from None
        except (urllib.error.URLError, TimeoutError, OSError) as e:
            reason = getattr(e, "reason", e)
            raise RuntimeError(f"Discord: {reason}") from None
        try:
            payload = json.loads(raw) if raw else {}
        except json.JSONDecodeError:
            raise RuntimeError("Discord: response is not JSON") from None
        if not isinstance(payload, (dict, list)):
            raise RuntimeError("Discord: unexpected response")
        return payload

    # ------------------------------------------------------------- messages

    def _fetch_messages(self, channel_id: str, cutoff: datetime) -> list[dict]:
        """The messages of one channel inside the lookback, sorted ascending.

        The API returns the newest first; the walk stops at the first
        message older than the cutoff (the ordering is reliable), at an
        empty page, at the max_messages cap or at MAX_PAGES. Pagination:
        `before=<the oldest message id of the page>`."""
        messages: list[dict] = []
        before = ""
        pages = 0
        stopped = False
        while not stopped and pages < MAX_PAGES:
            pages += 1
            url = f"{API_BASE}/channels/{channel_id}/messages?limit={PAGE_SIZE}"
            if before:
                url += f"&before={before}"
            batch = self._get(url)
            if not isinstance(batch, list):
                raise RuntimeError("Discord: messages response is not a list")
            for message in batch:
                if not isinstance(message, dict):
                    continue
                ts = _parse_dt(message.get("timestamp"))
                if ts is None:
                    continue  # a message without a parsable timestamp cannot be placed
                if ts < cutoff:
                    stopped = True  # older than the lookback: the walk is done
                    break
                messages.append(message)
                if len(messages) >= self.max_messages:
                    print(f"[discord:{self.slug}] {channel_id}: message cap "
                          f"{self.max_messages} reached — channel walk stopped",
                          flush=True)
                    stopped = True
                    break
            if not stopped:
                if not batch:
                    break  # empty page: the history is exhausted
                before = str(batch[-1].get("id") or "")
                if not before:
                    break
        if not stopped and pages >= MAX_PAGES:
            print(f"[discord:{self.slug}] {channel_id}: page cap {MAX_PAGES} "
                  f"reached — channel walk stopped", flush=True)
        messages.sort(key=lambda m: _parse_dt(m.get("timestamp")) or _EPOCH)
        return messages

    # -------------------------------------------------------- day grouping

    def _day_docs(self, channel_id: str, name: str, guild_id: str,
                  messages: list[dict]) -> int:
        """Group the (ascending) messages by UTC calendar day; one Doc per
        non-empty day. Returns the number of Docs created."""
        by_day: dict[str, list[tuple[datetime, dict, str]]] = {}
        for m in messages:
            content = str(m.get("content") or "").strip()
            if not content:
                continue  # empty message (embeds/attachments are not indexed)
            ts = _parse_dt(m.get("timestamp"))
            if ts is None:
                continue
            day = ts.astimezone(timezone.utc).strftime("%Y-%m-%d")
            by_day.setdefault(day, []).append((ts, m, content))
        count = 0
        for day in sorted(by_day):
            entries = by_day[day]
            _, first_msg, _ = entries[0]
            lines = []
            for ts, m, content in entries:
                author = _author_name(m)
                when = ts.astimezone(timezone.utc).strftime("%H:%M")
                lines.append(f"[{day} {when}] {author}: {content}")
            text = "\n".join(lines)
            if len(text) > MAX_DOC_CHARS:
                text = text[-MAX_DOC_CHARS:]  # keep the tail: newer messages matter
            first_id = str(first_msg.get("id") or "")
            url = (f"https://discord.com/channels/{guild_id}/{channel_id}/{first_id}"
                   if guild_id else "")  # DM channels have no guild permalink
            self._docs.append(Doc(
                id=f"{channel_id}:{day}",
                title=f"#{name or channel_id} {day}",
                url=url,
                text=text,
                space=channel_id,
                kind="message",
                meta={
                    "channel_id": channel_id,
                    "channel_name": name,
                    "guild_id": guild_id,
                    "date": day,
                    "messages": len(entries),
                },
                # day-level precision: the messages group by UTC day
                updated_ts=to_unix_ts(day),
            ))
            count += 1
        return count

    # ---------------------------------------------------------------- sync

    def sync(self) -> None:
        """Every channel: metadata -> messages -> day grouping -> docs.

        Auth errors propagate (the cycle is skipped with a clear message);
        a channel without access / deleted (403/404) is logged and skipped;
        transient failures are collected and block the prune at
        documents()."""
        self._docs = []
        self._errors = []
        cutoff = datetime.now(timezone.utc) - timedelta(days=self.lookback_days)
        n_messages = 0
        for channel_id in self.channels:
            try:
                meta = self._get(f"{API_BASE}/channels/{channel_id}")
                if not isinstance(meta, dict):
                    raise RuntimeError(
                        "Discord: channel metadata response is not an object")
                messages = self._fetch_messages(channel_id, cutoff)
                n_messages += len(messages)
                self._day_docs(channel_id, str(meta.get("name") or ""),
                               str(meta.get("guild_id") or ""), messages)
            except DiscordAuthError:
                raise  # wrong token: the whole source is down
            except DiscordNotFound as e:
                print(f"[discord:{self.slug}] {channel_id}: {e} — skipping "
                      f"channel", flush=True)
            except RuntimeError as e:
                self._errors.append(f"{channel_id}: {e}")
                print(f"[discord:{self.slug}] {channel_id}: {e} — temporary "
                      f"error", flush=True)
        print(f"[discord:{self.slug}] channels {len(self.channels)}, "
              f"messages {n_messages}, docs {len(self._docs)}, "
              f"errors {len(self._errors)}", flush=True)

    # ------------------------------------------------------------ documents

    def documents(self) -> Iterator[Doc]:
        yield from self._docs
        if self._errors:
            # transient failures block the cycle's prune (sync.py: the walk is
            # not complete), so a network blip does not remove already indexed
            # channel-days
            preview = "; ".join(self._errors[:10])
            raise RuntimeError(f"discord: {len(self._errors)} channel failures: {preview}")


@register_source("discord")
def create(env: dict) -> DiscordSource | None:
    """Gate: no DISCORD_BOT_TOKEN or no DISCORD_CHANNELS — no source.
    Invalid DISCORD_LOOKBACK_DAYS / DISCORD_MAX_MESSAGES fall back to the
    defaults without failing the cycle."""
    token = (env.get("DISCORD_BOT_TOKEN") or "").strip()
    if not token:
        return None
    channels = _parse_ids(env.get("DISCORD_CHANNELS") or "")
    if not channels:
        return None
    lookback = _positive_int(env.get("DISCORD_LOOKBACK_DAYS"), DEFAULT_LOOKBACK_DAYS)
    cap = _positive_int(env.get("DISCORD_MAX_MESSAGES"), DEFAULT_MAX_MESSAGES)
    return DiscordSource(token, channels, lookback, cap)