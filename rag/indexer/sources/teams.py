"""Microsoft Teams connector: channel messages -> Doc (source "teams").

Indexes the messages of the configured Microsoft Teams channels through
Microsoft Graph (client credentials) as one Doc per channel-day (UTC),
mirroring the slack connector: messages are sorted ascending and grouped by
calendar day; the doc text is the "[YYYY-MM-DD HH:MM] user: text" lines of
the day, cut to MAX_DOC_CHARS keeping the tail (the newest messages matter
most). The message body is HTML (`body.content` with `contentType`) and is
flattened to plain text.

Limitations (honest, documented):
- thread replies are NOT indexed: the channel-messages endpoint returns the
  ROOT messages only (like the comments of sentry / the threads of slack);
- the ordering of the Graph messages response is NOT guaranteed, so the
  lookback filter and the sort are CLIENT-side;
- private channels: reading them with the same application permission
  depends on the tenant configuration; a 403 there is treated like any
  other auth failure (operator action: admin consent / channel settings).

env:
- TEAMS_TENANT_ID, TEAMS_CLIENT_ID, TEAMS_CLIENT_SECRET (secret) — all
  required: an Entra ID (Azure AD) app registration with the application
  permission `ChannelMessage.Read.All` and admin consent. Without any of
  them the source is not created. The secret is memory only: it never
  enters logs or exceptions. The TEAMS_* env series is independent and
  never mixes with other connectors' prefixes.
- TEAMS_TEAMS (required) — team ids (GUIDs, no commas inside), separated by
  commas; deduplicated preserving order. Every id is percent-quoted into
  the request path.
- TEAMS_CHANNELS (optional) — comma-separated channel ids to index; empty
  means every channel of the teams.
- TEAMS_LOOKBACK_DAYS (optional, default 30 — like slack): messages older
  than now - lookback are never indexed (client-side filter).
- TEAMS_MAX_MESSAGES (optional, default 5000) — insurance cap of the
  messages collected per channel per cycle.

Walk:
1. one client-credentials token per cycle (cached on the source; the
   `_graph` helper does not cache);
2. per team: GET /teams/{team}/channels -> the channels (id, displayName),
   `@odata.nextLink` followed verbatim, capped at MAX_CHANNELS, the
   TEAMS_CHANNELS filter applied when set;
3. per channel: GET /teams/{team}/channels/{channel}/messages — pages via
   `@odata.nextLink` verbatim, collected up to TEAMS_MAX_MESSAGES and the
   hard MAX_PAGES cap (a safety net: the Graph ordering is not guaranteed,
   so there is no early stop mid-walk);
4. client-side: the lookback filter (createdDateTime >= now - lookback),
   ascending sort, grouping by UTC day.

Errors (the batches 1-3 pattern):
- Graph 401/403 (and any token-endpoint failure) -> TeamsAuthError: the
  cycle is skipped with a message naming the env variables and the app
  permission; retrying is pointless, the source is down;
- Graph 404 (a team/channel was deleted) — logged and skipped;
- 429/5xx/network/timeout — transient: collected and reported at the end
  of documents() so the indexer's prune of the cycle is blocked. Retry-After
  is NOT read (the decision of connectors 1-3): the retry happens on the
  cadence of the next cycle.

Caps: MAX_CHANNELS=500, MAX_PAGES=100, TEAMS_MAX_MESSAGES (default 5000).

Doc: id `{team_id}:{channel_id}:{day}`; title `#{displayName} {day}`; url
`https://teams.microsoft.com/l/message/{quoted channel id}/{message id}`
(the deep link of the channel-day's first message); space = the channel id;
kind "message"; text = the "[YYYY-MM-DD HH:MM] user: text" lines, keep tail
MAX_DOC_CHARS; meta: team_id, channel_id, channel_name, date, messages,
first/last createdDateTime. Messages with an empty flattened text are
skipped; an empty day produces no Doc. slug "teams" -> state key
`teams:teams`; incrementality — on the indexer side: sha256 of the document
text (a day Doc is stable: only the current day's Doc changes as messages
arrive).
"""
import urllib.parse
from datetime import datetime, timedelta, timezone
from typing import Iterator

from .azure_devops import _html_to_text
from ._graph import GRAPH_BASE, GraphAuthError, GraphNotFound, fetch_token, graph_get
from .base import Doc, Source, to_unix_ts
from .registry import register_source

MAX_CHANNELS = 500             # insurance cap on the channels listed per team
MAX_PAGES = 100                # hard page cap per channel (safety net)
DEFAULT_LOOKBACK_DAYS = 30     # TEAMS_LOOKBACK_DAYS fallback and invalid values
DEFAULT_MAX_MESSAGES = 5000    # TEAMS_MAX_MESSAGES fallback and invalid values
MAX_DOC_CHARS = 40000          # state.json protection: same limit as slack

_EPOCH = datetime(1970, 1, 1, tzinfo=timezone.utc)


class TeamsAuthError(RuntimeError):
    """401/403 from Graph or a failed token request: wrong credentials or
    missing app permission — retrying is pointless, the source is down."""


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
    """A comma-separated id list (TEAMS_TEAMS / TEAMS_CHANNELS):
    deduplicated, order preserved."""
    ids: list[str] = []
    for entry in (raw or "").split(","):
        entry = entry.strip()
        if entry and entry not in ids:
            ids.append(entry)
    return ids


def _parse_dt(raw) -> datetime | None:
    """An ISO-8601 Graph timestamp (`...Z` form) as an aware UTC datetime;
    None when absent or malformed. `Z` is replaced with `+00:00` because
    datetime.fromisoformat does not accept the `Z` suffix on older Pythons."""
    if not isinstance(raw, str) or not raw:
        return None
    try:
        return datetime.fromisoformat(raw.replace("Z", "+00:00"))
    except ValueError:
        return None


class TeamsSource(Source):
    name = "teams"
    kind = "message"
    slug = "teams"   # state key `teams:teams`

    def __init__(self, tenant_id: str, client_id: str, client_secret: str,
                 teams: list[str], channels: list[str] | None = None,
                 lookback_days: int = DEFAULT_LOOKBACK_DAYS,
                 max_messages: int = DEFAULT_MAX_MESSAGES):
        self.tenant_id = tenant_id
        self.client_id = client_id
        self.client_secret = client_secret  # memory only; never enters logs
        self.teams = teams
        self.channels = channels or []      # empty = every channel of the teams
        self.lookback_days = lookback_days
        self.max_messages = max_messages
        self._token = ""                    # one token per cycle
        self._docs: list[Doc] = []
        self._errors: list[str] = []

    # --------------------------------------------------------------- Graph

    def _get_token(self) -> str:
        """The cycle's access token, fetched once and cached. Any token
        failure (HTTP code or network) becomes TeamsAuthError: without a
        token nothing can be fetched, and the dominant failure modes are
        credential/configuration errors needing operator action."""
        if not self._token:
            try:
                self._token = fetch_token(self.tenant_id, self.client_id,
                                          self.client_secret)
            except RuntimeError as e:
                raise TeamsAuthError(
                    f"Teams: token request failed ({e}) — check "
                    f"TEAMS_TENANT_ID / TEAMS_CLIENT_ID / TEAMS_CLIENT_SECRET "
                    f"and the app registration (Entra ID: application "
                    f"permission ChannelMessage.Read.All with admin consent)") from None
        return self._token

    def _graph(self, url: str) -> dict:
        """GET one Graph URL (a relative path or an @odata.nextLink
        followed verbatim); GraphAuthError is wrapped into a TeamsAuthError
        naming the env variables and the app permission."""
        full = url if url.startswith("http") else f"{GRAPH_BASE}{url}"
        try:
            return graph_get(full, self._get_token())
        except GraphAuthError as e:
            raise TeamsAuthError(
                f"Teams: {e} — check TEAMS_TENANT_ID / TEAMS_CLIENT_ID / "
                f"TEAMS_CLIENT_SECRET and the app permissions "
                f"(ChannelMessage.Read.All with admin consent)") from None

    # ----------------------------------------------------------- channels

    def _list_channels(self, team: str) -> list[dict]:
        """The channels of one team (GET /teams/{team}/channels),
        `@odata.nextLink` followed verbatim, capped at MAX_CHANNELS, the
        TEAMS_CHANNELS filter applied."""
        url = f"/teams/{urllib.parse.quote(team, safe='')}/channels"
        channels: list[dict] = []
        while url:
            data = self._graph(url)
            for channel in data.get("value") or []:
                if isinstance(channel, dict):
                    channels.append(channel)
            if len(channels) >= MAX_CHANNELS:
                print(f"[teams:{self.slug}] {team}: channel cap {MAX_CHANNELS} "
                      f"reached — listing stopped", flush=True)
                break
            url = str(data.get("@odata.nextLink") or "")
        if self.channels:
            wanted = set(self.channels)
            channels = [c for c in channels if str(c.get("id") or "") in wanted]
        return channels[:MAX_CHANNELS]  # the cap is exact

    # ------------------------------------------------------------ messages

    def _fetch_messages(self, team: str, channel_id: str,
                        cutoff: datetime) -> list[dict]:
        """The root messages of one channel inside the lookback, sorted
        ascending.

        The endpoint returns the ROOT messages (replies are not indexed);
        pages via `@odata.nextLink` verbatim. The Graph ordering is not
        guaranteed, so there is no early stop: the walk is capped by
        MAX_PAGES and max_messages (counted over the collected messages)
        and the lookback filter runs client-side afterwards.
        """
        url = (f"/teams/{urllib.parse.quote(team, safe='')}/channels/"
               f"{urllib.parse.quote(channel_id, safe='')}/messages")
        messages: list[dict] = []
        pages = 0
        while url and pages < MAX_PAGES:
            pages += 1
            data = self._graph(url)
            for message in data.get("value") or []:
                if isinstance(message, dict):
                    messages.append(message)
            if len(messages) >= self.max_messages:
                print(f"[teams:{self.slug}] {channel_id}: message cap "
                      f"{self.max_messages} reached — channel walk stopped",
                      flush=True)
                break
            url = str(data.get("@odata.nextLink") or "")
        if pages >= MAX_PAGES and url:
            print(f"[teams:{self.slug}] {channel_id}: page cap {MAX_PAGES} "
                  f"reached — channel walk stopped", flush=True)
        messages = messages[:self.max_messages]  # the cap is exact
        messages = [m for m in messages
                    if (_parse_dt(m.get("createdDateTime")) or _EPOCH) >= cutoff]
        messages.sort(key=lambda m: _parse_dt(m.get("createdDateTime")) or _EPOCH)
        return messages

    # -------------------------------------------------------- day grouping

    @staticmethod
    def _message_text(message: dict) -> str:
        """The flattened message body: `body.content` is HTML
        (`contentType`) — tags stripped, entities unescaped."""
        body = message.get("body")
        content = body.get("content") if isinstance(body, dict) else None
        return _html_to_text(content).strip()

    @staticmethod
    def _author_name(message: dict) -> str:
        """from.user.displayName; "unknown" when absent."""
        sender = message.get("from")
        user = sender.get("user") if isinstance(sender, dict) else None
        name = user.get("displayName") if isinstance(user, dict) else None
        return str(name or "").strip() or "unknown"

    def _day_docs(self, team_id: str, channel: dict, messages: list[dict]) -> int:
        """Group the (ascending) messages by UTC calendar day; one Doc per
        non-empty day. Returns the number of Docs created."""
        channel_id = str(channel.get("id") or "")
        display_name = str(channel.get("displayName") or "")
        by_day: dict[str, list[tuple[datetime, dict, str]]] = {}
        for m in messages:
            text = self._message_text(m)
            if not text:
                continue  # empty flattened body — nothing to index
            dt = _parse_dt(m.get("createdDateTime"))
            if dt is None:
                continue  # a message without a parsable timestamp cannot be placed
            day = dt.astimezone(timezone.utc).strftime("%Y-%m-%d")
            by_day.setdefault(day, []).append((dt, m, text))
        count = 0
        for day in sorted(by_day):
            entries = by_day[day]
            _, first_msg, _ = entries[0]
            last_msg = entries[-1][1]
            lines = []
            for dt, m, text in entries:
                user = self._author_name(m)
                when = dt.astimezone(timezone.utc).strftime("%H:%M")
                lines.append(f"[{day} {when}] {user}: {text}")
            text = "\n".join(lines)
            if len(text) > MAX_DOC_CHARS:
                text = text[-MAX_DOC_CHARS:]  # keep the tail: newer messages matter
            first_id = urllib.parse.quote(str(first_msg.get("id") or ""), safe="")
            quoted_channel = urllib.parse.quote(channel_id, safe="")
            self._docs.append(Doc(
                id=f"{team_id}:{channel_id}:{day}",
                title=f"#{display_name or channel_id} {day}",
                url=(f"https://teams.microsoft.com/l/message/"
                     f"{quoted_channel}/{first_id}"),
                text=text,
                space=channel_id,
                kind="message",
                meta={
                    "team_id": team_id,
                    "channel_id": channel_id,
                    "channel_name": display_name,
                    "date": day,
                    "messages": len(entries),
                    "first_created": str(first_msg.get("createdDateTime") or ""),
                    "last_created": str(last_msg.get("createdDateTime") or ""),
                },
                # the last message's Graph createdDateTime (ISO 8601)
                updated_ts=to_unix_ts(last_msg.get("createdDateTime")),
            ))
            count += 1
        return count

    # ---------------------------------------------------------------- sync

    def sync(self) -> None:
        """Every team: channels -> messages -> day grouping -> docs.

        Auth errors propagate (the cycle is skipped with a clear message);
        a missing team/channel (404) is logged and skipped; transient
        failures are collected and block the prune at documents()."""
        self._docs = []
        self._errors = []
        self._token = ""  # a fresh token per cycle
        cutoff = datetime.now(timezone.utc) - timedelta(days=self.lookback_days)
        n_channels = 0
        n_messages = 0
        for team in self.teams:
            try:
                channels = self._list_channels(team)
            except TeamsAuthError:
                raise  # wrong credentials: the whole source is down
            except GraphNotFound as e:
                print(f"[teams:{self.slug}] {team}: {e} — skipping team",
                      flush=True)
                continue
            except RuntimeError as e:
                self._errors.append(f"team {team}: {e}")
                print(f"[teams:{self.slug}] {team}: {e} — temporary error",
                      flush=True)
                continue
            for channel in channels:
                channel_id = str(channel.get("id") or "")
                if not channel_id:
                    continue
                n_channels += 1
                try:
                    messages = self._fetch_messages(team, channel_id, cutoff)
                except TeamsAuthError:
                    raise  # wrong credentials: the whole source is down
                except GraphNotFound as e:
                    print(f"[teams:{self.slug}] {channel_id}: {e} — skipping "
                          f"channel", flush=True)
                    continue
                except RuntimeError as e:
                    self._errors.append(f"{channel_id}: {e}")
                    print(f"[teams:{self.slug}] {channel_id}: {e} — temporary "
                          f"error", flush=True)
                    continue
                n_messages += len(messages)
                self._day_docs(team, channel, messages)
        print(f"[teams:{self.slug}] teams {len(self.teams)}, "
              f"channels {n_channels}, messages {n_messages}, "
              f"docs {len(self._docs)}, errors {len(self._errors)}",
              flush=True)

    # ------------------------------------------------------------ documents

    def documents(self) -> Iterator[Doc]:
        yield from self._docs
        if self._errors:
            # transient failures block the cycle's prune (sync.py: the walk is
            # not complete), so a network blip does not remove already indexed
            # channel-days
            preview = "; ".join(self._errors[:10])
            raise RuntimeError(f"teams: {len(self._errors)} channel failures: {preview}")


@register_source("teams")
def create(env: dict) -> TeamsSource | None:
    """Gate: no tenant/client/secret/teams — no source. Invalid
    TEAMS_LOOKBACK_DAYS / TEAMS_MAX_MESSAGES fall back to the defaults
    without failing the cycle."""
    tenant = (env.get("TEAMS_TENANT_ID") or "").strip()
    client = (env.get("TEAMS_CLIENT_ID") or "").strip()
    secret = (env.get("TEAMS_CLIENT_SECRET") or "").strip()
    teams = _parse_ids(env.get("TEAMS_TEAMS") or "")
    if not tenant or not client or not secret or not teams:
        return None
    channels = _parse_ids(env.get("TEAMS_CHANNELS") or "")
    lookback = _positive_int(env.get("TEAMS_LOOKBACK_DAYS"), DEFAULT_LOOKBACK_DAYS)
    cap = _positive_int(env.get("TEAMS_MAX_MESSAGES"), DEFAULT_MAX_MESSAGES)
    return TeamsSource(tenant, client, secret, teams, channels, lookback, cap)