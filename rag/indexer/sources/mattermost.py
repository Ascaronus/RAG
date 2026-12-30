"""Mattermost connector (self-hosted Mattermost, REST API v4).

env: MATTERMOST_URL — base URL of the server (required); MATTERMOST_TOKEN —
bot or personal access token (required; sent as `Authorization: Bearer
<TOKEN>`); MATTERMOST_CHANNELS (optional) — comma-separated channel display
names; empty = every channel the token sees (the public ones); the filter is
a case-insensitive display_name match among the listed channels.

Indexes the ROOT messages of the (optionally name-filtered) channels: one
document per message ("--- author @ timestamp ---" + the message text).
Thread replies (non-empty root_id) are NOT indexed — a documented v1
limitation. Team and author names are looked up by id once and cached; a
failed lookup falls back to the id and never breaks the channel. Page-param
pagination (page=N, per_page=200), caps: MAX_CHANNELS=100 channels,
MAX_MESSAGES_PER_CHANNEL=500 root messages, MAX_DOC_CHARS=40000 per document.

Auth errors (401/403) abort the cycle with a clear message; a channel that
answers 404 (gone or not visible to the token) is logged and skipped — the
cycle continues and the prune is not blocked; everything else is transient
and collected — documents() raises at the end, the prune is blocked.
Incrementality — on the indexer side: sha256 of the message text
(state.json key `mattermost:<host>`).

Caps (module constants): MAX_CHANNELS=100, MAX_MESSAGES_PER_CHANNEL=500,
MAX_POSTS_PAGES=50, MAX_CHANNELS_PAGES=25, TITLE_CHARS=80,
MAX_DOC_CHARS=40000, PAGE_SIZE=200.
"""
import json
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from typing import Iterator

from .base import USER_AGENT, Doc, Source, to_unix_ts
from .registry import register_source

REQUEST_TIMEOUT = 30
PAGE_SIZE = 200                 # per_page for the channels/posts endpoints
MAX_CHANNELS = 100              # insurance cap on the channel walk
MAX_MESSAGES_PER_CHANNEL = 500  # insurance cap on root messages per channel
MAX_POSTS_PAGES = 50            # insurance: MAX_POSTS_PAGES * PAGE_SIZE posts
MAX_CHANNELS_PAGES = 25         # insurance: full pages of malformed channels
TITLE_CHARS = 80                # the message preview length in the title
MAX_DOC_CHARS = 40000           # state.json protection: same limit as gitlab/kiwi/web


class MattermostAuthError(RuntimeError):
    """401/403: wrong MATTERMOST_TOKEN — retrying is pointless, the source
    is down."""


class MattermostNotFound(RuntimeError):
    """404: the channel is gone or not visible to the token — a deterministic
    skip (the cycle continues, the prune is not blocked)."""


def _iso_timestamp(create_at) -> str:
    """Mattermost create_at is epoch milliseconds -> UTC ISO-8601; "" when
    absent or malformed."""
    try:
        ms = int(create_at)
    except (TypeError, ValueError):
        return ""
    if ms <= 0:
        return ""
    return datetime.fromtimestamp(ms / 1000, tz=timezone.utc).isoformat()


class MattermostSource(Source):
    name = "mattermost"
    kind = "message"

    def __init__(self, base_url: str, token: str, channels: list[str]):
        self.base = base_url.rstrip("/")
        self.token = token  # memory only; never enters logs/exceptions
        self.channels = channels
        self._filter = {c.lower() for c in channels}
        host = urllib.parse.urlparse(self.base).netloc
        if not host:
            # a scheme-less MATTERMOST_URL still yields a usable slug
            host = urllib.parse.urlparse("https://" + self.base).netloc
        self.slug = host
        self._docs: list[Doc] = []
        self._errors: list[str] = []
        self._teams: dict[str, str] = {}   # team_id -> display name (cache)
        self._users: dict[str, str] = {}   # user_id -> display name (cache)

    # ------------------------------------------------------------- HTTP

    def _request(self, path: str, params: dict | None = None) -> str:
        """GET <base><path>; returns the body text.

        Error — RuntimeError only with the code/reason (the server body may
        echo the request — we never print it). 401/403 — MattermostAuthError;
        404 — MattermostNotFound (deterministic skip).
        """
        url = f"{self.base}{path}"
        if params:
            url = f"{url}?{urllib.parse.urlencode(params)}"
        req = urllib.request.Request(url, headers={
            "Authorization": f"Bearer {self.token}",
            "Accept": "application/json",
            "User-Agent": USER_AGENT,
        })
        try:
            with urllib.request.urlopen(req, timeout=REQUEST_TIMEOUT) as r:
                body = r.read().decode(errors="replace")
        except urllib.error.HTTPError as e:
            if e.code in (401, 403):
                raise MattermostAuthError(
                    f"Mattermost: HTTP {e.code} — access denied, "
                    f"check MATTERMOST_TOKEN"
                ) from None
            if e.code == 404:
                raise MattermostNotFound(f"Mattermost {path}: HTTP 404") from None
            raise RuntimeError(f"Mattermost {path}: HTTP {e.code}") from None
        except (urllib.error.URLError, TimeoutError, OSError) as e:
            reason = getattr(e, "reason", e)
            raise RuntimeError(f"Mattermost {path}: {reason}") from None
        return body

    def _get_json(self, path: str, params: dict | None = None):
        body = self._request(path, params)
        try:
            return json.loads(body) if body else {}
        except json.JSONDecodeError:
            raise RuntimeError(
                f"Mattermost {path}: response is not JSON (len={len(body)})") from None

    # -------------------------------------------------------------- lists

    def _list_channels(self) -> list[dict]:
        """The channels the token sees: /api/v4/channels, page params.

        Guarded by MAX_CHANNELS_PAGES: a server answering full pages of
        malformed entries must not spin forever.
        """
        channels: list[dict] = []
        for page in range(MAX_CHANNELS_PAGES):
            batch = self._get_json("/api/v4/channels",
                                   {"page": page, "per_page": PAGE_SIZE})
            if not isinstance(batch, list):
                raise RuntimeError("Mattermost channels: unexpected response")
            batch = [c for c in batch if isinstance(c, dict)]
            channels.extend(batch)
            if len(batch) < PAGE_SIZE or len(channels) >= MAX_CHANNELS:
                break
        if len(channels) > MAX_CHANNELS:
            print(f"[mattermost:{self.slug}] channel cap {MAX_CHANNELS} reached "
                  f"({len(channels)} found)", flush=True)
            channels = channels[:MAX_CHANNELS]
        return channels

    def _channel_posts(self, channel_id: str) -> list[dict]:
        """The root messages of one channel (thread replies skipped — a v1
        limitation), newest first as the API returns them, capped by
        MAX_MESSAGES_PER_CHANNEL and guarded by MAX_POSTS_PAGES."""
        posts: list[dict] = []
        for page in range(MAX_POSTS_PAGES):
            data = self._get_json(f"/api/v4/channels/{channel_id}/posts",
                                  {"page": page, "per_page": PAGE_SIZE})
            if not isinstance(data, dict):
                raise RuntimeError(
                    f"Mattermost channel {channel_id}: unexpected posts response")
            order = data.get("order")
            post_map = data.get("posts")
            if not isinstance(order, list) or not isinstance(post_map, dict):
                raise RuntimeError(
                    f"Mattermost channel {channel_id}: unexpected posts response")
            for post_id in order:
                post = post_map.get(post_id)
                if not isinstance(post, dict):
                    continue
                if str(post.get("root_id") or ""):
                    continue  # thread reply — not indexed (v1 limitation)
                posts.append(post)
                if len(posts) >= MAX_MESSAGES_PER_CHANNEL:
                    posts = posts[:MAX_MESSAGES_PER_CHANNEL]
                    print(f"[mattermost:{self.slug}] channel {channel_id}: "
                          f"message cap {MAX_MESSAGES_PER_CHANNEL} reached",
                          flush=True)
                    return posts
            if len(order) < PAGE_SIZE:
                break
        return posts

    # ------------------------------------------------------------ lookups

    def _team_name(self, team_id: str) -> str:
        """Team display name, cached; a failed lookup falls back to the id
        (best effort: never breaks the channel)."""
        if team_id not in self._teams:
            name = ""
            try:
                data = self._get_json(f"/api/v4/teams/{team_id}")
                if isinstance(data, dict):
                    name = str(data.get("display_name") or "")
            except RuntimeError as e:
                print(f"[mattermost:{self.slug}] team lookup {team_id}: {e} "
                      f"— falling back to the id", flush=True)
            self._teams[team_id] = name or team_id
        return self._teams[team_id]

    def _user_name(self, user_id: str) -> str:
        """Author display name, cached; a failed lookup falls back to the id
        (best effort: never breaks the channel)."""
        if user_id not in self._users:
            name = ""
            try:
                data = self._get_json(f"/api/v4/users/{user_id}")
                if isinstance(data, dict):
                    first = str(data.get("first_name") or "").strip()
                    last = str(data.get("last_name") or "").strip()
                    name = (f"{first} {last}".strip()
                            or str(data.get("username") or ""))
            except RuntimeError as e:
                print(f"[mattermost:{self.slug}] user lookup {user_id}: {e} "
                      f"— falling back to the id", flush=True)
            self._users[user_id] = name or user_id
        return self._users[user_id]

    # --------------------------------------------------------------- text

    def _doc(self, channel: dict, post: dict) -> Doc | None:
        """One root message -> Doc; None when it carries no text (empty
        messages are not indexed, same as the other chat connectors)."""
        post_id = str(post.get("id") or "").strip()
        message = str(post.get("message") or "").strip()
        if not post_id or not message:
            return None
        display = str(channel.get("display_name") or "").strip()
        if not display:
            display = str(channel.get("id") or "")
        team_id = str(post.get("team_id") or "").strip()
        team = self._team_name(team_id) if team_id else "unknown"
        user_id = str(post.get("user_id") or "").strip()
        author = self._user_name(user_id) if user_id else "unknown"
        ts = _iso_timestamp(post.get("create_at"))
        return Doc(
            id=post_id,
            title=f"{display}: {message[:TITLE_CHARS]}",
            url=f"{self.base}/{team}/pl/{post_id}",
            text=f"--- {author} @ {ts} ---\n{message}"[:MAX_DOC_CHARS],
            space=display,
            kind="message",
            meta={"channel": display, "team": team, "timestamp": ts},
            updated_ts=to_unix_ts(post.get("create_at")),
        )

    # --------------------------------------------------------------- sync

    def sync(self) -> None:
        """Channel walk (optional display-name filter) + root messages.

        Auth errors propagate (the cycle is skipped with a clear message); a
        channel answering 404 (gone or not visible to the token) is logged
        and skipped — the cycle continues and the prune is not blocked;
        transient failures are collected and block the prune at documents().
        """
        self._docs = []
        self._errors = []
        try:
            channels = self._list_channels()
        except MattermostAuthError:
            raise  # wrong credentials: the whole source is down
        except RuntimeError as e:
            self._errors.append(f"channel list: {e}")
            print(f"[mattermost:{self.slug}] channel list: {e} — temporary "
                  f"error", flush=True)
            channels = []
        if self._filter:
            wanted = [c for c in channels
                      if str(c.get("display_name") or "").lower() in self._filter]
            seen = {str(c.get("display_name") or "").lower() for c in wanted}
            for name in self.channels:
                if name.lower() not in seen:
                    print(f"[mattermost:{self.slug}] channel {name!r}: not "
                          f"found among the visible channels — skipped",
                          flush=True)
            channels = wanted
        n_msgs = 0
        for channel in channels:
            channel_id = str(channel.get("id") or "").strip()
            if not channel_id:
                continue
            display = str(channel.get("display_name") or "").strip() or channel_id
            try:
                posts = self._channel_posts(channel_id)
            except MattermostNotFound as e:
                print(f"[mattermost:{self.slug}] {display}: {e} — skipping "
                      f"channel", flush=True)
                continue
            except MattermostAuthError:
                raise
            except RuntimeError as e:
                self._errors.append(f"{display}: {e}")
                print(f"[mattermost:{self.slug}] {display}: {e} — temporary "
                      f"error", flush=True)
                continue
            for post in posts:
                doc = self._doc(channel, post)
                if doc is not None:
                    self._docs.append(doc)
                    n_msgs += 1
        print(f"[mattermost:{self.slug}] channels: {len(channels)}, "
              f"messages: {n_msgs}, errors: {len(self._errors)}", flush=True)

    # ---------------------------------------------------------- documents

    def documents(self) -> Iterator[Doc]:
        yield from self._docs
        if self._errors:
            # transient failures block the cycle's prune (sync.py: the walk is
            # not complete), so a network blip does not remove already indexed
            # messages
            preview = "; ".join(self._errors[:10])
            raise RuntimeError(
                f"mattermost: {len(self._errors)} message failures: {preview}")


@register_source("mattermost")
def create(env: dict) -> MattermostSource | None:
    """Gate: no MATTERMOST_URL or MATTERMOST_TOKEN — no source.
    MATTERMOST_CHANNELS is optional (empty = every visible channel)."""
    url = (env.get("MATTERMOST_URL") or "").strip()
    token = (env.get("MATTERMOST_TOKEN") or "").strip()
    if not url or not token:
        return None
    channels: list[str] = []
    for entry in (env.get("MATTERMOST_CHANNELS") or "").split(","):
        entry = entry.strip()
        if entry and entry not in channels:
            channels.append(entry)
    return MattermostSource(url, token, channels)
