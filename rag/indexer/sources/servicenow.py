"""ServiceNow connector (Table API, corporate ITSM platform).

env: SNOW_INSTANCE — base URL of the instance (required, e.g.
https://dev12345.service-now.com). Authentication is one of two schemes:
SNOW_USER + SNOW_PASSWORD (HTTP Basic, base64(user:password) in the
`Authorization: Basic` header) or SNOW_TOKEN (OAuth, `Authorization: Bearer`);
the gate needs the instance plus one scheme — when both are set, SNOW_TOKEN
wins. The secret exists in memory only: it never enters logs, exception texts
or the request payload.

Indexes the knowledge base articles (table kb_knowledge): GET
/api/now/table/kb_knowledge with sysparm_display_value=true and an explicit
field list; the HTML `text` column is stripped to plain text with the stdlib
html.parser (deterministic: block tags become line breaks, script/style
content is dropped, character references are unescaped, whitespace inside a
line is collapsed). Offset pagination (sysparm_limit=PAGE_SIZE,
sysparm_offset=N; the next page while a full page came back), cap
MAX_ARTICLES. Auth errors (401/403) abort the cycle with a clear message;
everything else is transient and collected — documents() raises at the end,
the prune is blocked (a partial walk must not delete indexed articles).
Incrementality — on the indexer side: sha256 of the article text
(state.json key `servicenow:<host>`).

Caps (module constants): MAX_ARTICLES=2000, PAGE_SIZE=100,
MAX_DOC_CHARS=40000, MAX_PAGES=100.
"""
import base64
import json
import re
import urllib.error
import urllib.parse
import urllib.request
from html.parser import HTMLParser
from typing import Iterator

from .base import USER_AGENT, Doc, Source, to_unix_ts
from .registry import register_source

REQUEST_TIMEOUT = 30
PAGE_SIZE = 100            # sysparm_limit per page
MAX_ARTICLES = 2000        # insurance against infinite pagination
MAX_DOC_CHARS = 40000      # state.json protection: same limit as gitlab/kiwi/web
MAX_PAGES = 100            # insurance: full pages of malformed rows

TABLE = "kb_knowledge"
FIELDS = ("sys_id,number,short_description,text,"
          "sys_updated_on,workflow_state")

# Block-level tags become line breaks; script/style/head content is dropped
_BLOCK_TAGS = {"p", "div", "br", "tr", "li", "ul", "ol", "table", "pre",
               "blockquote", "section", "article", "header", "footer",
               "h1", "h2", "h3", "h4", "h5", "h6"}
_SKIP_TAGS = {"script", "style", "head"}


class ServiceNowAuthError(RuntimeError):
    """401/403: wrong SNOW_USER/SNOW_PASSWORD or SNOW_TOKEN — retrying is
    pointless, the source is down."""


class _HtmlText(HTMLParser):
    """Deterministic HTML -> plain text: block tags become line breaks,
    script/style content is dropped, character references are unescaped
    (convert_charrefs), whitespace inside a line is collapsed."""

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self._parts: list[str] = []
        self._skip_depth = 0

    def handle_starttag(self, tag, attrs):
        if tag in _SKIP_TAGS:
            self._skip_depth += 1
        elif tag in _BLOCK_TAGS:
            self._parts.append("\n")

    def handle_endtag(self, tag):
        if tag in _SKIP_TAGS:
            if self._skip_depth:
                self._skip_depth -= 1
        elif tag in _BLOCK_TAGS:
            self._parts.append("\n")

    def handle_data(self, data):
        if not self._skip_depth:
            self._parts.append(data)

    def text(self) -> str:
        lines = []
        for line in "".join(self._parts).splitlines():
            line = re.sub(r"\s+", " ", line).strip()
            if line:
                lines.append(line)
        return "\n".join(lines)


def _html_to_text(html: str) -> str:
    """Strip HTML tags to deterministic plain text (stdlib only)."""
    parser = _HtmlText()
    parser.feed(html)
    parser.close()
    return parser.text()


class ServiceNowSource(Source):
    name = "servicenow"
    kind = "kb-article"

    def __init__(self, instance: str, mode: str, secret: str):
        self.instance = instance.rstrip("/")
        self._mode = mode       # "bearer" | "basic"
        self._secret = secret   # memory only; never enters logs/exceptions
        host = urllib.parse.urlparse(self.instance).netloc
        if not host:
            # a scheme-less SNOW_INSTANCE still yields a usable slug
            host = urllib.parse.urlparse("https://" + self.instance).netloc
        self.slug = host
        self._articles: list[dict] = []
        self._errors: list[str] = []

    def _auth_header(self) -> str:
        """The Authorization value: Bearer (OAuth) or Basic (user:password)."""
        if self._mode == "bearer":
            return f"Bearer {self._secret}"
        creds = base64.b64encode(self._secret.encode()).decode()
        return f"Basic {creds}"

    # ------------------------------------------------------------- HTTP

    def _request(self, path: str, params: dict | None = None) -> str:
        """GET <instance><path>; returns the body text.

        Error — RuntimeError only with the code/reason (the server body may
        echo the request — we never print it). 401/403 — ServiceNowAuthError.
        """
        url = f"{self.instance}{path}"
        if params:
            url = f"{url}?{urllib.parse.urlencode(params)}"
        req = urllib.request.Request(url, headers={
            "Authorization": self._auth_header(),
            "Accept": "application/json",
            "User-Agent": USER_AGENT,
        })
        try:
            with urllib.request.urlopen(req, timeout=REQUEST_TIMEOUT) as r:
                body = r.read().decode(errors="replace")
        except urllib.error.HTTPError as e:
            if e.code in (401, 403):
                raise ServiceNowAuthError(
                    f"ServiceNow: HTTP {e.code} — access denied, "
                    f"check SNOW_USER/SNOW_PASSWORD or SNOW_TOKEN"
                ) from None
            raise RuntimeError(f"ServiceNow {path}: HTTP {e.code}") from None
        except (urllib.error.URLError, TimeoutError, OSError) as e:
            reason = getattr(e, "reason", e)
            raise RuntimeError(f"ServiceNow {path}: {reason}") from None
        return body

    def _get_json(self, path: str, params: dict | None = None):
        body = self._request(path, params)
        try:
            return json.loads(body) if body else {}
        except json.JSONDecodeError:
            raise RuntimeError(
                f"ServiceNow {path}: response is not JSON (len={len(body)})") from None

    # -------------------------------------------------------------- walk

    def _walk(self) -> None:
        """Offset pagination over the kb_knowledge table, capped.

        Guarded by MAX_PAGES: a server answering full pages of malformed rows
        must not spin forever.
        """
        offset = 0
        for _ in range(MAX_PAGES):
            data = self._get_json(f"/api/now/table/{TABLE}", {
                "sysparm_display_value": "true",
                "sysparm_fields": FIELDS,
                "sysparm_limit": PAGE_SIZE,
                "sysparm_offset": offset,
            })
            rows = data.get("result") if isinstance(data, dict) else None
            if not isinstance(rows, list):
                raise RuntimeError(f"ServiceNow {TABLE}: unexpected response")
            self._articles.extend(r for r in rows if isinstance(r, dict))
            if len(self._articles) >= MAX_ARTICLES:
                print(f"[servicenow:{self.slug}] article cap {MAX_ARTICLES} "
                      f"reached ({len(self._articles)} fetched)", flush=True)
                self._articles = self._articles[:MAX_ARTICLES]
                break
            if len(rows) < PAGE_SIZE:
                break
            offset += PAGE_SIZE

    # --------------------------------------------------------------- sync

    def sync(self) -> None:
        """Offset-paginated kb_knowledge walk.

        Auth errors propagate (the cycle is skipped with a clear message); a
        transient page failure is collected and blocks the prune at
        documents() — the partial walk result is kept.
        """
        self._articles = []
        self._errors = []
        try:
            self._walk()
        except ServiceNowAuthError:
            raise  # wrong credentials: the whole source is down
        except RuntimeError as e:
            self._errors.append(f"kb articles walk: {e}")
            print(f"[servicenow:{self.slug}] {e} — temporary error", flush=True)
        print(f"[servicenow:{self.slug}] articles fetched: "
              f"{len(self._articles)}, errors: {len(self._errors)}", flush=True)

    # ---------------------------------------------------------- documents

    def _doc(self, row: dict) -> Doc | None:
        """One kb_knowledge row -> Doc; None when it carries no identity."""
        sys_id = str(row.get("sys_id") or "").strip()
        number = str(row.get("number") or "").strip()
        if not sys_id and not number:
            return None
        article_id = number or sys_id   # KB0000001, fallback: sys_id
        title = str(row.get("short_description") or "").strip() or article_id
        state = str(row.get("workflow_state") or "")
        updated = str(row.get("sys_updated_on") or "")
        body = _html_to_text(str(row.get("text") or ""))
        url = (f"{self.instance}/nav_to.do?uri=kb_article.do?sys_id={sys_id}"
               if sys_id else self.instance)
        parts = [article_id if title == article_id else f"{article_id} — {title}"]
        meta_bits = [bit for bit in (
            f"State: {state}" if state else "",
            f"Updated: {updated}" if updated else "",
        ) if bit]
        if meta_bits:
            parts += [" | ".join(meta_bits), ""]
        if body:
            parts += [body, ""]
        return Doc(
            id=article_id,
            title=title,
            url=url,
            text="\n".join(parts).strip()[:MAX_DOC_CHARS],
            space=state,
            kind="kb-article",
            meta={"state": state, "updated_at": updated, "sys_id": sys_id},
            # ServiceNow hands sys_updated_on without an offset (GMT by
            # instance default); a naive stamp is read as UTC
            updated_ts=to_unix_ts(row.get("sys_updated_on")),
        )

    def documents(self) -> Iterator[Doc]:
        for row in self._articles:
            doc = self._doc(row)
            if doc is not None:
                yield doc
        if self._errors:
            # a transient page failure blocks the cycle's prune (sync.py: the
            # walk is not complete), so a network blip does not remove
            # already indexed articles
            preview = "; ".join(self._errors[:10])
            raise RuntimeError(
                f"servicenow: {len(self._errors)} article failures: {preview}")


@register_source("servicenow")
def create(env: dict) -> ServiceNowSource | None:
    """Gate: the instance plus one auth scheme — the SNOW_USER/SNOW_PASSWORD
    pair or SNOW_TOKEN; when both are set, SNOW_TOKEN wins (Bearer is the
    unambiguous form)."""
    instance = (env.get("SNOW_INSTANCE") or "").strip()
    if not instance:
        return None
    token = (env.get("SNOW_TOKEN") or "").strip()
    if token:
        return ServiceNowSource(instance, "bearer", token)
    user = (env.get("SNOW_USER") or "").strip()
    password = (env.get("SNOW_PASSWORD") or "").strip()
    if user and password:
        return ServiceNowSource(instance, "basic", f"{user}:{password}")
    return None
