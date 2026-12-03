"""Коннектор YouTrack (youtrack.example.com, REST API 2023.1+, JSON с `$`-ссылками).

env: YOUTRACK_URL (по умолчанию https://youtrack.example.com), YOUTRACK_TOKEN —
permanent-токен, ТОЛЬКО из окружения; без токена источник не создаётся.
YOUTRACK_PROJECT (shortName проекта, например `PROJ`) и YOUTRACK_QUERY (по умолчанию
"project:<project>") — чем именно ограничивать выборку.
Аутентификация — заголовок `Authorization: Bearer <token>`
(на этой сборке X-YouTrack-Access-Token не работает).

Загружается один список задач (`GET /api/issues` с `fields`+`format=json`,
комментарии — сразу в том же fields), плюс разбор customFields по значениям.
Инкрементальность — на стороне индексатора: state.json ключ
`youtrack:<host>`, sha256 текста задачи.
"""
import json
import re
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from typing import Iterator

from .base import USER_AGENT, Doc, Source
from .registry import register_source

DEFAULT_URL = "https://youtrack.example.com"
DEFAULT_PROJECT = "SHORTNAME"  # shortName проекта в YouTrack (задачи вида NN-1); задайте своим
REQUEST_TIMEOUT = 30
PAGE_SIZE = 50          # max на запрос REST v1
MAX_ISSUES = 2000       # страховка от бесконечной пагинации
MAX_COMMENTS = 10       # последних комментариев в текст задачи

# Разворачиваем ровно то, что нужно для payload/meta; лишнее YouTrack не отдаёт.
# Поля `updated`/`created`/`numberInProject` — официальные имена REST v1; на этой
# сборке `updatedAt`/`createdAt`/`number`/`readableNumber` в fields не разворачиваются.
FIELDS = (
    "id,numberInProject,summary,description,updated,created,"
    "project(name,shortName),projectCustomFields(value(name)),"
    "tags(name),state(name),"
    "comments(text,createdAt,updatedAt,author(login)),"
    "customFields(name,value(name,localization,presentation),$type)"
)

HTML_TAG_RE = re.compile(r"<[^>]+>")
WS_RE = re.compile(r"[ \t\u00a0]+")


def _iso(ts) -> str:
    """unix-мс в ISO8601 UTC для humans-readable строк и meta."""
    if not isinstance(ts, (int, float)):
        return ""
    return datetime.fromtimestamp(ts / 1000, tz=timezone.utc).strftime("%Y-%m-%d %H:%M UTC")


def _ts(issue: dict, camel: str, lower: str) -> int:
    """Метка времени задачи: на этой сборке fields разворачивает `updated`/`created`,
    а `updatedAt`/`createdAt` — только внутри comments."""
    for key in (camel, lower):
        val = issue.get(key)
        if isinstance(val, (int, float)):
            return int(val)
    return 0


def _clean(text: str) -> str:
    """YouTrack description/comments приходят HTML-ish: режем теги и \u00a0."""
    text = HTML_TAG_RE.sub(" ", text or "")
    text = text.replace("\u00a0", " ").replace("&nbsp;", " ")
    text = text.replace("&lt;", "<").replace("&gt;", ">").replace("&amp;", "&")
    lines = [WS_RE.sub(" ", ln).strip() for ln in text.splitlines()]
    return "\n".join(ln for ln in lines if ln)


def _values(field_val) -> list[str]:
    """Значение customField -> список человекочитаемых строк.

    JSON YouTrack отдаёт либо объект с `$type`, либо список, либо `$link`-ссылку
    `{"$type": "$link", "$value": "<id>"}` — её мы не разворачиваем (поэтому
    в fields запрошены name/localization/presentation).
    """
    if field_val is None:
        return []
    vals = field_val if isinstance(field_val, list) else [field_val]
    out = []
    for v in vals:
        if isinstance(v, dict):
            if v.get("$type") == "$link":
                continue  # нераскрытая ссылка — не светим id в payload
            s = v.get("localization") or v.get("name") or v.get("presentation") or ""
        else:
            s = str(v)
        if s:
            out.append(s)
    return out


class YouTrackSource(Source):
    name = "youtrack"
    kind = "issue"

    def __init__(self, base_url: str, token: str, project: str, query: str = ""):
        self.base = base_url.rstrip("/")
        self.host = urllib.parse.urlparse(self.base).netloc
        self.slug = self.host
        self.project = project
        self.token = token  # только в памяти; в логи/исключения не попадает
        # По-умолчанию — весь проект. Сортировку этот билд YouTrack в query не
        # принимает ("sort by ..." даёт пустую выборку без ошибки), поэтому порядок
        # берём серверный по умолчанию; инкрементальность — по sha256 на индексаторе.
        self.query = (query or f"project:{self.project}").strip()
        self._issues: list[dict] = []

    # ------------------------------------------------------------- HTTP

    def _get(self, path: str, params: dict) -> dict:
        url = f"{self.base}{path}?{urllib.parse.urlencode(params)}"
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
            # тело YouTrack иногда содержит echo запроса — не печатаем его вовсе
            raise RuntimeError(f"YouTrack {path}: HTTP {e.code}") from None
        except (urllib.error.URLError, TimeoutError, OSError) as e:
            reason = getattr(e, "reason", e)
            raise RuntimeError(f"YouTrack {path}: {reason}") from None
        try:
            return json.loads(raw) if raw else {}
        except json.JSONDecodeError:
            raise RuntimeError(f"YouTrack {path}: ответ не JSON (len={len(raw)})") from None

    # ------------------------------------------------------------- sync

    def sync(self) -> None:
        """Список задач проекта, отсортированный по обновлению (старые — дальше)."""
        issues: list[dict] = []
        start = 0
        query = self.query
        while start < MAX_ISSUES:
            page = self._get(
                "/api/issues",
                {"query": query, "fields": FIELDS, "format": "json", "start": start, "max": PAGE_SIZE},
            )
            if not isinstance(page, list):
                # YouTrack отвечает объект с message, когда запрос неверный
                msg = page.get("error") or page.get("message") or str(page)[:200]
                raise RuntimeError(f"YouTrack /api/issues: {msg}")
            issues.extend(page)
            if len(page) < PAGE_SIZE:
                break
            start += PAGE_SIZE
        self._issues = issues
        print(f"[youtrack:{self.slug}] задач получено: {len(self._issues)}", flush=True)

    # ---------------------------------------------------------- documents

    def documents(self) -> Iterator[Doc]:
        for issue in self._issues:
            number = issue.get("readableNumber") or ""
            if not number:  # на этой сборке readableNumber в fields не разворачивается
                project = issue.get("project") or {}
                short = project.get("shortName") or self.project
                num = issue.get("numberInProject") or issue.get("number") or "?"
                number = f"{short}-{num}"
            yield self._doc(number, issue)

    def _doc(self, number: str, issue: dict) -> Doc:
        project = issue.get("project") or {}
        space = project.get("shortName") or self.project
        summary = _clean(issue.get("summary", "")) or number

        cf = {}
        for c in issue.get("customFields") or []:
            if isinstance(c, dict) and c.get("name"):
                cf[c["name"]] = _values(c.get("value"))

        # State в этом билде YouTrack живёт в customFields ("State"), поле `state`
        # в fields не разворачивается — берём и то, и другое.
        state_name = ((issue.get("state") or {}).get("name")) or (cf.get("State") or [""])[0]
        tags = [t.get("name", "") for t in issue.get("tags") or [] if isinstance(t, dict)]
        tags = [t for t in tags if t]

        comments = [c for c in issue.get("comments") or [] if isinstance(c, dict)]
        comments.sort(key=lambda c: c.get("updatedAt") or c.get("createdAt") or 0)
        comments = comments[-MAX_COMMENTS:]

        parts = [
            f"{number} — {summary}",
            (
                f"Статус: {state_name or '—'} | Приоритет: {', '.join(cf.get('Priority', [])) or '—'}"
                f" | Severity: {', '.join(cf.get('Severity', [])) or '—'}"
            ),
            f"Теги: {', '.join(tags) if tags else '—'}",
            f"Создано: {_iso(_ts(issue, 'createdAt', 'created')) or '—'}"
            f" | Обновлено: {_iso(_ts(issue, 'updatedAt', 'updated')) or '—'}",
        ]
        description = _clean(issue.get("description", ""))
        if description:
            parts.append("Описание:\n" + description)
        if comments:
            lines = []
            for c in comments:
                author = ((c.get("author") or {}).get("login")) or "?"
                when = _iso(c.get("updatedAt") or c.get("createdAt"))
                text = _clean(c.get("text", ""))
                if text:
                    lines.append(f"[{when} {author}] {text}")
            if lines:
                parts.append(f"Комментарии (последние {len(lines)}):\n" + "\n".join(lines))
        text = "\n\n".join(parts)

        meta = {
            "status": state_name,
            "priority": cf.get("Priority", []),
            "severity": cf.get("Severity", []),
            "tags": tags,
            "updated": _ts(issue, "updatedAt", "updated"),
            "created": _ts(issue, "createdAt", "created"),
            "custom": {k: v for k, v in cf.items() if v},
        }
        return Doc(
            id=number,
            title=summary,
            url=f"{self.base}/{number}",
            text=text,
            space=space,
            kind=self.kind,
            meta=meta,
        )


@register_source("youtrack")
def create(env: dict) -> YouTrackSource | None:
    """Гейт: нет YOUTRACK_TOKEN — источника нет."""
    token = (env.get("YOUTRACK_TOKEN") or "").strip()
    if not token:
        return None
    url = (env.get("YOUTRACK_URL") or "").strip() or DEFAULT_URL
    project = (env.get("YOUTRACK_PROJECT") or "").strip() or DEFAULT_PROJECT
    query = (env.get("YOUTRACK_QUERY") or "").strip()
    return YouTrackSource(url, token, project, query)
