"""Коннектор вложений YouTrack: файлы задач -> текст -> Doc (источник "youtrack-att").

Скачивает из вложений задач PDF/Office-документы (ТЗ, спецификации, договоры,
тест-спреды) и отдаёт индексатору как текст. Прочие типы (скриншоты PNG и т.п.)
пропускаются: OCR сканов и изображений — вне объёма задачи.

- Гейт: RAG_YT_ATTACHMENTS (1/on/true/yes) + YOUTRACK_TOKEN — без них источник
  не создаётся (как у youtrack/kiwi/web). YOUTRACK_URL/YOUTRACK_PROJECT/
  YOUTRACK_QUERY — те же, что у коннектора youtrack (тот же API, тот же проект).
- Извлечение — слой `extractors` (pypdf/python-docx/openpyxl/python-pptx,
  отдельный слой образа): PDF без текстового слоя (скан) — детерминированный
  пропуск с логом; битый файл — пропуск с логом; отсутствующая библиотека
  деградирует мягко (пропуск + сводный лог, ленивый импорт внутри экстрактора).
- URL вложений подписаны и живёт недолго: скачиваются сразу в цикле и НЕ
  сохраняются в payload и логи (в логах — только номер задачи и имя файла).
- Инкрементальность — на стороне индексатора: sha256 извлечённого текста
  (state.json ключ `youtrack-att:<host>`). Временные сбои (сеть, 5xx при
  скачивании) в конце documents() поднимают исключение — prune цикла
  блокируется, транзитная ошибка не снимает уже проиндексированные вложения;
  404/410 — вложение намеренно не отдаётся, его точки снимаются.
- Sweep в app.py фильтрует и по source: slug источника = хост и совпадает с
  youtrack-коннектором, без фильтра source один свип сносил бы точки другого.
- Секреты скрабит индексатор (scrub_secrets в app.py) до чанкования.

env: RAG_YT_ATTACHMENTS (пусто — источник выключен), YOUTRACK_URL,
YOUTRACK_TOKEN, YOUTRACK_PROJECT, YOUTRACK_QUERY.
"""
import json
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from typing import Iterator

from extractors import (
    MIN_CHARS,
    SUPPORTED_EXTS,
    ExtractorError,
    ExtractorUnavailable,
    NoTextLayer,
    available_exts,
    extract,
)

from .base import USER_AGENT, Doc, Source
from .registry import register_source
from .youtrack import DEFAULT_PROJECT, DEFAULT_URL

REQUEST_TIMEOUT = 30         # API-выборка задач
DOWNLOAD_TIMEOUT = 60        # скачивание файла
MAX_DOC_CHARS = 40000        # защита state.json: тот же предел, что у kiwi/web
MAX_ATT_BYTES = 8 * 1024 * 1024  # здравый предел вложения (как у веб-коннектора)
ATTEMPTS = 3
RETRY_BACKOFF_SECONDS = (1.0, 3.0)   # как у kiwi/web
RETRYABLE_STATUS = (502, 503, 504)   # оборванный gateway
GONE_STATUS = (404, 410)             # вложение удалено — его точки снимет индексатор
PAGE_SIZE = 50                # max на запрос REST v1 (как в youtrack.py)
MAX_ISSUES = 2000             # страховка от бесконечной пагинации (как в youtrack.py)
ENABLE_VALUES = {"1", "on", "true", "yes"}

# Разворачиваем ровно то, что нужно: номер задачи, проект и вложения
# (id/имя/mime/размер/url — url подписанный, живёт недолго, в payload не кладём).
FIELDS_ATT = (
    "id,numberInProject,project(name,shortName),"
    "attachments(id,name,mimeType,size,url)"
)


class _Gone(Exception):
    """Вложение удалено (404/410) — детерминированный пропуск."""


class _TooBig(Exception):
    """Файл больше предела — детерминированный пропуск."""


class _Transient(Exception):
    """Временный сбой скачивания (сеть/5xx после ретраев) — блокирует prune."""


class YouTrackAttSource(Source):
    name = "youtrack-att"
    kind = "attachment"

    def __init__(self, base_url: str, token: str, project: str, query: str = ""):
        self.base = base_url.rstrip("/")
        self.host = urllib.parse.urlparse(self.base).netloc
        # slug = хост, тот же что у youtrack-коннектора: sweep app.py различает
        # источники по паре payload.source (фильтр добавлен туда же).
        self.slug = self.host
        self.project = project
        self.token = token  # только в памяти; в логи/исключения/payload не попадает
        self.query = (query or f"project:{self.project}").strip()
        self._items: list[tuple[str, str, dict]] = []  # (номер, space, attachment)
        self._docs: list[Doc] = []
        self._errors: list[str] = []

    # ------------------------------------------------------------- HTTP

    def _get(self, path: str, params: dict):
        """GET к REST API задач; ошибка — RuntimeError только с кодом/причиной
        (тело YouTrack иногда содержит echo запроса — не печатаем его вовсе)."""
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
            raise RuntimeError(f"YouTrack {path}: HTTP {e.code}") from None
        except (urllib.error.URLError, TimeoutError, OSError) as e:
            reason = getattr(e, "reason", e)
            raise RuntimeError(f"YouTrack {path}: {reason}") from None
        try:
            return json.loads(raw) if raw else {}
        except json.JSONDecodeError:
            raise RuntimeError(f"YouTrack {path}: ответ не JSON (len={len(raw)})") from None

    def _retry_log(self, item: str, attempt: int, reason) -> None:
        delay = RETRY_BACKOFF_SECONDS[min(attempt - 1, len(RETRY_BACKOFF_SECONDS) - 1)]
        print(f"[youtrack-att:{self.slug}] {item}: {reason} — повтор {attempt + 1}/{ATTEMPTS} через {delay:.0f} c", flush=True)
        time.sleep(delay)

    def _download(self, item: str, url: str) -> bytes:
        """Скачивание тела вложения. URL подписанный — в логи не попадает:
        логируем только метку `item` (номер задачи/имя файла)."""
        attempt = 0
        while True:
            attempt += 1
            req = urllib.request.Request(url, headers={
                "Authorization": f"Bearer {self.token}",
                "User-Agent": USER_AGENT,
            })
            try:
                with urllib.request.urlopen(req, timeout=DOWNLOAD_TIMEOUT) as r:
                    body = r.read(MAX_ATT_BYTES + 1)
                if len(body) > MAX_ATT_BYTES:
                    raise _TooBig(f"больше предела {MAX_ATT_BYTES // (1024 * 1024)} MiB")
                return body
            except _TooBig:
                raise
            except urllib.error.HTTPError as e:
                # тело не читаем: в нём может быть эхо параметров — важен только код
                if e.code in GONE_STATUS:
                    raise _Gone(f"HTTP {e.code} — вложение удалено") from None
                if e.code in RETRYABLE_STATUS and attempt < ATTEMPTS:
                    self._retry_log(item, attempt, f"HTTP {e.code}")
                    continue
                raise _Transient(f"HTTP {e.code}") from None
            except (urllib.error.URLError, TimeoutError, OSError) as e:
                if attempt < ATTEMPTS:
                    self._retry_log(item, attempt, getattr(e, "reason", e))
                    continue
                raise _Transient(f"сетевой сбой: {getattr(e, 'reason', e)}") from None

    # -------------------------------------------------------------- sync

    def _number(self, issue: dict) -> str:
        """Человекочитаемый номер задачи: на этой сборке readableNumber в fields
        не разворачивается — собираем как в youtrack.py (<shortName>-<number>)."""
        number = issue.get("readableNumber") or ""
        if not number:
            project = issue.get("project") or {}
            short = project.get("shortName") or self.project
            num = issue.get("numberInProject") or issue.get("number") or "?"
            number = f"{short}-{num}"
        return number

    def _att_url(self, att: dict) -> str:
        url = str(att.get("url") or "").strip()
        if not url:
            return ""
        if url.startswith("/"):
            return self.base + url
        return url

    def sync(self) -> None:
        """Выборка задач с вложениями, скачивание и извлечение — всё за один вызов
        (как у веб-коннектора: documents() только отдаёт prepared-доки)."""
        self._items = []
        self._docs = []
        self._errors = []

        issues: list[dict] = []
        start = 0
        prev_ids: set[str] | None = None
        while start < MAX_ISSUES:
            page = self._get(
                "/api/issues",
                {"query": self.query, "fields": FIELDS_ATT, "format": "json",
                 "start": start, "max": PAGE_SIZE},
            )
            if not isinstance(page, list):
                msg = page.get("error") or page.get("message") or str(page)[:200]
                raise RuntimeError(f"YouTrack /api/issues: {msg}")
            # Защита от сборки, которая игнорирует start: она возвращает одну и ту
            # же выборку на каждый запрос (проверено: $skip/$top работают, start/max
            # нет). Идентичная страница второй раз — выборка получена полностью,
            # дальше крутить пагинацию бессмысленно (40 одинаковых запросов за цикл).
            ids = {str(i.get("id")) for i in page if isinstance(i, dict)}
            if prev_ids is not None and ids == prev_ids and page:
                print(f"[youtrack-att:{self.slug}] сервер вернул идентичную страницу "
                      f"— пагинация не поддерживается сборкой, стоп", flush=True)
                break
            prev_ids = ids
            issues.extend(page)
            if len(page) < PAGE_SIZE:
                break
            start += PAGE_SIZE

        seen: set[tuple[str, str]] = set()  # (номер, id вложения) — пагинация может пересекаться
        for issue in issues:
            if not isinstance(issue, dict):
                continue
            number = self._number(issue)
            project = issue.get("project") or {}
            space = project.get("shortName") or self.project
            for att in issue.get("attachments") or []:
                if not isinstance(att, dict) or not att.get("name"):
                    continue
                key = (number, str(att.get("id") or att.get("name")))
                if key in seen:
                    continue
                seen.add(key)
                self._items.append((number, space, att))
        with_att = len({n for n, _, _ in self._items})
        print(f"[youtrack-att:{self.slug}] задач с вложениями: {with_att}, файлов: {len(self._items)}", flush=True)

        counts = {"ok": 0, "scan": 0, "empty": 0, "gone": 0, "big": 0,
                  "unreadable": 0, "unsupported": 0, "noextractor": 0, "error": 0}
        skipped_types: dict[str, int] = {}
        noextractor: dict[str, int] = {}
        avail = available_exts()

        for number, space, att in self._items:
            name = str(att.get("name") or "")
            item = f"{number}/{name}"
            ext = ("." + name.rsplit(".", 1)[-1].lower()) if "." in name else ""
            if ext not in SUPPORTED_EXTS:
                counts["unsupported"] += 1
                skipped_types[ext or "(без расширения)"] = skipped_types.get(ext or "(без расширения)", 0) + 1
                continue
            if ext not in avail:
                counts["noextractor"] += 1
                noextractor[ext] = noextractor.get(ext, 0) + 1
                continue
            size = att.get("size")
            if isinstance(size, (int, float)) and size > MAX_ATT_BYTES:
                counts["big"] += 1
                print(f"[youtrack-att:{self.slug}] {item}: больше предела {MAX_ATT_BYTES // (1024 * 1024)} MiB — пропуск", flush=True)
                continue

            url = self._att_url(att)
            if not url:
                counts["unreadable"] += 1
                print(f"[youtrack-att:{self.slug}] {item}: у вложения нет url — пропуск", flush=True)
                continue
            try:
                body = self._download(item, url)
            except _Gone as e:
                counts["gone"] += 1
                print(f"[youtrack-att:{self.slug}] {item}: {e}, точки будут сняты", flush=True)
                continue
            except _TooBig as e:
                counts["big"] += 1
                print(f"[youtrack-att:{self.slug}] {item}: {e} — пропуск", flush=True)
                continue
            except _Transient as e:
                counts["error"] += 1
                self._errors.append(f"{item}: {e}")
                print(f"[youtrack-att:{self.slug}] {item}: {e} — временная ошибка", flush=True)
                continue

            try:
                text = extract(body, name).strip()
            except NoTextLayer as e:
                counts["scan"] += 1
                print(f"[youtrack-att:{self.slug}] {item}: {e} — пропуск", flush=True)
                continue
            except ExtractorUnavailable as e:
                counts["noextractor"] += 1
                noextractor[ext] = noextractor.get(ext, 0) + 1
                print(f"[youtrack-att:{self.slug}] {item}: {e}", flush=True)
                continue
            except ExtractorError as e:
                counts["unreadable"] += 1
                print(f"[youtrack-att:{self.slug}] {item}: файл не читается ({e}) — пропуск", flush=True)
                continue
            if len(text) < MIN_CHARS:
                counts["empty"] += 1
                print(f"[youtrack-att:{self.slug}] {item}: пустой документ — пропуск", flush=True)
                continue

            parts = [f"{number} — {name}", text]
            self._docs.append(Doc(
                id=f"{number}/{att.get('id')}",
                title=name,
                url=f"{self.base}/{number}",
                text="\n\n".join(parts)[:MAX_DOC_CHARS],
                space=space,
                kind=self.kind,
                meta={
                    "issue": number,
                    "attachment_id": att.get("id"),
                    "name": name,
                    "mime": att.get("mimeType") or "",
                    "size": att.get("size"),
                    "extractor": ext.lstrip("."),
                    "chars": len(text),
                    "fetched": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                },
            ))
            counts["ok"] += 1

        summary = (
            f"[youtrack-att:{self.slug}] проиндексировано {counts['ok']}, сканов {counts['scan']}, "
            f"пустых {counts['empty']}, удалённых {counts['gone']}, oversized {counts['big']}, "
            f"нечитаемых {counts['unreadable']}, других типов {counts['unsupported']}, "
            f"без экстрактора {counts['noextractor']}, ошибок {counts['error']}"
        )
        print(summary, flush=True)
        if skipped_types:
            detail = ", ".join(f"{k}×{v}" for k, v in sorted(skipped_types.items()))
            print(f"[youtrack-att:{self.slug}] пропущенные типы (OCR вне объёма): {detail}", flush=True)
        if noextractor:
            detail = ", ".join(f"{k}×{v}" for k, v in sorted(noextractor.items()))
            print(f"[youtrack-att:{self.slug}] нет библиотеки экстрактора: {detail} — мягкая деградация", flush=True)

    def documents(self) -> Iterator[Doc]:
        yield from self._docs
        if self._errors:
            # временные сбои блокируют prune цикла (app.py: complete=False), поэтому
            # сетевой сбой или протухшая сессия не снимают уже проиндексированные вложения.
            # 404/410 ошибками не считаются: их точки снимаются намеренно.
            preview = "; ".join(self._errors[:10])
            raise RuntimeError(
                f"временных сбоев при скачивании вложений: {len(self._errors)} ({preview})"
            )


@register_source("youtrack-att")
def create(env: dict) -> YouTrackAttSource | None:
    """Гейт: RAG_YT_ATTACHMENTS не включён или нет YOUTRACK_TOKEN — источника нет."""
    toggle = (env.get("RAG_YT_ATTACHMENTS") or "").strip().lower()
    if toggle not in ENABLE_VALUES:
        return None
    token = (env.get("YOUTRACK_TOKEN") or "").strip()
    if not token:
        return None
    url = (env.get("YOUTRACK_URL") or "").strip() or DEFAULT_URL
    project = (env.get("YOUTRACK_PROJECT") or "").strip() or DEFAULT_PROJECT
    query = (env.get("YOUTRACK_QUERY") or "").strip()
    return YouTrackAttSource(url, token, project, query)
