"""Коннектор веб-страниц: белый список URL -> основной текст -> Doc.

Принцип обхода (план расширения источников): только белый список (RAG_WEB_URLS, через
запятую) и только внутри хоста/префикса путей из списка — произвольный
краулинг запрещён. Основной текст извлекает trafilatura (отдельный слой
образа; без неё источник деградирует мягко — пропуск + лог, см. sync()).

- robots.txt соблюдается (Disallow из блоков User-agent: *); если robots.txt
  недоступен (401/403/404/сеть) — обход разрешается с предупреждением: это
  свои сервисы, многие за auth.
- HTTP Basic-auth поддерживается: RAG_WEB_USER/RAG_WEB_PASSWORD уходят только
  заголовком Authorization и никогда не попадают в логи, исключения и индекс
  (креды в URL обрезаются на входе).
- SPA-оболочки за логином (админ-панели вроде Portainer/pgAdmin) отдают
  пустую оболочку: страница с извлечённым текстом короче RAG_WEB_MIN_CHARS
  логируется как «пустая страница» и пропускается — мусор в корпус не попадает.
- Инкрементальность — на стороне индексатора: sha256 извлечённого текста
  (state.json). Временные сбои (5xx, таймауты, неверные креды) блокируют prune
  цикла, чтобы транзитная ошибка не снимала уже проиндексированные страницы;
  404/410 намеренно не отдаются — их точки снимаются.
- Секреты скрабит индексатор (scrub_secrets в app.py) до чанкования.

env: RAG_WEB_URLS (пусто — источник выключен), RAG_WEB_USER, RAG_WEB_PASSWORD,
RAG_WEB_MIN_CHARS (по умолчанию 200). Пример белого списка:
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
MAX_DOC_CHARS = 40000           # защита от раздутого state.json: текст сверх — не храним
MAX_BODY_BYTES = 8 * 1024 * 1024  # здравый предел: больше — это лог-файл, а не страница
ATTEMPTS = 3
RETRY_BACKOFF_SECONDS = (1.0, 3.0)   # как у kiwi
RETRYABLE_STATUS = (502, 503, 504)   # оборванный gateway
GONE_STATUS = (404, 410)             # страница удалена — её точки снимет индексатор
TITLE_RE = re.compile(rb"<title[^>]*>(.*?)</title>", re.IGNORECASE | re.DOTALL)


class WebPageError(RuntimeError):
    """Временный сбой загрузки страницы (сеть, таймаут, слишком большой ответ)."""


class WebPagesSource(Source):
    name = "web"
    kind = "page"

    def __init__(self, urls: list[str], user: str, password: str, min_chars: int = 200):
        self.user = user
        self.password = password  # только в памяти; в логи/исключения/payload не попадает
        self.min_chars = min_chars
        self.seeds: list[str] = []
        seen: set[str] = set()
        for raw in urls:
            url = raw.strip().split("#", 1)[0].strip()  # fragment в запросе не бывает
            parts = urllib.parse.urlsplit(url)
            if parts.scheme not in ("http", "https"):
                print(f"[web] {raw}: неподдерживаемая схема, пропуск", flush=True)
                continue
            if parts.username or parts.password:
                # креды в URL утекли бы в payload.url и логи — режем, auth только заголовком.
                # В логе печатаем netloc БЕЗ userinfo и сам URL только после зачистки.
                hostport = parts.netloc.rsplit("@", 1)[-1]
                print(f"[web] {hostport}{parts.path}: userinfo в URL обрезан (креды — только заголовком)", flush=True)
                url = urllib.parse.urlunsplit((parts.scheme, hostport, parts.path, parts.query, ""))
            if url not in seen:
                seen.add(url)
                self.seeds.append(url)
        if not self.seeds:
            raise ValueError("в RAG_WEB_URLS нет валидных http(s) URL")
        # slug — netloc первого сида: ключ state.json и payload.repo (образец youtrack/kiwi).
        # При смене хоста в списке источник переиндексируется целиком, старые точки снимаются sweep'ом.
        self.slug = urllib.parse.urlparse(self.seeds[0]).netloc
        self._docs: list[Doc] = []
        self._errors: list[str] = []             # временные сбои: url + причина (без тел ответов)
        self._robots: dict[str, list[str]] = {}  # host -> префиксы Disallow

    # ----------------------------------------------------------- транспорт

    def _headers(self) -> dict[str, str]:
        headers = {"User-Agent": USER_AGENT}
        if self.user and self.password:
            token = base64.b64encode(f"{self.user}:{self.password}".encode()).decode()
            headers["Authorization"] = f"Basic {token}"
        return headers

    def _retry_log(self, url: str, attempt: int, reason: str) -> None:
        delay = RETRY_BACKOFF_SECONDS[min(attempt - 1, len(RETRY_BACKOFF_SECONDS) - 1)]
        print(f"[web:{self.slug}] {url}: {reason} — повтор {attempt + 1}/{ATTEMPTS} через {delay:.0f} c", flush=True)
        time.sleep(delay)

    def _get(self, url: str) -> tuple[int, str, bytes]:
        """GET с ретраями; возвращает (status, final_url, body). Исключение — только сетевой сбой."""
        attempt = 0
        while True:
            attempt += 1
            try:
                req = urllib.request.Request(url, headers=self._headers())
                with urllib.request.urlopen(req, timeout=REQUEST_TIMEOUT) as r:
                    body = r.read(MAX_BODY_BYTES + 1)
                    if len(body) > MAX_BODY_BYTES:
                        raise WebPageError(f"страница больше предела {MAX_BODY_BYTES // (1024 * 1024)} MiB")
                    return r.status, r.geturl(), body
            except urllib.error.HTTPError as e:
                # тело не читаем: в нём может быть эхо параметров — важен только код
                if e.code in RETRYABLE_STATUS and attempt < ATTEMPTS:
                    self._retry_log(url, attempt, f"HTTP {e.code}")
                    continue
                return e.code, url, b""
            except (urllib.error.URLError, TimeoutError, OSError) as e:
                if attempt < ATTEMPTS:
                    self._retry_log(url, attempt, getattr(e, "reason", e))
                    continue
                raise WebPageError(f"сетевой сбой: {getattr(e, 'reason', e)}") from None

    # -------------------------------------------------------------- robots

    @staticmethod
    def _parse_robots(text: str) -> list[str]:
        """Префиксы Disallow из блоков User-agent: * (упрощённый RFC 9309:
        префиксное совпадение по пути, без звёздочек и $). Пустой Disallow = всё разрешено."""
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
                # 401/403/404/сеть — robots.txt недоступен: разрешаем обход, но логируем (свои сервисы)
                print(f"[web:{self.slug}] {host}: robots.txt недоступен — обход разрешён (предупреждение)", flush=True)
            self._robots[host] = rules
        path = parts.path or "/"
        return any(path.startswith(rule) for rule in self._robots[host])

    # --------------------------------------------------------------- область

    @staticmethod
    def _in_scope(seed: str, final_url: str) -> bool:
        """Финальный URL внутри периметра сида: тот же хост и префикс пути сида.
        Путь сида "/docs" разрешает "/docs", "/docs/...", но не "/docsx"; корень — весь хост."""
        s = urllib.parse.urlsplit(seed)
        f = urllib.parse.urlsplit(final_url)
        if f.netloc.lower() != s.netloc.lower():
            return False
        prefix = s.path.rstrip("/")
        return not prefix or f.path == prefix or f.path.startswith(prefix + "/")

    # ------------------------------------------------------------ извлечение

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
        """Обработка одного сида; возвращает категорию: ok|empty|robots|gone|error."""
        if self._robots_disallow(seed):
            print(f"[web:{self.slug}] {seed}: robots.txt запретил, пропуск", flush=True)
            return "robots"
        try:
            status, final_url, body = self._get(seed)
        except WebPageError as e:
            self._errors.append(f"{seed}: {e}")
            print(f"[web:{self.slug}] {seed}: {e}", flush=True)
            return "error"
        if status in GONE_STATUS:
            print(f"[web:{self.slug}] {seed}: HTTP {status} — страница удалена, точки будут сняты", flush=True)
            return "gone"
        if status != 200:
            # 401/403 (неверные креды) и прочие коды — временные: prune цикла блокируется
            self._errors.append(f"{seed}: HTTP {status}")
            print(f"[web:{self.slug}] {seed}: HTTP {status} — временная ошибка", flush=True)
            return "error"
        if not self._in_scope(seed, final_url):
            # редирект увёл за периметр белого списка: не индексируем и не снимаем старые точки
            f = urllib.parse.urlsplit(final_url)
            self._errors.append(f"{seed}: редирект вне белого списка ({f.netloc}{f.path})")
            print(f"[web:{self.slug}] {seed}: редирект вне белого списка ({f.netloc}{f.path}), пропуск", flush=True)
            return "error"
        extracted = (trafilatura.extract(body, url=final_url) or "").strip()
        if len(extracted) < self.min_chars:
            # анти-цель коннектора: SPA-оболочки и админ-панели отдают пустой wrapper
            print(f"[web:{self.slug}] {final_url}: пустая страница (вероятно SPA-оболочка), пропуск", flush=True)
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
        # ЛЕНИВЫЙ импорт: пакет sources импортируется на старте индексатора, и
        # отсутствующая trafilatura не должна ронять весь индексатор — источник
        # деградирует мягко (app.py ловит исключение sync() и пропускает цикл).
        try:
            import trafilatura
        except ImportError:
            raise RuntimeError(
                "trafilatura не установлен — источник web пропускается (отдельный слой образа, см. indexer/Dockerfile)"
            ) from None
        self._docs = []
        self._errors = []
        self._robots = {}
        counts = {"ok": 0, "empty": 0, "robots": 0, "gone": 0, "error": 0}
        for seed in self.seeds:
            counts[self._process_seed(seed, trafilatura)] += 1
        print(
            f"[web:{self.slug}] загружено {counts['ok']}, пустых {counts['empty']}, "
            f"robots {counts['robots']}, удалённых {counts['gone']}, ошибок {counts['error']}",
            flush=True,
        )

    def documents(self) -> Iterator[Doc]:
        yield from self._docs
        if self._errors:
            # временные сбои блокируют prune цикла (app.py: complete=False), поэтому
            # 5xx или протухшие креды не снимают уже проиндексированные страницы.
            # 404/410 ошибками не считаются: их страницы намеренно не отдаются.
            preview = "; ".join(self._errors[:10])
            more = f"; и ещё {len(self._errors) - 10}" if len(self._errors) > 10 else ""
            raise RuntimeError(f"web: {len(self._errors)} стр. с временными ошибками: {preview}{more}")


@register_source("web")
def create(env: dict) -> WebPagesSource | None:
    """Гейт: нет RAG_WEB_URLS — источника нет."""
    urls = [u.strip() for u in (env.get("RAG_WEB_URLS") or "").split(",") if u.strip()]
    if not urls:
        return None
    user = (env.get("RAG_WEB_USER") or "").strip()
    password = (env.get("RAG_WEB_PASSWORD") or "").strip()
    min_chars = 200
    try:
        min_chars = int((env.get("RAG_WEB_MIN_CHARS") or "").strip() or 200)
    except ValueError:
        pass  # мусорное значение — дефолт
    return WebPagesSource(urls, user, password, min_chars)