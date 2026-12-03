"""Коннектор Kiwi TCMS (tcms.example.com, 17.2) — чтение TestCase и TestRun.

Транспорт: JSON-RPC 2.0 на POST /json-rpc/ (эталон поведения — qa/tcms.py в
your-org/qa-automation, их qa.config не копируем, requests не тянем —
только urllib + http.cookiejar).

Особенности 17.2, проверенные на живом инстансе:
- авторизация только вызовом Auth.login(user, password); дальше Django держит
  сессионную cookie (CookieJar). Basic auth инстанс не принимает; неавторизованный
  вызов -> ошибка -32098 Authentication failed;
- params — позиционный список; именованные параметры отклоняются с -32602;
- методов TestCaseRun.* и TestRun.store_* нет (-32601), исполнения читают через
  TestExecution.filter/get;
- Cloudflare-tunnel обрывается 502/503/504 — ретраи только read-методов.

env: KIWI_URL (по умолчанию https://tcms.example.com), KIWI_USER, KIWI_PASSWORD.
Без user/password источник не создаётся. Пароль в логи и исключения не попадает.
"""
import json
import time
import urllib.error
import urllib.parse
import urllib.request
from http.cookiejar import CookieJar
from typing import Any, Iterator

from .base import USER_AGENT, Doc, Source
from .registry import register_source

DEFAULT_URL = "https://tcms.example.com"
REQUEST_TIMEOUT = 30
MAX_DOC_CHARS = 40000   # защита от раздутого state.json: текст сверх — не храним

AUTH_REQUIRED_CODE = -32098
METHOD_NOT_FOUND_CODE = -32601
READ_SUFFIXES = (".filter", ".get")   # только их можно повторять
ATTEMPTS_FOR_READS = 3
RETRY_BACKOFF_SECONDS = (1.0, 3.0)
RETRYABLE_STATUS = (502, 503, 504)   # оборванный Cloudflare-tunnel


class KiwiRpcError(RuntimeError):
    """Ошибка RPC: транспорт, HTTP или error в ответе JSON-RPC."""

    def __init__(self, message: str, code: int | None = None):
        super().__init__(message)
        self.code = code


class KiwiSource(Source):
    name = "kiwi"
    kind = "testcase"
    # один источник отдаёт документы двух kind-ов; индексатору нужен один state-ключ,
    # поэтому files хранит TestCase под "TC-<id>" и TestRun под "TR-<id>"
    multi_kind = True

    def __init__(self, base_url: str, user: str, password: str):
        self.base = base_url.rstrip("/")
        self.host = urllib.parse.urlparse(self.base).netloc
        self.slug = self.host
        self.user = user
        self.password = password  # только в памяти; в логи/исключения не попадает
        self._opener = urllib.request.build_opener(urllib.request.HTTPCookieProcessor(CookieJar()))
        self._request_id = 0
        self._logged_in = False
        self._lookup: dict[str, dict[int, str]] = {}
        self._cases: list[dict] = []
        self._runs: list[dict] = []

    # -------------------------------------------------------------- RPC

    def _round_trip(self, method: str, params: list) -> Any:
        self._request_id += 1
        payload = {
            "jsonrpc": "2.0",
            "id": self._request_id,
            "method": method,
            # id обязателен: без него TCMS считает запрос уведомлением и
            # отвечает 204 с пустым телом; params — позиционный список
            "params": params,
        }
        req = urllib.request.Request(
            f"{self.base}/json-rpc/",
            data=json.dumps(payload).encode(),
            headers={"Content-Type": "application/json", "User-Agent": USER_AGENT},
            method="POST",
        )
        try:
            with self._opener.open(req, timeout=REQUEST_TIMEOUT) as r:
                raw = r.read().decode(errors="replace")
                status = r.status
        except urllib.error.HTTPError as e:
            if e.code in RETRYABLE_STATUS:
                raise KiwiRpcError(f"Kiwi {method}: HTTP {e.code} (gateway)") from None
            # тело Kiwi может содержать echo параметров — печатаем только код
            raise KiwiRpcError(f"Kiwi {method}: HTTP {e.code}") from None
        except (urllib.error.URLError, TimeoutError, OSError) as e:
            raise KiwiRpcError(f"Kiwi {method}: {getattr(e, 'reason', e)}") from None
        if status == 204:
            raise KiwiRpcError(f"Kiwi {method}: 204 без тела")
        try:
            data = json.loads(raw) if raw else {}
        except json.JSONDecodeError:
            raise KiwiRpcError(f"Kiwi {method}: ответ не JSON (len={len(raw)})") from None
        error = data.get("error")
        if error:
            code = error.get("code")
            raise KiwiRpcError(f"Kiwi {method}: {error.get('message') or 'без описания'}", code)
        return data.get("result")

    def call(self, method: str, *params: Any) -> Any:
        """Позиционный вызов RPC-метода.

        При -32098 (сессионная cookie протухла) перелогинимся один раз и повторяем
        вызов; read-методы дополнительно ретраются после gateway-ошибок tunnel'а.
        """
        if not self._logged_in and method != "Auth.login":
            self.login()
        attempts = ATTEMPTS_FOR_READS if method.endswith(READ_SUFFIXES) else 1
        relogged = False
        attempt = 0
        while True:
            attempt += 1
            try:
                return self._round_trip(method, list(params))
            except KiwiRpcError as e:
                if e.code == AUTH_REQUIRED_CODE and method != "Auth.login" and not relogged:
                    relogged = True
                    self._logged_in = False
                    self.login()
                    continue
                if e.code is not None or attempt >= attempts:
                    raise
                delay = RETRY_BACKOFF_SECONDS[min(attempt - 1, len(RETRY_BACKOFF_SECONDS) - 1)]
                print(f"[kiwi:{self.slug}] {e} — повтор {attempt + 1}/{attempts} через {delay:.0f} c", flush=True)
                time.sleep(delay)

    def rows(self, model: str, query: dict | None = None) -> list[dict]:
        """<Model>.filter списком; пустой query обязателен — это {}."""
        return self.call(f"{model}.filter", query or {}) or []

    def login(self) -> None:
        """Auth.login — токен в ответе не нужен, важна сессионная cookie."""
        self._round_trip("Auth.login", [self.user, self.password])
        self._logged_in = True

    # ------------------------------------------------------------- sync

    def sync(self) -> None:
        """Справочники + TestCase + TestRun. Один набор запросов на цикл."""
        # справочники id -> name для space/meta; дёргаются редко и они маленькие
        for model in ("Product", "Category", "Priority", "TestPlan", "Build", "TestExecutionStatus"):
            try:
                self._lookup[model] = {r["id"]: r.get("name", "") for r in self.rows(model) if isinstance(r, dict)}
            except KiwiRpcError as e:
                print(f"[kiwi:{self.slug}] справочник {model}: {e}", flush=True)
                self._lookup[model] = {}
        self._cases = [r for r in self.rows("TestCase") if isinstance(r, dict)]
        self._runs = [r for r in self.rows("TestRun") if isinstance(r, dict)]
        print(f"[kiwi:{self.slug}] кейсов {len(self._cases)}, ранов {len(self._runs)}", flush=True)

    # ---------------------------------------------------------- documents

    def documents(self) -> Iterator[Doc]:
        for case in self._cases:
            yield self._case_doc(case)
        for run in self._runs:
            yield self._run_doc(run)

    def _name(self, model: str, pk) -> str:
        if not isinstance(pk, int):
            pk = (pk or {}).get("id") if isinstance(pk, dict) else None
        return self._lookup.get(model, {}).get(pk, "")

    def _case_doc(self, case: dict) -> Doc:
        cid = case.get("id", "?")
        summary = case.get("summary") or f"TC-{cid}"
        category = self._name("Category", case.get("category"))
        priority = self._name("Priority", case.get("priority"))
        parts = [
            f"TC-{cid} — {summary}",
            f"Категория: {category or '—'} | Приоритет: {priority or '—'}",
            f"Автоматизирован: {'да' if case.get('is_automated') else 'нет'}"
            f" | Активен: {'да' if case.get('is_active') else 'нет'}"
            f" | Подтверждён: {'да' if case.get('is_confirmed') else 'нет'}",
        ]
        for label, key in (
            ("Текст кейса", "text"), ("Скрипт", "script"),
            ("Подготовка", "setup"), ("Шаги", "action"), ("Ожидаемый результат", "expected"),
        ):
            value = (case.get(key) or "").strip()
            if value:
                parts.append(f"{label}:\n{value}")
        return Doc(
            id=f"TC-{cid}",
            title=summary,
            url=f"{self.base}/testCase/{cid}",
            text="\n\n".join(parts)[:MAX_DOC_CHARS],
            space=category,
            kind="testcase",
            meta={
                "is_automated": case.get("is_automated"),
                "is_active": case.get("is_active"),
                "is_confirmed": case.get("is_confirmed"),
                # в Kiwi 17 поля case_status нет — берём, если инстанс его вернёт
                "case_status": case.get("case_status"),
                "priority": priority,
                "category": category,
                "product": self._name("Product", case.get("product")),
                "dt_modified": case.get("dt_modified") or case.get("last_updated") or "",
            },
        )

    def _run_doc(self, run: dict) -> Doc:
        rid = run.get("id", "?")
        summary = run.get("summary") or f"TR-{rid}"
        plan = self._name("TestPlan", run.get("plan"))
        build = self._name("Build", run.get("build"))
        parts = [
            f"TR-{rid} — {summary}",
            f"План: {plan or '—'} | Сборка: {build or '—'}"
            f" | Продукт: {self._name('Product', run.get('product')) or '—'}",
        ]
        notes = (run.get("notes") or "").strip()
        if notes:
            parts.append(f"Заметки:\n{notes}")
        # статусы исполнений: в 17.2 это TestExecution.*, пробуем оба варианта фильтра
        statuses: dict[str, int] = {}
        for query in ({"run": rid}, {"run__id": rid}):
            try:
                for ex in self.rows("TestExecution", query):
                    name = self._name("TestExecutionStatus", ex.get("status")) or "unknown"
                    statuses[name] = statuses.get(name, 0) + 1
                break
            except KiwiRpcError as e:
                if e.code in (METHOD_NOT_FOUND_CODE, -32602, -32001):
                    continue  # попробуем другой вариант фильтра
                print(f"[kiwi:{self.slug}] TestExecution run={rid}: {e}", flush=True)
                break
        if statuses:
            parts.append("Статусы исполнений: " + ", ".join(f"{k}: {v}" for k, v in sorted(statuses.items())))
        return Doc(
            id=f"TR-{rid}",
            title=summary,
            url=f"{self.base}/testRun/{rid}",
            text="\n\n".join(parts)[:MAX_DOC_CHARS],
            space=plan,
            kind="run",
            meta={
                "product": self._name("Product", run.get("product")),
                "build": build,
                "plan": plan,
                "statuses": statuses,
                "dt_modified": run.get("dt_modified") or run.get("last_updated") or "",
            },
        )


@register_source("kiwi")
def create(env: dict) -> KiwiSource | None:
    """Гейт: нет KIWI_USER или KIWI_PASSWORD — источника нет."""
    user = (env.get("KIWI_USER") or "").strip()
    password = (env.get("KIWI_PASSWORD") or "").strip()
    if not user or not password:
        return None
    url = (env.get("KIWI_URL") or "").strip() or DEFAULT_URL
    return KiwiSource(url, user, password)
