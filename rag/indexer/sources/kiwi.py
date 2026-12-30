"""Kiwi TCMS connector (tcms.example.com, 17.2) — reads TestCase and TestRun.

Transport: JSON-RPC 2.0 via POST /json-rpc/ (behavioral reference — qa/tcms.py in
your-org/qa-automation; we do not copy their qa.config, do not pull in requests —
only urllib + http.cookiejar).

Quirks of 17.2, verified on the live instance:
- authorization only via the Auth.login(user, password) call; after that Django holds
  a session cookie (CookieJar). The instance does not accept Basic auth; an unauthenticated
  call -> error -32098 Authentication failed;
- params — a positional list; named parameters are rejected with -32602;
- there are no TestCaseRun.* and TestRun.store_* methods (-32601), executions are read via
  TestExecution.filter/get;
- the Cloudflare tunnel drops with 502/503/504 — retries only for read methods.

env: KIWI_URL (default https://tcms.example.com), KIWI_USER, KIWI_PASSWORD.
Without user/password the source is not created. The password never enters logs or exceptions.
"""
import json
import time
import urllib.error
import urllib.parse
import urllib.request
from http.cookiejar import CookieJar
from typing import Any, Iterator

from .base import USER_AGENT, Doc, Source, to_unix_ts
from .registry import register_source

DEFAULT_URL = "https://tcms.example.com"
REQUEST_TIMEOUT = 30
MAX_DOC_CHARS = 40000   # protection against a bloated state.json: text beyond this — not stored

AUTH_REQUIRED_CODE = -32098
METHOD_NOT_FOUND_CODE = -32601
READ_SUFFIXES = (".filter", ".get")   # only these can be retried
ATTEMPTS_FOR_READS = 3
RETRY_BACKOFF_SECONDS = (1.0, 3.0)
RETRYABLE_STATUS = (502, 503, 504)   # dropped Cloudflare tunnel


class KiwiRpcError(RuntimeError):
    """RPC error: transport, HTTP, or error in the JSON-RPC response."""

    def __init__(self, message: str, code: int | None = None):
        super().__init__(message)
        self.code = code


class KiwiSource(Source):
    name = "kiwi"
    kind = "testcase"
    # one source yields documents of two kinds; the indexer needs one state key,
    # so files store TestCase under "TC-<id>" and TestRun under "TR-<id>"
    multi_kind = True

    def __init__(self, base_url: str, user: str, password: str):
        self.base = base_url.rstrip("/")
        self.host = urllib.parse.urlparse(self.base).netloc
        self.slug = self.host
        self.user = user
        self.password = password  # memory only; never enters logs/exceptions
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
            # id is required: without it TCMS treats the request as a notification and
            # responds 204 with an empty body; params — a positional list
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
            # Kiwi's body may contain an echo of the params — we print only the code
            raise KiwiRpcError(f"Kiwi {method}: HTTP {e.code}") from None
        except (urllib.error.URLError, TimeoutError, OSError) as e:
            raise KiwiRpcError(f"Kiwi {method}: {getattr(e, 'reason', e)}") from None
        if status == 204:
            raise KiwiRpcError(f"Kiwi {method}: 204 without body")
        try:
            data = json.loads(raw) if raw else {}
        except json.JSONDecodeError:
            raise KiwiRpcError(f"Kiwi {method}: response is not JSON (len={len(raw)})") from None
        error = data.get("error")
        if error:
            code = error.get("code")
            raise KiwiRpcError(f"Kiwi {method}: {error.get('message') or 'no description'}", code)
        return data.get("result")

    def call(self, method: str, *params: Any) -> Any:
        """Positional call of an RPC method.

        On -32098 (the session cookie has expired) we re-login once and retry
        the call; read methods are additionally retried after tunnel gateway errors.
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
                print(f"[kiwi:{self.slug}] {e} — retry {attempt + 1}/{attempts} in {delay:.0f}s", flush=True)
                time.sleep(delay)

    def rows(self, model: str, query: dict | None = None) -> list[dict]:
        """<Model>.filter as a list; an empty query is required — it is {}."""
        return self.call(f"{model}.filter", query or {}) or []

    def login(self) -> None:
        """Auth.login — the token in the response is not needed, the session cookie matters."""
        self._round_trip("Auth.login", [self.user, self.password])
        self._logged_in = True

    # ------------------------------------------------------------- sync

    def sync(self) -> None:
        """Lookups + TestCase + TestRun. One set of requests per cycle."""
        # id -> name lookups for space/meta; rarely called and small
        for model in ("Product", "Category", "Priority", "TestPlan", "Build", "TestExecutionStatus"):
            try:
                self._lookup[model] = {r["id"]: r.get("name", "") for r in self.rows(model) if isinstance(r, dict)}
            except KiwiRpcError as e:
                print(f"[kiwi:{self.slug}] lookup {model}: {e}", flush=True)
                self._lookup[model] = {}
        self._cases = [r for r in self.rows("TestCase") if isinstance(r, dict)]
        self._runs = [r for r in self.rows("TestRun") if isinstance(r, dict)]
        print(f"[kiwi:{self.slug}] cases {len(self._cases)}, runs {len(self._runs)}", flush=True)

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
            f"Category: {category or '—'} | Priority: {priority or '—'}",
            f"Automated: {'yes' if case.get('is_automated') else 'no'}"
            f" | Active: {'yes' if case.get('is_active') else 'no'}"
            f" | Confirmed: {'yes' if case.get('is_confirmed') else 'no'}",
        ]
        for label, key in (
            ("Case text", "text"), ("Script", "script"),
            ("Setup", "setup"), ("Steps", "action"), ("Expected result", "expected"),
        ):
            value = (case.get(key) or "").strip()
            if value:
                parts.append(f"{label}:\n{value}")
        dt_modified = case.get("dt_modified") or case.get("last_updated") or ""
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
                # Kiwi 17 has no case_status field — we take it if the instance returns it
                "case_status": case.get("case_status"),
                "priority": priority,
                "category": category,
                "product": self._name("Product", case.get("product")),
                "dt_modified": dt_modified,
            },
            updated_ts=to_unix_ts(dt_modified),
        )

    def _run_doc(self, run: dict) -> Doc:
        rid = run.get("id", "?")
        summary = run.get("summary") or f"TR-{rid}"
        plan = self._name("TestPlan", run.get("plan"))
        build = self._name("Build", run.get("build"))
        parts = [
            f"TR-{rid} — {summary}",
            f"Plan: {plan or '—'} | Build: {build or '—'}"
            f" | Product: {self._name('Product', run.get('product')) or '—'}",
        ]
        notes = (run.get("notes") or "").strip()
        if notes:
            parts.append(f"Notes:\n{notes}")
        # execution statuses: in 17.2 these are TestExecution.*, we try both filter variants
        statuses: dict[str, int] = {}
        for query in ({"run": rid}, {"run__id": rid}):
            try:
                for ex in self.rows("TestExecution", query):
                    name = self._name("TestExecutionStatus", ex.get("status")) or "unknown"
                    statuses[name] = statuses.get(name, 0) + 1
                break
            except KiwiRpcError as e:
                if e.code in (METHOD_NOT_FOUND_CODE, -32602, -32001):
                    continue  # try the other filter variant
                print(f"[kiwi:{self.slug}] TestExecution run={rid}: {e}", flush=True)
                break
        if statuses:
            parts.append("Execution statuses: " + ", ".join(f"{k}: {v}" for k, v in sorted(statuses.items())))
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
            updated_ts=to_unix_ts(run.get("dt_modified") or run.get("last_updated")),
        )


@register_source("kiwi")
def create(env: dict) -> KiwiSource | None:
    """Gate: no KIWI_USER or KIWI_PASSWORD — no source."""
    user = (env.get("KIWI_USER") or "").strip()
    password = (env.get("KIWI_PASSWORD") or "").strip()
    if not user or not password:
        return None
    url = (env.get("KIWI_URL") or "").strip() or DEFAULT_URL
    return KiwiSource(url, user, password)