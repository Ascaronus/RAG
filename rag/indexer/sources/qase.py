"""Qase connector (Qase Cloud TMS, REST API v1, JSON).

env: QASE_TOKEN — an API token (secret), required; without it the source is
not created. QASE_PROJECTS — comma-separated project codes (e.g.
AUTO,STORE); required. QASE_URL — the API base (default
https://api.qase.io/v1).

Authentication — the `Token: <token>` header: the canonical header name of
the Qase OpenAPI spec and the official clients (NOT `Authorization: Bearer`,
NOT `X-Api-Token`).

Indexes the test cases of every listed project: title, description,
pre/post conditions and the numbered steps (action -> expected result) —
every HTML field is flattened to plain text — plus the suite name, the enum
labels and the custom fields. The enum labels (severity/type/status/
automation) follow the DEFAULT Qase scale; the scales are workspace-
configurable, so an unknown value is kept as the raw number (best effort).
Priority has no default labels — the raw number is shown. Test runs and
results are NOT indexed (execution data, not knowledge). Rate-limit headers
(Retry-After and friends) are deliberately NOT honoured: transient failures
are collected and block the cycle's prune, and the next cycle retries them
(a fixed cycle-granular cadence — the same decision as the batch-1
connectors). Per-project failures do not stop the cycle: a missing project
code (404) is skipped, transient failures are collected and reported at the
end of documents(). Incrementality — on the indexer side: sha256 of the
document text (state.json key `qase:qase`).

Caps (module constants): MAX_CASES=2000 per project, PAGE_SIZE=100,
MAX_DOC_CHARS=40000.
"""
import json
import urllib.error
import urllib.parse
import urllib.request
from typing import Iterator

from .azure_devops import _html_to_text
from .base import USER_AGENT, Doc, Source, to_unix_ts
from .registry import register_source

DEFAULT_URL = "https://api.qase.io/v1"
REQUEST_TIMEOUT = 30
PAGE_SIZE = 100           # cases per page (the listing endpoint default)
MAX_CASES = 2000          # insurance cap per project
MAX_DOC_CHARS = 40000     # state.json protection: same limit as gitlab/kiwi/web

# Default Qase enum scales (workspace-configurable; unknown values stay raw)
SEVERITY_LABELS = {1: "blocker", 2: "critical", 3: "major", 4: "normal",
                   5: "minor", 6: "trivial"}
TYPE_LABELS = {1: "functional", 2: "smoke", 3: "regression", 4: "security",
               5: "usability", 6: "performance", 7: "acceptance"}
STATUS_LABELS = {0: "actual", 1: "draft", 2: "deprecated"}
AUTOMATION_LABELS = {0: "manual", 1: "to-be-automated", 2: "automated"}


class QaseAuthError(RuntimeError):
    """401/403: wrong or insufficient QASE_TOKEN — retrying is pointless."""


class QaseNotFound(RuntimeError):
    """404: the project code does not exist — a deterministic skip."""


def _enum_label(value, labels: dict | None) -> str:
    """A readable label of an enum field; an unknown value — the raw number,
    a missing one — "" (the scales are workspace-configurable, best effort)."""
    if value is None or value == "":
        return ""
    if isinstance(value, bool):
        return str(value)
    if isinstance(value, int):
        if labels is not None:
            return labels.get(value, str(value))
        return str(value)
    return str(value)


class QaseSource(Source):
    name = "qase"
    kind = "testcase"
    slug = "qase"   # fixed: one cloud instance, every project under it

    def __init__(self, base_url: str, token: str, projects: list[str]):
        self.base = base_url.rstrip("/")
        self.token = token  # memory only; never enters logs/exceptions
        self.projects = projects
        self._docs: list[Doc] = []
        self._errors: list[str] = []

    # ---------------------------------------------------------------- HTTP

    def _request(self, path: str, params: dict | None = None) -> str:
        """GET <base><path>; returns the body text.

        Error — RuntimeError only with the code/reason (the server body may
        echo the request — we never print it). 401/403 — QaseAuthError with a
        clear message about the token; 404 — QaseNotFound.
        """
        url = f"{self.base}{path}"
        if params:
            url = f"{url}?{urllib.parse.urlencode(params)}"
        req = urllib.request.Request(
            url,
            headers={
                # the canonical Qase header name (OpenAPI spec / official
                # clients): `Token`, not `Authorization: Bearer`
                "Token": self.token,
                "Accept": "application/json",
                "User-Agent": USER_AGENT,
            },
        )
        try:
            with urllib.request.urlopen(req, timeout=REQUEST_TIMEOUT) as r:
                return r.read().decode(errors="replace")
        except urllib.error.HTTPError as e:
            if e.code in (401, 403):
                raise QaseAuthError(
                    f"Qase {path}: HTTP {e.code} — access denied, "
                    f"check QASE_TOKEN"
                ) from None
            if e.code == 404:
                raise QaseNotFound(f"Qase {path}: HTTP {e.code}") from None
            raise RuntimeError(f"Qase {path}: HTTP {e.code}") from None
        except (urllib.error.URLError, TimeoutError, OSError) as e:
            reason = getattr(e, "reason", e)
            raise RuntimeError(f"Qase {path}: {reason}") from None

    def _get_json(self, path: str, params: dict | None = None) -> dict:
        """GET + the Qase envelope check ({"status": ..., ...}).

        A {"status": false} envelope at HTTP 200 is transient: the message
        comes from `errorMessage` (the `error` key also occurs in the wild).
        """
        body = self._request(path, params)
        try:
            data = json.loads(body) if body else {}
        except json.JSONDecodeError:
            raise RuntimeError(f"Qase {path}: response is not JSON (len={len(body)})") from None
        if not isinstance(data, dict):
            raise RuntimeError(f"Qase {path}: unexpected response")
        if not data.get("status", True):
            message = str(data.get("errorMessage") or data.get("error") or "unknown error")[:200]
            raise RuntimeError(f"Qase {path}: {message}")
        return data

    # --------------------------------------------------------------- cases

    def _cases(self, code: str) -> list[dict]:
        """All cases of a project, page by page (offset pagination), capped.

        Stops when a page comes back short, when the collected total is
        reached, or when the MAX_CASES cap is hit.
        """
        cases: list[dict] = []
        offset = 0
        while len(cases) < MAX_CASES:
            data = self._get_json(f"/case/{code}",
                                  {"limit": PAGE_SIZE, "offset": offset})
            result = data.get("result")
            if not isinstance(result, dict):
                raise RuntimeError(f"Qase cases for {code}: unexpected response")
            entities = result.get("entities")
            if not isinstance(entities, list):
                raise RuntimeError(f"Qase cases for {code}: unexpected response")
            cases.extend(e for e in entities if isinstance(e, dict))
            offset += PAGE_SIZE
            if len(entities) < PAGE_SIZE:
                break
            total = result.get("total")
            if isinstance(total, int) and offset >= total:
                break
        if len(cases) > MAX_CASES:
            print(f"[qase:{self.slug}] {code}: case cap {MAX_CASES} reached "
                  f"({len(cases)} fetched)", flush=True)
            cases = cases[:MAX_CASES]
        return cases

    def _suite_map(self, code: str) -> dict[int, str]:
        """suite_id -> title map for the cards; best effort: a failure only
        costs the suite names, the cases themselves are already in hand."""
        try:
            data = self._get_json(f"/suite/{code}")
            result = data.get("result")
            if not isinstance(result, list):
                raise RuntimeError(f"Qase suites for {code}: unexpected response")
        except QaseAuthError:
            raise
        except QaseNotFound as e:
            print(f"[qase:{self.slug}] {code}: {e} — no suite map", flush=True)
            return {}
        except RuntimeError as e:
            self._errors.append(f"{code}: suites: {e}")
            print(f"[qase:{self.slug}] {code}: suites: {e} — cases indexed "
                  f"without suite names", flush=True)
            return {}
        suites: dict[int, str] = {}
        for suite in result:
            if not isinstance(suite, dict):
                continue
            sid = suite.get("id")
            if isinstance(sid, int):
                suites[sid] = str(suite.get("title") or "")
        return suites

    # ------------------------------------------------------------ documents

    @staticmethod
    def _steps(case: dict) -> list[dict]:
        """The case steps in position order (the API order as the fallback)."""
        steps = [s for s in (case.get("steps") or []) if isinstance(s, dict)]
        if steps and all(isinstance(s.get("position"), int) for s in steps):
            steps.sort(key=lambda s: s["position"])
        return steps

    def _doc(self, code: str, case: dict, suites: dict[int, str]) -> Doc | None:
        case_id = case.get("id")
        if not isinstance(case_id, int):
            return None
        title = str(case.get("title") or "").strip() or f"QC-{case_id}"
        suite_id = case.get("suite_id")
        suite_title = suites.get(suite_id, "") if isinstance(suite_id, int) else ""
        sev = _enum_label(case.get("severity"), SEVERITY_LABELS)
        pri = _enum_label(case.get("priority"), None)
        typ = _enum_label(case.get("type"), TYPE_LABELS)
        status = _enum_label(case.get("status"), STATUS_LABELS)
        auto = _enum_label(case.get("automation"), AUTOMATION_LABELS)
        parts = [f"QC-{case_id} — {title}"]
        meta_bits = [bit for bit in (
            f"Suite: {suite_title}" if suite_title else "",
            f"Severity: {sev}" if sev else "",
            f"Priority: {pri}" if pri else "",
            f"Type: {typ}" if typ else "",
            f"Status: {status}" if status else "",
            f"Automation: {auto}" if auto else "",
        ) if bit]
        if meta_bits:
            parts += [" | ".join(meta_bits), ""]
        for label, key in (("Description", "description"),
                           ("Preconditions", "preconditions"),
                           ("Postconditions", "postconditions")):
            value = _html_to_text(case.get(key))
            if value:
                parts += [f"{label}:\n{value}", ""]
        steps = self._steps(case)
        if steps:
            parts.append(f"## Steps ({len(steps)})")
            parts.append("")
            for idx, step in enumerate(steps, 1):
                action = _html_to_text(step.get("action"))
                expected = _html_to_text(step.get("expected_result"))
                line = f"{idx}. {action}" if action else f"{idx}."
                if expected:
                    line += f" -> {expected}"
                parts.append(line)
            parts.append("")
        custom = [cf for cf in (case.get("custom_fields") or [])
                  if isinstance(cf, dict)]
        if custom:
            parts.append("## Custom fields")
            parts.append("")
            for cf in custom:
                cf_id = str(cf.get("id") or "?")
                value = cf.get("value")
                value = "" if value is None else str(value)
                parts.append(f"- {cf_id}: {value}" if value else f"- {cf_id}")
            parts.append("")
        return Doc(
            id=f"QC-{case_id}",
            title=title,
            url=f"https://app.qase.io/project/{code}?case={case_id}",
            text="\n".join(parts).strip()[:MAX_DOC_CHARS],
            space=code,
            kind="testcase",
            meta={"severity": sev, "priority": pri, "type": typ,
                  "status": status, "automation": auto,
                  "suite_id": suite_id,
                  "updated_at": str(case.get("updated_at") or "")},
            updated_ts=to_unix_ts(case.get("updated_at")),
        )

    # --------------------------------------------------------------- sync

    def sync(self) -> None:
        """Every project code: the paginated cases, then the suite map.

        Auth errors propagate (the cycle is skipped with a clear message); a
        missing project code (404) is logged and skipped; transient failures
        are collected and block the prune at documents().
        """
        self._docs = []
        self._errors = []
        for code in self.projects:
            try:
                cases = self._cases(code)
                suites = self._suite_map(code)
            except QaseAuthError:
                raise  # wrong credentials: the whole source is down
            except QaseNotFound as e:
                print(f"[qase:{self.slug}] {code}: {e} — skipping", flush=True)
                continue
            except RuntimeError as e:
                self._errors.append(f"{code}: {e}")
                print(f"[qase:{self.slug}] {code}: {e} — temporary error",
                      flush=True)
                continue
            for case in cases:
                doc = self._doc(code, case, suites)
                if doc is not None:
                    self._docs.append(doc)
        print(f"[qase:{self.slug}] projects: {len(self.projects)}, "
              f"cases: {len(self._docs)}, errors: {len(self._errors)}",
              flush=True)

    def documents(self) -> Iterator[Doc]:
        yield from self._docs
        if self._errors:
            # transient failures block the cycle's prune (sync.py: the walk
            # is not complete), so a network blip does not remove already
            # indexed cases
            preview = "; ".join(self._errors[:10])
            raise RuntimeError(f"qase: {len(self._errors)} failures: {preview}")


@register_source("qase")
def create(env: dict) -> QaseSource | None:
    """Gate: no QASE_TOKEN or no valid QASE_PROJECTS — no source."""
    token = (env.get("QASE_TOKEN") or "").strip()
    if not token:
        return None
    projects: list[str] = []
    for entry in (env.get("QASE_PROJECTS") or "").split(","):
        entry = entry.strip()
        if entry and entry not in projects:
            projects.append(entry)
    if not projects:
        return None
    url = (env.get("QASE_URL") or "").strip() or DEFAULT_URL
    return QaseSource(url, token, projects)