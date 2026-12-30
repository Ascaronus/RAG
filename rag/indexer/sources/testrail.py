"""TestRail connector (TestRail Cloud / Server, REST API v2, JSON).

env: TESTRAIL_URL — the instance base (e.g. https://acme.testrail.net or a
self-hosted host), required; TESTRAIL_EMAIL + TESTRAIL_API_KEY — the
account for HTTP Basic (the API key is a secret), required;
TESTRAIL_PROJECTS — comma-separated numeric project ids, required. Without
any of them the source is not created.

Authentication — HTTP Basic: base64(email:api_key) in the `Authorization`
header. The API lives at {TESTRAIL_URL}/index.php?/api/v2/{method} (the
trailing slash of the host is stripped); GET parameters are appended with
`&` — the canonical TestRail form (the URL already carries `?` from
`index.php?`, and the server's own pagination links use `&`).

Indexes the TEST CASES of every listed project: title, suite name, refs,
type/priority labels (from the per-project lookup maps) and the custom
fields (preconditions, steps, mission, goals). Steps: the
`custom_steps_separated` entries are preferred, otherwise the
`custom_steps` + `custom_expected` pair; the HTML step fields are flattened
to plain text. Test runs and results are NOT indexed — they are execution
data, not knowledge; sections are not indexed either (the section_id goes
into the meta). Pagination follows the server's `_links.next` verbatim (the
root-absolute TestRail form with `&`, glued to the host); a Server with
pagination disabled (no `_links` or a null `next`) answers with everything
in one page and is handled as-is. Rate-limit headers (Retry-After) are
deliberately NOT honoured: transient failures are collected and block the
cycle's prune, and the next cycle retries them (a fixed cycle-granular
cadence — the same decision as the batch-1 connectors). Per-project
failures do not stop the cycle: a project the key cannot access
(400/403/404) is skipped, transient failures are collected and reported at
the end of documents(). Incrementality — on the indexer side: sha256 of
the document text (state.json key `testrail:testrail`).

Caps (module constants): MAX_CASES=2000 per project, PAGE_SIZE=250 (the
TestRail Cloud default; the API maximum 500 requires TestRail 10.10+ and
is deliberately NOT used), MAX_DOC_CHARS=40000.
"""
import base64
import json
import urllib.error
import urllib.parse
import urllib.request
from typing import Iterator

from .azure_devops import _html_to_text
from .base import USER_AGENT, Doc, Source, to_unix_ts
from .registry import register_source

REQUEST_TIMEOUT = 30
PAGE_SIZE = 250           # TestRail Cloud default page; the API maximum 500
                          # requires TestRail 10.10+ and is not used
MAX_CASES = 2000          # insurance cap per project
MAX_DOC_CHARS = 40000     # state.json protection: same limit as gitlab/kiwi/web


class TestRailAuthError(RuntimeError):
    """401: wrong TESTRAIL_EMAIL / TESTRAIL_API_KEY — retrying is pointless,
    the source is down."""


class TestRailSkipProject(RuntimeError):
    """400/403/404: the project id is wrong or the key has no access to it —
    a deterministic skip for that project (the cycle continues)."""


class TestRailSource(Source):
    name = "testrail"
    kind = "testcase"
    slug = "testrail"   # fixed: the listed projects are one source

    def __init__(self, base_url: str, email: str, api_key: str,
                 project_ids: list[int]):
        self.base = base_url.rstrip("/")
        parsed = urllib.parse.urlparse(self.base)
        # the host the server's `_links.next` (root-absolute) is glued to
        self.host = f"{parsed.scheme}://{parsed.netloc}"
        self.email = email
        self.api_key = api_key  # memory only; never enters logs/exceptions
        self.project_ids = project_ids
        self._docs: list[Doc] = []
        self._errors: list[str] = []

    # ---------------------------------------------------------------- HTTP

    def _request(self, url: str, params: dict | None = None) -> tuple[str, dict]:
        """GET url; returns (body text, lowercase response headers).

        url is either an absolute URL (a `_links.next` already glued to the
        host in _cases), a root-absolute path (defensively glued to the
        host), or an API method path (get_projects, get_cases/{id}, ...)
        resolved against {base}/index.php?/api/v2/. GET parameters are
        appended with `&` — the canonical TestRail form (the URL already
        carries `?` from `index.php?`).

        Error — RuntimeError only with the code/reason (the server body may
        echo the request — we never print it). 401 — TestRailAuthError;
        400/403/404 — TestRailSkipProject (deterministic: wrong id or no
        access).
        """
        if url.startswith(("http://", "https://")):
            pass  # absolute URL (a `_links.next`, followed verbatim)
        elif url.startswith("/"):
            url = f"{self.host}{url}"   # root-absolute: glue to the host
        else:
            url = f"{self.base}/index.php?/api/v2/{url}"
            if params:
                url = f"{url}&{urllib.parse.urlencode(params)}"
        basic = base64.b64encode(
            f"{self.email}:{self.api_key}".encode()).decode()
        req = urllib.request.Request(
            url,
            headers={
                "Authorization": f"Basic {basic}",
                "Accept": "application/json",
                "User-Agent": USER_AGENT,
            },
        )
        try:
            with urllib.request.urlopen(req, timeout=REQUEST_TIMEOUT) as r:
                body = r.read().decode(errors="replace")
                resp_headers = {k.lower(): v for k, v in r.headers.items()}
        except urllib.error.HTTPError as e:
            if e.code == 401:
                raise TestRailAuthError(
                    f"TestRail {url}: HTTP {e.code} — access denied, "
                    f"check TESTRAIL_EMAIL / TESTRAIL_API_KEY"
                ) from None
            if e.code in (400, 403, 404):
                raise TestRailSkipProject(f"TestRail {url}: HTTP {e.code}") from None
            raise RuntimeError(f"TestRail {url}: HTTP {e.code}") from None
        except (urllib.error.URLError, TimeoutError, OSError) as e:
            reason = getattr(e, "reason", e)
            raise RuntimeError(f"TestRail {url}: {reason}") from None
        return body, resp_headers

    def _get_json(self, url: str, params: dict | None = None):
        """GET + JSON parse; returns whatever the endpoint sends (a list or
        an object — the caller validates the shape)."""
        body, _ = self._request(url, params)
        try:
            return json.loads(body) if body else {}
        except json.JSONDecodeError:
            raise RuntimeError(f"TestRail {url}: response is not JSON (len={len(body)})") from None

    # ------------------------------------------------------------ lookups

    def _projects_map(self) -> dict[int, str]:
        """project_id -> name map (get_projects); best effort — a failure
        only costs the pretty space names (fallback: project-<id>)."""
        try:
            data = self._get_json("get_projects")
            if not isinstance(data, list):
                raise RuntimeError("TestRail get_projects: unexpected response")
        except TestRailAuthError:
            raise
        except TestRailSkipProject as e:
            print(f"[testrail:{self.slug}] get_projects: {e} — project names "
                  f"unavailable, space falls back to project-<id>", flush=True)
            return {}
        except RuntimeError as e:
            self._errors.append(f"get_projects: {e}")
            print(f"[testrail:{self.slug}] get_projects: {e} — project names "
                  f"unavailable, space falls back to project-<id>", flush=True)
            return {}
        names: dict[int, str] = {}
        for project in data:
            if isinstance(project, dict) and isinstance(project.get("id"), int):
                names[project["id"]] = str(project.get("name") or "")
        return names

    def _id_name_map(self, endpoint: str, what: str) -> dict[int, str]:
        """An id -> name map from a lookup endpoint (get_suites/{id},
        get_case_types/{id}, get_priorities/{id}); best effort: a failure
        only costs the labels for this cycle."""
        try:
            data = self._get_json(endpoint)
            if not isinstance(data, list):
                raise RuntimeError(f"TestRail {endpoint}: unexpected response")
        except TestRailAuthError:
            raise
        except TestRailSkipProject as e:
            print(f"[testrail:{self.slug}] {endpoint}: {e} — {what} "
                  f"unavailable for this cycle", flush=True)
            return {}
        except RuntimeError as e:
            self._errors.append(f"{endpoint}: {e}")
            print(f"[testrail:{self.slug}] {endpoint}: {e} — {what} "
                  f"unavailable for this cycle", flush=True)
            return {}
        mapping: dict[int, str] = {}
        for item in data:
            if isinstance(item, dict) and isinstance(item.get("id"), int):
                mapping[item["id"]] = str(item.get("name") or "")
        return mapping

    # --------------------------------------------------------------- cases

    def _cases(self, project_id: int) -> list[dict]:
        """All cases of a project, following the server's `_links.next`
        verbatim, capped by MAX_CASES.

        Stops when a page comes back empty, when `_links` is missing or its
        `next` is null (a Server with pagination disabled), or when the cap
        is hit.
        """
        cases: list[dict] = []
        offset = 0
        next_url: str | None = None
        while len(cases) < MAX_CASES:
            if next_url is None:
                data = self._get_json(f"get_cases/{project_id}",
                                      {"limit": PAGE_SIZE, "offset": offset})
            else:
                # follow the server's link verbatim, glued to the host
                # (the root-absolute TestRail form with `&`); an absolute
                # link (defensive) is passed through as-is
                next_full = (next_url
                             if next_url.startswith(("http://", "https://"))
                             else f"{self.host}{next_url}")
                data = self._get_json(next_full)
            if not isinstance(data, dict):
                raise RuntimeError(f"TestRail cases for project {project_id}: "
                                   f"unexpected response")
            batch = data.get("cases")
            if not isinstance(batch, list):
                raise RuntimeError(f"TestRail cases for project {project_id}: "
                                   f"unexpected response")
            cases.extend(c for c in batch if isinstance(c, dict))
            offset += PAGE_SIZE
            if not batch:
                break
            links = data.get("_links")
            candidate = links.get("next") if isinstance(links, dict) else None
            next_url = candidate if isinstance(candidate, str) and candidate else None
            if next_url is None:
                break
        if len(cases) > MAX_CASES:
            print(f"[testrail:{self.slug}] project {project_id}: case cap "
                  f"{MAX_CASES} reached ({len(cases)} fetched)", flush=True)
            cases = cases[:MAX_CASES]
        return cases

    # ------------------------------------------------------------ documents

    def _doc(self, project_id: int, case: dict,
             suites: dict[int, str], types: dict[int, str],
             priorities: dict[int, str], projects: dict[int, str]) -> Doc | None:
        case_id = case.get("id")
        if not isinstance(case_id, int):
            return None
        title = str(case.get("title") or "").strip() or f"TR-{case_id}"
        suite_id = case.get("suite_id")
        section_id = case.get("section_id")
        type_id = case.get("type_id")
        priority_id = case.get("priority_id")
        suite_name = suites.get(suite_id, "") if isinstance(suite_id, int) else ""
        type_label = types.get(type_id, "") if isinstance(type_id, int) else ""
        priority_label = (priorities.get(priority_id, "")
                          if isinstance(priority_id, int) else "")
        space = projects.get(project_id, "") or f"project-{project_id}"
        refs = str(case.get("refs") or "").strip()

        parts = [f"TR-{case_id} — {title}"]
        meta_bits = [bit for bit in (
            f"Suite: {suite_name}" if suite_name else "",
            f"Refs: {refs}" if refs else "",
            f"Type: {type_label}" if type_label else "",
            f"Priority: {priority_label}" if priority_label else "",
        ) if bit]
        if meta_bits:
            parts += [" | ".join(meta_bits), ""]
        preconditions = str(case.get("custom_preconditions") or "").strip()
        if preconditions:
            parts += [f"Preconditions:\n{preconditions}", ""]
        separated = case.get("custom_steps_separated")
        separated = [s for s in separated if isinstance(s, dict)] \
            if isinstance(separated, list) else []
        if separated:
            parts.append(f"## Steps ({len(separated)})")
            parts.append("")
            for idx, step in enumerate(separated, 1):
                content = _html_to_text(step.get("content"))
                expected = _html_to_text(step.get("expected"))
                line = f"{idx}. {content}" if content else f"{idx}."
                if expected:
                    line += f" -> {expected}"
                parts.append(line)
            parts.append("")
        else:
            custom_steps = _html_to_text(case.get("custom_steps"))
            custom_expected = _html_to_text(case.get("custom_expected"))
            if custom_steps:
                parts += [f"Steps:\n{custom_steps}", ""]
            if custom_expected:
                parts += [f"Expected:\n{custom_expected}", ""]
        mission = str(case.get("custom_mission") or "").strip()
        if mission:
            parts += [f"Mission:\n{mission}", ""]
        goals = str(case.get("custom_goals") or "").strip()
        if goals:
            parts += [f"Goals:\n{goals}", ""]
        return Doc(
            id=f"TR-{case_id}",
            title=title,
            url=f"{self.base}/index.php?/cases/view/{case_id}",
            text="\n".join(parts).strip()[:MAX_DOC_CHARS],
            space=space,
            kind="testcase",
            meta={"suite_id": suite_id, "section_id": section_id,
                  "type": type_label, "priority": priority_label,
                  "updated_on": case.get("updated_on")},
            # the API stamp arrives raw (unix seconds or an ISO string, both parse)
            updated_ts=to_unix_ts(case.get("updated_on")),
        )

    # --------------------------------------------------------------- sync

    def sync(self) -> None:
        """Project names map, then per project: the suite/type/priority
        lookups and the paginated cases.

        Auth errors propagate (the cycle is skipped with a clear message); a
        project the key cannot access (400/403/404) is logged and skipped;
        transient failures are collected and block the prune at documents().
        """
        self._docs = []
        self._errors = []
        projects = self._projects_map()
        for project_id in self.project_ids:
            try:
                suites = self._id_name_map(f"get_suites/{project_id}",
                                           "suite names")
                types = self._id_name_map(f"get_case_types/{project_id}",
                                          "case type labels")
                priorities = self._id_name_map(f"get_priorities/{project_id}",
                                               "priority labels")
                cases = self._cases(project_id)
            except TestRailAuthError:
                raise  # wrong credentials: the whole source is down
            except TestRailSkipProject as e:
                print(f"[testrail:{self.slug}] project {project_id}: {e} — "
                      f"skipping", flush=True)
                continue
            except RuntimeError as e:
                self._errors.append(f"project {project_id}: {e}")
                print(f"[testrail:{self.slug}] project {project_id}: {e} — "
                      f"temporary error", flush=True)
                continue
            for case in cases:
                doc = self._doc(project_id, case, suites, types, priorities,
                                projects)
                if doc is not None:
                    self._docs.append(doc)
        print(f"[testrail:{self.slug}] projects: {len(self.project_ids)}, "
              f"cases: {len(self._docs)}, errors: {len(self._errors)}",
              flush=True)

    def documents(self) -> Iterator[Doc]:
        yield from self._docs
        if self._errors:
            # transient failures block the cycle's prune (sync.py: the walk
            # is not complete), so a network blip does not remove already
            # indexed cases
            preview = "; ".join(self._errors[:10])
            raise RuntimeError(
                f"testrail: {len(self._errors)} failures: {preview}")


@register_source("testrail")
def create(env: dict) -> TestRailSource | None:
    """Gate: no TESTRAIL_URL / TESTRAIL_EMAIL / TESTRAIL_API_KEY or no valid
    TESTRAIL_PROJECTS — no source."""
    url = (env.get("TESTRAIL_URL") or "").strip()
    email = (env.get("TESTRAIL_EMAIL") or "").strip()
    api_key = (env.get("TESTRAIL_API_KEY") or "").strip()
    if not url or not email or not api_key:
        return None
    project_ids: list[int] = []
    for entry in (env.get("TESTRAIL_PROJECTS") or "").split(","):
        entry = entry.strip()
        if not entry:
            continue
        try:
            project_id = int(entry)
        except ValueError:
            print(f"[testrail] invalid TESTRAIL_PROJECTS entry {entry!r} — "
                  f"skipped", flush=True)
            continue
        if project_id not in project_ids:
            project_ids.append(project_id)
    if not project_ids:
        return None
    return TestRailSource(url, email, api_key, project_ids)