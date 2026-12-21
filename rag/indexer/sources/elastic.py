"""Elasticsearch / OpenSearch connector (scroll search API, JSON).

One module, two registrations: Elasticsearch and OpenSearch share the same
API family (OpenSearch is a fork of Elasticsearch 7.10), so a single
``ElasticSource`` class serves both; the ``elasticsearch`` and ``opensearch``
factories differ only in their env prefix (ELASTICSEARCH_* / OPENSEARCH_*)
and their registered name. ``opensearch`` is registered by the package
``__init__`` rather than by a decorator here, so the registry stays in
alphabetical order for the drift guard — see the comment there.

Indexes the documents of the explicitly configured indices (``*_INDICES``).
Which indices are indexed — and whether they may hold secrets — is the
operator's responsibility, exactly like ``RAG_REPOS`` / ``RAG_S3_BUCKETS``:
the connector indexes what it is told to, and secret filtering of the
indexed documents is a source-configuration concern (the epic-wide
requirement).

env (per prefix):
- {PREFIX}_URL — required, e.g. ``https://es.example.com:9200``.
- {PREFIX}_INDICES — required, comma-separated index names/patterns
  (e.g. ``logs-*,docs``); deduplicated preserving order. Without a URL or
  without valid indices the source is not created.
- {PREFIX}_USERNAME + {PREFIX}_PASSWORD — optional HTTP Basic.
- {PREFIX}_API_KEY — optional; takes priority over Basic: the canonical
  ``Authorization: ApiKey <key>`` header (the ES/OpenSearch API-key form).

Walk (scroll API, shared by ES and OpenSearch):
1. ``POST {base}/{index}/_search?scroll=2m`` with ``{"size": 500, "query":
   {"match_all": {}}}`` — the index name in the path is percent-quoted with
   ``*`` and ``,`` kept safe (index patterns contain them).
2. While hits are returned and the per-index cap is not reached:
   ``POST {base}/_search/scroll`` with ``{"scroll": "2m", "scroll_id": ...}``.
3. Best-effort cleanup: ``DELETE {base}/_search/scroll/{scroll_id}`` (errors
   are ignored — the scroll context expires on its own).

Document model: one document per hit. id ``{index}:{_id}``; url empty (an ES
document has no per-document web URL — like s3/loki); kind "document"; space
empty. The text renders the top-level ``_source`` fields: scalars as
``key: value``, nested dict/list as compact JSON (``ensure_ascii=False``),
each field cut at MAX_FIELD_CHARS, ``None`` values skipped, the whole text
capped at MAX_DOC_CHARS. A hit without ``_source`` (or without any renderable
field) is skipped. meta: index, doc_id, field_count.

Errors:
- 401/403 — ElasticAuthError naming the prefix's credential variables (the
  cycle is skipped with a clear message).
- 404 on an index — logged and skipped (deterministic: the index is gone). A
  404 anywhere in the walk (initial search or scroll) is treated this way.
- 429/5xx/network/timeout — transient: collected and reported at the end of
  documents() so the indexer's prune of the cycle is blocked (a blip must not
  remove already indexed documents). An error body at HTTP 200 (the ES/
  OpenSearch ``{"error": ...}`` envelope) is transient too, with the body
  message cut to 200 chars (the request body is never printed).

Caps (module constants): BATCH_SIZE=500 (scroll page), MAX_DOCS_PER_INDEX=5000
(insurance; on reaching — a log and the index walk stops), MAX_FIELD_CHARS=2000,
MAX_DOC_CHARS=40000.

Incrementality — on the indexer side: sha256 of the document text (state.json
key ``elasticsearch:<host>`` / ``opensearch:<host>``).
"""
import base64
import json
import urllib.error
import urllib.parse
import urllib.request
from typing import Iterator

from .base import USER_AGENT, Doc, Source
from .registry import register_source

REQUEST_TIMEOUT = 30
SCROLL_TTL = "2m"             # scroll context lifetime
BATCH_SIZE = 500              # hits per scroll page (the `size` parameter)
MAX_DOCS_PER_INDEX = 5000     # insurance cap per index
MAX_FIELD_CHARS = 2000        # per-field cut inside the document text
MAX_DOC_CHARS = 40000         # state.json protection: same limit as s3/loki


class ElasticAuthError(RuntimeError):
    """401/403: wrong or missing credentials — retrying is pointless."""


class ElasticIndexNotFound(RuntimeError):
    """404: the index is gone — a deterministic skip for that index."""


class ElasticSource(Source):
    kind = "document"
    # `name` is set per instance by the factory ("elasticsearch"/"opensearch")

    def __init__(self, name: str, base_url: str, indices: list[str],
                 username: str = "", password: str = "", api_key: str = ""):
        self.name = name
        self.prefix = name.upper()   # env prefix: ELASTICSEARCH / OPENSEARCH
        self.base = base_url.rstrip("/")
        self.host = urllib.parse.urlparse(self.base).netloc
        self.slug = self.host
        self.indices = indices
        self.username = username
        self.password = password  # memory only; never enters logs/exceptions
        self.api_key = api_key    # memory only; never enters logs/exceptions
        self._docs: list[Doc] = []
        self._errors: list[str] = []

    # ---------------------------------------------------------------- HTTP

    def _auth_header(self) -> str | None:
        """ApiKey wins over Basic; None when no credentials are configured."""
        if self.api_key:
            return f"ApiKey {self.api_key}"
        if self.username:
            basic = base64.b64encode(
                f"{self.username}:{self.password}".encode()).decode()
            return f"Basic {basic}"
        return None

    def _post(self, path: str, payload: dict) -> dict:
        """POST a JSON body; returns the parsed response body.

        Error — RuntimeError only with the code/reason (the server body may
        echo the request — we never print it). 401/403 — ElasticAuthError;
        404 — ElasticIndexNotFound; an error body at HTTP 200 — transient.
        """
        url = f"{self.base}{path}"
        headers = {
            "Content-Type": "application/json",
            "Accept": "application/json",
            "User-Agent": USER_AGENT,
        }
        auth = self._auth_header()
        if auth:
            headers["Authorization"] = auth
        req = urllib.request.Request(
            url, data=json.dumps(payload).encode(), headers=headers,
            method="POST")
        try:
            with urllib.request.urlopen(req, timeout=REQUEST_TIMEOUT) as r:
                body = r.read().decode(errors="replace")
        except urllib.error.HTTPError as e:
            if e.code in (401, 403):
                raise ElasticAuthError(
                    f"{self.name}: HTTP {e.code} — access denied, check "
                    f"{self.prefix}_USERNAME / {self.prefix}_PASSWORD / "
                    f"{self.prefix}_API_KEY"
                ) from None
            if e.code == 404:
                raise ElasticIndexNotFound(
                    f"{self.name}: HTTP {e.code} — index not found") from None
            raise RuntimeError(f"{self.name}: HTTP {e.code}") from None
        except (urllib.error.URLError, TimeoutError, OSError) as e:
            reason = getattr(e, "reason", e)
            raise RuntimeError(f"{self.name}: {reason}") from None
        try:
            data = json.loads(body) if body else {}
        except json.JSONDecodeError:
            raise RuntimeError(
                f"{self.name}: response is not JSON (len={len(body)})") from None
        if not isinstance(data, dict):
            raise RuntimeError(f"{self.name}: unexpected response")
        if "error" in data:
            # an error body at HTTP 200 (the ES/OpenSearch envelope) — transient
            raise RuntimeError(f"{self.name}: {self._body_error(data)}")
        return data

    @staticmethod
    def _body_error(data: dict) -> str:
        """The message of an ES/OpenSearch error body, cut to 200 chars."""
        err = data.get("error")
        if isinstance(err, dict):
            return str(err.get("reason") or err.get("type") or err)[:200]
        return str(err)[:200]

    # ---------------------------------------------------------- scroll walk

    def _hits_of(self, data: dict) -> list[dict]:
        hits = data.get("hits")
        if not isinstance(hits, dict) or not isinstance(hits.get("hits"), list):
            raise RuntimeError(f"{self.name}: unexpected response (no hits)")
        return [h for h in hits["hits"] if isinstance(h, dict)]

    def _clear_scroll(self, scroll_id: str) -> None:
        """Best-effort scroll cleanup: errors are ignored (it expires itself)."""
        try:
            headers = {"User-Agent": USER_AGENT}
            auth = self._auth_header()
            if auth:
                headers["Authorization"] = auth
            req = urllib.request.Request(
                f"{self.base}/_search/scroll/"
                f"{urllib.parse.quote(scroll_id, safe='')}",
                headers=headers, method="DELETE")
            with urllib.request.urlopen(req, timeout=REQUEST_TIMEOUT):
                pass
        except Exception:
            pass  # best effort: the scroll context expires on its own

    def _walk_index(self, index: str) -> int:
        """Scroll-walk one index; returns the number of documents built.

        Raises ElasticAuthError (propagates), ElasticIndexNotFound (a
        deterministic skip) or RuntimeError (transient — collected by sync).
        """
        quoted = urllib.parse.quote(index, safe="*,-")
        data = self._post(
            f"/{quoted}/_search?scroll={SCROLL_TTL}",
            {"size": BATCH_SIZE, "query": {"match_all": {}}})
        scroll_id = str(data.get("_scroll_id") or "")
        n_docs = 0
        try:
            hits = self._hits_of(data)
            while hits:
                for hit in hits:
                    doc = self._doc(index, hit)
                    if doc is not None:
                        self._docs.append(doc)
                        n_docs += 1
                    if n_docs >= MAX_DOCS_PER_INDEX:
                        print(f"[{self.name}:{self.slug}] {index}: doc cap "
                              f"{MAX_DOCS_PER_INDEX} reached — walk stopped",
                              flush=True)
                        return n_docs
                if not scroll_id:
                    break
                data = self._post(
                    "/_search/scroll",
                    {"scroll": SCROLL_TTL, "scroll_id": scroll_id})
                scroll_id = str(data.get("_scroll_id") or scroll_id)
                hits = self._hits_of(data)
        finally:
            if scroll_id:
                self._clear_scroll(scroll_id)
        return n_docs

    # -------------------------------------------------------------- document

    def _doc(self, index: str, hit: dict) -> Doc | None:
        """One hit -> Doc; None when there is nothing to render (no _source,
        no _id, or no renderable field) — such hits are skipped."""
        source = hit.get("_source")
        if not isinstance(source, dict):
            return None
        doc_id = str(hit.get("_id") or "")
        if not doc_id:
            return None
        lines: list[str] = []
        for key, value in source.items():
            if value is None:
                continue  # None fields carry no knowledge
            if isinstance(value, (dict, list)):
                rendered = json.dumps(value, ensure_ascii=False)
            else:
                rendered = str(value)
            lines.append(f"{key}: {rendered[:MAX_FIELD_CHARS]}")
        if not lines:
            return None
        return Doc(
            id=f"{index}:{doc_id}",
            title=f"{index}/{doc_id}",
            url="",   # an ES document has no per-document web URL
            text="\n".join(lines)[:MAX_DOC_CHARS],
            space="",
            kind=self.kind,
            meta={"index": index, "doc_id": doc_id,
                  "field_count": len(lines)},
        )

    # ----------------------------------------------------------------- sync

    def sync(self) -> None:
        """Walk every configured index.

        Auth errors propagate (the cycle is skipped with a clear message); a
        missing index (404) is logged and skipped; transient failures are
        collected and block the prune at documents().
        """
        self._docs = []
        self._errors = []
        for index in self.indices:
            try:
                self._walk_index(index)
            except ElasticAuthError:
                raise  # wrong credentials: the whole source is down
            except ElasticIndexNotFound as e:
                print(f"[{self.name}:{self.slug}] {index}: {e} — skipping",
                      flush=True)
            except RuntimeError as e:
                self._errors.append(f"{index}: {e}")
                print(f"[{self.name}:{self.slug}] {index}: {e} — temporary error",
                      flush=True)
        print(f"[{self.name}:{self.slug}] indices {len(self.indices)}, "
              f"docs {len(self._docs)}, errors {len(self._errors)}", flush=True)

    def documents(self) -> Iterator[Doc]:
        yield from self._docs
        if self._errors:
            # transient failures block the cycle's prune (sync.py: the walk is
            # not complete), so a blip does not remove already indexed docs
            preview = "; ".join(self._errors[:10])
            raise RuntimeError(
                f"{self.name}: {len(self._errors)} failures: {preview}")


def _parse_indices(raw: str) -> list[str]:
    """Comma-separated index names -> deduplicated list, order preserved."""
    indices: list[str] = []
    for entry in (raw or "").split(","):
        entry = entry.strip()
        if entry and entry not in indices:
            indices.append(entry)
    return indices


def _create_elastic(name: str, prefix: str, env: dict) -> ElasticSource | None:
    """Shared factory: gate on URL + INDICES, build the source for one name."""
    url = (env.get(f"{prefix}_URL") or "").strip()
    indices = _parse_indices(env.get(f"{prefix}_INDICES") or "")
    if not url or not indices:
        return None
    return ElasticSource(
        name, url, indices,
        (env.get(f"{prefix}_USERNAME") or "").strip(),
        (env.get(f"{prefix}_PASSWORD") or "").strip(),
        (env.get(f"{prefix}_API_KEY") or "").strip(),
    )


@register_source("elasticsearch")
def create_elasticsearch(env: dict) -> ElasticSource | None:
    """Gate: no ELASTICSEARCH_URL or no valid ELASTICSEARCH_INDICES — no source."""
    return _create_elastic("elasticsearch", "ELASTICSEARCH", env)


def create_opensearch(env: dict) -> ElasticSource | None:
    """Gate: no OPENSEARCH_URL or no valid OPENSEARCH_INDICES — no source.

    NOT decorated with @register_source here: this module is imported between
    confluence and gdrive, but "opensearch" sorts between notion and postgres.
    The drift guard compares the registry's insertion order with the sorted
    catalog, so the package __init__ registers this factory at its alphabetical
    position (see the comment there).
    """
    return _create_elastic("opensearch", "OPENSEARCH", env)