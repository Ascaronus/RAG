"""SharePoint connector: Microsoft Graph drive items -> Doc (source "sharepoint").

Indexes the files of configured SharePoint sites through Microsoft Graph
(client credentials), through the same extractor layer as the s3 /
nextcloud / local-files connectors: text/code files by extension and
PDF/Office documents via `rag.indexer.extractors`, same soft degradation.

env:
- SHAREPOINT_TENANT_ID, SHAREPOINT_CLIENT_ID, SHAREPOINT_CLIENT_SECRET
  (secret) — all required: an Entra ID (Azure AD) app registration with the
  application permission `Files.Read.All` (or `Sites.Read.All`) and admin
  consent. Without any of them the source is not created. The secret is
  memory only: it never enters logs or exceptions.
- SHAREPOINT_SITES (required) — site references separated by SEMICOLONS
  (`;`): Graph site ids may contain commas (the `host,guid,guid` form), so
  a comma is not a safe separator (the LOKI_QUERIES precedent). Entries are
  deduplicated preserving order; every site id is percent-quoted into the
  request path.
- SHAREPOINT_DRIVES (optional) — comma-separated drive ids to index; empty
  means every document library of the site.
- SHAREPOINT_MAX_FILE_KB (optional, default 2048 — like s3/nextcloud): the
  per-file size limit; the drive item's `size` is checked BEFORE any
  download. An invalid value falls back to the default with a log.

Walk per site:
1. one client-credentials token per cycle (cached on the source; the
   `_graph` helper does not cache);
2. GET /sites/{site}/drives -> the document libraries (SHAREPOINT_DRIVES
   filter applied when set);
3. per drive, breadth-first from the root: GET
   /drives/{drive}/root/children and /drives/{drive}/items/{item}/children,
   following `@odata.nextLink` verbatim (already percent-encoded — the
   TestRail `_links.next` precedent); an item with a `folder` facet is a
   folder (queued), anything else is a file;
4. a file: size gate (the `size` property, before the download), then GET
   /drives/{drive}/items/{item}/content — 302 to a pre-authenticated URL
   (urllib follows the redirect; the SAS token in that URL replaces the
   Authorization header) — and the extractor layer:
   - text/code extension (indexable) — UTF-8 decode (errors=replace); a
     NUL byte means binary content — skip; empty/whitespace — skip;
   - PDF/Office extension (SUPPORTED_EXTS) — bytes -> `extract`; no
     library — soft skip; corrupt file or scan without a text layer —
     soft skip; shorter than MIN_CHARS — skip (empty);
   - any other extension — skip (other-types counter);
   - a failed download — soft skip (unreadable counter): one unreachable
     file never blocks the cycle.

Errors (the batches 1-3 pattern):
- Graph 401/403 (and any token-endpoint failure) -> SharePointAuthError:
  the cycle is skipped with a message naming the env variables and the app
  permissions; retrying is pointless, the source is down;
- Graph 404 (a site/drive/folder was deleted) — logged and skipped;
- 429/5xx/network/timeout — transient: collected and reported at the end
  of documents() so the indexer's prune of the cycle is blocked. Retry-After
  is NOT read (the decision of connectors 1-3): the retry happens on the
  cadence of the next cycle.

Caps: MAX_FILES=5000, MAX_FOLDERS=500 (like nextcloud) — on reaching, a log
and the walk stops.

Doc: id `{drive_id}:{item_id}`; title = the item name; url = the item's
`webUrl` (the real permalink Graph returns); space = the drive name
(falling back to the drive id — the kb grouping); kind "document"; text =
the content, capped at MAX_DOC_CHARS; meta: drive_id, drive_name, path (the
item path inside the drive), size, modified (lastModifiedDateTime). slug
"sharepoint" -> state key `sharepoint:sharepoint`; incrementality — on the
indexer side: sha256 of the document text.
"""
import os
import urllib.error
import urllib.parse
import urllib.request
from collections import deque
from typing import Iterator

from rag.chunking import indexable
from rag.indexer.extractors import (
    MIN_CHARS,
    SUPPORTED_EXTS,
    ExtractorError,
    ExtractorUnavailable,
    NoTextLayer,
    available_exts,
    extract,
)

from ._graph import GRAPH_BASE, GraphAuthError, GraphNotFound, fetch_token, graph_get
from .base import USER_AGENT, Doc, Source, to_unix_ts
from .registry import register_source

REQUEST_TIMEOUT = 30
DEFAULT_MAX_FILE_KB = 2048     # per-file size limit (SHAREPOINT_MAX_FILE_KB)
MAX_FILES = 5000               # insurance cap on the files walked per cycle
MAX_FOLDERS = 500              # insurance cap on the folders listed
MAX_DOC_CHARS = 40000          # state.json protection: same limit as s3


class SharePointAuthError(RuntimeError):
    """401/403 from Graph or a failed token request: wrong credentials or
    missing app permissions — retrying is pointless, the source is down."""


def _parse_sites(raw: str) -> list[str]:
    """SHAREPOINT_SITES -> deduplicated site list, order preserved.
    Semicolon-separated: Graph site ids contain commas."""
    sites: list[str] = []
    for entry in (raw or "").split(";"):
        entry = entry.strip()
        if entry and entry not in sites:
            sites.append(entry)
    return sites


def _parse_ids(raw: str) -> list[str]:
    """A comma-separated id list (SHAREPOINT_DRIVES): deduplicated, order
    preserved (drive ids are GUIDs without commas)."""
    ids: list[str] = []
    for entry in (raw or "").split(","):
        entry = entry.strip()
        if entry and entry not in ids:
            ids.append(entry)
    return ids


def _max_file_kb(raw: str) -> int:
    """SHAREPOINT_MAX_FILE_KB -> positive int or the default; an invalid
    value falls back to the default with a log line."""
    raw = (raw or "").strip()
    if not raw:
        return DEFAULT_MAX_FILE_KB
    try:
        parsed = int(raw)
        if parsed > 0:
            return parsed
    except ValueError:
        pass
    print(f"[sharepoint] invalid SHAREPOINT_MAX_FILE_KB {raw!r} — using default "
          f"{DEFAULT_MAX_FILE_KB}", flush=True)
    return DEFAULT_MAX_FILE_KB


class SharePointSource(Source):
    name = "sharepoint"
    kind = "document"
    slug = "sharepoint"   # state key `sharepoint:sharepoint`

    def __init__(self, tenant_id: str, client_id: str, client_secret: str,
                 sites: list[str], drives: list[str] | None = None,
                 max_kb: int = DEFAULT_MAX_FILE_KB):
        self.tenant_id = tenant_id
        self.client_id = client_id
        self.client_secret = client_secret  # memory only; never enters logs
        self.sites = sites
        self.drives = drives or []          # empty = every library of the site
        self.max_kb = max_kb
        self._token = ""                    # one token per cycle
        self._docs: list[Doc] = []
        self._errors: list[str] = []

    # --------------------------------------------------------------- Graph

    def _get_token(self) -> str:
        """The cycle's access token, fetched once and cached. Any token
        failure (HTTP code or network) becomes SharePointAuthError: without
        a token nothing can be fetched, and the dominant failure modes are
        credential/configuration errors needing operator action."""
        if not self._token:
            try:
                self._token = fetch_token(self.tenant_id, self.client_id,
                                          self.client_secret)
            except RuntimeError as e:
                raise SharePointAuthError(
                    f"SharePoint: token request failed ({e}) — check "
                    f"SHAREPOINT_TENANT_ID / SHAREPOINT_CLIENT_ID / "
                    f"SHAREPOINT_CLIENT_SECRET and the app registration "
                    f"(Entra ID: application permission Files.Read.All or "
                    f"Sites.Read.All with admin consent)") from None
        return self._token

    def _graph(self, url: str) -> dict:
        """GET one Graph URL (a relative path or an @odata.nextLink
        followed verbatim); GraphAuthError is wrapped into a
        SharePointAuthError naming the env variables and the app
        permissions."""
        full = url if url.startswith("http") else f"{GRAPH_BASE}{url}"
        try:
            return graph_get(full, self._get_token())
        except GraphAuthError as e:
            raise SharePointAuthError(
                f"SharePoint: {e} — check SHAREPOINT_TENANT_ID / "
                f"SHAREPOINT_CLIENT_ID / SHAREPOINT_CLIENT_SECRET and the "
                f"app permissions (Files.Read.All / Sites.Read.All with "
                f"admin consent)") from None

    def _list_drives(self, site: str) -> list[dict]:
        """The document libraries of one site (GET /sites/{site}/drives),
        `@odata.nextLink` followed verbatim, SHAREPOINT_DRIVES applied."""
        url = f"/sites/{urllib.parse.quote(site, safe='')}/drives"
        drives: list[dict] = []
        while url:
            data = self._graph(url)
            for drive in data.get("value") or []:
                if isinstance(drive, dict):
                    drives.append(drive)
            url = str(data.get("@odata.nextLink") or "")
        if self.drives:
            wanted = set(self.drives)
            drives = [d for d in drives if str(d.get("id") or "") in wanted]
        return drives

    def _list_children(self, url: str) -> list[dict]:
        """One folder's children (root or folder), `@odata.nextLink`
        followed verbatim."""
        items: list[dict] = []
        while url:
            data = self._graph(url)
            for item in data.get("value") or []:
                if isinstance(item, dict):
                    items.append(item)
            url = str(data.get("@odata.nextLink") or "")
        return items

    def _download(self, drive_id: str, item_id: str) -> bytes:
        """GET .../content: 302 to a pre-authenticated URL — urllib follows
        the redirect (the SAS in that URL replaces the Authorization
        header). 401/403 -> SharePointAuthError even here (a credential
        failure that surfaces mid-download fails the cycle); any other
        HTTP/network failure propagates as RuntimeError — the caller
        soft-skips the file (one unreachable file never blocks the cycle)."""
        url = (f"{GRAPH_BASE}/drives/{urllib.parse.quote(drive_id, safe='')}"
               f"/items/{urllib.parse.quote(item_id, safe='')}/content")
        req = urllib.request.Request(url, headers={
            "Authorization": f"Bearer {self._get_token()}",
            "User-Agent": USER_AGENT,
        })
        try:
            with urllib.request.urlopen(req, timeout=REQUEST_TIMEOUT) as r:
                return r.read()
        except urllib.error.HTTPError as e:
            if e.code in (401, 403):
                raise SharePointAuthError(
                    f"SharePoint: HTTP {e.code} — access denied, check "
                    f"SHAREPOINT_TENANT_ID / SHAREPOINT_CLIENT_ID / "
                    f"SHAREPOINT_CLIENT_SECRET and the app permissions") from None
            raise RuntimeError(f"SharePoint: content HTTP {e.code}") from None
        except (urllib.error.URLError, TimeoutError, OSError) as e:
            reason = getattr(e, "reason", e)
            raise RuntimeError(f"SharePoint: content: {reason}") from None

    # --------------------------------------------------------------- walk

    def _walk(self, drive_id: str, drive_name: str, avail: set[str],
              counts: dict, skipped_types: dict[str, int],
              noextractor: dict[str, int], state: dict) -> None:
        """BFS one drive from its root; the caps and the counters live in
        `state`/`counts` (shared across drives of the whole cycle).

        Auth errors propagate (the cycle is skipped with a clear message);
        a missing folder (404) is logged and skipped; transient listing
        failures are collected and block the prune at documents()."""
        queue: deque[tuple[str, str]] = deque([("", "")])  # (item_id, path prefix)
        while queue:
            if state["files"] >= MAX_FILES:
                print(f"[sharepoint:{self.slug}] file cap {MAX_FILES} reached — "
                      f"walk stopped", flush=True)
                return
            if state["folders"] >= MAX_FOLDERS:
                print(f"[sharepoint:{self.slug}] folder cap {MAX_FOLDERS} "
                      f"reached — walk stopped", flush=True)
                return
            item_id, prefix = queue.popleft()
            state["folders"] += 1
            quoted = urllib.parse.quote(drive_id, safe="")
            if item_id:
                url = (f"/drives/{quoted}/items/"
                       f"{urllib.parse.quote(item_id, safe='')}/children")
            else:
                url = f"/drives/{quoted}/root/children"
            try:
                entries = self._list_children(url)
            except SharePointAuthError:
                raise  # wrong credentials: the whole source is down
            except GraphNotFound as e:
                print(f"[sharepoint:{self.slug}] {prefix or '/'}: {e} — "
                      f"skipping folder", flush=True)
                continue
            except RuntimeError as e:
                self._errors.append(f"{prefix or '/'}: {e}")
                print(f"[sharepoint:{self.slug}] {prefix or '/'}: {e} — "
                      f"temporary error", flush=True)
                continue
            for item in entries:
                name = str(item.get("name") or "")
                if "folder" in item:
                    queue.append((str(item.get("id") or ""), f"{prefix}{name}/"))
                    continue
                if state["files"] >= MAX_FILES:
                    print(f"[sharepoint:{self.slug}] file cap {MAX_FILES} "
                          f"reached — walk stopped", flush=True)
                    return
                state["files"] += 1
                try:
                    self._index_one(drive_id, drive_name, item, prefix, avail,
                                    counts, skipped_types, noextractor)
                except SharePointAuthError:
                    raise  # credentials expired mid-cycle: the source is down
                except Exception as e:
                    # safety net: one bad file must never break the cycle
                    counts["unreadable"] += 1
                    print(f"[sharepoint:{self.slug}] {prefix}{name}: unexpected "
                          f"error ({e}) — skipped", flush=True)

    # ----------------------------------------------------------- per-file

    def _index_one(self, drive_id: str, drive_name: str, item: dict,
                   prefix: str, avail: set[str], counts: dict,
                   skipped_types: dict[str, int],
                   noextractor: dict[str, int]) -> None:
        """One file: size gate (the `size` property, before any download),
        then the text / document / other branch."""
        name = str(item.get("name") or "")
        path = f"{prefix}{name}"
        size = item.get("size")
        if isinstance(size, int) and size > self.max_kb * 1024:
            counts["big"] += 1
            print(f"[sharepoint:{self.slug}] {path}: larger than limit "
                  f"{self.max_kb} KB — skipped", flush=True)
            return
        ext = os.path.splitext(name)[1].lower()
        if ext in SUPPORTED_EXTS:
            if ext not in avail:
                counts["noextractor"] += 1
                noextractor[ext] = noextractor.get(ext, 0) + 1
                print(f"[sharepoint:{self.slug}] {path}: no extractor library "
                      f"for {ext} — skipped", flush=True)
                return
        elif not indexable(name):
            counts["other"] += 1
            skip_key = ext or "(no extension)"
            skipped_types[skip_key] = skipped_types.get(skip_key, 0) + 1
            return
        # the file is worth downloading: a failed GET is a soft skip
        try:
            body = self._download(drive_id, str(item.get("id") or ""))
        except SharePointAuthError:
            raise
        except Exception as e:
            counts["unreadable"] += 1
            print(f"[sharepoint:{self.slug}] {path}: download failed ({e}) — "
                  f"skipped", flush=True)
            return
        if ext in SUPPORTED_EXTS:
            self._index_document(drive_id, drive_name, item, path, ext, body,
                                 counts, noextractor)
        else:
            self._index_text(drive_id, drive_name, item, path, body, counts)

    def _index_text(self, drive_id: str, drive_name: str, item: dict,
                    path: str, body: bytes, counts: dict) -> None:
        """Text/code file: UTF-8 decode, NUL means binary, blank means empty."""
        text = body.decode("utf-8", errors="replace")
        if "\x00" in text:
            counts["binary"] += 1
            print(f"[sharepoint:{self.slug}] {path}: binary content — skipped",
                  flush=True)
            return
        if not text.strip():
            counts["empty"] += 1
            return
        self._docs.append(self._make_doc(drive_id, drive_name, item, path, text))
        counts["ok"] += 1

    def _index_document(self, drive_id: str, drive_name: str, item: dict,
                        path: str, ext: str, body: bytes, counts: dict,
                        noextractor: dict[str, int]) -> None:
        """PDF/Office file: bytes -> extractors.extract -> MIN_CHARS gate."""
        try:
            text = (extract(body, os.path.basename(path)) or "").strip()
        except (NoTextLayer, ExtractorError) as e:
            counts["unreadable"] += 1
            print(f"[sharepoint:{self.slug}] {path}: extraction failed ({e}) — "
                  f"skipped", flush=True)
            return
        except ExtractorUnavailable as e:
            # the library disappeared mid-cycle — same soft degradation
            counts["noextractor"] += 1
            noextractor[ext] = noextractor.get(ext, 0) + 1
            print(f"[sharepoint:{self.slug}] {path}: {e}", flush=True)
            return
        if len(text) < MIN_CHARS:
            counts["empty"] += 1
            return
        doc = self._make_doc(drive_id, drive_name, item, path, text)
        doc.meta["extractor"] = ext.lstrip(".")
        doc.meta["chars"] = len(text)
        self._docs.append(doc)
        counts["ok"] += 1

    def _make_doc(self, drive_id: str, drive_name: str, item: dict,
                  path: str, text: str) -> Doc:
        """One file Doc: id `{drive_id}:{item_id}`, the real webUrl permalink,
        space = the drive name (fallback: the drive id)."""
        return Doc(
            id=f"{drive_id}:{item.get('id')}",
            title=str(item.get("name") or ""),
            url=str(item.get("webUrl") or ""),
            text=text[:MAX_DOC_CHARS],
            space=drive_name or drive_id,
            kind=self.kind,
            meta={
                "drive_id": drive_id,
                "drive_name": drive_name,
                "path": path,
                "size": item.get("size"),
                "modified": str(item.get("lastModifiedDateTime") or ""),
            },
            updated_ts=to_unix_ts(item.get("lastModifiedDateTime")),
        )

    # --------------------------------------------------------------- sync

    def sync(self) -> None:
        """Every site: drives -> BFS walk -> per-file docs.

        A listing failure is collected (transient — blocks the prune); every
        per-file failure is a skip with a log — the cycle never fails on a
        single file."""
        self._docs = []
        self._errors = []
        self._token = ""  # a fresh token per cycle
        avail = available_exts()  # once per cycle, like s3/nextcloud
        counts = {"ok": 0, "empty": 0, "big": 0, "unreadable": 0,
                  "binary": 0, "other": 0, "noextractor": 0}
        skipped_types: dict[str, int] = {}
        noextractor: dict[str, int] = {}
        state = {"files": 0, "folders": 0}
        n_drives = 0
        for site in self.sites:
            try:
                drives = self._list_drives(site)
            except SharePointAuthError:
                raise  # wrong credentials: the whole source is down
            except GraphNotFound as e:
                print(f"[sharepoint:{self.slug}] {site}: {e} — skipping site",
                      flush=True)
                continue
            except RuntimeError as e:
                self._errors.append(f"site {site}: drives: {e}")
                print(f"[sharepoint:{self.slug}] {site}: {e} — temporary error",
                      flush=True)
                continue
            for drive in drives:
                drive_id = str(drive.get("id") or "")
                if not drive_id:
                    continue
                n_drives += 1
                self._walk(drive_id, str(drive.get("name") or ""), avail,
                           counts, skipped_types, noextractor, state)
        print(
            f"[sharepoint:{self.slug}] sites {len(self.sites)}, "
            f"drives {n_drives}, files {state['files']}, "
            f"docs {len(self._docs)}, errors {len(self._errors)}",
            flush=True,
        )
        print(
            f"[sharepoint:{self.slug}] indexed: {counts['ok']}, "
            f"skipped: empty {counts['empty']}, big {counts['big']}, "
            f"unreadable {counts['unreadable']}, binary {counts['binary']}, "
            f"other types {counts['other']}, no extractor "
            f"{counts['noextractor']}",
            flush=True,
        )
        if skipped_types:
            detail = ", ".join(f"{k}×{v}" for k, v in sorted(skipped_types.items()))
            print(f"[sharepoint:{self.slug}] skipped types: {detail}", flush=True)
        if noextractor:
            detail = ", ".join(f"{k}×{v}" for k, v in sorted(noextractor.items()))
            print(f"[sharepoint:{self.slug}] no extractor library: {detail} — "
                  f"soft degradation", flush=True)

    def documents(self) -> Iterator[Doc]:
        yield from self._docs
        if self._errors:
            # transient failures block the cycle's prune (sync.py: the walk is
            # not complete), so a network blip does not remove already indexed
            # files
            preview = "; ".join(self._errors[:10])
            raise RuntimeError(
                f"sharepoint: {len(self._errors)} listing failures: {preview}")


@register_source("sharepoint")
def create(env: dict) -> SharePointSource | None:
    """Gate: no tenant/client/secret/sites — no source. An invalid
    SHAREPOINT_MAX_FILE_KB falls back to the default with a log."""
    tenant = (env.get("SHAREPOINT_TENANT_ID") or "").strip()
    client = (env.get("SHAREPOINT_CLIENT_ID") or "").strip()
    secret = (env.get("SHAREPOINT_CLIENT_SECRET") or "").strip()
    sites = _parse_sites(env.get("SHAREPOINT_SITES") or "")
    if not tenant or not client or not secret or not sites:
        return None
    drives = _parse_ids(env.get("SHAREPOINT_DRIVES") or "")
    max_kb = _max_file_kb(env.get("SHAREPOINT_MAX_FILE_KB") or "")
    return SharePointSource(tenant, client, secret, sites, drives, max_kb)