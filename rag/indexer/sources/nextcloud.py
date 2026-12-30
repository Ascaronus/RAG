"""Nextcloud connector: WebDAV files -> Doc (source "nextcloud").

Indexes the files of configured paths/directories of a Nextcloud user over
WebDAV, through the same extractor layer as the s3 / local-files connectors:
text/code files by extension (the `indexable` filter the git walk uses) and
PDF/Office documents via `rag.indexer.extractors` (same libraries, same soft
degradation).

env:
- NEXTCLOUD_URL (required), e.g. ``https://cloud.example.com``.
- NEXTCLOUD_USER (required).
- NEXTCLOUD_APP_PASSWORD (required, secret). For instances with an external
  auth provider (SSO/LDAP) app passwords are the recommended credential:
  the connector authenticates with HTTP Basic (user:app password).
- NEXTCLOUD_PATHS (required) — comma-separated paths/directories to walk
  (e.g. ``/Documents,/Projects``); ``/`` is allowed (the whole user disk).
  Paths are normalized (duplicate slashes collapsed, leading slash ensured,
  trailing slash dropped) and deduplicated preserving order.
- NEXTCLOUD_MAX_FILE_KB (optional, default 2048 — like s3): the per-file
  size limit; getcontentlength is checked BEFORE any download, a larger file
  is skipped with a log. An invalid value falls back to the default with a
  log.
Without URL/user/password/paths the source is not created.

WebDAV (the official Nextcloud protocol):
- the files base is ``{NEXTCLOUD_URL}/remote.php/dav/files/{user}`` (the user
  is percent-quoted);
- a directory is listed with ``PROPFIND {dav}{path}``, headers ``Depth: 1``,
  ``Content-Type: application/xml`` and Basic auth, with the canonical
  propfind body (resourcetype/getcontentlength/getlastmodified/getetag);
- the response is parsed with ``xml.etree.ElementTree`` (namespace
  ``{DAV:}``); the directory's own response (href matches the requested path)
  is skipped; hrefs are percent-encoded (unquoted); a collection is
  ``<d:resourcetype><d:collection/></d:resourcetype>`` or an href with a
  trailing slash; the walk is breadth-first from every root, capped by
  MAX_FILES and MAX_FOLDERS (on reaching — a log and the walk stops).

Per-file behaviour (the s3 pattern: a per-object failure is a skip with a
log, documents() never raises for them):
- text/code extension (indexable) — download, decode UTF-8 (errors=replace);
  a NUL byte means binary content — skip; empty/whitespace-only — skip;
- PDF/Office extension (SUPPORTED_EXTS) — download bytes and extract via
  `extract`; no library — soft skip (no extractor counter); corrupt file or
  scan without a text layer — skip (unreadable); shorter than MIN_CHARS —
  skip (empty);
- any other extension — skip (other types counter, summary detail);
- a failed download (GET) — soft skip (unreadable counter): one unreachable
  file never blocks the cycle.

Errors:
- listing failures (PROPFIND) are transient: collected and reported at the
  end of documents() so the indexer's prune of the cycle is blocked;
- 401/403 — NextcloudAuthError (the cycle is skipped with a clear message),
  including a credential failure that surfaces mid-download;
- 404 on a directory — logged and skipped (deterministic).

Doc: id = the normalized path (e.g. ``/Documents/notes.md``); title = the
basename; url = ``{NEXTCLOUD_URL}/f/{path}`` (the web link, path
percent-encoded); kind "document"; space = the Nextcloud user (the storage
root — the s3 "bucket" analogy). text = the content, capped at MAX_DOC_CHARS;
meta: size, last_modified, etag. slug = the URL host; state key
`nextcloud:<host>`; incrementality — on the indexer side: sha256 of the
document text.
"""
import base64
import os
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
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

from .base import USER_AGENT, Doc, Source, to_unix_ts
from .registry import register_source

REQUEST_TIMEOUT = 30
DEFAULT_MAX_FILE_KB = 2048     # per-file size limit (NEXTCLOUD_MAX_FILE_KB)
MAX_FILES = 5000               # insurance cap on the files walked per cycle
MAX_FOLDERS = 500              # insurance cap on the directories listed
MAX_DOC_CHARS = 40000          # state.json protection: same limit as s3

DAV_PREFIX = "/remote.php/dav/files/"
_DAV = "{DAV:}"                # ElementTree namespace for the DAV: prefix

# the canonical PROPFIND body (the official Nextcloud property set)
PROPFIND_BODY = (
    '<?xml version="1.0" encoding="UTF-8"?>\n'
    '<d:propfind xmlns:d="DAV:">\n'
    '  <d:prop>\n'
    '    <d:resourcetype/>\n'
    '    <d:getcontentlength/>\n'
    '    <d:getlastmodified/>\n'
    '    <d:getetag/>\n'
    '  </d:prop>\n'
    '</d:propfind>'
)


class NextcloudAuthError(RuntimeError):
    """401/403: wrong NEXTCLOUD_USER / NEXTCLOUD_APP_PASSWORD — retrying is
    pointless, the source is down."""


class NextcloudNotFound(RuntimeError):
    """404: the directory is gone — a deterministic skip."""


def _normalize_path(path: str) -> str:
    """Collapse duplicate slashes, ensure a leading slash, drop the trailing
    one (the root stays "/")."""
    segments = [seg for seg in (path or "").split("/") if seg and seg != "."]
    if not segments:
        return "/"
    return "/" + "/".join(segments)


def _parse_paths(raw: str) -> list[str]:
    """NEXTCLOUD_PATHS -> normalized, deduplicated path list, order preserved."""
    paths: list[str] = []
    for entry in (raw or "").split(","):
        entry = entry.strip()
        if not entry:
            continue
        norm = _normalize_path(entry)
        if norm not in paths:
            paths.append(norm)
    return paths


def _max_file_kb(raw: str) -> int:
    """NEXTCLOUD_MAX_FILE_KB -> positive int or the default; an invalid value
    falls back to the default with a log line."""
    raw = (raw or "").strip()
    if not raw:
        return DEFAULT_MAX_FILE_KB
    try:
        parsed = int(raw)
        if parsed > 0:
            return parsed
    except ValueError:
        pass
    print(f"[nextcloud] invalid NEXTCLOUD_MAX_FILE_KB {raw!r} — using default "
          f"{DEFAULT_MAX_FILE_KB}", flush=True)
    return DEFAULT_MAX_FILE_KB


class NextcloudSource(Source):
    name = "nextcloud"
    kind = "document"

    def __init__(self, base_url: str, user: str, app_password: str,
                 paths: list[str], max_kb: int = DEFAULT_MAX_FILE_KB):
        self.base = base_url.rstrip("/")
        self.host = urllib.parse.urlparse(self.base).netloc
        self.slug = self.host
        self.user = user
        self.app_password = app_password  # memory only; never enters logs
        self.paths = paths
        self.max_kb = max_kb
        # the WebDAV files base of this user (URL-quoted) and the unquoted
        # prefix used to map response hrefs back to paths
        self.dav = f"{self.base}{DAV_PREFIX}{urllib.parse.quote(user, safe='')}"
        self.dav_path = f"{DAV_PREFIX}{user}"
        basic = base64.b64encode(f"{user}:{app_password}".encode()).decode()
        self._auth = f"Basic {basic}"
        self._docs: list[Doc] = []
        self._errors: list[str] = []

    # --------------------------------------------------------------- WebDAV

    @staticmethod
    def _quote_path(path: str) -> str:
        """Percent-encode a normalized path for a WebDAV URL, segment by
        segment; the leading slash is kept (the DAV base ends with the user
        name, so the path must carry its own separator)."""
        quoted = "/".join(urllib.parse.quote(seg, safe="")
                          for seg in path.split("/") if seg)
        return f"/{quoted}" if path.startswith("/") else quoted

    def _propfind(self, folder: str) -> list[dict]:
        """PROPFIND Depth:1 on one directory; returns its children.

        The directory's own response (href matches the requested path) is
        skipped. Raises NextcloudAuthError on 401/403, NextcloudNotFound on
        404, RuntimeError (transient) on anything else.
        """
        url = f"{self.dav}{self._quote_path(folder)}"
        req = urllib.request.Request(
            url,
            data=PROPFIND_BODY.encode(),
            headers={
                "Depth": "1",
                "Content-Type": "application/xml",
                "Authorization": self._auth,
                "User-Agent": USER_AGENT,
            },
            method="PROPFIND",
        )
        try:
            with urllib.request.urlopen(req, timeout=REQUEST_TIMEOUT) as r:
                body = r.read().decode(errors="replace")
        except urllib.error.HTTPError as e:
            if e.code in (401, 403):
                raise NextcloudAuthError(
                    f"Nextcloud: HTTP {e.code} — access denied, check "
                    f"NEXTCLOUD_USER / NEXTCLOUD_APP_PASSWORD") from None
            if e.code == 404:
                raise NextcloudNotFound(
                    f"Nextcloud {folder}: HTTP {e.code} — directory not found"
                ) from None
            raise RuntimeError(f"Nextcloud {folder}: HTTP {e.code}") from None
        except (urllib.error.URLError, TimeoutError, OSError) as e:
            reason = getattr(e, "reason", e)
            raise RuntimeError(f"Nextcloud {folder}: {reason}") from None
        return self._parse_propfind(body, folder)

    def _parse_propfind(self, body: str, folder: str) -> list[dict]:
        try:
            root = ET.fromstring(body)
        except ET.ParseError:
            raise RuntimeError(
                f"Nextcloud {folder}: response is not valid XML") from None
        entries: list[dict] = []
        for resp in root.iter(f"{_DAV}response"):
            href = urllib.parse.unquote(resp.findtext(f"{_DAV}href") or "")
            if not href.startswith(self.dav_path):
                continue  # not under this user's files root — skip
            path = _normalize_path(href[len(self.dav_path):])
            if path == folder:
                continue  # the directory's own response
            prop = resp.find(f"{_DAV}propstat/{_DAV}prop")
            is_collection = href.endswith("/")
            size = None
            last_modified = ""
            etag = ""
            if prop is not None:
                restype = prop.find(f"{_DAV}resourcetype")
                if (restype is not None
                        and restype.find(f"{_DAV}collection") is not None):
                    is_collection = True
                clen = prop.findtext(f"{_DAV}getcontentlength")
                if clen is not None:
                    try:
                        size = int(clen)
                    except ValueError:
                        size = None
                last_modified = prop.findtext(f"{_DAV}getlastmodified") or ""
                etag = prop.findtext(f"{_DAV}getetag") or ""
            entries.append({"path": path, "collection": is_collection,
                            "size": size, "last_modified": last_modified,
                            "etag": etag})
        return entries

    def _get_file(self, path: str) -> bytes:
        """GET one file's bytes. 401/403 -> NextcloudAuthError even here (a
        credential failure that surfaces mid-download fails the cycle); any
        other HTTP failure propagates as RuntimeError — the caller soft-skips
        the file (one unreachable file never blocks the cycle)."""
        url = f"{self.dav}{self._quote_path(path)}"
        req = urllib.request.Request(
            url,
            headers={"Authorization": self._auth, "User-Agent": USER_AGENT},
        )
        try:
            with urllib.request.urlopen(req, timeout=REQUEST_TIMEOUT) as r:
                return r.read()
        except urllib.error.HTTPError as e:
            if e.code in (401, 403):
                raise NextcloudAuthError(
                    f"Nextcloud: HTTP {e.code} — access denied, check "
                    f"NEXTCLOUD_USER / NEXTCLOUD_APP_PASSWORD") from None
            raise RuntimeError(f"Nextcloud {path}: HTTP {e.code}") from None

    # ------------------------------------------------------------- walk

    def _walk(self, avail: set[str], counts: dict, skipped_types: dict[str, int],
              noextractor: dict[str, int]) -> tuple[int, int]:
        """BFS from every configured root; returns (files seen, folders listed).

        Auth errors propagate (the cycle is skipped with a clear message); a
        missing directory (404) is logged and skipped; transient listing
        failures are collected and block the prune at documents()."""
        queue: deque[str] = deque(self.paths)
        files_seen = 0
        folders = 0
        while queue:
            if files_seen >= MAX_FILES:
                print(f"[nextcloud:{self.slug}] file cap {MAX_FILES} reached — "
                      f"walk stopped", flush=True)
                break
            if folders >= MAX_FOLDERS:
                print(f"[nextcloud:{self.slug}] folder cap {MAX_FOLDERS} "
                      f"reached — walk stopped", flush=True)
                break
            folder = queue.popleft()
            folders += 1
            try:
                entries = self._propfind(folder)
            except NextcloudAuthError:
                raise  # wrong credentials: the whole source is down
            except NextcloudNotFound as e:
                print(f"[nextcloud:{self.slug}] {folder}: {e} — skipping",
                      flush=True)
                continue
            except RuntimeError as e:
                self._errors.append(f"{folder}: {e}")
                print(f"[nextcloud:{self.slug}] {folder}: {e} — temporary error",
                      flush=True)
                continue
            for entry in entries:
                if entry["collection"]:
                    queue.append(entry["path"])
                    continue
                if files_seen >= MAX_FILES:
                    print(f"[nextcloud:{self.slug}] file cap {MAX_FILES} "
                          f"reached — walk stopped", flush=True)
                    return files_seen, folders
                files_seen += 1
                try:
                    self._index_one(entry["path"], entry, avail, counts,
                                    skipped_types, noextractor)
                except NextcloudAuthError:
                    raise  # credentials expired mid-cycle: the source is down
                except Exception as e:
                    # safety net: one bad file must never break the cycle
                    counts["unreadable"] += 1
                    print(f"[nextcloud:{self.slug}] {entry['path']}: unexpected "
                          f"error ({e}) — skipped", flush=True)
        return files_seen, folders

    # ---------------------------------------------------------- per-file

    def _index_one(self, path: str, entry: dict, avail: set[str], counts: dict,
                   skipped_types: dict[str, int],
                   noextractor: dict[str, int]) -> None:
        """One file: size gate (getcontentlength, before any download), then
        the text / document / other branch."""
        ext = os.path.splitext(path)[1].lower()
        size = entry.get("size")
        if size is not None and size > self.max_kb * 1024:
            counts["big"] += 1
            print(f"[nextcloud:{self.slug}] {path}: larger than limit "
                  f"{self.max_kb} KB — skipped", flush=True)
            return
        if ext in SUPPORTED_EXTS:
            if ext not in avail:
                counts["noextractor"] += 1
                noextractor[ext] = noextractor.get(ext, 0) + 1
                print(f"[nextcloud:{self.slug}] {path}: no extractor library "
                      f"for {ext} — skipped", flush=True)
                return
        elif not indexable(path):
            counts["other"] += 1
            skip_key = ext or "(no extension)"
            skipped_types[skip_key] = skipped_types.get(skip_key, 0) + 1
            return
        # the file is worth downloading: a failed GET is a soft skip
        try:
            body = self._get_file(path)
        except NextcloudAuthError:
            raise
        except Exception as e:
            counts["unreadable"] += 1
            print(f"[nextcloud:{self.slug}] {path}: download failed ({e}) — "
                  f"skipped", flush=True)
            return
        if ext in SUPPORTED_EXTS:
            self._index_document(path, entry, ext, body, counts, noextractor)
        else:
            self._index_text(path, entry, body, counts)

    def _index_text(self, path: str, entry: dict, body: bytes,
                    counts: dict) -> None:
        """Text/code file: UTF-8 decode, NUL means binary, blank means empty."""
        text = body.decode("utf-8", errors="replace")
        if "\x00" in text:
            counts["binary"] += 1
            print(f"[nextcloud:{self.slug}] {path}: binary content — skipped",
                  flush=True)
            return
        if not text.strip():
            counts["empty"] += 1
            return
        self._docs.append(Doc(
            id=path,
            title=os.path.basename(path),
            url=f"{self.base}/f/{self._quote_path(path).lstrip('/')}",
            text=text[:MAX_DOC_CHARS],
            space=self.user,
            kind=self.kind,
            meta=self._meta(entry),
            # WebDAV hands the stamp as an HTTP-date (RFC 1123)
            updated_ts=to_unix_ts(entry.get("last_modified")),
        ))
        counts["ok"] += 1

    def _index_document(self, path: str, entry: dict, ext: str, body: bytes,
                        counts: dict, noextractor: dict[str, int]) -> None:
        """PDF/Office file: bytes -> extractors.extract -> MIN_CHARS gate."""
        try:
            text = (extract(body, os.path.basename(path)) or "").strip()
        except (NoTextLayer, ExtractorError) as e:
            counts["unreadable"] += 1
            print(f"[nextcloud:{self.slug}] {path}: extraction failed ({e}) — "
                  f"skipped", flush=True)
            return
        except ExtractorUnavailable as e:
            # the library disappeared mid-cycle — same soft degradation
            counts["noextractor"] += 1
            noextractor[ext] = noextractor.get(ext, 0) + 1
            print(f"[nextcloud:{self.slug}] {path}: {e}", flush=True)
            return
        if len(text) < MIN_CHARS:
            counts["empty"] += 1
            return
        meta = self._meta(entry)
        meta["extractor"] = ext.lstrip(".")
        meta["chars"] = len(text)
        self._docs.append(Doc(
            id=path,
            title=os.path.basename(path),
            url=f"{self.base}/f/{self._quote_path(path).lstrip('/')}",
            text=text[:MAX_DOC_CHARS],
            space=self.user,
            kind=self.kind,
            meta=meta,
            updated_ts=to_unix_ts(entry.get("last_modified")),
        ))
        counts["ok"] += 1

    @staticmethod
    def _meta(entry: dict) -> dict:
        """Shared meta of every indexed file."""
        return {"size": entry.get("size"),
                "last_modified": entry.get("last_modified", ""),
                "etag": entry.get("etag", "")}

    # ----------------------------------------------------------------- sync

    def sync(self) -> None:
        """Walk every configured root, then download/extract each file.

        A listing failure is collected (transient — blocks the prune); every
        per-file failure is a skip with a log — the cycle never fails on a
        single file."""
        self._docs = []
        self._errors = []
        avail = available_exts()  # once per cycle, like s3
        counts = {"ok": 0, "empty": 0, "big": 0, "unreadable": 0,
                  "binary": 0, "other": 0, "noextractor": 0}
        skipped_types: dict[str, int] = {}
        noextractor: dict[str, int] = {}
        files_seen, folders = self._walk(avail, counts, skipped_types, noextractor)
        print(
            f"[nextcloud:{self.slug}] files seen: {files_seen}, folders: "
            f"{folders}, indexed: {counts['ok']}, "
            f"skipped: empty {counts['empty']}, big {counts['big']}, "
            f"unreadable {counts['unreadable']}, binary {counts['binary']}, "
            f"other types {counts['other']}, no extractor "
            f"{counts['noextractor']}",
            flush=True,
        )
        if skipped_types:
            detail = ", ".join(f"{k}×{v}" for k, v in sorted(skipped_types.items()))
            print(f"[nextcloud:{self.slug}] skipped types: {detail}", flush=True)
        if noextractor:
            detail = ", ".join(f"{k}×{v}" for k, v in sorted(noextractor.items()))
            print(f"[nextcloud:{self.slug}] no extractor library: {detail} — "
                  f"soft degradation", flush=True)

    def documents(self) -> Iterator[Doc]:
        yield from self._docs
        if self._errors:
            # transient listing failures block the cycle's prune (sync.py: the
            # walk is not complete), so a network blip does not remove already
            # indexed files
            preview = "; ".join(self._errors[:10])
            raise RuntimeError(
                f"nextcloud: {len(self._errors)} listing failures: {preview}")


@register_source("nextcloud")
def create(env: dict) -> NextcloudSource | None:
    """Gate: no URL/user/app password/paths — no source. An invalid
    NEXTCLOUD_MAX_FILE_KB falls back to the default with a log."""
    url = (env.get("NEXTCLOUD_URL") or "").strip()
    user = (env.get("NEXTCLOUD_USER") or "").strip()
    app_password = (env.get("NEXTCLOUD_APP_PASSWORD") or "").strip()
    paths = _parse_paths(env.get("NEXTCLOUD_PATHS") or "")
    if not url or not user or not app_password or not paths:
        return None
    max_kb = _max_file_kb(env.get("NEXTCLOUD_MAX_FILE_KB") or "")
    return NextcloudSource(url, user, app_password, paths, max_kb)