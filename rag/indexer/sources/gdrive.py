"""Google Drive connector: folder files -> Doc (source "gdrive").

Indexes the files of one or more Google Drive folders (the service account
must have read access to them) through the same extractor layer as the s3
connector: text/code files by extension (the same `indexable` filter the
git walk uses) and PDF/Office documents via `rag.indexer.extractors` (same
libraries, same soft degradation). Google-native files go through the
Drive v3 export API: Docs and Slides export as text/plain, Sheets as
text/csv; other google-apps types (forms, drawings, scripts) are skipped.

google-auth is imported LAZILY inside the factory: without it (or without
any configured entry) the source is simply not created and the cycle
continues (sync.py catches the factory error and logs "[gdrive] not
created: ...").

env:
- GDRIVE_CREDENTIALS_FILE (required) — path to the service account key
  JSON. Empty — the source is not created (the gate); an unreadable file —
  a clear RuntimeError (sync.py logs "not created" and continues). The key
  material never enters logs or exception messages.
- GDRIVE_FOLDERS (required) — comma-separated folder ids or Drive folder
  URLs (https://drive.google.com/drive/folders/<ID>..., the mobile
  variant, or ?id=<ID>); entries are normalized to the folder id,
  deduplicated preserving order, malformed ones dropped with a warning.
  Without at least one valid entry the source is not created (the gate).
- GDRIVE_SCOPES (optional, default
  https://www.googleapis.com/auth/drive.readonly) — comma-separated OAuth
  scopes for the service account token.
- GDRIVE_MAX_FILE_KB (optional, default 2048) — per-file size limit; the
  listing's size is checked BEFORE any download and the download stream is
  capped too (export responses may carry no Content-Length). An invalid
  value falls back to the default without failing the cycle.
- GDRIVE_MAX_FILES (optional, default 500) — insurance cap on the files
  listed per folder per cycle.

Per-file behaviour (files are like s3 objects: a per-file failure is a
skip with a log, documents() never raises for them):
- text/code extension (indexable) — download (GET /files/<id>?alt=media),
  decode UTF-8 (errors=replace); a NUL byte after decoding means binary
  content — skip; empty/whitespace-only — skip (empty);
- PDF/Office extension (SUPPORTED_EXTS) — download bytes and extract via
  `extract`; no library for the extension — soft skip (no extractor
  counter); corrupt file or scan without a text layer — skip (unreadable);
  shorter than MIN_CHARS — skip (empty);
- Google-native (application/vnd.google-apps.*): Docs/Slides export as
  text/plain, Sheets as text/csv (GET /files/<id>/export?mimeType=...);
  export output shorter than MIN_CHARS — skip (empty); other google-apps
  types — skip (google-native counter);
- shortcuts (application/vnd.google-apps.shortcut) are skipped too — a v1
  limitation, the target file is not resolved;
- any other extension — skip (other types counter, summary detail);
- a failed download/export — soft skip (unreadable counter): one
  unreachable file never blocks the cycle.

Folder listing failures are transient: they are collected and reported at
the end of documents() so the indexer's prune of the cycle is blocked (the
github pattern) — a network blip must not remove already indexed points. A
missing folder (404/410) is a deterministic skip (logged, no prune block).

HTTP error mapping (Drive v3): 401 — "token rejected" (google-auth
refreshes the token itself; one bad cycle is not fatal); 403 — quota/
rate-limit or access-not-configured, transient with a hint to check that
the Drive API is enabled and the service account has folder access; only
whitelisted reason codes (quotaExceeded etc.) are extracted from the error
body, the body itself is never printed; 404/410 — GDriveNotFound;
429/5xx — transient; network/timeout — RuntimeError.

Text is cut to MAX_DOC_CHARS like every other source (state.json
protection). Doc id is the Drive file id, space is the folder id the file
was found in; state key `gdrive:drive`; incrementality — on the indexer
side: sha256 of the document text.
"""
import json
import os
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timezone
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

API_BASE = "https://www.googleapis.com/drive/v3"
DEFAULT_SCOPES = "https://www.googleapis.com/auth/drive.readonly"
REQUEST_TIMEOUT = 30
LIST_PAGE_SIZE = 200          # pageSize per files.list page
READ_CHUNK = 65536            # download stream chunk for the size cap
MAX_DOC_CHARS = 40000         # state.json protection: same limit as s3
DEFAULT_MAX_FILE_KB = 2048    # per-file size limit (GDRIVE_MAX_FILE_KB)
DEFAULT_MAX_FILES = 500       # insurance cap per folder (GDRIVE_MAX_FILES)

GOOGLE_NATIVE = "application/vnd.google-apps."
SHORTCUT_MIME = GOOGLE_NATIVE + "shortcut"
# Google-native mimeType -> export format (GET /files/<id>/export?mimeType=...)
EXPORT_MIME = {
    GOOGLE_NATIVE + "document": "text/plain",
    GOOGLE_NATIVE + "spreadsheet": "text/csv",
    GOOGLE_NATIVE + "presentation": "text/plain",
}
# Only these reason codes may appear in error messages: the Drive error
# body can echo the request, so nothing else from it is ever printed.
_ERROR_REASONS = {
    "quotaExceeded", "rateLimitExceeded", "userRateLimitExceeded",
    "accessNotConfigured", "forbidden", "notFound", "unavailable",
}
_QUOTA_REASONS = {"quotaExceeded", "rateLimitExceeded", "userRateLimitExceeded"}


class GDriveNotFound(RuntimeError):
    """404/410: the file or folder is gone — a deterministic skip."""


class _FileTooLarge(RuntimeError):
    """The download stream passed max_kb*1024 bytes — a deterministic skip
    (big); the response is aborted, not buffered."""


def _parse_folders(raw: str) -> list[str]:
    """GDRIVE_FOLDERS -> deduplicated folder id list, order preserved.

    Entries are bare folder ids or Drive folder URLs (…/drive/folders/<ID>,
    the mobile variant, or ?id=<ID>); malformed ones are dropped with a
    warning.
    """
    folders: list[str] = []
    for entry in (raw or "").split(","):
        entry = entry.strip()
        if not entry:
            continue
        folder_id = _entry_to_folder_id(entry)
        if not folder_id:
            print(f"[gdrive] invalid GDRIVE_FOLDERS entry {entry!r} — skipped",
                  flush=True)
            continue
        if folder_id not in folders:
            folders.append(folder_id)
    return folders


def _entry_to_folder_id(entry: str) -> str:
    """One GDRIVE_FOLDERS entry -> folder id or "" when malformed.

    A bare entry without "://" is the id itself (whitespace makes it
    invalid); a URL yields the segment after "/folders/" or the "id"
    query parameter.
    """
    if "://" not in entry:
        return "" if any(c.isspace() for c in entry) else entry
    parts = urllib.parse.urlsplit(entry)
    if "/folders/" in parts.path:
        segment = parts.path.split("/folders/", 1)[1].split("/", 1)[0].strip()
        if segment:
            return segment
    return urllib.parse.parse_qs(parts.query).get("id", [""])[0].strip()


def _expired(credentials) -> bool:
    """True when the credentials carry a past expiry timestamp."""
    expiry = getattr(credentials, "expiry", None)
    if expiry is None:
        return False
    if expiry.tzinfo is None:
        expiry = expiry.replace(tzinfo=timezone.utc)
    return expiry <= datetime.now(timezone.utc)


class ServiceAccountTokenProvider:
    """Access-token provider for a service account (lazy google-auth).

    Holds the key file path and the scopes; the credentials object is
    created on the first token() call (the google-auth import happens
    there too) and refreshed through google.auth.transport.requests.Request
    whenever it is invalid or past its expiry. Key material never enters
    logs or exception messages.
    """

    def __init__(self, credentials_file: str, scopes: list[str]):
        self._credentials_file = credentials_file
        self._scopes = list(scopes)
        self._credentials = None   # created on the first token() call
        self._request = None       # the refresh transport, created on demand

    def token(self) -> str:
        """A current access token, refreshing it when needed."""
        if self._credentials is None:
            from google.oauth2 import service_account
            self._credentials = (
                service_account.Credentials.from_service_account_file(
                    self._credentials_file, scopes=self._scopes)
            )
        if not self._credentials.valid or _expired(self._credentials):
            if self._request is None:
                from google.auth.transport.requests import Request
                self._request = Request()
            self._credentials.refresh(self._request)
        token = self._credentials.token
        if not token:
            raise RuntimeError(
                "Google Drive token provider: no access token after refresh "
                "— check the service account key file"
            )
        return token


def _error_reasons(e: urllib.error.HTTPError) -> set[str]:
    """Whitelisted reason codes from an HTTPError body.

    The body itself is never printed (it may echo the request); only the
    known reason strings are extracted, everything else is ignored.
    """
    try:
        raw = e.read(65536)
        data = json.loads(raw.decode("utf-8", errors="replace"))
    except Exception:
        return set()
    reasons: set[str] = set()
    err = data.get("error") if isinstance(data, dict) else None
    if not isinstance(err, dict):
        return reasons
    code = err.get("code")
    if isinstance(code, str) and code in _ERROR_REASONS:
        reasons.add(code)
    for item in err.get("errors") or []:
        if isinstance(item, dict):
            reason = str(item.get("reason") or "")
            if reason in _ERROR_REASONS:
                reasons.add(reason)
    return reasons


class GDriveSource(Source):
    name = "gdrive"
    kind = "document"
    slug = "drive"   # state key `gdrive:drive`

    def __init__(self, token_provider, folders: list[str],
                 max_kb: int = DEFAULT_MAX_FILE_KB,
                 max_files: int = DEFAULT_MAX_FILES):
        # token_provider: any callable () -> str (the ServiceAccountTokenProvider
        # .token in production, a fake in tests); it is called per request so
        # the bearer token is always fresh
        self._token_provider = token_provider
        self.folders = list(folders)
        self.max_kb = max_kb
        self.max_files = max_files
        self._docs: list[Doc] = []
        self._errors: list[str] = []

    # ------------------------------------------------------------- HTTP

    def _request(self, path: str, params: dict | None = None,
                 cap: bool = False) -> tuple[bytes, dict]:
        """GET <API_BASE><path>; returns (body bytes, lowercase headers).

        The bearer token is fetched per request (the provider refreshes as
        needed) and travels only in the Authorization header — never in
        logs. With cap=True the body is read in chunks and a response past
        max_kb*1024 bytes aborts with _FileTooLarge (export responses may
        carry no Content-Length).

        Error mapping (HTTPError): 401 — "token rejected" (google-auth
        refreshes by itself, one bad cycle is not fatal); 403 — quota or
        access-not-configured, transient with a hint; 404/410 —
        GDriveNotFound; 429/5xx — transient; network/timeout — RuntimeError.
        """
        url = f"{API_BASE}{path}"
        if params:
            url = f"{url}?{urllib.parse.urlencode(params)}"
        headers = {
            "Authorization": f"Bearer {self._token_provider()}",
            "User-Agent": USER_AGENT,
            "Accept": "application/json",
        }
        req = urllib.request.Request(url, headers=headers)
        try:
            with urllib.request.urlopen(req, timeout=REQUEST_TIMEOUT) as r:
                body = self._read_capped(r) if cap else r.read()
                resp_headers = {k.lower(): v for k, v in r.headers.items()}
        except urllib.error.HTTPError as e:
            raise self._http_error(e, path) from None
        except (urllib.error.URLError, TimeoutError, OSError) as e:
            reason = getattr(e, "reason", e)
            raise RuntimeError(f"Drive {path}: {reason}") from None
        return body, resp_headers

    def _read_capped(self, resp) -> bytes:
        """Read the response body in chunks, aborting past max_kb*1024 bytes
        (the listing size may be absent or wrong for Google-native exports)."""
        limit = self.max_kb * 1024
        chunks: list[bytes] = []
        total = 0
        while True:
            chunk = resp.read(READ_CHUNK)
            if not chunk:
                break
            total += len(chunk)
            if total > limit:
                raise _FileTooLarge(f"larger than limit {self.max_kb} KB")
            chunks.append(chunk)
        return b"".join(chunks)

    def _http_error(self, e: urllib.error.HTTPError, path: str) -> RuntimeError:
        """HTTPError -> exception with a safe message: the response body is
        never printed, only whitelisted reason codes are quoted."""
        if e.code == 401:
            return RuntimeError(
                f"Drive {path}: HTTP 401 — token rejected (google-auth "
                f"refreshes the token; the next cycle retries)"
            )
        if e.code in (404, 410):
            return GDriveNotFound(f"Drive {path}: HTTP {e.code} — gone")
        if e.code == 403:
            reasons = _error_reasons(e)
            quota = reasons & _QUOTA_REASONS
            if quota:
                return RuntimeError(
                    f"Drive {path}: HTTP 403 — quota/rate limit "
                    f"({', '.join(sorted(quota))}) — temporary"
                )
            hint = f" ({', '.join(sorted(reasons))})" if reasons else ""
            return RuntimeError(
                f"Drive {path}: HTTP 403 — access denied{hint}: check the "
                f"Drive API is enabled for the project and the service "
                f"account has access to the folder — temporary"
            )
        if e.code == 429 or e.code >= 500:
            return RuntimeError(f"Drive {path}: HTTP {e.code} — temporary")
        return RuntimeError(f"Drive {path}: HTTP {e.code}")

    def _get_json(self, path: str, params: dict | None = None) -> dict:
        body, _ = self._request(path, params)
        try:
            data = json.loads(body.decode("utf-8", errors="replace")) if body else {}
        except json.JSONDecodeError:
            raise RuntimeError(
                f"Drive {path}: response is not JSON (len={len(body)})") from None
        if not isinstance(data, dict):
            raise RuntimeError(f"Drive {path}: unexpected response shape")
        return data

    # ----------------------------------------------------------- listing

    def _list_files(self, folder_id: str) -> list[dict]:
        """GET /files for one folder with pageToken pagination (pageSize=200),
        capped at self.max_files per folder. Raises on a listing failure
        (transient — collected by sync, blocks the prune at documents())."""
        items: list[dict] = []
        query = f"'{folder_id}' in parents and trashed = false"
        fields = ("nextPageToken, files(id, name, mimeType, size, modifiedTime, "
                  "webViewLink, shortcutDetails)")
        token = None
        while True:
            params: dict = {"q": query, "fields": fields,
                            "pageSize": LIST_PAGE_SIZE}
            if token:
                params["pageToken"] = token
            data = self._get_json("/files", params)
            items.extend(f for f in (data.get("files") or []) if isinstance(f, dict))
            token = str(data.get("nextPageToken") or "") or None
            if len(items) >= self.max_files or not token:
                break
        if len(items) > self.max_files:
            print(f"[gdrive:{self.slug}] folder {folder_id}: file cap "
                  f"{self.max_files} reached — "
                  f"{len(items) - self.max_files} more skipped", flush=True)
            items = items[:self.max_files]
        return items

    # ---------------------------------------------------------- download

    def _download(self, file_id: str) -> bytes:
        """Regular file bytes: GET /files/<id>?alt=media (stream-capped)."""
        body, _ = self._request(f"/files/{file_id}", {"alt": "media"}, cap=True)
        return body

    def _export(self, file_id: str, mime: str) -> bytes:
        """Google-native export: GET /files/<id>/export?mimeType=<mime>."""
        body, _ = self._request(f"/files/{file_id}/export",
                                {"mimeType": mime}, cap=True)
        return body

    # ---------------------------------------------------------------- sync

    def sync(self) -> None:
        """List every folder, then download/extract each file.

        A listing failure is collected (transient — blocks the prune); a
        missing folder (404/410) is a deterministic skip; every per-file
        failure is a skip with a log — the cycle never fails on a single
        file."""
        self._docs = []
        self._errors = []
        avail = available_exts()  # once per cycle, like s3
        counts = {"ok": 0, "empty": 0, "big": 0, "unreadable": 0,
                  "binary": 0, "other": 0, "noextractor": 0,
                  "googlenative": 0, "shortcut": 0}
        skipped_types: dict[str, int] = {}
        noextractor: dict[str, int] = {}
        seen = 0
        for folder_id in self.folders:
            try:
                items = self._list_files(folder_id)
            except GDriveNotFound as e:
                print(f"[gdrive:{self.slug}] folder {folder_id}: {e} — skipping",
                      flush=True)
                continue
            except Exception as e:
                # transient listing failure: block the prune at documents()
                self._errors.append(f"{folder_id}: {e}")
                print(f"[gdrive:{self.slug}] folder {folder_id}: {e} "
                      f"— temporary error", flush=True)
                continue
            for item in items:
                seen += 1
                name = str(item.get("name") or "")
                try:
                    self._index_one(folder_id, item, avail, counts,
                                    skipped_types, noextractor)
                except Exception as e:
                    # safety net: one bad file must never break the cycle
                    counts["unreadable"] += 1
                    print(f"[gdrive:{self.slug}] {folder_id}/{name}: unexpected "
                          f"error ({e}) — skipped", flush=True)

        print(
            f"[gdrive:{self.slug}] folders: {len(self.folders)}, "
            f"files seen: {seen}, indexed: {counts['ok']}, "
            f"skipped: empty {counts['empty']}, big {counts['big']}, "
            f"unreadable {counts['unreadable']}, binary {counts['binary']}, "
            f"other types {counts['other']}, no extractor {counts['noextractor']}, "
            f"google-native {counts['googlenative']}, shortcuts {counts['shortcut']}",
            flush=True,
        )
        if skipped_types:
            detail = ", ".join(f"{k}×{v}" for k, v in sorted(skipped_types.items()))
            print(f"[gdrive:{self.slug}] skipped types: {detail}", flush=True)
        if noextractor:
            detail = ", ".join(f"{k}×{v}" for k, v in sorted(noextractor.items()))
            print(f"[gdrive:{self.slug}] no extractor library: {detail} — soft degradation",
                  flush=True)

    def _index_one(self, folder_id: str, item: dict, avail: set[str],
                   counts: dict, skipped_types: dict[str, int],
                   noextractor: dict[str, int]) -> None:
        """One file: size gate (the listing size, before any download), then
        the shortcut / Google-native export / document / text / other branch."""
        file_id = str(item.get("id") or "")
        name = str(item.get("name") or "")
        mime = str(item.get("mimeType") or "")
        if not file_id or not name:
            return
        if mime == SHORTCUT_MIME:
            counts["shortcut"] += 1  # v1 limitation: shortcuts are skipped
            print(f"[gdrive:{self.slug}] {folder_id}/{name}: shortcut — skipped "
                  f"(v1 limitation)", flush=True)
            return
        try:
            size = int(item.get("size") or 0)
        except (TypeError, ValueError):
            size = 0
        if size > self.max_kb * 1024:
            counts["big"] += 1
            print(f"[gdrive:{self.slug}] {folder_id}/{name}: larger than limit "
                  f"{self.max_kb} KB — skipped", flush=True)
            return
        if mime.startswith(GOOGLE_NATIVE):
            self._index_google_native(folder_id, item, counts)
            return
        ext = os.path.splitext(name)[1].lower()
        if ext in SUPPORTED_EXTS:
            if ext not in avail:
                counts["noextractor"] += 1
                noextractor[ext] = noextractor.get(ext, 0) + 1
                print(f"[gdrive:{self.slug}] {folder_id}/{name}: no extractor "
                      f"library for {ext} — skipped", flush=True)
                return
        elif not indexable(name):
            counts["other"] += 1
            skip_key = ext or "(no extension)"
            skipped_types[skip_key] = skipped_types.get(skip_key, 0) + 1
            return
        # the file is worth downloading: a failed download is a soft skip
        try:
            body = self._download(file_id)
        except _FileTooLarge as e:
            counts["big"] += 1
            print(f"[gdrive:{self.slug}] {folder_id}/{name}: {e} — skipped",
                  flush=True)
            return
        except Exception as e:
            counts["unreadable"] += 1
            print(f"[gdrive:{self.slug}] {folder_id}/{name}: download failed "
                  f"({e}) — skipped", flush=True)
            return
        if ext in SUPPORTED_EXTS:
            self._index_document(folder_id, item, ext, body, counts, noextractor)
        else:
            self._index_text(folder_id, item, body, counts)

    def _index_google_native(self, folder_id: str, item: dict,
                             counts: dict) -> None:
        """Google-native file: export to text (Docs/Slides -> text/plain,
        Sheets -> text/csv); other google-apps types are skipped (v1)."""
        file_id = str(item.get("id") or "")
        name = str(item.get("name") or "")
        mime = str(item.get("mimeType") or "")
        export_mime = EXPORT_MIME.get(mime)
        if not export_mime:
            counts["googlenative"] += 1
            print(f"[gdrive:{self.slug}] {folder_id}/{name}: {mime} has no "
                  f"export mapping — skipped", flush=True)
            return
        try:
            body = self._export(file_id, export_mime)
        except _FileTooLarge as e:
            counts["big"] += 1
            print(f"[gdrive:{self.slug}] {folder_id}/{name}: {e} — skipped",
                  flush=True)
            return
        except Exception as e:
            counts["unreadable"] += 1
            print(f"[gdrive:{self.slug}] {folder_id}/{name}: export failed "
                  f"({e}) — skipped", flush=True)
            return
        text = body.decode("utf-8", errors="replace").strip()
        if len(text) < MIN_CHARS:
            counts["empty"] += 1
            return
        self._docs.append(Doc(
            id=file_id,
            title=name,
            url=self._url(file_id, item),
            text=text[:MAX_DOC_CHARS],
            space=folder_id,
            kind=self.kind,
            meta=self._meta(folder_id, item),
            updated_ts=to_unix_ts(item.get("modifiedTime")),
        ))
        counts["ok"] += 1

    def _index_text(self, folder_id: str, item: dict, body: bytes,
                    counts: dict) -> None:
        """Text/code file: UTF-8 decode, NUL means binary, blank means empty."""
        file_id = str(item.get("id") or "")
        name = str(item.get("name") or "")
        text = body.decode("utf-8", errors="replace")
        if "\x00" in text:
            counts["binary"] += 1
            print(f"[gdrive:{self.slug}] {folder_id}/{name}: binary content — skipped",
                  flush=True)
            return
        if not text.strip():
            counts["empty"] += 1
            return
        self._docs.append(Doc(
            id=file_id,
            title=name,
            url=self._url(file_id, item),
            text=text[:MAX_DOC_CHARS],
            space=folder_id,
            kind=self.kind,
            meta=self._meta(folder_id, item),
            updated_ts=to_unix_ts(item.get("modifiedTime")),
        ))
        counts["ok"] += 1

    def _index_document(self, folder_id: str, item: dict, ext: str,
                        body: bytes, counts: dict,
                        noextractor: dict[str, int]) -> None:
        """PDF/Office file: bytes -> extractors.extract -> MIN_CHARS gate."""
        file_id = str(item.get("id") or "")
        name = str(item.get("name") or "")
        try:
            text = (extract(body, name) or "").strip()
        except (NoTextLayer, ExtractorError) as e:
            counts["unreadable"] += 1
            print(f"[gdrive:{self.slug}] {folder_id}/{name}: extraction failed "
                  f"({e}) — skipped", flush=True)
            return
        except ExtractorUnavailable as e:
            # the library disappeared mid-cycle — same soft degradation
            counts["noextractor"] += 1
            noextractor[ext] = noextractor.get(ext, 0) + 1
            print(f"[gdrive:{self.slug}] {folder_id}/{name}: {e}", flush=True)
            return
        if len(text) < MIN_CHARS:
            counts["empty"] += 1
            return
        meta = self._meta(folder_id, item)
        meta["extractor"] = ext.lstrip(".")
        meta["chars"] = len(text)
        self._docs.append(Doc(
            id=file_id,
            title=name,
            url=self._url(file_id, item),
            text=text[:MAX_DOC_CHARS],
            space=folder_id,
            kind=self.kind,
            meta=meta,
            updated_ts=to_unix_ts(item.get("modifiedTime")),
        ))
        counts["ok"] += 1

    def _url(self, file_id: str, item: dict) -> str:
        """webViewLink from the listing, with the canonical file URL as fallback."""
        return str(item.get("webViewLink") or "").strip() or \
            f"https://drive.google.com/file/d/{file_id}/view"

    def _meta(self, folder_id: str, item: dict) -> dict:
        """Shared meta of every indexed file."""
        return {
            "file_id": str(item.get("id") or ""),
            "name": str(item.get("name") or ""),
            "mime_type": str(item.get("mimeType") or ""),
            "size": item.get("size"),
            "modified_time": str(item.get("modifiedTime") or ""),
            "folder": folder_id,
        }

    # ------------------------------------------------------------ documents

    def documents(self) -> Iterator[Doc]:
        yield from self._docs
        if self._errors:
            # transient listing failures block the cycle's prune (sync.py:
            # the walk is not complete), so a network blip does not remove
            # already indexed files
            preview = "; ".join(self._errors[:10])
            raise RuntimeError(f"gdrive: {len(self._errors)} listing failures: {preview}")


@register_source("gdrive")
def create(env: dict) -> GDriveSource | None:
    """Gate: no GDRIVE_FOLDERS — no source. The key file is read here (an
    unreadable file is a clear RuntimeError); google-auth is imported
    lazily: its absence raises RuntimeError (sync.py logs "not created" and
    continues). The key material never enters logs."""
    folders = _parse_folders(env.get("GDRIVE_FOLDERS") or "")
    if not folders:
        return None
    key_file = (env.get("GDRIVE_CREDENTIALS_FILE") or "").strip()
    if not key_file:
        return None
    try:
        with open(key_file, "rb"):
            pass  # readability check only: the contents never leave here
    except OSError as e:
        raise RuntimeError(
            f"Google Drive connector cannot read service account key file "
            f"{key_file!r}: {e}"
        ) from e
    try:
        from google.oauth2 import service_account  # noqa: F401 — import check
        from google.auth import transport  # noqa: F401 — import check
    except ImportError as e:
        raise RuntimeError(
            "Google Drive connector requires google-auth — install it "
            "(docker/indexer-gdrive-requirements.txt) or leave GDRIVE_FOLDERS empty"
        ) from e
    scopes = [s.strip() for s in (env.get("GDRIVE_SCOPES") or "").split(",")
              if s.strip()]
    if not scopes:
        scopes = [DEFAULT_SCOPES]
    max_kb = DEFAULT_MAX_FILE_KB
    raw = (env.get("GDRIVE_MAX_FILE_KB") or "").strip()
    if raw:
        try:
            parsed = int(raw)
            if parsed > 0:
                max_kb = parsed
        except ValueError:
            pass  # invalid value — default, documented in the module header
    max_files = DEFAULT_MAX_FILES
    raw = (env.get("GDRIVE_MAX_FILES") or "").strip()
    if raw:
        try:
            parsed = int(raw)
            if parsed > 0:
                max_files = parsed
        except ValueError:
            pass
    provider = ServiceAccountTokenProvider(key_file, scopes)
    return GDriveSource(provider.token, folders, max_kb, max_files)
