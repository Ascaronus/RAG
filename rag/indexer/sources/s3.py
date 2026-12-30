"""S3/MinIO connector: bucket objects -> Doc (source "s3").

Indexes objects of one or more S3 buckets (optionally scoped to a prefix)
through the same extractor layer as the local-files connector: text/code
objects by extension (the same `indexable` filter the git walk uses) and
PDF/Office documents via `rag.indexer.extractors` (same libraries, same
soft degradation). Works against AWS S3 and any S3-compatible storage
(MinIO, Cloudflare R2, LocalStack) through a custom endpoint URL.

boto3 is imported LAZILY inside the factory: without it (or without any
configured entry) the source is simply not created and the cycle continues
(sync.py catches the factory error and logs "[s3] not created: ...").

env:
- RAG_S3_BUCKETS (required) — comma-separated entries `bucket` or
  `bucket/prefix` (prefix — a "folder" inside the bucket, no leading or
  trailing "/"). Entries are deduplicated preserving order; empty ones
  after strip are dropped. Without at least one entry the source is not
  created (the gate).
- RAG_S3_ENDPOINT_URL (optional) — custom endpoint passed to the boto3
  client as endpoint_url (MinIO/R2/LocalStack). Empty — AWS; the state key
  is then `s3:aws`, with an endpoint — `s3:<endpoint host>`.
- RAG_S3_REGION (optional) — region_name for the client (None when empty).
- AWS_ACCESS_KEY_ID, AWS_SECRET_ACCESS_KEY (optional) — passed to the
  client explicitly when present in the env dict; otherwise boto3 picks
  up its own env/instance profile. Secrets never enter logs.
- RAG_S3_MAX_FILE_KB (optional, default 2048) — per-object size limit;
  the listing's ContentLength is checked BEFORE any download, a larger
  object is skipped with a log. An invalid value falls back to the default
  without failing the cycle.
- RAG_S3_MAX_OBJECTS (optional, default 5000) — insurance cap on the
  objects listed per target (bucket[/prefix]) per cycle.

Per-object behaviour (objects are like local files: a per-object failure
is a skip with a log, documents() never raises for them):
- text/code extension (indexable) — download, decode UTF-8
  (errors=replace); a NUL byte after decoding means binary content —
  skip; empty/whitespace-only — skip (empty);
- PDF/Office extension (SUPPORTED_EXTS) — download bytes and extract via
  `extract`; no library for the extension — soft skip (no extractor
  counter); corrupt file or scan without a text layer — skip (unreadable);
  shorter than MIN_CHARS — skip (empty);
- any other extension — skip (other types counter, summary detail);
- a failed download (get_object) — soft skip (unreadable counter): one
  unreachable object never blocks the cycle.

Listing failures (list_objects_v2) are transient: they are collected and
reported at the end of documents() so the indexer's prune of the cycle is
blocked (the github pattern) — a network blip must not remove already
indexed points.

Text is cut to MAX_DOC_CHARS like every other source (state.json
protection). Doc id and url are `s3://<bucket>/<key>` (S3 objects have no
web URL); state key `s3:<endpoint host>` or `s3:aws`; incrementality — on
the indexer side: sha256 of the document text.
"""
import os
import urllib.parse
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

from .base import Doc, Source, to_unix_ts
from .registry import register_source

MAX_DOC_CHARS = 40000          # state.json protection: same limit as local_files
DEFAULT_MAX_FILE_KB = 2048     # per-object size limit (RAG_S3_MAX_FILE_KB)
DEFAULT_MAX_OBJECTS = 5000     # insurance cap per target (RAG_S3_MAX_OBJECTS)
LIST_PAGE_SIZE = 1000          # MaxKeys per list_objects_v2 page


def _parse_targets(raw: str) -> list[tuple[str, str]]:
    """RAG_S3_BUCKETS -> deduplicated (bucket, prefix) list, order preserved.

    Entries are `bucket` or `bucket/prefix`; leading/trailing slashes of
    the whole entry and of the prefix are stripped; entries empty after
    strip are dropped; duplicates (same bucket+prefix) are kept once.
    """
    targets: list[tuple[str, str]] = []
    for entry in (raw or "").split(","):
        entry = entry.strip().strip("/")
        if not entry:
            continue
        bucket, _, prefix = entry.partition("/")
        bucket = bucket.strip()
        prefix = prefix.strip("/")
        if not bucket:
            continue
        if (bucket, prefix) not in targets:
            targets.append((bucket, prefix))
    return targets


def _last_modified_iso(value) -> str | None:
    """LastModified as ISO-8601 UTC (datetime), otherwise str(value)/None."""
    if isinstance(value, datetime):
        if value.tzinfo is None:
            value = value.replace(tzinfo=timezone.utc)
        return value.astimezone(timezone.utc).isoformat(timespec="seconds")
    if value is None:
        return None
    return str(value)


class S3Source(Source):
    name = "s3"
    kind = "document"
    slug = "aws"   # the factory replaces it with the endpoint host when set

    def __init__(self, client, targets: list[tuple[str, str]],
                 max_kb: int = DEFAULT_MAX_FILE_KB,
                 max_objects: int = DEFAULT_MAX_OBJECTS):
        # client: any object with list_objects_v2()/get_object() in the
        # boto3 shape — created ONLY in the factory (lazy boto3 import),
        # a fake is substituted in tests
        self.client = client
        self.targets = targets
        self.max_kb = max_kb
        self.max_objects = max_objects
        self._docs: list[Doc] = []
        self._errors: list[str] = []

    # ------------------------------------------------------------- listing

    def _list_objects(self, bucket: str, prefix: str) -> list[dict]:
        """list_objects_v2 with ContinuationToken pagination (MaxKeys=1000),
        capped at self.max_objects per target. Raises on a listing failure
        (transient — collected by sync, blocks the prune at documents())."""
        items: list[dict] = []
        token = None
        while True:
            kwargs = {"Bucket": bucket, "Prefix": prefix,
                      "MaxKeys": LIST_PAGE_SIZE}
            if token:
                kwargs["ContinuationToken"] = token
            page = self.client.list_objects_v2(**kwargs) or {}
            items.extend(page.get("Contents") or [])
            if len(items) >= self.max_objects:
                break
            if not page.get("IsTruncated"):
                break
            token = page.get("NextContinuationToken")
            if not token:
                break
        if len(items) > self.max_objects:
            print(f"[s3:{self.slug}] {bucket}/{prefix or '(root)'}: object cap "
                  f"{self.max_objects} reached — "
                  f"{len(items) - self.max_objects} more skipped", flush=True)
            items = items[:self.max_objects]
        return items

    def _get_object(self, bucket: str, key: str) -> bytes:
        """get_object body as bytes: boto3 returns bytes or a stream —
        both are supported (a file-like Body is read())."""
        resp = self.client.get_object(Bucket=bucket, Key=key)
        body = resp.get("Body")
        if hasattr(body, "read"):
            body = body.read()
        return body

    # ------------------------------------------------------------------ sync

    def sync(self) -> None:
        """List every target, then download/extract each object.

        A listing failure is collected (transient — blocks the prune);
        every per-object failure is a skip with a log — the cycle never
        fails on a single object."""
        self._docs = []
        self._errors = []
        avail = available_exts()  # once per cycle, like local_files
        counts = {"ok": 0, "empty": 0, "big": 0, "unreadable": 0,
                  "binary": 0, "other": 0, "noextractor": 0, "folder": 0}
        skipped_types: dict[str, int] = {}
        noextractor: dict[str, int] = {}
        seen = 0
        for bucket, prefix in self.targets:
            try:
                items = self._list_objects(bucket, prefix)
            except Exception as e:
                # transient listing failure: block the prune at documents()
                self._errors.append(f"{bucket}/{prefix or '(root)'}: {e}")
                print(f"[s3:{self.slug}] {bucket}/{prefix or '(root)'}: {e} "
                      f"— temporary error", flush=True)
                continue
            for item in items:
                key = str(item.get("Key") or "")
                if not key:
                    continue
                seen += 1
                if key.endswith("/"):
                    counts["folder"] += 1  # "folder" markers are not objects
                    continue
                try:
                    self._index_one(bucket, key, item, avail, counts,
                                    skipped_types, noextractor)
                except Exception as e:
                    # safety net: one bad object must never break the cycle
                    counts["unreadable"] += 1
                    print(f"[s3:{self.slug}] s3://{bucket}/{key}: unexpected "
                          f"error ({e}) — skipped", flush=True)

        print(
            f"[s3:{self.slug}] objects seen: {seen}, indexed: {counts['ok']}, "
            f"skipped: empty {counts['empty']}, big {counts['big']}, "
            f"unreadable {counts['unreadable']}, binary {counts['binary']}, "
            f"other types {counts['other']}, no extractor {counts['noextractor']}, "
            f"folders {counts['folder']}",
            flush=True,
        )
        if skipped_types:
            detail = ", ".join(f"{k}×{v}" for k, v in sorted(skipped_types.items()))
            print(f"[s3:{self.slug}] skipped types: {detail}", flush=True)
        if noextractor:
            detail = ", ".join(f"{k}×{v}" for k, v in sorted(noextractor.items()))
            print(f"[s3:{self.slug}] no extractor library: {detail} — soft degradation",
                  flush=True)

    def _index_one(self, bucket: str, key: str, item: dict, avail: set[str],
                   counts: dict, skipped_types: dict[str, int],
                   noextractor: dict[str, int]) -> None:
        """One object: size gate (ContentLength from the listing, before any
        download), then the text / document / other branch."""
        ext = os.path.splitext(key)[1].lower()
        size = item.get("Size") or 0
        if size > self.max_kb * 1024:
            counts["big"] += 1
            print(f"[s3:{self.slug}] s3://{bucket}/{key}: larger than limit "
                  f"{self.max_kb} KB — skipped", flush=True)
            return
        if ext in SUPPORTED_EXTS:
            if ext not in avail:
                counts["noextractor"] += 1
                noextractor[ext] = noextractor.get(ext, 0) + 1
                print(f"[s3:{self.slug}] s3://{bucket}/{key}: no extractor "
                      f"library for {ext} — skipped", flush=True)
                return
        elif not indexable(key):
            counts["other"] += 1
            skip_key = ext or "(no extension)"
            skipped_types[skip_key] = skipped_types.get(skip_key, 0) + 1
            return
        # the object is worth downloading: a failed get_object is a soft skip
        try:
            body = self._get_object(bucket, key)
        except Exception as e:
            counts["unreadable"] += 1
            print(f"[s3:{self.slug}] s3://{bucket}/{key}: download failed "
                  f"({e}) — skipped", flush=True)
            return
        if ext in SUPPORTED_EXTS:
            self._index_document(bucket, key, item, ext, body, counts, noextractor)
        else:
            self._index_text(bucket, key, item, body, counts)

    def _index_text(self, bucket: str, key: str, item: dict, body: bytes,
                    counts: dict) -> None:
        """Text/code object: UTF-8 decode, NUL means binary, blank means empty."""
        text = body.decode("utf-8", errors="replace")
        if "\x00" in text:
            counts["binary"] += 1
            print(f"[s3:{self.slug}] s3://{bucket}/{key}: binary content — skipped",
                  flush=True)
            return
        if not text.strip():
            counts["empty"] += 1
            return
        doc_id = f"s3://{bucket}/{key}"
        meta = self._meta(bucket, key, item)
        self._docs.append(Doc(
            id=doc_id,
            title=key.rsplit("/", 1)[-1],
            url=doc_id,  # S3 objects have no web URL
            text=text[:MAX_DOC_CHARS],
            space=bucket,
            kind=self.kind,
            meta=meta,
            updated_ts=to_unix_ts(meta.get("last_modified")),
        ))
        counts["ok"] += 1

    def _index_document(self, bucket: str, key: str, item: dict, ext: str,
                        body: bytes, counts: dict,
                        noextractor: dict[str, int]) -> None:
        """PDF/Office object: bytes -> extractors.extract -> MIN_CHARS gate."""
        try:
            text = (extract(body, key.rsplit("/", 1)[-1]) or "").strip()
        except (NoTextLayer, ExtractorError) as e:
            counts["unreadable"] += 1
            print(f"[s3:{self.slug}] s3://{bucket}/{key}: extraction failed "
                  f"({e}) — skipped", flush=True)
            return
        except ExtractorUnavailable as e:
            # the library disappeared mid-cycle — same soft degradation
            counts["noextractor"] += 1
            noextractor[ext] = noextractor.get(ext, 0) + 1
            print(f"[s3:{self.slug}] s3://{bucket}/{key}: {e}", flush=True)
            return
        if len(text) < MIN_CHARS:
            counts["empty"] += 1
            return
        meta = self._meta(bucket, key, item)
        meta["extractor"] = ext.lstrip(".")
        meta["chars"] = len(text)
        doc_id = f"s3://{bucket}/{key}"
        self._docs.append(Doc(
            id=doc_id,
            title=key.rsplit("/", 1)[-1],
            url=doc_id,  # S3 objects have no web URL
            text=text[:MAX_DOC_CHARS],
            space=bucket,
            kind=self.kind,
            meta=meta,
            updated_ts=to_unix_ts(meta.get("last_modified")),
        ))
        counts["ok"] += 1

    def _meta(self, bucket: str, key: str, item: dict) -> dict:
        """Shared meta of every indexed object."""
        return {
            "bucket": bucket,
            "key": key,
            "size": item.get("Size"),
            "last_modified": _last_modified_iso(item.get("LastModified")),
            "etag": item.get("ETag"),
        }

    # ------------------------------------------------------------ documents

    def documents(self) -> Iterator[Doc]:
        yield from self._docs
        if self._errors:
            # transient listing failures block the cycle's prune (sync.py:
            # the walk is not complete), so a network blip does not remove
            # already indexed objects
            preview = "; ".join(self._errors[:10])
            raise RuntimeError(f"s3: {len(self._errors)} listing failures: {preview}")


@register_source("s3")
def create(env: dict) -> S3Source | None:
    """Gate: no RAG_S3_BUCKETS — no source. boto3 is imported lazily: its
    absence raises RuntimeError (sync.py logs "not created" and continues);
    credentials travel only into the client, never into logs."""
    targets = _parse_targets(env.get("RAG_S3_BUCKETS") or "")
    if not targets:
        return None
    try:
        import boto3
    except ImportError as e:
        raise RuntimeError(
            "S3 connector requires boto3 — install it "
            "(docker/indexer-s3-requirements.txt) or leave RAG_S3_BUCKETS empty"
        ) from e
    kwargs: dict = {}
    endpoint = (env.get("RAG_S3_ENDPOINT_URL") or "").strip()
    if endpoint:
        kwargs["endpoint_url"] = endpoint
    region = (env.get("RAG_S3_REGION") or "").strip()
    if region:
        kwargs["region_name"] = region
    access_key = (env.get("AWS_ACCESS_KEY_ID") or "").strip()
    secret_key = (env.get("AWS_SECRET_ACCESS_KEY") or "").strip()
    if access_key:
        kwargs["aws_access_key_id"] = access_key
    if secret_key:
        kwargs["aws_secret_access_key"] = secret_key
    client = boto3.client("s3", **kwargs)
    max_kb = DEFAULT_MAX_FILE_KB
    raw = (env.get("RAG_S3_MAX_FILE_KB") or "").strip()
    if raw:
        try:
            parsed = int(raw)
            if parsed > 0:
                max_kb = parsed
        except ValueError:
            pass  # invalid value — default, documented in the module header
    max_objects = DEFAULT_MAX_OBJECTS
    raw = (env.get("RAG_S3_MAX_OBJECTS") or "").strip()
    if raw:
        try:
            parsed = int(raw)
            if parsed > 0:
                max_objects = parsed
        except ValueError:
            pass
    source = S3Source(client, targets, max_kb, max_objects)
    if endpoint:
        source.slug = urllib.parse.urlparse(endpoint).netloc or "aws"
    return source
