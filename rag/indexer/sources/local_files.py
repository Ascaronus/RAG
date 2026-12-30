"""Local files connector: files/directories/globs -> Doc (source "local").

Indexes local files on the indexer host: text/code files by extension (the
same `indexable` filter the git walk uses) and PDF/Office documents through
the extractors layer (same libraries and soft degradation as youtrack-att).

env:
- RAG_LOCAL_PATHS (required) — comma-separated files, directories or glob
  patterns (expanded with glob.glob(recursive=True); a literal file path
  works through glob too). Without it the source is disabled; empty entries
  after strip are dropped.
- RAG_LOCAL_EXCLUDE (optional) — comma-separated glob patterns; a file is
  excluded when a pattern matches its full path (fnmatch, separators are
  normalized) or its basename.
- RAG_LOCAL_MAX_FILE_KB (optional, default 2048) — per-file size limit;
  a larger file is skipped with a log. An invalid value falls back to the
  default without failing the cycle.

The directory walk (os.walk, followlinks=False) never descends into noise
directories: `.git`, `__pycache__`, `node_modules`, venv/env, build caches,
IDE dirs, dist/build/.next/.nuxt — and any hidden (dot) directory. Files are
deduplicated by abspath across all entries.

Per-file behaviour (a local file is not a transient network failure, so
documents() never raises and the cycle's prune is never blocked):
- text/code extension (indexable) — read as UTF-8 (errors=replace); a NUL
  byte after decoding means binary content — skip; empty/whitespace-only —
  skip (empty);
- PDF/Office extension (SUPPORTED_EXTS) — read bytes and extract via
  `extract`; no library for the extension — soft skip (no extractor
  counter, summary detail); corrupt file or scan without a text layer —
  skip (unreadable); shorter than MIN_CHARS — skip (empty);
- any other extension — skip (other types counter, summary detail).

Text is cut to MAX_DOC_CHARS like every other source (state.json
protection). Doc id and url are the file's abspath (local files have no web
URL); state key `local:local`; incrementality — on the indexer side: sha256
of the document text.
"""
import fnmatch
import glob
import os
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

MAX_DOC_CHARS = 40000          # state.json protection: same limit as kiwi/web/gitlab
DEFAULT_MAX_FILE_KB = 2048     # per-file size limit (RAG_LOCAL_MAX_FILE_KB)

# directories never walked into (plus every hidden directory — _is_noise_dir)
NOISE_DIRS = frozenset({
    ".git", "__pycache__", "node_modules", ".venv", "venv", "env", ".tox",
    ".mypy_cache", ".pytest_cache", ".idea", ".vscode", "dist", "build",
    ".next", ".nuxt",
})


def _is_noise_dir(name: str) -> bool:
    """Noise directory names are never walked into, hidden ones included."""
    return name.startswith(".") or name in NOISE_DIRS


def _mtime_iso(timestamp: float) -> str:
    """File mtime as ISO-8601 UTC with seconds precision."""
    return datetime.fromtimestamp(timestamp, tz=timezone.utc).isoformat(timespec="seconds")


class LocalFilesSource(Source):
    name = "local"
    kind = "document"
    slug = "local"

    def __init__(self, paths: list[str], exclude: list[str] | None = None,
                 max_kb: int = DEFAULT_MAX_FILE_KB):
        self.paths = paths
        self.exclude = exclude or []
        self.max_kb = max_kb
        self._docs: list[Doc] = []

    # ---------------------------------------------------------- collection

    def _excluded(self, path: str) -> bool:
        """RAG_LOCAL_EXCLUDE match: full path (either separator form) or basename."""
        forms = (path, path.replace(os.sep, "/"))
        basename = os.path.basename(path)
        return any(fnmatch.fnmatch(form, pattern) for pattern in self.exclude
                   for form in forms) or \
            any(fnmatch.fnmatch(basename, pattern) for pattern in self.exclude)

    def _collect_files(self) -> list[str]:
        """Expand every entry (directory walk or glob), dedup by abspath,
        apply RAG_LOCAL_EXCLUDE. Never raises: a bad pattern yields nothing."""
        files: list[str] = []
        seen: set[str] = set()
        for entry in self.paths:
            candidates: list[str] = []
            if os.path.isdir(entry):
                for root, dirs, names in os.walk(entry):
                    # prune noise directories at the directory level
                    dirs[:] = sorted(d for d in dirs if not _is_noise_dir(d))
                    candidates.extend(os.path.join(root, name) for name in sorted(names))
            else:
                candidates.extend(sorted(glob.glob(entry, recursive=True)))
            for path in candidates:
                abspath = os.path.abspath(path)
                if abspath in seen or not os.path.isfile(abspath):
                    continue
                seen.add(abspath)
                if self._excluded(abspath):
                    continue
                files.append(abspath)
        return files

    # ----------------------------------------------------------------- sync

    def sync(self) -> None:
        """Collect the files, read/extract each one, build the docs.
        Every failure is a per-file skip with a log — the cycle never fails."""
        self._docs = []
        files = self._collect_files()
        avail = available_exts()  # once per cycle, like youtrack-att
        counts = {"ok": 0, "empty": 0, "big": 0, "unreadable": 0,
                  "binary": 0, "other": 0, "noextractor": 0}
        skipped_types: dict[str, int] = {}
        noextractor: dict[str, int] = {}

        for path in files:
            try:
                self._index_one(path, avail, counts, skipped_types, noextractor)
            except Exception as e:
                # safety net: a local file must never break the cycle
                counts["unreadable"] += 1
                print(f"[local:{self.slug}] {path}: unexpected error ({e}) — skipped",
                      flush=True)

        print(
            f"[local:{self.slug}] files seen: {len(files)}, indexed: {counts['ok']}, "
            f"skipped: empty {counts['empty']}, big {counts['big']}, "
            f"unreadable {counts['unreadable']}, binary {counts['binary']}, "
            f"other types {counts['other']}, no extractor {counts['noextractor']}",
            flush=True,
        )
        if skipped_types:
            detail = ", ".join(f"{k}×{v}" for k, v in sorted(skipped_types.items()))
            print(f"[local:{self.slug}] skipped types: {detail}", flush=True)
        if noextractor:
            detail = ", ".join(f"{k}×{v}" for k, v in sorted(noextractor.items()))
            print(f"[local:{self.slug}] no extractor library: {detail} — soft degradation",
                  flush=True)

    def _index_one(self, path: str, avail: set[str], counts: dict,
                   skipped_types: dict[str, int], noextractor: dict[str, int]) -> None:
        """One file: size gate, then the text / document / other branch."""
        ext = os.path.splitext(path)[1].lower()
        try:
            st = os.stat(path)
        except OSError as e:
            counts["unreadable"] += 1
            print(f"[local:{self.slug}] {path}: unreadable ({e}) — skipped", flush=True)
            return
        if st.st_size > self.max_kb * 1024:
            counts["big"] += 1
            print(f"[local:{self.slug}] {path}: larger than limit {self.max_kb} KB "
                  f"— skipped", flush=True)
            return
        if ext in SUPPORTED_EXTS:
            if ext not in avail:
                counts["noextractor"] += 1
                noextractor[ext] = noextractor.get(ext, 0) + 1
                print(f"[local:{self.slug}] {path}: no extractor library for {ext} "
                      f"— skipped", flush=True)
                return
            self._index_document(path, st, ext, counts, noextractor)
            return
        if indexable(path.replace(os.sep, "/")):
            self._index_text(path, st, counts)
            return
        counts["other"] += 1
        key = ext or "(no extension)"
        skipped_types[key] = skipped_types.get(key, 0) + 1

    def _index_text(self, path: str, st: os.stat_result, counts: dict) -> None:
        """Text/code file: read as UTF-8, NUL means binary, blank means empty."""
        try:
            with open(path, "r", encoding="utf-8", errors="replace") as f:
                text = f.read()
        except OSError as e:
            counts["unreadable"] += 1
            print(f"[local:{self.slug}] {path}: unreadable ({e}) — skipped", flush=True)
            return
        if "\x00" in text:
            counts["binary"] += 1
            print(f"[local:{self.slug}] {path}: binary content — skipped", flush=True)
            return
        if not text.strip():
            counts["empty"] += 1
            return
        self._docs.append(Doc(
            id=path,
            title=os.path.basename(path),
            url=path,  # local files have no web URL
            text=text[:MAX_DOC_CHARS],
            kind=self.kind,
            meta={"file": path, "size": st.st_size, "mtime": _mtime_iso(st.st_mtime)},
            updated_ts=to_unix_ts(st.st_mtime),
        ))
        counts["ok"] += 1

    def _index_document(self, path: str, st: os.stat_result, ext: str,
                        counts: dict, noextractor: dict[str, int]) -> None:
        """PDF/Office file: bytes -> extractors.extract -> text with MIN_CHARS gate."""
        try:
            with open(path, "rb") as f:
                body = f.read()
        except OSError as e:
            counts["unreadable"] += 1
            print(f"[local:{self.slug}] {path}: unreadable ({e}) — skipped", flush=True)
            return
        try:
            text = (extract(body, os.path.basename(path)) or "").strip()
        except (NoTextLayer, ExtractorError) as e:
            counts["unreadable"] += 1
            print(f"[local:{self.slug}] {path}: extraction failed ({e}) — skipped",
                  flush=True)
            return
        except ExtractorUnavailable as e:
            # the library disappeared mid-cycle — same soft degradation
            counts["noextractor"] += 1
            noextractor[ext] = noextractor.get(ext, 0) + 1
            print(f"[local:{self.slug}] {path}: {e}", flush=True)
            return
        if len(text) < MIN_CHARS:
            counts["empty"] += 1
            return
        self._docs.append(Doc(
            id=path,
            title=os.path.basename(path),
            url=path,  # local files have no web URL
            text=text[:MAX_DOC_CHARS],
            kind=self.kind,
            meta={
                "file": path,
                "size": st.st_size,
                "mtime": _mtime_iso(st.st_mtime),
                "extractor": ext.lstrip("."),
                "chars": len(text),
            },
            updated_ts=to_unix_ts(st.st_mtime),
        ))
        counts["ok"] += 1

    # ------------------------------------------------------------ documents

    def documents(self) -> Iterator[Doc]:
        # local files are not transient failures: never raise, never block prune
        yield from self._docs


@register_source("local")
def create(env: dict) -> LocalFilesSource | None:
    """Gate: no RAG_LOCAL_PATHS — no source. An invalid RAG_LOCAL_MAX_FILE_KB
    falls back to the default without failing the cycle."""
    paths = [p.strip() for p in (env.get("RAG_LOCAL_PATHS") or "").split(",") if p.strip()]
    if not paths:
        return None
    exclude = [p.strip() for p in (env.get("RAG_LOCAL_EXCLUDE") or "").split(",") if p.strip()]
    max_kb = DEFAULT_MAX_FILE_KB
    raw = (env.get("RAG_LOCAL_MAX_FILE_KB") or "").strip()
    if raw:
        try:
            parsed = int(raw)
            if parsed > 0:
                max_kb = parsed
        except ValueError:
            pass  # invalid value — default, documented in the module header
    return LocalFilesSource(paths, exclude, max_kb)
