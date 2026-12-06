"""Git Indexer: GitHub -> chunks -> Qdrant. Incrementally, once per RAG_POLL_SECONDS.

Correctness model (see CHANGE-PLAN.md):
- the source of truth is the sha256 of the file content, not the git-diff; the commit only informs the payload;
- the chunk ID is content-addressed: uuid5(sha256(text)) — a retry does not spawn duplicates;
- the order is deliberate: first the embeddings and upsert, and only then the removal of the file's old
  chunks. On an embedding failure the file stays in the index in its previous state,
  its state is not updated, the next wave will retry;
- orphans (deleted files, filtered paths, vanished repos) are cleaned up by sweep
  over the state after a successful run.
"""
import hashlib
import json
import os
import re
import subprocess
import sys
import time
import urllib.error
import urllib.request
import uuid
from pathlib import Path

import tiktoken
from fastembed import TextEmbedding

from sources import Doc, Source, create_source, source_names

import hybrid

# Contract: the whole RAG <= 2 CPU in total; indexer gets 0.3 and one BLAS thread
os.environ.setdefault("OMP_NUM_THREADS", "1")

GITHUB_TOKEN = os.environ.get("GITHUB_TOKEN", "")
RAG_REPOS = [r.strip() for r in os.environ.get("RAG_REPOS", "").split(",") if r.strip()]
POLL_SECONDS = int(os.environ.get("RAG_POLL_SECONDS", "300"))
MAX_FILE_KB = int(os.environ.get("RAG_MAX_FILE_KB", "128"))
QDRANT_URL = os.environ.get("QDRANT_URL", "http://qdrant:6333")
QDRANT_API_KEY = os.environ.get("QDRANT_API_KEY", "")
COLLECTION = os.environ.get("RAG_COLLECTION", "code")
MODEL = os.environ.get("EMBED_MODEL", "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2")
DIM = int(os.environ.get("EMBED_DIM", "384"))
REPOS_DIR = Path(os.environ.get("RAG_REPOS_DIR", "/repos"))
# Recreating the collection on a dimension mismatch — only with explicit consent.
ALLOW_RECREATE = os.environ.get("RAG_ALLOW_RECREATE", "").strip().lower() in ("1", "true", "yes")

# The real embedding window is 128 tokens: the cap is baked into truncation.max_length in
# the model snapshot's tokenizer.json (models--qdrant--paraphrase-...-onnx-Q), and fastembed
# applies it via enable_truncation. The chunk tail beyond the window does not enter the vector,
# so we chunk by the window, not by bytes. 96 tiktoken tokens give a margin: on the live
# corpus the ratio of model tokens to tiktoken is 0.75..1.20 (median 0.98), i.e.
# <= 96 tiktoken -> roughly <= 118 model tokens.
CHUNK_TOKENS = int(os.environ.get("RAG_CHUNK_TOKENS", "96"))
# tails shorter than this carry no separate meaning, we glue them to the previous chunk
MIN_CHUNK_TOKENS = int(os.environ.get("RAG_MIN_CHUNK_TOKENS", "8"))
# protection against bloat: one file does not emit more chunks per pass
# (the largest file in our corpus, 184 KB, gives 185 chunks — the limit is well above)
MAX_CHUNKS_PER_FILE = int(os.environ.get("RAG_MAX_CHUNKS_PER_FILE", "256"))
# changing the chunker invalidates the state: files are re-chunked without a content change
CHUNKER_VERSION = "3-scrub"

# Exact token counter for the context budget (contract: 2048 tokens per response).
# o200k_base is a multilingual BPE (ru/en/sr), the BPE cache is baked into the image (TIKTOKEN_CACHE_DIR).
TOKENIZER_NAME = os.environ.get("RAG_TOKENIZER", "o200k_base")

# The hybrid's lexical channel (stage 6): a separate sparse collection, because Qdrant
# 1.16.0 does not allow adding a sparse vector to an existing `code` (see the hybrid notes
# in hybrid.py). The dense channel is not touched at all.
LEX_COLLECTION = os.environ.get("RAG_LEX_COLLECTION", "code_lex")
LEX_ENABLED = os.environ.get("RAG_LEX_ENABLED", "1").strip().lower() not in ("0", "false", "no", "")

_encoding = None


def get_encoding():
    global _encoding
    if _encoding is None:
        _encoding = tiktoken.get_encoding(TOKENIZER_NAME)
    return _encoding


def count_tokens(text: str) -> int:
    """tiktoken tokens (o200k_base) — the same metric as the context budget in the API."""
    return len(get_encoding().encode_ordinary(text))

# extensible files that are worth indexing at all
CODE_EXTS = {
    ".py", ".js", ".jsx", ".ts", ".tsx", ".java", ".kt", ".go", ".rs", ".c",
    ".h", ".hpp", ".cpp", ".cs", ".rb", ".php", ".scala", ".swift", ".sql",
    ".sh", ".yml", ".yaml", ".toml", ".ini", ".json", ".xml", ".html", ".css",
    ".scss", ".md", ".txt",
}

# --- anti-leak: secrets do not enter the index, working code is not lost -------
# A file is cut off only by path/name (an explicit secrets store). A value
# that looks like a key/password/DSN is scrubbed to [REDACTED] before chunking: earlier
# such a chunk (and often the whole file) was silently dropped, which made working
# files with password words in their names disappear from the index, and the checker saw nothing.

# only "store" names are blocked: password-reset.ts or SECRETS.md are
# working code and documentation, not a file with keys
SECRET_WORDS = (
    "secret", "credential", "keystore", "passwd", "passfile", "passphrase",
    "private_key", "private-key", "secret_key", "secret-key", "api_key",
    "apikey", "api-key", "access_key", "access-key", "auth_key", "auth-key",
    "session_secret", "client_secret", "client-secret",
)
SECRET_NAME_RE = re.compile(
    r"^(?:" + "|".join(SECRET_WORDS) + r")(?:s|es)?(?=[0-9_\-]|$)", re.I
)
# config paths where secrets live by default; .env.example is not touched
SECRET_PATH_RE = re.compile(
    r"(?:"
    r"(?:^|/)\.env(?!\S*(?:example|sample|template|dist|schema)$)"
    r"|(?:^|/)(?:secrets?|credentials?|keystore)(?:/|$|[._-])"
    r"|(?:^|/)env\.local$"
    r"|(?:^|/)config\.(?:local|secret|private)(?:\.[A-Za-z0-9]+)?$"
    r"|(?:^|/)(?:aws|gcp|sa|account|service)[_-]?credentials?\.json$"
    r"|(?:^|/)id_(?:rsa|ed25519|dsa|ecdsa)(?:\.pub)?$"
    r"|(?:^|/)(?:\.netrc|[A-Za-z]*passwd(?:\.d)?|passfile)$"
    r")",
    re.I,
)
# an extension, not a path: private keys and key bundles
SECRET_PATH_EXTS = (".pem", ".key", ".pfx", ".p12", ".jks", ".asc", ".kdbx")
# documentation is not cut off by name: in it secrets appear only as placeholders,
# and a description of password-reset/secrets is needed in search
DOC_EXTS = (".md", ".rst", ".txt", ".adoc", ".org")

# known value formats and DSNs — these are secrets regardless of context
SECRET_FORMAT_RE = re.compile(
    r"(?:"
    r"(?<![A-Za-z0-9])sk-(?:[A-Za-z0-9_]{1,12}-){0,3}[A-Za-z0-9_]{16,}"
    r"|gh[pousr}]?_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9]{20,}"
    r"|xapp-[A-Za-z0-9]{16,}|xox[baprs]-[A-Za-z0-9_\-]{10,}"
    r"|AKIA[0-9A-Z]{16,}|AIza[0-9A-Za-z_\-]{30,}|ya29\.[A-Za-z0-9_\-]{20,}"
    r"|(?<![A-Za-z0-9])eyJ[A-Za-z0-9_\-]{4,}\.[A-Za-z0-9_\-]{4,}(?:\.[A-Za-z0-9_\-]{4,})?"
    r"|-----BEGIN [A-Z ]*PRIVATE KEY-----|\bBearer [A-Za-z0-9_\-\.\=]{20,}"
    r"|(?:mongodb\+srv://)?[A-Za-z0-9._%+-]+:[A-Za-z0-9._%+\-]{6,}@"
    r"[A-Za-z0-9.\-]+\.[A-Za-z]{2,}"
    r")"
)
# 5) DSN with a password inside (user:pass@ is required, a bare redis://host is not touched):
# postgres://user:pass@host -> postgres://user:[REDACTED]@host, the URL stays readable
SECRET_DSN_RE = re.compile(
    r"((?:postgres(?:ql)?|mysql|mongodb(?:\+srv)?|redis|rediss|amqp|ftp|sftp|"
    r"smtp|smtps|nats)://[^\s'\"`/@]{1,64}:)([^\s'\"`@]{1,128})(@)"
)
# basic auth in commands and documentation: curl -u admin:S3cr3t -> curl -u
# admin:[REDACTED]. Values with $ { } (CI variables) are not touched.
SECRET_BASIC_AUTH_RE = re.compile(
    r"(\s-{1,2}u\s+[\"']?)([^\s\"':$]{1,40}):([^\s\"'${}\[\]]{8,})"
)
_SECRET_KEY = (
    r"(?:secret|passwd|password|pwd|token|api[ _]?key|access[_ _]?key"
    r"|private[_ _]?key|client[_ _]?secret|auth[_ _]?key"
    r"|session[_ _]?secret|credential)"
)
# key-name and a quoted string: password: "..." / 'token': '...'.
# The quote may differ (group 3) — so `token: "a" + "b"` is not glued into one.
# The value must look like a key, not like a human: a digit, a symbol or
# length >= 20. Otherwise `"password": "Password"` (a form label) was lost.
_SECRETISH = r"(?=[^'\"`\s]{0,300}[0-9$@!%^&*+=~|<>/])"
_NO_VAR = r"(?![$(<%])"
_NO_ENV = (
    r"(?!process\.env|os\.environ|os\.getenv|getenv|params|config|settings"
    r"|secrets|cookie|header|value|input|payload)"
)
SECRET_KEYVAL_QUOTED = re.compile(
    r"(?i)(" + _SECRET_KEY + r")([\s\"']{0,3}[:=][\s\"']{0,2})"
    r"(['\"`])" + _NO_VAR + _SECRETISH + r"(?!\[REDACTED\])([^'\"`\s]{8,})\3"
)
# key-name and a "bare" value: password = <example-value>. No dot inside
# the value and a mandatory digit/symbol: parseCookieValue(, creds.password,
# process.env.X and empty '' do not fall into such a pattern.
SECRET_KEYVAL_BARE = re.compile(
    r"(?i)(" + _SECRET_KEY + r")([\s\"']{0,3}[:=][\s\"']{0,2})"
    + _NO_ENV + _NO_VAR
    + r"(?=[A-Za-z0-9@#$%^&*+=!~_\-]{8,}(?:[\s,;)\]}]|$))"
    r"(?=[A-Za-z0-9@#$%^&*+=!~_\-]*[0-9@#$%^&*])"
    r"([A-Za-z0-9@#$%^&*+=!~_\-]{8,})"
)
# definitively not a secret: a placeholder from documentation or an example
PLACEHOLDER_RE = re.compile(
    r"(?ix)^(?:x{3,}|<[^>]*>|\.{2,}|REDACTED|CHANGE_?ME|REPLACE\w*|your[_\-]?\w*|TODO|TBD"
    r"|null|undefined|none|false|true|0+|place-?holder|example\w*|dummy\w*"
    r"|sample\w*|test\w*|default\w*|\$\{?\w+\}?|%\w*|__\w+__)$"
)


def is_secret_path(path: str) -> bool:
    """The path/name looks like a file with secrets (documentation is not touched)."""
    p = path.lower()
    if p.endswith(DOC_EXTS):
        return False
    if SECRET_PATH_RE.search(p):
        return True
    if p.endswith(SECRET_PATH_EXTS):
        return True
    return bool(SECRET_NAME_RE.search(Path(p).stem))


def scrub_secrets(text: str) -> tuple[str, int]:
    """Secret-like values -> [REDACTED]. Returns (text, number of replacements).

    The file stays in search, the key does not. Empty strings and documentation
    placeholders ('', 'changeme', '<token>') are not counted: they are not secrets anyway.
    """
    n = 0

    def _fmt(m: re.Match) -> str:
        nonlocal n
        n += 1
        return "[REDACTED]"

    def _quoted(m: re.Match) -> str:
        nonlocal n
        if PLACEHOLDER_RE.fullmatch(m.group(4)):
            return m.group(0)
        n += 1
        return m.group(1) + m.group(2) + m.group(3) + "[REDACTED]" + m.group(3)

    def _bare(m: re.Match) -> str:
        nonlocal n
        if PLACEHOLDER_RE.fullmatch(m.group(3)):
            return m.group(0)
        n += 1
        return m.group(1) + m.group(2) + "[REDACTED]"

    def _basic(m: re.Match) -> str:
        nonlocal n
        if PLACEHOLDER_RE.fullmatch(m.group(3)):
            return m.group(0)
        n += 1
        return m.group(1) + m.group(2) + ":[REDACTED]"

    def _dsn(m: re.Match) -> str:
        nonlocal n
        if PLACEHOLDER_RE.fullmatch(m.group(2)):
            return m.group(0)
        n += 1
        return m.group(1) + "[REDACTED]" + m.group(3)

    out = SECRET_BASIC_AUTH_RE.sub(_basic, text)
    out = SECRET_DSN_RE.sub(_dsn, out)
    out = SECRET_FORMAT_RE.sub(_fmt, out)
    out = SECRET_KEYVAL_QUOTED.sub(_quoted, out)
    out = SECRET_KEYVAL_BARE.sub(_bare, out)
    return out, n


def qdrant(path: str, method: str = "GET", body: dict | None = None):
    req = urllib.request.Request(
        f"{QDRANT_URL}{path}",
        method=method,
        data=json.dumps(body).encode() if body is not None else None,
        headers={
            "Content-Type": "application/json",
            **({"api-key": QDRANT_API_KEY} if QDRANT_API_KEY else {}),
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=60) as r:
            raw = r.read().decode()
            return json.loads(raw) if raw else {}
    except urllib.error.HTTPError as e:
        detail = e.read().decode(errors="replace")[:2000]
        raise RuntimeError(f"{method} {path}: HTTP {e.code}: {detail}") from None


def ensure_collection():
    """Creates the collection; on a dimension mismatch it does NOT silently drop data."""
    try:
        info = qdrant(f"/collections/{COLLECTION}")["result"]
        vectors_cfg = (info.get("config", {}).get("params", {}) or {}).get("vectors") or {}
        size = vectors_cfg.get("size") if isinstance(vectors_cfg, dict) else None
        if size is not None and size != DIM:
            if not ALLOW_RECREATE:
                sys.exit(
                    f"collection {COLLECTION}: dim {size} != {DIM}. This would delete the entire index. "
                    "Take a snapshot and run with RAG_ALLOW_RECREATE=true if recreation is agreed."
                )
            snap = qdrant(f"/collections/{COLLECTION}/snapshots", "POST")
            print(f"snapshot before recreating: {snap.get('result', {}).get('name', 'n/a')}", flush=True)
            qdrant(f"/collections/{COLLECTION}", "DELETE")
        else:
            # the collection already exists — still bring the payload indexes up to date (idempotent)
            index_payload_fields()
            return
    except RuntimeError as e:
        if "HTTP 404" not in str(e):
            raise
    qdrant(
        f"/collections/{COLLECTION}",
        "PUT",
        {"vectors": {"size": DIM, "distance": "Cosine"}},
    )
    index_payload_fields()


def index_payload_fields():
    """Payload indexes per the contract; PUT is idempotent — it can run every cycle."""
    for field, ftype in (
        ("repo", "keyword"), ("path", "keyword"), ("commit", "keyword"),
        ("kind", "keyword"), ("source", "keyword"), ("url", "keyword"),
        # external sources (stage 4): space — project/category, hash — chunk sha256
        ("space", "keyword"), ("hash", "keyword"),
        ("token_count", "integer"),
        ("text", "text"),
    ):
        qdrant(
            f"/collections/{COLLECTION}/index",
            "PUT",
            {"field_name": field, "field_type": ftype},
        )


# --- lexical channel of hybrid search (stage 6) ---------------------------------
# A separate sparse collection, not a sparse vector in `code`: Qdrant 1.16.0 does not
# allow adding a sparse vector to an existing collection, and recreating `code` would
# break the "additive operations only" contract. Everything here is additive: `code` is
# not changed, on any sparse-channel trouble it is disabled and indexing proceeds as before.
LEX_MIRROR_KEYS = ("kind", "source", "repo", "space", "path", "url", "commit", "title", "chunk",
                   "token_count")
LEX_FILTER_FIELDS = (
    ("kind", "keyword"), ("source", "keyword"), ("repo", "keyword"),
    ("commit", "keyword"), ("space", "keyword"), ("path", "keyword"),
    ("token_count", "integer"),
)

_lex_state = "unknown"  # unknown -> ok | off
_lex_baseline: tuple[int, int] | None = None  # (dense, lex) after the last full reconciliation


def lex_collection_config_ok() -> bool:
    """The sparse vector's name in the existing collection must match ours."""
    try:
        sparse = hybrid.lex_sparse_params(qdrant(f"/collections/{LEX_COLLECTION}"))
    except Exception:
        return True  # we do not read this build's config shape — do not disable the channel just in case
    if not sparse:
        print(f"[lex] no sparse vector in {LEX_COLLECTION} — channel disabled", flush=True)
        return False
    if hybrid.LEX_VECTOR not in sparse:
        print(f"[lex] the sparse vector is named not {hybrid.LEX_VECTOR!r} ({list(sparse)}) "
              f"— channel disabled", flush=True)
        return False
    modifier = (sparse.get(hybrid.LEX_VECTOR) or {}).get("modifier")
    if modifier != hybrid.LEX_MODIFIER:
        # idf is given by Qdrant; without it the ranking is worse, but still valid
        print(f"[lex] modifier={modifier!r}, expected {hybrid.LEX_MODIFIER!r} — "
              f"the lexical channel will run without idf", flush=True)
    return True


def ensure_lex_collection() -> bool:
    """Creates the sparse collection (only if it does not exist) and prepares the payload indexes."""
    global _lex_state
    if not LEX_ENABLED:
        _lex_state = "off"
        return False
    if _lex_state == "ok":
        return True
    try:
        qdrant(f"/collections/{LEX_COLLECTION}")
    except RuntimeError as e:
        if "HTTP 404" not in str(e):
            print(f"[lex] {LEX_COLLECTION} unreadable: {e} — channel disabled", flush=True)
            _lex_state = "off"
            return False
        try:
            qdrant(f"/collections/{LEX_COLLECTION}", "PUT", hybrid.lex_collection_body())
            print(f"[lex] created sparse collection {LEX_COLLECTION} "
                  f"(modifier={hybrid.LEX_MODIFIER})", flush=True)
        except RuntimeError as ce:
            print(f"[lex] failed to create {LEX_COLLECTION}: {ce} — channel disabled", flush=True)
            _lex_state = "off"
            return False
    if not lex_collection_config_ok():
        _lex_state = "off"
        return False
    for field, ftype in LEX_FILTER_FIELDS:
        try:
            qdrant(f"/collections/{LEX_COLLECTION}/index", "PUT",
                   {"field_name": field, "field_type": ftype})
        except RuntimeError as e:
            # without the index the filter still works, just slower
            print(f"[lex] payload index {field}: {e}", flush=True)
    _lex_state = "ok"
    return True


def lex_mirror_points(points: list[dict]) -> list[dict]:
    """Dense-channel points -> sparse points with the same ids and a payload slice.

    The same id is the point of the hybrid: the API merges the channels by id (RRF),
    a separate dedup is not needed. `text` is not written to the lexical collection:
    it weighs twice as much as the weights themselves, and for text the API goes
    to the dense channel.
    """
    mirror = []
    for p in points:
        pl = p.get("payload") or {}
        vec = hybrid.doc_vector(pl.get("text", ""))
        if not vec:
            continue
        mirror.append({
            "id": p["id"],
            "vector": {hybrid.LEX_VECTOR: vec},
            "payload": {k: pl[k] for k in LEX_MIRROR_KEYS if k in pl},
        })
    return mirror


def lex_upsert(points: list[dict]):
    if not ensure_lex_collection():
        return
    mirror = lex_mirror_points(points)
    if mirror:
        qdrant(f"/collections/{LEX_COLLECTION}/points", "PUT", {"points": mirror})


def upsert_points(points: list[dict]):
    """The dense channel is the source of truth: its failure stops writing the file.

    A lexical-channel failure is not counted: without it search remains fully working,
    just without the second channel, and it will be rebuilt during reconciliation.
    """
    qdrant(f"/collections/{COLLECTION}/points", "PUT", {"points": points})
    try:
        lex_upsert(points)
    except Exception as e:
        print(f"[lex] upsert skipped (dense channel intact): {str(e)[:200]}", flush=True)


def lex_delete_ids(ids: list[str]):
    if _lex_state != "ok" or not ids:
        return
    for start in range(0, len(ids), 256):
        try:
            qdrant(f"/collections/{LEX_COLLECTION}/points/delete",
                   "POST", {"points": ids[start:start + 256]})
        except Exception as e:
            print(f"[lex] delete skipped: {str(e)[:200]}", flush=True)


def collection_points_count(name: str) -> int | None:
    try:
        return int(qdrant(f"/collections/{name}")["result"].get("points_count", 0))
    except Exception:
        return None


def lex_rebuild():
    """Rebuilds the lexical channel from the dense one: text is in the payload, embeddings are not needed.

    It also cleans up orphans — sparse-channel points that have no pair in the dense one.
    The operation is additive to `code`: it reads it and never writes to it.
    """
    made, seen, offset = 0, 0, None
    known: set[str] = set()
    while True:
        body: dict = {"limit": 64, "with_payload": True}
        if offset:
            body["offset"] = offset
        res = qdrant(f"/collections/{COLLECTION}/points/scroll", "POST", body).get("result", {})
        page = res.get("points", [])
        seen += len(page)
        known.update(p["id"] for p in page)
        mirror = lex_mirror_points(page)
        if mirror:
            qdrant(f"/collections/{LEX_COLLECTION}/points", "PUT", {"points": mirror})
            made += len(mirror)
        offset = res.get("next_page_offset")
        if not offset:
            break
    # chunks without words stay without a sparse vector: this is a legal channel gap
    if seen - made:
        print(f"[lex] chunks without words (not written to the lexical channel): {seen - made}", flush=True)
    stale, offset = [], None
    while True:
        body = {"limit": 256, "with_payload": False}
        if offset:
            body["offset"] = offset
        res = qdrant(f"/collections/{LEX_COLLECTION}/points/scroll", "POST", body).get("result", {})
        for p in res.get("points", []):
            if p["id"] not in known:
                stale.append(p["id"])
        offset = res.get("next_page_offset")
        if not offset:
            break
    for start in range(0, len(stale), 256):
        qdrant(f"/collections/{LEX_COLLECTION}/points/delete",
               "POST", {"points": stale[start:start + 256]})
    print(f"[lex] rebuilt {made} points, removed {len(stale)} orphans", flush=True)


def lex_reconcile():
    """Channel reconciliation by the invariant `code_lex ⊆ code`.

    Counter equality is the wrong criterion: a chunk without words has no sparse vector,
    so the lexical channel is legally smaller than the dense one, and equality would catch
    a perpetual "divergence". We compute the `dense - lex` gap and raise the alarm only
    if it grew relative to the reference taken right after a full rebuild (meaning the
    dense channel moved ahead — writes to the sparse channel were lost), or if the
    lexical channel became larger than the dense one (orphans without a pair appeared in it).

    Scrolling both channels every cycle is more expensive for the 0.4 CPU limit than two
    counter queries: divergence is a rare event, and the normal path writes both channels at once.
    """
    global _lex_baseline
    if not ensure_lex_collection():
        return
    dense = collection_points_count(COLLECTION)
    lex = collection_points_count(LEX_COLLECTION)
    if dense is None or lex is None:
        return
    if _lex_baseline is not None:
        gap = dense - lex
        base = _lex_baseline[0] - _lex_baseline[1]
        if 0 <= gap <= base:
            return
        why = "orphans in the lexical channel" if gap < 0 else f"lag of {gap - base} points"
    else:
        why = "first reconciliation"
    print(f"[lex] dense={dense}, lex={lex} ({why}) — reconciling the lexical channel", flush=True)
    lex_rebuild()
    _lex_baseline = (collection_points_count(COLLECTION), collection_points_count(LEX_COLLECTION))


def git(repo_dir: Path, *args: str) -> str:
    r = subprocess.run(
        ["git", *args], cwd=repo_dir, capture_output=True, text=True, timeout=600
    )
    if r.returncode != 0:
        raise RuntimeError(f"git {' '.join(args)}: {r.stderr.strip()[:500]}")
    return r.stdout.strip()


def repo_url(slug: str) -> str:
    return f"https://x-access-token:{GITHUB_TOKEN}@github.com/{slug}.git"


def sync_repo(slug: str) -> tuple[str, str]:
    """Clones or pulls the repo. Returns (branch, commit)."""
    repo_dir = REPOS_DIR / slug.replace("/", "__")
    if not (repo_dir / ".git").exists():
        repo_dir.mkdir(parents=True, exist_ok=True)
        git(repo_dir.parent, "clone", "--depth", "50", repo_url(slug), str(repo_dir))
    else:
        git(repo_dir, "remote", "set-url", "origin", repo_url(slug))
        git(repo_dir, "fetch", "--depth", "50", "origin")
        branch = git(repo_dir, "rev-parse", "--abbrev-ref", "HEAD")
        git(repo_dir, "reset", "--hard", f"origin/{branch}")
    branch = git(repo_dir, "rev-parse", "--abbrev-ref", "HEAD")
    commit = git(repo_dir, "rev-parse", "HEAD")
    return branch, commit


def indexable(rel: str) -> bool:
    low = rel.lower()
    if any(seg in low for seg in ("/node_modules/", "/.git/", "/dist/", "/build/", "/__pycache__/")):
        return False
    ext = "." + low.rsplit("/", 1)[-1].rsplit(".", 1)[-1] if "." in low.rsplit("/", 1)[-1] else ""
    return ext in CODE_EXTS and not is_secret_path(rel)


def read_file_chunks(repo_dir: Path, rel: str):
    """File -> (sha256 of bytes, chunks within the embedding window with line boundaries)."""
    fp = repo_dir / rel
    try:
        raw = fp.read_bytes()
        if len(raw) > MAX_FILE_KB * 1024:
            return None, []
        text = raw.decode("utf-8", errors="ignore")
    except OSError:
        return None, []
    text, scrubbed = scrub_secrets(text)
    if scrubbed:
        # we do not stay silent: the file is indexed, but a secret-like value was found in it
        print(f"[secret-scrub] {rel}: {scrubbed} values replaced with [REDACTED]",
              flush=True)
    if not text.strip():
        return None, []
    return hashlib.sha256(raw).hexdigest(), chunk_text(text, rel)


def chunk_text(text: str, label: str = "") -> list[str]:
    """Common chunker for the embedding window — one for git and external sources.

    Boundaries by lines, size by tokens (CHUNK_TOKENS), not by bytes: the model
    only sees the first 128 tokens of input, so a chunk larger than the window loses its tail
    from the vector. A line longer than the window is cut by words; a tail shorter
    than MIN_CHUNK_TOKENS is glued to the previous chunk, so that fragments do not
    turn into separate embeddings. More than MAX_CHUNKS_PER_FILE chunks are not emitted:
    the tail beyond the limit does not enter the index, we write about it.
    """
    chunks: list[str] = []
    buf: list[str] = []
    size = 0
    for ln in text.splitlines(keepends=True):
        n = count_tokens(ln)
        if n > CHUNK_TOKENS:
            if buf:
                chunks.append("".join(buf))
                buf, size = [], 0
            chunks.extend(split_long_line(ln))
        elif buf and size + n > CHUNK_TOKENS:
            chunks.append("".join(buf))
            buf, size = [ln], n
        else:
            buf.append(ln)
            size += n
    if buf:
        chunks.append("".join(buf))

    merged: list[str] = []
    for c in chunks:
        if merged and count_tokens(c) < MIN_CHUNK_TOKENS:
            merged[-1] += c
        else:
            merged.append(c)
    if len(merged) > MAX_CHUNKS_PER_FILE:
        print(
            f"chunker: {label or 'document'} trimmed from {len(merged)} to {MAX_CHUNKS_PER_FILE} chunks"
            " — the file tail did not enter the index",
            flush=True,
        )
        merged = merged[:MAX_CHUNKS_PER_FILE]
    return merged


def split_long_line(line: str) -> list[str]:
    """A line longer than the window -> word pieces within CHUNK_TOKENS."""
    out: list[str] = []
    buf: list[str] = []
    size = 0
    for word in re.findall(r"\S+\s*", line):
        n = count_tokens(word)
        if buf and size + n > CHUNK_TOKENS:
            out.append("".join(buf))
            buf, size = [word], n
        else:
            buf.append(word)
            size += n
    if buf:
        out.append("".join(buf))
    return out


def chunk_point_id(text: str) -> str:
    """Content-addressed ID: the same text gives the same point."""
    h = hashlib.sha256(text.encode("utf-8", errors="ignore")).hexdigest()
    return str(uuid.uuid5(uuid.NAMESPACE_URL, f"chunk:{h}"))


def delete_ids(ids: list[str]):
    for start in range(0, len(ids), 256):
        batch = ids[start:start + 256]
        qdrant(
            f"/collections/{COLLECTION}/points/delete",
            "POST",
            {"points": batch},
        )
        # the same ids in the lexical channel: otherwise dead points remain in the sparse collection
        lex_delete_ids(batch)


def index_file(model: TextEmbedding, slug: str, commit: str, rel: str, repo_dir: Path) -> list[str]:
    """Embed ALL chunks -> upsert -> only then remove the old IDs.

    Returns the new IDs; an exception means "nothing was touched in state",
    the file's old points stay in the index.
    """
    fhash, chunks = read_file_chunks(repo_dir, rel)
    if fhash is None:
        return []
    prepared = []  # (id, text, vector, tokens)
    enc = get_encoding()
    for start in range(0, len(chunks), 8):
        batch = chunks[start:start + 8]
        vectors = list(model.embed(batch))
        for vec, txt in zip(vectors, batch):
            vec = [float(x) for x in vec]
            if len(vec) != DIM:
                raise RuntimeError(f"vector {len(vec)} != EMBED_DIM {DIM} — model and config diverged")
            prepared.append((chunk_point_id(txt), txt, vec, len(enc.encode_ordinary(txt))))
    # all embeddings were obtained — we can write
    for start in range(0, len(prepared), 8):
        points = [
            {
                "id": pid,
                "vector": vec,
                "payload": {
                    "kind": "code",
                    "source": "git",
                    "repo": slug,
                    "path": rel,
                    "url": f"https://github.com/{slug}/blob/{commit}/{rel}",
                    "commit": commit,
                    "hash": hashlib.sha256(txt.encode("utf-8", errors="ignore")).hexdigest(),
                    "chunk": i,
                    "title": rel,
                    "text": txt[:8000],
                    # token count in the stored text — the API computes the budget by it
                    "token_count": len(enc.encode_ordinary(txt[:8000])),
                },
            }
            for i, (pid, txt, vec, _tc) in enumerate(prepared[start:start + 8], start=start)
        ]
        upsert_points(points)
    return [pid for pid, _, _, _ in prepared]


def sweep_orphans(slug: str, expected_ids: set[str], source: str = ""):
    """Removes the repo's points that are not in state (deleted files, secrets, filter resets).

    source is an extra payload.source filter: for external sources the slug can
    match (youtrack and youtrack-att are the same host), without this filter one
    source's sweep would remove the other's points. For git points source is always "git" — the filter is not needed.
    """
    must = [{"key": "repo", "match": {"value": slug}}]
    if source:
        must.append({"key": "source", "match": {"value": source}})
    stale, offset = [], None
    while True:
        body = {
            "filter": {"must": must},
            "limit": 256,
            "with_payload": False,
        }
        if offset:
            body["offset"] = offset
        res = qdrant(f"/collections/{COLLECTION}/points/scroll", "POST", body).get("result", {})
        for p in res.get("points", []):
            if p["id"] not in expected_ids:
                stale.append(p["id"])
        offset = res.get("next_page_offset")
        if not offset:
            break
    if stale:
        print(f"[{slug}] sweep: removing {len(stale)} orphans", flush=True)
        delete_ids(stale)


def load_state() -> dict:
    sp = REPOS_DIR / "state.json"
    if sp.exists():
        try:
            return json.loads(sp.read_text())
        except json.JSONDecodeError:
            print("state.json corrupted — starting from a clean state (sweep will restore it)", flush=True)
            return {}
    return {}


def save_state(state: dict):
    sp = REPOS_DIR / "state.json"
    tmp = sp.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(state, indent=2))
    tmp.replace(sp)


def sync_repo_index(model: TextEmbedding, state: dict, slug: str):
    repo_dir = REPOS_DIR / slug.replace("/", "__")
    try:
        _, commit = sync_repo(slug)
    except Exception as e:
        print(f"[{slug}] git: {e}", flush=True)
        return
    st = state.setdefault(slug, {"commit": "", "files": {}, "failed": {}, "stats": {}})
    prev_files = st.get("files", {})

    # walk the whole tree by content hash — git-diff is no longer the source of truth
    tracked: dict[str, str] = {}
    for rel in git(repo_dir, "ls-files").splitlines():
        if not indexable(rel):
            continue
        fp = repo_dir / rel
        try:
            if fp.stat().st_size > MAX_FILE_KB * 1024:
                continue
            tracked[rel] = hashlib.sha256(fp.read_bytes()).hexdigest()
        except OSError:
            continue

    stale_files = [p for p in prev_files if p not in tracked]
    # the source of truth is the content hash plus the chunker version: if the chunker
    # changed, the content is the same but the chunks are different, so the file counts as changed again
    changed = [
        p
        for p, h in tracked.items()
        if prev_files.get(p, {}).get("hash") != h
        or prev_files.get(p, {}).get("chunker") != CHUNKER_VERSION
    ]
    if st.get("commit") == commit and not stale_files and not changed:
        return
    print(
        f"[{slug}] commit {commit[:8]}: files {len(tracked)}, reindexing {len(changed)}, "
        f"removing {len(stale_files)}",
        flush=True,
    )

    done = 0
    for p in changed:
        try:
            new_ids = index_file(model, slug, commit, p, repo_dir)
        except Exception as e:
            failed = st.setdefault("failed", {})
            rec = failed.setdefault(p, {"count": 0})
            rec["count"] += 1
            rec["last_error"] = str(e)[:300]
            print(f"[{slug}] {p}: failure #{rec['count']} (old points intact): {e}", flush=True)
            save_state(state)
            continue
        old_ids = prev_files.get(p, {}).get("ids", [])
        dropped = [i for i in old_ids if i not in set(new_ids)]
        if dropped:
            delete_ids(dropped)
        st["files"][p] = {
            "hash": tracked[p],
            "chunker": CHUNKER_VERSION,
            "chunks": len(new_ids),
            "ids": new_ids,
        }
        st.get("failed", {}).pop(p, None)
        # progress is written in batches: the re-chunking cycle is long, a container restart
        # must not reset what is already done. We count the files processed in this cycle:
        # len(st["files"]) with an already loaded state is constant and % never gives 0
        done += 1
        if done % 25 == 0:
            save_state(state)
            print(f"[{slug}] progress {done}/{len(changed)}", flush=True)

    # deleted / no-longer-indexable files: we clean their points after the main wave
    for p in stale_files:
        delete_ids(prev_files[p].get("ids", []))
        st["files"].pop(p, None)

    expected = {i for f in st["files"].values() for i in f.get("ids", [])}
    sweep_orphans(slug, expected)

    st["commit"] = commit  # informational: a file failure does not affect correctness
    st["stats"] = {
        "documents": len(st["files"]),
        "chunks": sum(f.get("chunks", 0) for f in st["files"].values()),
        "skipped_unchanged": len(tracked) - len(changed),
        "failed_files": len(st.get("failed", {})),
    }
    save_state(state)


def index_document(model: TextEmbedding, src: Source, doc: Doc) -> list[str]:
    """External document -> chunks -> embeddings in batches of 8 -> upsert.

    The order is the same as git: first all the embeddings, then the write; an exception means
    "nothing was touched in the index", the document's old points remain.
    """
    # We scrub secrets before chunking — as on the git path: pages of an external site
    # and tracker cards may contain secret-like values (DSNs, keys,
    # curl -u). The hash in state.json is computed from the original text — the same pattern
    # as in read_file_chunks: changing the scrubber does not require re-grinding the corpus.
    text, scrubbed = scrub_secrets(doc.text)
    if scrubbed:
        print(f"[secret-scrub] {src.name}:{doc.id}: {scrubbed} values replaced with [REDACTED]", flush=True)
    chunks = chunk_text(text, f"{src.name}:{doc.id}")
    prepared = []  # (id, text, vector, tokens)
    enc = get_encoding()
    for start in range(0, len(chunks), 8):
        batch = chunks[start:start + 8]
        vectors = list(model.embed(batch))
        for vec, txt in zip(vectors, batch):
            vec = [float(x) for x in vec]
            if len(vec) != DIM:
                raise RuntimeError(f"vector {len(vec)} != EMBED_DIM {DIM} — model and config diverged")
            prepared.append((chunk_point_id(txt), txt, vec, len(enc.encode_ordinary(txt))))
    for start in range(0, len(prepared), 8):
        points = [
            {
                "id": pid,
                "vector": vec,
                "payload": {
                    "kind": doc.kind,
                    "source": src.name,
                    # repo is kept for filter compatibility: for external ones — the source slug
                    "repo": src.slug,
                    "space": doc.space,
                    "path": doc.id,
                    "url": doc.url,
                    "commit": "",  # external sources have no commit
                    "hash": hashlib.sha256(txt.encode("utf-8", errors="ignore")).hexdigest(),
                    "chunk": i,
                    "title": doc.title[:2000],
                    "text": txt[:8000],
                    "token_count": len(enc.encode_ordinary(txt[:8000])),
                    "meta": doc.meta,
                },
            }
            for i, (pid, txt, vec, _tc) in enumerate(prepared[start:start + 8], start=start)
        ]
        upsert_points(points)
    return [pid for pid, _, _, _ in prepared]


def sync_source_index(model: TextEmbedding, state: dict, src: Source):
    """One external source per cycle: sync -> documents -> embed/upsert -> prune.

    The scheme is the same as git: sha256 of the document content, embed -> upsert -> delete;
    there are no deletions of vanished documents until the document walk completes successfully
    (a network error halfway — the points are intact, their state is not touched).
    """
    key = f"{src.name}:{src.slug}"
    try:
        src.sync()
    except Exception as e:
        print(f"[{key}] sync failed (skipping this source in this cycle): {e}", flush=True)
        return
    st = state.setdefault(key, {"commit": "", "files": {}, "failed": {}, "stats": {}})
    prev_files = st.get("files", {})

    seen: set[str] = set()
    skipped = 0
    complete = False
    try:
        for doc in src.documents():
            seen.add(doc.id)
            dhash = hashlib.sha256(doc.text.encode("utf-8", errors="ignore")).hexdigest()
            prev = prev_files.get(doc.id, {})
            if prev.get("hash") == dhash and prev.get("chunker") == CHUNKER_VERSION:
                skipped += 1
                continue
            try:
                new_ids = index_document(model, src, doc)
            except Exception as e:
                failed = st.setdefault("failed", {})
                rec = failed.setdefault(doc.id, {"count": 0})
                rec["count"] += 1
                rec["last_error"] = str(e)[:300]
                print(f"[{key}] {doc.id}: failure #{rec['count']} (old points intact): {e}", flush=True)
                save_state(state)
                continue
            old_ids = prev_files.get(doc.id, {}).get("ids", [])
            dropped = [i for i in old_ids if i not in set(new_ids)]
            if dropped:
                delete_ids(dropped)
            st["files"][doc.id] = {
                "hash": dhash,
                "chunker": CHUNKER_VERSION,
                "chunks": len(new_ids),
                "ids": new_ids,
            }
            st.get("failed", {}).pop(doc.id, None)
        complete = True
    except Exception as e:
        print(f"[{key}] documents() interrupted: {e} — no prune or sweep in this cycle", flush=True)

    if complete:
        # vanished documents (closed/deleted in the source) — we clean them after the main wave
        for p in [p for p in prev_files if p not in seen]:
            delete_ids(prev_files[p].get("ids", []))
            st["files"].pop(p, None)
        expected = {i for f in st["files"].values() for i in f.get("ids", [])}
        sweep_orphans(src.slug, expected, src.name)

    st["stats"] = {
        "documents": len(st["files"]),
        "chunks": sum(f.get("chunks", 0) for f in st["files"].values()),
        "skipped_unchanged": skipped,
        "failed": len(st.get("failed", {})),
    }
    save_state(state)


def sync_external(model: TextEmbedding, state: dict):
    """External sources from the registry; without env creds create_source returns None."""
    enabled = []
    for name in source_names():
        try:
            src = create_source(name, os.environ)
        except Exception as e:
            print(f"[{name}] not created: {e}", flush=True)
            continue
        if src is None:
            continue  # gate: no creds — no source
        enabled.append(src)
        try:
            sync_source_index(model, state, src)
        except Exception as e:
            print(f"[{src.name}:{src.slug}] cycle error: {e}", flush=True)
    # sources that were disabled (env removed): we clean their points from the index
    active = {f"{s.name}:{s.slug}" for s in enabled}
    for key in [k for k in list(state) if ":" in k and k not in active]:
        try:
            name, slug = key.split(":", 1)
            sweep_orphans(slug, set(), name)
            state.pop(key, None)
            save_state(state)
        except Exception as e:
            print(f"[{key}] drop error: {e}", flush=True)


def sync_all(model: TextEmbedding, state: dict):
    ensure_lex_collection()
    for slug in RAG_REPOS:
        try:
            sync_repo_index(model, state, slug)
        except Exception as e:
            print(f"[{slug}] cycle error: {e}", flush=True)
    sync_external(model, state)
    # repos removed from RAG_REPOS: we clean their points from the index
    for slug in [s for s in list(state) if ":" not in s and s not in RAG_REPOS]:
        try:
            sweep_orphans(slug, set())
            state.pop(slug, None)
            save_state(state)
        except Exception as e:
            print(f"[{slug}] drop error: {e}", flush=True)
    try:
        lex_reconcile()
    except Exception as e:
        print(f"[lex] channel reconciliation failed (dense channel intact): {str(e)[:200]}", flush=True)


def main():
    print(f"indexer start: repos={RAG_REPOS} model={MODEL} sources={source_names()}", flush=True)
    for _ in range(60):
        try:
            ensure_collection()
            break
        except Exception as e:
            print(f"qdrant wait: {e}", flush=True)
            time.sleep(5)
    else:
        sys.exit("Qdrant unavailable")
    model = TextEmbedding(MODEL)
    print("model loaded", flush=True)
    state = load_state()
    while True:
        try:
            sync_all(model, state)
        except Exception as e:
            print(f"cycle error: {e}", flush=True)
        time.sleep(POLL_SECONDS)


if __name__ == "__main__":
    main()
