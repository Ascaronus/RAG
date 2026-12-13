"""SQLite backend of the ``VectorStore`` protocol (plan item 47, step D2b).

A second storage backend for weak hardware and single-container deploys: the
whole index lives in one SQLite file (stdlib ``sqlite3``), so the stack needs
no Qdrant service at all. Selected by ``RAG_VECTOR_BACKEND=sqlite`` in
``rag.store.get_store()``; the file location is ``RAG_VECTOR_SQLITE_PATH``
(default ``/data/rag.sqlite`` - the indexer and the api containers must share
one volume there).

Design decisions (all deliberate trade-offs for the modest volumes this
backend targets - thousands of chunks, not millions):

- Dense search is brute-force cosine over every point of the collection, in
  pure Python (``math``). numpy is NOT used: it is only available transitively
  (through fastembed in the docker images) and a clean ``pip install .[dev]``
  environment does not have it, so the store must not depend on it.
- The lexical channel runs on SQLite FTS5 (stdlib): every upsert also writes
  the chunk tokens into a ``{collection}_lex`` FTS5 table, and
  ``sparse_search`` ranks the matches with BM25. If the sqlite3 build has no
  FTS5 (rare), the channel falls back to a coarse Python token-overlap scan
  over the payload texts - the response shape stays the same, only the ranking
  function changes (see ``_sparse_fallback``).
- Query vocabulary: the Qdrant sparse vectors carry hashed term ids
  (``rag.lexical.term_id``), which cannot be turned back into words, so the
  store keeps a ``_lex_terms`` id->word map filled on upsert and consults it
  when building the FTS5 MATCH expression.
- Filters implement only the subset ``rag.api.services.filters.build_filter``
  and the indexer's sweep produce: ``must`` / ``should`` / ``must_not``,
  ``match`` with ``value`` / ``any`` / ``text`` and ``range``. ``match.text``
  is evaluated as a PREFIX match on the payload string - that is the contract
  ``filters.py`` encodes for ``path_prefix`` ("the path is a plain keyword,
  so a prefix = match(text), not a substring").
- One connection per instance guarded by a lock (``check_same_thread=False``):
  the API is multithreaded (FastAPI) and the indexer is a separate process;
  WAL journaling lets the two processes share the file safely.

Response shapes: every method returns the raw response dict in the Qdrant
REST form (``{"result": ...}``), exactly like ``QdrantStore`` - the callers
(API services, indexer, backfill) keep their existing parsing. Errors raise
``SqliteStoreError``, a ``RuntimeError`` whose message has the
``"<METHOD> <path>: HTTP <code>: <detail>"`` shape ``QdrantError`` uses, so
the callers' ``"HTTP 404" in str(e)`` probes keep working unchanged.
"""
import json
import math
import os
import re
import sqlite3
import struct
import threading

from rag import lexical

# Collection names become table names ({collection}_points / {collection}_lex),
# so they must be plain SQL identifiers.
_NAME_RE = re.compile(r"^[A-Za-z0-9_]+$")


class SqliteStoreError(RuntimeError):
    """A store-level failure in the Qdrant error-text form.

    Subclasses ``RuntimeError`` (like ``QdrantError``) and formats its message
    the same way, so the indexer's ``"HTTP 404" in str(e)`` checks and the
    generic ``except RuntimeError`` handlers keep working.
    """

    def __init__(self, method: str, path: str, code: int, detail: str):
        super().__init__(f"{method} {path}: HTTP {code}: {detail}")
        self.method = method
        self.path = path
        self.code = code
        self.detail = detail


def _pack_vector(vec) -> bytes:
    """float32 little-endian blob (the on-disk vector format)."""
    return struct.pack(f"<{len(vec)}f", *[float(x) for x in vec])


def _unpack_vector(blob: bytes) -> list[float]:
    count = len(blob) // 4
    return list(struct.unpack(f"<{count}f", blob))


def _cosine(a: list[float], b: list[float]) -> float:
    """Cosine similarity; a zero-norm vector scores 0.0 (no direction)."""
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(x * x for x in b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / (norm_a * norm_b)


# --- filter evaluation (the build_filter subset, see the module docstring) ---

def _field_ok(value, constraint: dict) -> bool:
    """One key/range/match constraint against a payload value."""
    if "range" in constraint:
        rng = constraint["range"]
        try:
            num = float(value)
        except (TypeError, ValueError):
            return False
        if "gt" in rng and not num > float(rng["gt"]):
            return False
        if "gte" in rng and not num >= float(rng["gte"]):
            return False
        if "lt" in rng and not num < float(rng["lt"]):
            return False
        if "lte" in rng and not num <= float(rng["lte"]):
            return False
        return True
    match = constraint.get("match") or {}
    if value is None:
        return False
    if "value" in match:
        return value == match["value"]
    if "any" in match:
        return any(value == want for want in match["any"])
    if "text" in match:
        # prefix match: the path_prefix contract of services/filters.py
        return isinstance(value, str) and value.startswith(str(match["text"]))
    return False


def _constraint_ok(payload: dict, constraint: dict) -> bool:
    """Recursive Qdrant-style constraint (must / should / must_not / key)."""
    if "must" in constraint:
        return all(_constraint_ok(payload, c) for c in constraint["must"])
    if "should" in constraint:
        return any(_constraint_ok(payload, c) for c in constraint["should"])
    if "must_not" in constraint:
        return not _constraint_ok(payload, constraint["must_not"])
    if "key" in constraint:
        return _field_ok(payload.get(constraint["key"]), constraint)
    # unknown constraint shape: permissive, like "no filter"
    return True


def _filter_ok(payload: dict, flt) -> bool:
    if not flt:
        return True
    return _constraint_ok(payload, flt)


class SqliteStore:
    """The SQLite backend of the ``VectorStore`` protocol.

    Schema (one file, stdlib sqlite3):

    - ``_collections``: collection name -> vector dimension;
    - ``{collection}_points``: id TEXT PRIMARY KEY, payload TEXT (JSON),
      vector BLOB (float32 little-endian);
    - ``{collection}_lex``: FTS5 table (point_id UNINDEXED, tokens) - the
      lexical channel of this backend, filled on upsert from the payload text;
    - ``_lex_terms``: term_id -> term map (the Qdrant sparse vectors carry
      hashed term ids; FTS5 needs the words back).

    The lexical alias of the Qdrant layout (``code_lex``) resolves to the base
    collection (``code``): the API keeps calling the sparse channel by its
    Qdrant collection name, but here the lex data lives inside the dense one.
    """

    def __init__(self, path: str):
        self.path = path
        memory = path in (":memory:", "memory:")
        if not memory:
            directory = os.path.dirname(os.path.abspath(path))
            if directory:
                os.makedirs(directory, exist_ok=True)
        # one connection + a lock: FastAPI is multithreaded, the indexer is a
        # separate process (WAL keeps cross-process reads/writes safe)
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(path, check_same_thread=False)
        if not memory:
            try:
                self._conn.execute("PRAGMA journal_mode=WAL")
                self._conn.execute("PRAGMA synchronous=NORMAL")
            except sqlite3.Error:
                pass  # a filesystem without WAL support: the default journal works too
        self._fts_ok = self._probe_fts5()
        self._op_id = 0
        with self._lock:
            self._conn.execute(
                "CREATE TABLE IF NOT EXISTS _collections "
                "(name TEXT PRIMARY KEY, dim INTEGER NOT NULL)")
            if self._fts_ok:
                self._conn.execute(
                    "CREATE TABLE IF NOT EXISTS _lex_terms "
                    "(term_id INTEGER PRIMARY KEY, term TEXT NOT NULL)")
            self._conn.commit()

    # --- internals -----------------------------------------------------------

    def _probe_fts5(self) -> bool:
        """Whether this sqlite3 build supports FTS5 virtual tables."""
        try:
            self._conn.execute("CREATE VIRTUAL TABLE _fts_probe USING fts5(x)")
            self._conn.execute("DROP TABLE _fts_probe")
            return True
        except sqlite3.Error:
            return False

    @staticmethod
    def _check_name(collection: str):
        if not _NAME_RE.match(collection or ""):
            raise SqliteStoreError(
                "GET", f"/collections/{collection}", 400,
                "invalid collection name (expected [A-Za-z0-9_]+)")

    def _has_table(self, name: str) -> bool:
        row = self._conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type IN ('table', 'view') AND name = ?",
            (name,)).fetchone()
        return row is not None

    def _resolve(self, collection: str) -> str:
        """Points-collection name for a collection argument.

        Accepts the points collection itself ("code") and the lexical alias
        ("code_lex"): the alias is recognized when ``<alias>_points`` does not
        exist but ``<base>_points`` does (base = the name without "_lex").
        Raises the Qdrant-404-shaped error when neither exists.

        Runs under the connection lock: several public methods resolve the
        collection BEFORE taking the lock, and the connection is shared
        between threads (``check_same_thread=False``), so unsynchronized
        executes here could interleave with another thread's statements and
        observe a missing table. The lock is reentrant, so calling this from
        an already-locked section is safe.
        """
        self._check_name(collection)
        with self._lock:
            if self._has_table(f"{collection}_points"):
                return collection
            if collection.endswith("_lex"):
                base = collection[: -len("_lex")]
                if self._has_table(f"{base}_points"):
                    return base
        raise SqliteStoreError(
            "GET", f"/collections/{collection}", 404,
            "Not found: nothing specified")

    def _next_op(self) -> int:
        self._op_id += 1
        return self._op_id

    def _rows(self, base: str) -> list[tuple[str, dict]]:
        """All (id, payload) pairs of a collection, ordered by id."""
        rows = self._conn.execute(
            f"SELECT id, payload FROM {base}_points ORDER BY id").fetchall()
        return [(row[0], json.loads(row[1])) for row in rows]

    def _shape_payload(self, payload: dict, with_payload):
        """Payload projection for a point record (True / field list / False)."""
        if with_payload is False:
            return None
        if isinstance(with_payload, list):
            return {k: v for k, v in payload.items() if k in with_payload}
        return payload

    def _lex_write(self, base: str, pid: str, text: str,
                   path: str = "", title: str = ""):
        """(Re)write the FTS5 row and the term vocabulary for one point."""
        self._conn.execute(f"DELETE FROM {base}_lex WHERE point_id = ?", (pid,))
        tokens = lexical.terms(text) if text else []
        # identifier boost of path/title, mirroring lexical.doc_vector (TB-71):
        # the card's own identifier terms get extra tf; repeated tokens are how
        # FTS5 term frequency carries the same signal
        boost = lexical.LEX_PATH_ID_BOOST
        if boost > 0:
            for term in lexical.path_title_id_terms(path, title):
                tokens += [term] * boost
        if not tokens:
            return
        self._conn.execute(
            f"INSERT INTO {base}_lex(point_id, tokens) VALUES (?, ?)",
            (pid, " ".join(tokens)))
        for term in set(tokens):
            self._conn.execute(
                "INSERT OR IGNORE INTO _lex_terms(term_id, term) VALUES (?, ?)",
                (lexical.term_id(term), term))

    # --- collection management -------------------------------------------------

    def collection_info(self, collection: str) -> dict:
        base = self._resolve(collection)
        with self._lock:
            row = self._conn.execute(
                "SELECT dim FROM _collections WHERE name = ?", (base,)).fetchone()
            count = self._conn.execute(
                f"SELECT COUNT(*) FROM {base}_points").fetchone()[0]
        return {"result": {
            "status": "green",
            "points_count": count,
            "indexed": True,
            "config": {"params": {"vectors": {
                "size": row[0], "distance": "Cosine"}}},
        }}

    def create_collection(self, collection: str, dim: int) -> dict:
        self._check_name(collection)
        with self._lock:
            row = self._conn.execute(
                "SELECT dim FROM _collections WHERE name = ?", (collection,)).fetchone()
            if row is not None:
                if row[0] != dim:
                    # Qdrant-like: a dimension change would delete the index
                    raise SqliteStoreError(
                        "PUT", f"/collections/{collection}", 409,
                        f"Wrong dimension: existing {row[0]}, requested {dim}")
                return {"result": True}  # same dim: no-op, idempotent
            self._conn.execute(
                "INSERT INTO _collections(name, dim) VALUES (?, ?)", (collection, dim))
            self._conn.execute(
                f"CREATE TABLE IF NOT EXISTS {collection}_points "
                "(id TEXT PRIMARY KEY, payload TEXT NOT NULL, vector BLOB NOT NULL)")
            if self._fts_ok:
                self._conn.execute(
                    f"CREATE VIRTUAL TABLE IF NOT EXISTS {collection}_lex "
                    "USING fts5(point_id UNINDEXED, tokens)")
            self._conn.commit()
        return {"result": True}

    def delete_collection(self, collection: str) -> dict:
        base = self._resolve(collection)
        with self._lock:
            self._conn.execute(f"DROP TABLE IF EXISTS {base}_points")
            if self._fts_ok:
                self._conn.execute(f"DROP TABLE IF EXISTS {base}_lex")
            self._conn.execute("DELETE FROM _collections WHERE name = ?", (base,))
            self._conn.commit()
        return {"result": True}

    def put_payload_index(self, collection: str, field: str, field_type: str) -> dict:
        # no-op on this backend: SQLite has no payload indexes to manage;
        # the method exists so the indexer's idempotent index loop stays intact
        self._resolve(collection)
        return {"result": True}

    # --- points -----------------------------------------------------------------

    def upsert_points(self, collection: str, points: list[dict]) -> dict:
        base = self._resolve(collection)
        with self._lock:
            for point in points:
                pid = str(point["id"])
                vec = point.get("vector")
                blob = _pack_vector(vec) if vec is not None else b""
                payload = point.get("payload") or {}
                self._conn.execute(
                    f"INSERT OR REPLACE INTO {base}_points(id, payload, vector) "
                    "VALUES (?, ?, ?)",
                    (pid, json.dumps(payload, ensure_ascii=False), blob))
                if self._fts_ok:
                    self._lex_write(base, pid, payload.get("text") or "",
                                    payload.get("path") or "",
                                    payload.get("title") or "")
            self._conn.commit()
        return {"result": {"operation_id": self._next_op()}}

    def delete_ids(self, collection: str, ids: list) -> dict:
        base = self._resolve(collection)
        with self._lock:
            for pid in ids:
                pid = str(pid)
                self._conn.execute(f"DELETE FROM {base}_points WHERE id = ?", (pid,))
                if self._fts_ok:
                    self._conn.execute(
                        f"DELETE FROM {base}_lex WHERE point_id = ?", (pid,))
            self._conn.commit()
        return {"result": {}}

    def get_points(self, collection: str, ids: list, with_payload=None) -> dict:
        base = self._resolve(collection)
        out = []
        with self._lock:
            for pid in ids:
                row = self._conn.execute(
                    f"SELECT id, payload FROM {base}_points WHERE id = ?",
                    (str(pid),)).fetchone()
                if row is None:
                    continue  # Qdrant returns only the points it found
                record = {"id": row[0], "version": 1}
                payload = self._shape_payload(json.loads(row[1]), with_payload)
                if payload is not None:
                    record["payload"] = payload
                out.append(record)
        return {"result": out}

    def set_payload(self, collection: str, payload: dict, points: list) -> dict:
        base = self._resolve(collection)
        with self._lock:
            for pid in points:
                pid = str(pid)
                row = self._conn.execute(
                    f"SELECT payload FROM {base}_points WHERE id = ?", (pid,)).fetchone()
                if row is None:
                    continue
                merged = json.loads(row[0])
                merged.update(payload)
                self._conn.execute(
                    f"UPDATE {base}_points SET payload = ? WHERE id = ?",
                    (json.dumps(merged, ensure_ascii=False), pid))
                if self._fts_ok and "text" in payload:
                    self._lex_write(base, pid, merged.get("text") or "",
                                    merged.get("path") or "",
                                    merged.get("title") or "")
            self._conn.commit()
        return {"result": {"operation_id": self._next_op()}}

    def scroll(self, collection: str, flt=None, limit: int = 10,
               with_payload=True, offset=None) -> dict:
        base = self._resolve(collection)
        with self._lock:
            matched = [(pid, payload) for pid, payload in self._rows(base)
                       if _filter_ok(payload, flt)]
        start = 0
        if offset is not None:
            if isinstance(offset, int):
                start = offset
            else:
                # the Qdrant contract: the offset is the last-seen point id
                for i, (pid, _) in enumerate(matched):
                    if pid == str(offset):
                        start = i + 1
                        break
                else:
                    start = len(matched)  # an unknown id: nothing is left
        page = matched[start:start + limit]
        points = []
        for pid, payload in page:
            record = {"id": pid, "version": 1}
            shaped = self._shape_payload(payload, with_payload)
            if shaped is not None:
                record["payload"] = shaped
            points.append(record)
        next_offset = page[-1][0] if page and start + limit < len(matched) else None
        return {"result": {"points": points, "next_page_offset": next_offset}}

    # --- search -------------------------------------------------------------------

    def dense_search(self, collection: str, vector: list[float], flt=None,
                     limit: int = 10, with_payload: bool = True) -> dict:
        """Brute-force cosine over every point of the collection (see the
        module docstring: a deliberate trade-off for modest volumes)."""
        base = self._resolve(collection)
        query = [float(x) for x in vector]
        scored = []
        with self._lock:
            rows = self._conn.execute(
                f"SELECT id, payload, vector FROM {base}_points").fetchall()
        for pid, raw_payload, blob in rows:
            if not blob:
                continue
            vec = _unpack_vector(blob)
            if len(vec) != len(query):
                continue  # a dimension mismatch: the point cannot be compared
            payload = json.loads(raw_payload)
            if not _filter_ok(payload, flt):
                continue
            scored.append((_cosine(query, vec), pid, payload))
        scored.sort(key=lambda item: (-item[0], item[1]))  # ties by id: deterministic
        out = []
        for score, pid, payload in scored[:limit]:
            record = {"score": score, "id": pid, "version": 1}
            shaped = self._shape_payload(payload, with_payload)
            if shaped is not None:
                record["payload"] = shaped
            out.append(record)
        return {"result": out}

    def sparse_search(self, collection: str, vector: dict, flt=None,
                      limit: int = 10, with_payload: bool = True) -> dict:
        """The lexical channel of this backend: FTS5 BM25 over the tokens
        written on upsert (fallback: Python token overlap - see below).

        The query arrives as the Qdrant sparse vector (hashed term ids from
        ``rag.lexical.query_vector``); the ids are turned back into words
        through the ``_lex_terms`` vocabulary map. The response shape is the
        Qdrant one: ``{"result": [{"score", "id", "payload", "version"}...]}``
        with the score higher-is-better (the FTS5 rank is lower-is-better, so
        the sign is flipped).
        """
        base = self._resolve(collection)
        indices = (vector or {}).get("indices") or []
        if not indices:
            return {"result": []}
        terms = self._terms_for(indices)
        if not terms:
            return {"result": []}
        if self._fts_ok:
            scored = self._sparse_fts(base, terms, flt, limit, with_payload)
        else:
            scored = self._sparse_fallback(base, terms, flt, limit, with_payload)
        return {"result": scored}

    def _terms_for(self, indices: list) -> list[str]:
        """term ids -> words (the ids the query vector carries are opaque)."""
        if not self._fts_ok:
            return []
        with self._lock:
            rows = self._conn.execute(
                f"SELECT term FROM _lex_terms WHERE term_id IN "
                f"({','.join('?' * len(indices))})",
                [int(i) for i in indices]).fetchall()
        return [row[0] for row in rows]

    def _sparse_fts(self, base: str, terms: list[str], flt,
                    limit: int, with_payload) -> list[dict]:
        """FTS5 BM25 ranking; all matches are fetched, filtered and sliced."""
        expression = " OR ".join('"{}"'.format(t.replace('"', '""')) for t in terms)
        with self._lock:
            rows = self._conn.execute(
                f"SELECT f.point_id, p.payload, bm25({base}_lex) AS s "
                f"FROM {base}_lex AS f JOIN {base}_points AS p "
                "ON p.id = f.point_id "
                f"WHERE {base}_lex MATCH ? ORDER BY s",
                (expression,)).fetchall()
        out = []
        for pid, raw_payload, rank in rows:
            payload = json.loads(raw_payload)
            if not _filter_ok(payload, flt):
                continue
            record = {"score": -rank, "id": pid, "version": 1}  # FTS5 rank: lower is better
            shaped = self._shape_payload(payload, with_payload)
            if shaped is not None:
                record["payload"] = shaped
            out.append(record)
        return out[:limit]

    def _sparse_fallback(self, base: str, terms: list[str], flt,
                         limit: int, with_payload) -> list[dict]:
        """No FTS5 in this sqlite3 build: a coarse Python scan over the payload
        texts. The score is the number of query terms (unigrams + bigrams, the
        same vocabulary as ``rag.lexical``) present in the chunk - not BM25,
        but the ranking stays useful for the hybrid channel's purposes."""
        wanted = set(terms)
        scored = []
        for pid, payload in self._rows(base):
            if not _filter_ok(payload, flt):
                continue
            doc_terms = set(lexical.terms(payload.get("text") or ""))
            # path/title identifier terms count as present (TB-71), the coarse
            # mirror of the tf boost the FTS/Qdrant paths carry
            doc_terms.update(lexical.path_title_id_terms(
                payload.get("path") or "", payload.get("title") or ""))
            hits = len(wanted & doc_terms)
            if hits:
                scored.append((hits, pid, payload))
        scored.sort(key=lambda item: (-item[0], item[1]))
        out = []
        for hits, pid, payload in scored[:limit]:
            record = {"score": float(hits), "id": pid, "version": 1}
            shaped = self._shape_payload(payload, with_payload)
            if shaped is not None:
                record["payload"] = shaped
            out.append(record)
        return out

    # --- stats -----------------------------------------------------------------------

    def count(self, collection: str, flt=None) -> dict:
        base = self._resolve(collection)
        with self._lock:
            if not flt:
                total = self._conn.execute(
                    f"SELECT COUNT(*) FROM {base}_points").fetchone()[0]
            else:
                total = sum(1 for _, payload in self._rows(base)
                            if _filter_ok(payload, flt))
        return {"result": {"count": total}}

    def facet(self, collection: str, key: str, flt=None,
              exact: bool = True, limit: int = 20) -> dict:
        """Exact counting over the payloads (the ``exact`` flag is accepted
        for protocol compatibility and always means True here)."""
        base = self._resolve(collection)
        counts: dict = {}
        for _, payload in self._rows(base):
            if not _filter_ok(payload, flt):
                continue
            value = payload.get(key)
            if value is None:
                continue
            counts[value] = counts.get(value, 0) + 1
        hits = sorted(counts.items(), key=lambda kv: (-kv[1], str(kv[0])))[:limit]
        return {"result": {"hits": [{"value": v, "count": c} for v, c in hits]}}

    # --- backend-specific helpers ---------------------------------------------------

    def lex_supported(self) -> bool:
        """Whether this store can serve the lexical channel (FTS5 usable).

        Not part of the ``VectorStore`` protocol: the API's lexical-channel
        service asks this on the sqlite backend instead of checking the Qdrant
        sparse-vector config.
        """
        return self._fts_ok

    def close(self):
        with self._lock:
            self._conn.close()