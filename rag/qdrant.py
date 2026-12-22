"""Minimal Qdrant HTTP client shared by the API and the indexer (stdlib only).

Error contract (kept identical to the two clients this module replaced):

- a non-2xx HTTP response raises ``QdrantError`` — it carries the status code,
  the response detail and the request context, and subclasses ``RuntimeError``
  so ``except RuntimeError`` handlers keep working; its ``str()`` has the
  ``"<METHOD> <path>: HTTP <code>: <detail>"`` form the indexer's 404 checks
  rely on;
- connection problems propagate as ``urllib.error.URLError`` unchanged — the
  callers decide whether that is fatal (indexer start) or a 503 (API health).

The API additionally redacts known secret values out of error texts before
they reach a response (see ``rag.secrets.redact``); the client itself does not
know about secrets.
"""
import json
import os
import urllib.error
import urllib.request
import uuid


class QdrantError(RuntimeError):
    """A non-2xx Qdrant response."""

    def __init__(self, method: str, path: str, code: int, detail: str):
        super().__init__(f"{method} {path}: HTTP {code}: {detail}")
        self.method = method
        self.path = path
        self.code = code
        self.detail = detail


# Snapshot and recovery endpoints (TB-64 backup/restore): they move more than
# a JSON document (a snapshot file is downloaded or uploaded) and a large
# collection can take minutes to snapshot, upload or recover, so they run with
# a longer timeout than the 60 s request default; the error contract stays
# identical to the one above (QdrantError on non-2xx, URLError unchanged).
SNAPSHOT_TIMEOUT = 600


def _multipart_snapshot_body(field_name: str, file_name: str, data: bytes,
                             boundary: str) -> bytes:
    """One multipart/form-data part: the snapshot file under ``field_name``.

    Built by hand (stdlib only) for the Qdrant snapshot-upload endpoint,
    which expects the field name ``snapshot`` and the file name carried in
    the Content-Disposition header.
    """
    head = (
        f"--{boundary}\r\n"
        f'Content-Disposition: form-data; name="{field_name}"; filename="{file_name}"\r\n'
        "Content-Type: application/octet-stream\r\n"
        "\r\n"
    ).encode("utf-8")
    tail = f"\r\n--{boundary}--\r\n".encode("utf-8")
    return head + data + tail


class Qdrant:
    """Thin JSON-over-HTTP client for the Qdrant REST API."""

    def __init__(self, url: str, api_key: str = "", timeout: int = 60):
        self.url = url.rstrip("/")
        self.api_key = api_key
        self.timeout = timeout

    def request(self, path: str, method: str = "GET", body: dict | None = None) -> dict:
        req = urllib.request.Request(
            f"{self.url}{path}",
            data=json.dumps(body).encode() if body is not None else None,
            method=method,
            headers={
                "Content-Type": "application/json",
                **({"api-key": self.api_key} if self.api_key else {}),
            },
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                raw = resp.read().decode()
                return json.loads(raw) if raw else {}
        except urllib.error.HTTPError as e:
            detail = e.read().decode(errors="replace")[:2000]
            raise QdrantError(method, path, e.code, detail) from None

    # --- collection aliases (blue-green indexing) ---------------------------------
    # Collection and alias names share one namespace in Qdrant: an alias with
    # the name of an existing collection cannot be created. The blue-green
    # controller (rag/bluegreen.py) routes every configured collection name
    # through an alias and flips aliases atomically with a single batch.

    def list_aliases(self) -> list[dict]:
        """``GET /aliases``: every alias as ``{"alias_name", "collection_name"}``.

        The way to tell an alias from a physical collection: a name absent
        from this list is a collection (or nothing at all). The server wraps
        the entries: Qdrant 1.16 answers ``{"result": {"aliases": [...]}}``
        (observed on a real stand while the bare-list assumption made the
        indexer refuse to start after a migration); older builds answer a
        bare list - both shapes are accepted.
        """
        resp = self.request("/aliases", "GET")
        result = resp.get("result")
        if isinstance(result, dict):
            result = result.get("aliases")
        return result if isinstance(result, list) else []

    def resolve_alias(self, alias: str) -> str | None:
        """The collection an alias points at; None when the alias does not exist."""
        for entry in self.list_aliases():
            if isinstance(entry, dict) and entry.get("alias_name") == alias:
                target = entry.get("collection_name")
                return target if isinstance(target, str) else None
        return None

    def create_alias(self, collection: str, alias: str) -> dict:
        """``POST /collections/aliases`` with a single ``create_alias`` action."""
        return self.request(
            "/collections/aliases", "POST",
            {"actions": [{"create_alias": {"collection_name": collection,
                                           "alias_name": alias}}]})

    def delete_alias(self, alias: str) -> dict:
        """``POST /collections/aliases`` with a single ``delete_alias`` action."""
        return self.request(
            "/collections/aliases", "POST",
            {"actions": [{"delete_alias": {"alias_name": alias}}]})

    def switch_aliases(self, actions: list[dict]) -> dict:
        """One ``POST /collections/aliases`` batch - the atomic alias switch.

        Qdrant performs multiple alias actions atomically ("no concurrent
        requests will be affected"), so one request carrying a
        ``[delete_alias, create_alias]`` pair per collection flips the whole
        alias set without a visible intermediate state; the caller builds the
        actions (see ``rag.bluegreen.BlueGreen.commit``/``rollback``).
        """
        return self.request("/collections/aliases", "POST", {"actions": actions})

    # --- snapshots and recovery (TB-64 backup/restore) ---------------------------

    def _call(self, path: str, method: str = "GET", body: dict | None = None) -> dict:
        """``request()`` with the snapshot timeout: same wire behavior and the
        same error contract (QdrantError on non-2xx, URLError propagates)."""
        req = urllib.request.Request(
            f"{self.url}{path}",
            data=json.dumps(body).encode() if body is not None else None,
            method=method,
            headers={
                "Content-Type": "application/json",
                **({"api-key": self.api_key} if self.api_key else {}),
            },
        )
        try:
            with urllib.request.urlopen(req, timeout=SNAPSHOT_TIMEOUT) as resp:
                raw = resp.read().decode()
                return json.loads(raw) if raw else {}
        except urllib.error.HTTPError as e:
            detail = e.read().decode(errors="replace")[:2000]
            raise QdrantError(method, path, e.code, detail) from None

    def create_snapshot(self, collection: str, wait: bool = True) -> dict:
        """Snapshot one collection; returns the snapshot description dict.

        ``POST /collections/{name}/snapshots?wait=...``. With ``wait=true``
        (the default) the call is synchronous on Qdrant 1.16: the response
        result already carries the finished description
        (``{"name": ..., "size": ..., "checksum": ...?}``), so there is no
        separate creation status to poll on this version. ``wait=false``
        answers without a result; callers must then not expect a name here.
        """
        wait_param = "true" if wait else "false"
        resp = self._call(f"/collections/{collection}/snapshots?wait={wait_param}", "POST")
        result = resp.get("result")
        return result if isinstance(result, dict) else {}

    def download_snapshot(self, collection: str, snapshot_name: str, dest_path) -> int:
        """Stream the snapshot file to ``dest_path``; returns the byte count.

        ``GET /collections/{name}/snapshots/{snapshot_name}`` answers with the
        snapshot file itself (no JSON envelope), so the response body is read
        in chunks and written as-is.
        """
        path = f"/collections/{collection}/snapshots/{snapshot_name}"
        req = urllib.request.Request(
            f"{self.url}{path}",
            method="GET",
            headers={"api-key": self.api_key} if self.api_key else {},
        )
        try:
            with urllib.request.urlopen(req, timeout=SNAPSHOT_TIMEOUT) as resp, \
                    open(dest_path, "wb") as out:
                total = 0
                while True:
                    chunk = resp.read(1024 * 1024)
                    if not chunk:
                        break
                    out.write(chunk)
                    total += len(chunk)
        except urllib.error.HTTPError as e:
            detail = e.read().decode(errors="replace")[:2000]
            raise QdrantError("GET", path, e.code, detail) from None
        return total

    def collection_exists(self, collection: str) -> bool:
        """True when the collection exists; False for the Qdrant 404 shape."""
        try:
            self._call(f"/collections/{collection}", "GET")
            return True
        except QdrantError as e:
            if e.code == 404:
                return False
            raise

    def delete_collection(self, collection: str) -> dict:
        """``DELETE /collections/{name}``.

        The restore path drops the target collection before recovering it from
        a snapshot, so the recovery starts from a clean collection.
        """
        return self._call(f"/collections/{collection}", "DELETE")

    def upload_snapshot(self, collection: str, file_path, checksum: str = "") -> dict:
        """Upload a snapshot file and recover the collection from it (one call).

        ``POST /collections/{name}/snapshots/upload?wait=true[&checksum=...]``
        is the Qdrant 1.16 multipart endpoint that stores the uploaded file in
        the collection snapshot directory and then recovers the collection from
        it; ``wait=true`` makes the call synchronous. The optional ``checksum``
        (sha256 hex) is verified server-side before the recovery runs. The
        whole file is held in memory for the upload; snapshots of this corpus
        are hundreds of MB at most.
        """
        path = f"/collections/{collection}/snapshots/upload"
        query = "wait=true"
        if checksum:
            query += f"&checksum={checksum}"
        with open(file_path, "rb") as f:
            data = f.read()
        boundary = uuid.uuid4().hex
        req = urllib.request.Request(
            f"{self.url}{path}?{query}",
            data=_multipart_snapshot_body("snapshot", os.path.basename(str(file_path)),
                                          data, boundary),
            method="POST",
            headers={
                "Content-Type": f"multipart/form-data; boundary={boundary}",
                **({"api-key": self.api_key} if self.api_key else {}),
            },
        )
        try:
            with urllib.request.urlopen(req, timeout=SNAPSHOT_TIMEOUT) as resp:
                raw = resp.read().decode()
                return json.loads(raw) if raw else {}
        except urllib.error.HTTPError as e:
            detail = e.read().decode(errors="replace")[:2000]
            raise QdrantError("POST", path, e.code, detail) from None