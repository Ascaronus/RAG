#!/usr/bin/env bash
# Backup the RAG stack: Qdrant collection snapshots + indexer state.json + .env.
#
# Usage:
#   ./scripts/backup.sh [output-dir]        (default: ./backups)
#
# The result is one timestamped archive: rag-backup-<UTC>.tar.gz
# It contains:
#   qdrant/<collection>.snapshot   Qdrant snapshots (dense + lexical)
#   state.json                     indexer incremental-sync memory
#   lessons.json                   lessons store (only when RAG_LESSONS_FILE
#                                  exists in rag-api; agent memory, RAG-75)
#   .env                           full configuration (SECRETS INSIDE!)
#   MANIFEST.txt                   versions and checksums
#
# Security: the archive contains .env with API keys and tokens. The script
# creates it with mode 600; store it encrypted or delete after restore.
#
# How it works: Qdrant is not published to the host, so the snapshot API is
# called from inside the docker network via the api container (it has the
# key and the network route). Snapshot files are copied out of the qdrant
# container with `docker cp`.

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OUT_DIR="${1:-$REPO_ROOT/backups}"
COMPOSE="docker compose -f $REPO_ROOT/docker-compose.yml"
STAMP="$(date -u +%Y%m%dT%H%M%SZ)"
WORK="$(mktemp -d)"
ARCHIVE="$OUT_DIR/rag-backup-$STAMP.tar.gz"

cleanup() { rm -rf "$WORK"; }
trap cleanup EXIT

mkdir -p "$OUT_DIR" "$WORK/qdrant"

# Read collection names from .env (defaults: code / code_lex).
# shellcheck disable=SC1091
set -a; [ -f "$REPO_ROOT/.env" ] && . "$REPO_ROOT/.env"; set +a
COLLECTION="${RAG_COLLECTION:-code}"
LEX_COLLECTION="${RAG_LEX_COLLECTION:-code_lex}"

echo "[backup] taking Qdrant snapshots (collections: $COLLECTION, $LEX_COLLECTION)"

# 1) Ask Qdrant to snapshot each collection (from inside the network).
# wait=true makes the call synchronous: the response already carries the
# finished snapshot name (the list endpoint has no status field to poll).
snapshot_collection() {
    local coll="$1"
    $COMPOSE exec -T api python - "$coll" <<'PYEOF'
import json, os, sys, urllib.request

coll = sys.argv[1]
base = "http://qdrant:6333"
key = os.environ.get("QDRANT_API_KEY", "")

req = urllib.request.Request(base + f"/collections/{coll}/snapshots?wait=true", method="POST")
if key:
    req.add_header("api-key", key)
with urllib.request.urlopen(req, timeout=600) as r:
    d = json.loads(r.read().decode())
name = (d.get("result") or {}).get("name")
if not name:
    print("ERROR: no snapshot name in response:", d, file=sys.stderr)
    sys.exit(1)
print(name)
PYEOF
}

SNAP_DENSE="$(snapshot_collection "$COLLECTION")"
SNAP_LEX="$(snapshot_collection "$LEX_COLLECTION")"
echo "[backup] snapshots ready: $SNAP_DENSE, $SNAP_LEX"

# 2) Copy the snapshot files out of the qdrant container.
# Qdrant v1.16 keeps snapshots in /qdrant/snapshots/<collection>/ (NOT in storage).
docker cp "rag-qdrant:/qdrant/snapshots/$COLLECTION/$SNAP_DENSE" \
    "$WORK/qdrant/${COLLECTION}.snapshot"
docker cp "rag-qdrant:/qdrant/snapshots/$LEX_COLLECTION/$SNAP_LEX" \
    "$WORK/qdrant/${LEX_COLLECTION}.snapshot"

# 3) Indexer state (incremental-sync memory).
docker cp rag-indexer:/repos/state.json "$WORK/state.json"

# 4) Lessons store (agent memory, RAG-75): only when rag-api has the file
# (feature on). The path follows the api-side env, default /lessons/...
LESSONS_FILE="${RAG_LESSONS_FILE:-/lessons/lessons.json}"
if docker exec rag-api test -f "$LESSONS_FILE" 2>/dev/null; then
    docker cp "rag-api:$LESSONS_FILE" "$WORK/lessons.json"
else
    echo "[backup] lessons: $LESSONS_FILE not present in rag-api, skipping"
fi

# 5) Configuration (secrets inside — mode 600 below).
cp "$REPO_ROOT/.env" "$WORK/.env"

# 6) Manifest.
{
    echo "created_utc: $STAMP"
    echo "version: $(cat "$REPO_ROOT/VERSION" 2>/dev/null || echo unknown)"
    echo "collections: $COLLECTION, $LEX_COLLECTION"
    echo "--- checksums ---"
    FILES="qdrant/*.snapshot state.json .env"
    [ -f "$WORK/lessons.json" ] && FILES="$FILES lessons.json"
    # shellcheck disable=SC2086  # word splitting is intentional: glob + optional file
    (cd "$WORK" && sha256sum $FILES)
} > "$WORK/MANIFEST.txt"

chmod 600 "$WORK/.env"

tar -czf "$ARCHIVE" -C "$WORK" .
chmod 600 "$ARCHIVE"

echo "[backup] done: $ARCHIVE"
echo "[backup] WARNING: the archive contains .env with secrets — store it encrypted."