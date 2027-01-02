#!/usr/bin/env bash
# Restore the RAG stack from a backup archive created by scripts/backup.sh.
#
# Usage:
#   ./scripts/restore.sh <archive.tar.gz>
#
# What it does:
#   1. Extracts the archive to a temp directory.
#   2. Stops the indexer (so it does not write state during restore).
#   3. Copies the Qdrant snapshots into the qdrant container and recovers
#      both collections from them (async operation; the script waits).
#   4. Copies state.json back into the indexer container.
#   5. Restores lessons.json when the archive carries it (api stopped for
#      the copy; the archive predates agent memory -> nothing to restore).
#   6. Optionally restores .env (only with --with-env; it overwrites the
#      current configuration, secrets included).
#   7. Restarts the indexer.
#
# After the restore the index equals the state at backup time; the next
# indexer cycle re-syncs whatever changed since then (state.json drives it).

set -euo pipefail

ARCHIVE="${1:-}"
if [ -z "$ARCHIVE" ]; then
    echo "usage: $0 <archive.tar.gz> [--with-env]" >&2
    exit 2
fi
WITH_ENV=0
[ "${2:-}" = "--with-env" ] && WITH_ENV=1

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
COMPOSE="docker compose -f $REPO_ROOT/docker-compose.yml"
WORK="$(mktemp -d)"

cleanup() { rm -rf "$WORK"; }
trap cleanup EXIT

# shellcheck disable=SC1091
set -a; [ -f "$REPO_ROOT/.env" ] && . "$REPO_ROOT/.env"; set +a
COLLECTION="${RAG_COLLECTION:-code}"
LEX_COLLECTION="${RAG_LEX_COLLECTION:-code_lex}"

tar -xzf "$ARCHIVE" -C "$WORK"
[ -f "$WORK/MANIFEST.txt" ] && { echo "[restore] manifest:"; cat "$WORK/MANIFEST.txt"; }

echo "[restore] stopping the indexer"
$COMPOSE stop indexer

echo "[restore] recovering Qdrant collections"
for pair in "$COLLECTION:$WORK/qdrant/${COLLECTION}.snapshot" \
            "$LEX_COLLECTION:$WORK/qdrant/${LEX_COLLECTION}.snapshot"; do
    coll="${pair%%:*}"
    snap="$WORK/qdrant/${coll}.snapshot"
    [ -f "$snap" ] || { echo "[restore] missing snapshot for $coll" >&2; exit 1; }
    # put the snapshot where qdrant expects them
    # (Qdrant v1.16 keeps snapshots in /qdrant/snapshots/<collection>/)
    docker exec rag-qdrant mkdir -p "/qdrant/snapshots/$coll"
    docker cp "$snap" "rag-qdrant:/qdrant/snapshots/$coll/restore.snapshot"
    $COMPOSE exec -T api python - "$coll" <<'PYEOF'
import json, os, sys, time, urllib.request

coll = sys.argv[1]
base = "http://qdrant:6333"
key = os.environ.get("QDRANT_API_KEY", "")

def call(method, path, body=None):
    req = urllib.request.Request(base + path, method=method)
    if key:
        req.add_header("api-key", key)
    data = json.dumps(body).encode() if body is not None else None
    req.add_header("Content-Type", "application/json")
    with urllib.request.urlopen(req, data, timeout=300) as r:
        return json.loads(r.read().decode())

call("PUT", f"/collections/{coll}/snapshots/recover",
     {"location": f"file:///qdrant/snapshots/{coll}/restore.snapshot"})
for _ in range(150):
    time.sleep(2)
    st = call("GET", f"/collections/{coll}")
    if st.get("result", {}).get("status") == "green":
        print(f"[restore] {coll} recovered")
        sys.exit(0)
print(f"[restore] {coll} did not turn green in time", file=sys.stderr)
sys.exit(1)
PYEOF
done

echo "[restore] restoring state.json"
docker cp "$WORK/state.json" rag-indexer:/repos/state.json

# Lessons store (agent memory, RAG-75) when the archive carries it. The api
# is the single writer of lessons.json: stop it for the copy so the restore
# cannot race a concurrent save (the store has no cache — the next api
# operation reads the restored file from disk).
if [ -f "$WORK/lessons.json" ]; then
    LESSONS_FILE="${RAG_LESSONS_FILE:-/lessons/lessons.json}"
    if docker exec rag-api test -d "$(dirname "$LESSONS_FILE")" 2>/dev/null; then
        echo "[restore] restoring lessons.json (api stopped for the copy)"
        $COMPOSE stop api
        docker cp "$WORK/lessons.json" "rag-api:$LESSONS_FILE"
        $COMPOSE start api
    else
        echo "[restore] WARNING: $(dirname "$LESSONS_FILE") not present in rag-api; lessons.json skipped" >&2
    fi
fi

if [ "$WITH_ENV" = "1" ]; then
    echo "[restore] restoring .env (overwrites current configuration!)"
    cp "$WORK/.env" "$REPO_ROOT/.env"
    chmod 600 "$REPO_ROOT/.env"
    echo "[restore] NOTE: run 'docker compose up -d --force-recreate' to apply the new .env"
fi

echo "[restore] starting the indexer"
$COMPOSE start indexer

echo "[restore] done. The next cycle re-syncs everything that changed since the backup."