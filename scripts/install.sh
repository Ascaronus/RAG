#!/usr/bin/env bash
# RAG stack installer for Linux.
# Checks Docker and the compose plugin, creates .env from .env.example with
# generated secrets (QDRANT_API_KEY, RAG_API_KEYS, RAG_WEB_SESSION_SECRET),
# builds and starts the stack with docker compose.
# Panel accounts are NOT created here - see the final instructions.
set -euo pipefail

INSTALL_DIR="$(pwd)"
ENV_FILE=""
NO_BUILD=0

usage() {
  cat <<'EOF'
Usage: install.sh [options]

Installs and starts the RAG stack (qdrant, indexer, api, mcp, web) with
docker compose from the repository root.

Options:
  --dir <path>      Directory containing docker-compose.yml (default: current directory)
  --env-file <path> Env file to create/use (default: <dir>/.env)
  --no-build        Skip image build, run "docker compose up -d" only
  -h, --help        Show this help

The script generates random QDRANT_API_KEY, RAG_API_KEYS and
RAG_WEB_SESSION_SECRET into .env. An existing .env is never overwritten.
RAG_REPOS is left as in .env.example: fill it in yourself.
EOF
}

die() {
  echo "error: $*" >&2
  exit 1
}

while [ $# -gt 0 ]; do
  case "$1" in
    --dir)
      [ $# -ge 2 ] || die "--dir requires a path"
      INSTALL_DIR="$2"
      shift 2
      ;;
    --env-file)
      [ $# -ge 2 ] || die "--env-file requires a path"
      ENV_FILE="$2"
      shift 2
      ;;
    --no-build)
      NO_BUILD=1
      shift
      ;;
    -h | --help)
      usage
      exit 0
      ;;
    *)
      echo "error: unknown option: $1" >&2
      usage >&2
      exit 2
      ;;
  esac
done

# --- environment checks ------------------------------------------------------

command -v docker >/dev/null 2>&1 ||
  die "docker not found. Install Docker Engine: https://docs.docker.com/engine/install/"

docker info >/dev/null 2>&1 ||
  die "docker daemon is not answering (docker info failed).
       Start Docker (e.g. systemctl start docker) or add your user to the docker group."

docker compose version >/dev/null 2>&1 ||
  die "docker compose plugin not found (docker compose version failed).
       Install it: https://docs.docker.com/compose/install/ (package docker-compose-plugin)."

[ -f "$INSTALL_DIR/docker-compose.yml" ] ||
  die "docker-compose.yml not found in '$INSTALL_DIR'.
       Run from the repository root or pass --dir <path to repository root>."

[ -f "$INSTALL_DIR/.env.example" ] ||
  die ".env.example not found in '$INSTALL_DIR' - this does not look like the RAG repository root."

# --- .env with generated secrets ---------------------------------------------

# 2*$1 hex characters from /dev/urandom; openssl as fallback.
gen_hex() {
  local bytes="$1" out=""
  if [ -r /dev/urandom ] && command -v od >/dev/null 2>&1 && command -v tr >/dev/null 2>&1; then
    out="$(head -c "$bytes" /dev/urandom | od -An -tx1 | tr -d ' \n')"
  fi
  if [ "${#out}" -ne $((bytes * 2)) ] && command -v openssl >/dev/null 2>&1; then
    out="$(openssl rand -hex "$bytes")"
  fi
  [ "${#out}" -eq $((bytes * 2)) ] ||
    die "random generation failed (need /dev/urandom with od, or openssl)"
  printf '%s' "$out"
}

# Replace the value of KEY only if it is empty or still a placeholder.
set_env_value() {
  local key="$1" value="$2"
  if grep -qE "^${key}=(please-change-me.*)?$" "$ENV_FILE"; then
    sed -i "s|^${key}=.*|${key}=${value}|" "$ENV_FILE"
  fi
}

[ -n "$ENV_FILE" ] || ENV_FILE="$INSTALL_DIR/.env"

if [ -e "$ENV_FILE" ]; then
  echo "note: '$ENV_FILE' already exists - keeping it as is (not overwriting)."
else
  cp "$INSTALL_DIR/.env.example" "$ENV_FILE"
  chmod 600 "$ENV_FILE"
  echo "created '$ENV_FILE' from .env.example"

  set_env_value QDRANT_API_KEY "$(gen_hex 24)"          # 48 hex chars
  set_env_value RAG_API_KEYS "$(gen_hex 24)"            # 48 hex chars
  set_env_value RAG_WEB_SESSION_SECRET "$(gen_hex 32)"  # 64 hex chars
  echo "generated QDRANT_API_KEY, RAG_API_KEYS, RAG_WEB_SESSION_SECRET"
fi

if [ "$ENV_FILE" != "$INSTALL_DIR/.env" ]; then
  echo "warning: the stack reads variables from '$INSTALL_DIR/.env' (env_file in"
  echo "         docker-compose.yml). Your --env-file is '$ENV_FILE'; copy or link it"
  echo "         to '$INSTALL_DIR/.env' before starting, or re-run without --env-file."
fi

# --- build and start ----------------------------------------------------------

cd "$INSTALL_DIR"

if [ "$NO_BUILD" -eq 1 ]; then
  echo "starting the stack (no build)..."
  docker compose up -d
else
  echo "building and starting the stack..."
  docker compose up -d --build
fi

# Best-effort wait for the API to become healthy.
if command -v curl >/dev/null 2>&1; then
  echo "waiting for the API to become healthy..."
  healthy=0
  for ((i = 1; i <= 30; i++)); do
    if curl -fsS http://127.0.0.1:8080/health >/dev/null 2>&1; then
      healthy=1
      break
    fi
    sleep 2
  done
  if [ "$healthy" -eq 1 ]; then
    echo "API is healthy: http://127.0.0.1:8080/health"
  else
    echo "warning: API did not answer within 60s; check: docker compose logs api"
  fi
fi

cat <<EOF

Installation finished.

  .env file:    $ENV_FILE
  Web panel:    http://127.0.0.1:8082
  API health:   http://127.0.0.1:8080/health

Next steps:
  1. Fill in RAG_REPOS (owner/repo:branch, comma-separated) and optional
     connectors (GITHUB_TOKEN, YOUTRACK_*, KIWI_*, RAG_WEB_*) in the .env,
     then apply: docker compose up -d
  2. Create a panel account (the installer does NOT create one):
       docker compose exec web python -m rag.web.tools '<password>'
     Paste the printed pbkdf2_sha256 hash into RAG_WEB_USERS in .env, e.g.:
       RAG_WEB_USERS='{"admin": {"password_hash": "...", "role": "manage", "sensitive": true}}'
     Keep the JSON in single quotes (compose interpolates \$ in env files),
     then restart the panel: docker compose up -d web
  3. To expose the panel/MCP beyond loopback, set RAG_BIND_IP in .env.
EOF
