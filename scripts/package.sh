#!/usr/bin/env bash
# Packages the RAG stack for distribution:
#   --format tar : rag-<version>-linux.tar.gz (move to another server, install with install.sh)
#   --format deb : rag_<version>_all.deb (Ubuntu/Debian, installs files to /opt/rag)
# Secrets (.env) are never included in any package.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"

FORMAT=""
VERSION=""
OUT_DIR=""

usage() {
  cat <<'EOF'
Usage: package.sh --format tar|deb [options]

Options:
  --format tar|deb  Package format (required)
  --version <v>     Version string (default: contents of the VERSION file)
  --out <dir>       Output directory (default: <repo>/dist)
  -h, --help        Show this help

The tar package unpacks to rag-<version>/ plus INSTALL.txt at the archive root.
The deb package installs the stack files to /opt/rag (postinst prints the
installation instructions; it does not start anything by itself).
EOF
}

die() {
  echo "error: $*" >&2
  exit 1
}

while [ $# -gt 0 ]; do
  case "$1" in
    --format)
      [ $# -ge 2 ] || die "--format requires a value (tar|deb)"
      FORMAT="$2"
      shift 2
      ;;
    --version)
      [ $# -ge 2 ] || die "--version requires a value"
      VERSION="$2"
      shift 2
      ;;
    --out)
      [ $# -ge 2 ] || die "--out requires a path"
      OUT_DIR="$2"
      shift 2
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

[ -n "$FORMAT" ] || die "--format is required (tar|deb)"
case "$FORMAT" in
  tar | deb) ;;
  *) die "--format must be 'tar' or 'deb' (got '$FORMAT')" ;;
esac

if [ -z "$VERSION" ]; then
  [ -f "$REPO_ROOT/VERSION" ] || die "VERSION file not found in $REPO_ROOT; pass --version"
  VERSION="$(tr -d '[:space:]' <"$REPO_ROOT/VERSION")"
fi
[ -n "$VERSION" ] || die "empty version"

[ -n "$OUT_DIR" ] || OUT_DIR="$REPO_ROOT/dist"
mkdir -p "$OUT_DIR"

TMP_DIR="$(mktemp -d)"
trap 'rm -rf "$TMP_DIR"' EXIT

STAGE="$TMP_DIR/rag-$VERSION"
mkdir -p "$STAGE"

# --- collect the payload -------------------------------------------------------

# Directories and files needed to build and run the stack. Never .env, .git
# or tests; .dockerignore is included so the build context on the target
# machine stays small and cannot pick up .env or other local junk.
for item in rag docker docs eval scripts; do
  [ -e "$REPO_ROOT/$item" ] || die "missing '$item' in the repository root"
  cp -R "$REPO_ROOT/$item" "$STAGE/"
done
for file in docker-compose.yml .env.example .dockerignore README.md README.ru.md VERSION LICENSE NOTICE THIRD_PARTY_NOTICES; do
  [ -e "$REPO_ROOT/$file" ] || die "missing '$file' in the repository root"
  cp "$REPO_ROOT/$file" "$STAGE/"
done

# Drop junk that cp -R may have brought along (defensive).
find "$STAGE" -type d -name "__pycache__" -prune -exec rm -rf {} + 2>/dev/null || true
find "$STAGE" -type f -name "*.pyc" -delete 2>/dev/null || true
find "$STAGE" -type f -name ".env" -delete 2>/dev/null || true

# --- tar package ----------------------------------------------------------------

if [ "$FORMAT" = "tar" ]; then
  INSTALL_TXT="$TMP_DIR/INSTALL.txt"
  cat >"$INSTALL_TXT" <<EOF
RAG stack $VERSION - installation
=================================

1. Unpack and enter the directory:
     tar -xzf rag-$VERSION-linux.tar.gz
     cd rag-$VERSION

2. Requirements: Docker Engine with the compose plugin
   (https://docs.docker.com/engine/install/, package docker-compose-plugin).

3. Run the installer (as a user allowed to run docker):
     ./scripts/install.sh
   It creates .env with generated secrets (QDRANT_API_KEY, RAG_API_KEYS,
   RAG_WEB_SESSION_SECRET) and starts the stack with docker compose.

4. Edit .env: set RAG_REPOS (owner/repo:branch, comma-separated) and any
   connectors you need (GITHUB_TOKEN, YOUTRACK_*, KIWI_*, RAG_WEB_*), then:
     docker compose up -d

5. Panel accounts are created manually after the first start:
     docker compose exec web python -m rag.web.tools '<password>'
   Paste the printed pbkdf2_sha256 hash into RAG_WEB_USERS in .env
   (keep the JSON in single quotes), then: docker compose up -d web

Useful URLs (loopback by default):
  Web panel:  http://127.0.0.1:8082
  API:        http://127.0.0.1:8080/health
EOF

  ARCHIVE="$OUT_DIR/rag-$VERSION-linux.tar.gz"
  tar -czf "$ARCHIVE" -C "$TMP_DIR" "rag-$VERSION" INSTALL.txt
  echo "created $ARCHIVE"
  exit 0
fi

# --- deb package ----------------------------------------------------------------

command -v dpkg-deb >/dev/null 2>&1 ||
  die "dpkg-deb not found. .deb packaging must run on Ubuntu/Debian (or WSL);
       on other systems use --format tar."

DEB_ROOT="$TMP_DIR/deb"
mkdir -p "$DEB_ROOT/DEBIAN" "$DEB_ROOT/opt/rag"
cp -R "$STAGE"/. "$DEB_ROOT/opt/rag/"

cat >"$DEB_ROOT/DEBIAN/control" <<EOF
Package: rag
Version: $VERSION
Section: misc
Priority: optional
Architecture: all
Maintainer: RAG Maintainers <rag@example.com>
Description: RAG retrieval stack (qdrant, indexer, api, mcp, web panel)
 Docker compose stack for code and documentation retrieval. The files are
 installed to /opt/rag; run /opt/rag/scripts/install.sh to generate .env,
 build the images and start the stack.
EOF

# postinst only prints instructions: "docker compose up --build" is long and
# requires Docker to be running, and running it inside dpkg would make the
# installation hang or fail on machines where Docker is not up yet.
cat >"$DEB_ROOT/DEBIAN/postinst" <<'EOF'
#!/bin/sh
set -e
case "$1" in
  configure)
    echo ""
    echo "RAG stack files installed to /opt/rag."
    echo ""
    echo "Next steps:"
    echo "  cd /opt/rag"
    echo "  ./scripts/install.sh     # creates .env with secrets, builds and starts the stack"
    echo "  edit /opt/rag/.env       # set RAG_REPOS and optional connectors"
    echo ""
    ;;
esac
exit 0
EOF
chmod 755 "$DEB_ROOT/DEBIAN/postinst"

# License metadata: Debian policy puts the package copyright file under
# /usr/share/doc/<package>/copyright; full license texts also ship in the
# /opt/rag payload (LICENSE, NOTICE, THIRD_PARTY_NOTICES).
mkdir -p "$DEB_ROOT/usr/share/doc/rag"
cp "$REPO_ROOT/LICENSE" "$DEB_ROOT/usr/share/doc/rag/copyright"

DEB="$OUT_DIR/rag_${VERSION}_all.deb"
dpkg-deb --build "$DEB_ROOT" "$DEB"
echo "created $DEB"
