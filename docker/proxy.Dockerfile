# RAG scoped Docker API proxy (RAG-74, feature flag — compose profile
# "docker-proxy") — build context is the repository ROOT (docker compose:
# context: ., dockerfile: docker/proxy.Dockerfile).
#
# The ONLY service that may hold the host /var/run/docker.sock in proxy mode.
# It listens on a private unix-socket volume and forwards to the daemon just
# the panel's allow-listed operations (inspect/stats/system-df reads,
# start/stop/restart, resource-limit updates, the fixed rag.backup exec);
# everything else is rejected with 403 before the daemon is touched
# (fail-closed). The service code is stdlib only (rag/dockerproxy.py) — the
# same single-file pattern as the OCR sidecar; the allow-list is the complete
# route surface documented in the module docstring and docs/SECURITY.md.
FROM python:3.12-slim
LABEL org.opencontainers.image.licenses="Apache-2.0"

WORKDIR /app

# License files shipped with the image.
COPY LICENSE NOTICE THIRD_PARTY_NOTICES ./

# The shared package namespace (rag/__init__.py is lightweight: docstring +
# version only) and the proxy module itself.
COPY rag/__init__.py rag/__init__.py
COPY rag/dockerproxy.py rag/dockerproxy.py

# No EXPOSE: the panel reaches the proxy over the rag-proxy-sock volume
# (unix socket), never over TCP. Compose hardening for this service:
# read_only, cap_drop ALL, no-new-privileges, no published ports.
CMD ["python", "-m", "rag.dockerproxy"]