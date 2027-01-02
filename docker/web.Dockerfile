# RAG web panel backend — build context is the repository ROOT
# (docker compose: context: ., dockerfile: docker/web.Dockerfile).
FROM python:3.12-slim
LABEL org.opencontainers.image.licenses="Apache-2.0"

# The docker CLI for the allow-listed container actions (start/stop/restart).
# The daemon itself lives on the host: by default (legacy mode) its socket is
# mounted by docker-compose; in proxy mode (RAG-74 feature flag) the panel
# reaches the daemon through the scoped proxy instead (rag/dockerproxy.py,
# RAG_DOCKER_PROXY_URL) and holds no socket of its own.
# Pinned static binary, architecture-aware; no docker packages from apt.
RUN apt-get update \
 && apt-get install -y --no-install-recommends curl ca-certificates \
 && rm -rf /var/lib/apt/lists/* \
 && case "$(dpkg --print-architecture)" in \
      amd64) DARCH=x86_64 ;; \
      arm64) DARCH=aarch64 ;; \
      *) echo "unsupported architecture" && exit 1 ;; \
    esac \
 && curl -fsSL "https://download.docker.com/linux/static/stable/${DARCH}/docker-27.4.1.tgz" \
    | tar -xz -C /usr/local/bin --strip-components=1 docker/docker \
 && docker --version

# Versions pinned like the other services: the image must build identically.
# httpx is the proxy client to the RAG API; no heavy ML deps in this service.
RUN pip install --no-cache-dir fastapi==0.119.0 uvicorn==0.32.1 httpx==0.28.1

WORKDIR /app

# License files shipped with the image.
COPY LICENSE NOTICE THIRD_PARTY_NOTICES ./

# The shared package namespace (rag.web + the rag.api.settings key contract).
COPY rag/ rag/

EXPOSE 8080
CMD ["uvicorn", "rag.web.main:app", "--host", "0.0.0.0", "--port", "8080"]