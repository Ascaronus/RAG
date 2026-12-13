# RAG MCP server — build context is the repository ROOT (docker compose:
# context: ., dockerfile: docker/mcp.Dockerfile).
FROM python:3.12-slim
LABEL org.opencontainers.image.licenses="Apache-2.0"

WORKDIR /app

# License files shipped with the image.
COPY LICENSE NOTICE THIRD_PARTY_NOTICES ./

# MCP SDK 1.x (the staging instance is not latest v2 with a different module structure).
# pydantic < 2.12: 2.14 removed eval_type_backport, which mcp 1.13.1 depends on.
# Installed before the code copy so the pip layer survives code changes.
RUN pip install --no-cache-dir "mcp==1.13.1" "pydantic==2.11.7"

# The server is a thin proxy: it only needs the package namespace (no heavy deps).
COPY rag/ rag/

EXPOSE 8081
CMD ["python", "-m", "rag.mcp"]
