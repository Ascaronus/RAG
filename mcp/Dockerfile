FROM python:3.12-slim

WORKDIR /app
COPY server.py .

# MCP SDK 1.x (the staging instance is not latest v2 with a different module structure).
# pydantic < 2.12: 2.14 removed eval_type_backport, which mcp 1.13.1 depends on.
RUN pip install --no-cache-dir "mcp==1.13.1" "pydantic==2.11.7"

EXPOSE 8081
CMD ["python", "server.py"]