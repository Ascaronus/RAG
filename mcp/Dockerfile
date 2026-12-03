FROM python:3.12-slim

WORKDIR /app
COPY server.py .

# MCP SDK 1.x (на стенде не latest v2 с другой структурой модулей).
# pydantic < 2.12: в 2.14 удалён eval_type_backport, на котором висит mcp 1.13.1.
RUN pip install --no-cache-dir "mcp==1.13.1" "pydantic==2.11.7"

EXPOSE 8081
CMD ["python", "server.py"]
