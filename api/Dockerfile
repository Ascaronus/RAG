FROM python:3.12-slim

# The tokenizer's BPE files are warmed up at build time (tiktoken pulls them from azureedge);
# all versions are explicitly pinned — the image must build identically on the runner without network.
ENV TIKTOKEN_CACHE_DIR=/tiktoken-cache
RUN mkdir -p /tiktoken-cache \
 && pip install --no-cache-dir fastapi==0.119.0 uvicorn==0.32.1 \
      fastembed==0.8.0 tiktoken==0.12.0 \
 && python -c "import tiktoken; tiktoken.get_encoding('cl100k_base'); tiktoken.get_encoding('o200k_base')"

WORKDIR /app
COPY app.py .
# Shared lexical-channel module (must be byte-for-byte identical to the one in ../indexer)
COPY hybrid.py .

EXPOSE 8080
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8080"]