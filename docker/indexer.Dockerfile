# RAG indexer — build context is the repository ROOT (docker compose:
# context: ., dockerfile: docker/indexer.Dockerfile).
FROM python:3.12-slim
LABEL org.opencontainers.image.licenses="Apache-2.0"

RUN apt-get update \
 && apt-get install -y --no-install-recommends git ca-certificates \
 && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# License files shipped with the image.
COPY LICENSE NOTICE THIRD_PARTY_NOTICES ./

# tiktoken downloads its BPE files on first use; pin the version, warm the cache at
# build time and keep the same cache dir at runtime so the indexer never depends on
# openaipublic.azureedge.net being reachable. Versions live in
# docker/indexer-requirements.txt (Qdrant and git are used through the stdlib:
# urllib + subprocess).
COPY docker/indexer-requirements.txt docker/indexer-requirements.txt
ENV TIKTOKEN_CACHE_DIR=/tiktoken-cache
RUN mkdir -p /tiktoken-cache \
 && pip install --no-cache-dir -r docker/indexer-requirements.txt \
 && python -c "import tiktoken; tiktoken.get_encoding('cl100k_base'); tiktoken.get_encoding('o200k_base')"

# Extractor deps (web connector) in their own layer: code changes must not
# reinstall trafilatura. If the layer is unavailable the connector degrades
# softly (skip + log) — see rag/indexer/sources/web_pages.py.
COPY docker/indexer-web-requirements.txt docker/indexer-web-requirements.txt
RUN pip install --no-cache-dir -r docker/indexer-web-requirements.txt

# Extractor deps (PDF/Office documents, TB-49) in their own layer: code changes
# must not reinstall pypdf/python-docx/openpyxl/python-pptx. If a library is
# unavailable the extractor degrades softly (skip + log) — see rag/indexer/extractors/.
COPY docker/indexer-extractors-requirements.txt docker/indexer-extractors-requirements.txt
RUN pip install --no-cache-dir -r docker/indexer-extractors-requirements.txt

# S3 connector deps (boto3) in their own layer: code changes must not reinstall
# botocore. If boto3 is unavailable the connector is not created (the indexer
# logs "not created" and continues) — see rag/indexer/sources/s3.py.
COPY docker/indexer-s3-requirements.txt docker/indexer-s3-requirements.txt
RUN pip install --no-cache-dir -r docker/indexer-s3-requirements.txt

# Google Drive connector deps (google-auth) in their own layer: code changes
# must not reinstall the google auth chain. If google-auth is unavailable the
# connector is not created (the indexer logs "not created" and continues) —
# see rag/indexer/sources/gdrive.py.
COPY docker/indexer-gdrive-requirements.txt docker/indexer-gdrive-requirements.txt
RUN pip install --no-cache-dir -r docker/indexer-gdrive-requirements.txt

# The single shared package (one copy of the lexical module — the API image
# imports the same rag/lexical.py, divergence is impossible by construction).
COPY rag/ rag/

CMD ["python", "-m", "rag.indexer"]
