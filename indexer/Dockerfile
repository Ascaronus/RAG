FROM python:3.12-slim

RUN apt-get update \
 && apt-get install -y --no-install-recommends git ca-certificates \
 && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# tiktoken downloads its BPE files on first use; pin the version, warm the cache at
# build time and keep the same cache dir at runtime so the indexer never depends on
# openaipublic.azureedge.net being reachable. Versions live in requirements.txt
# (Qdrant and git are used through the stdlib: urllib + subprocess).
COPY requirements.txt .
ENV TIKTOKEN_CACHE_DIR=/tiktoken-cache
RUN mkdir -p /tiktoken-cache \
 && pip install --no-cache-dir -r requirements.txt \
 && python -c "import tiktoken; tiktoken.get_encoding('cl100k_base'); tiktoken.get_encoding('o200k_base')"

# Extractor deps (web connector) in their own layer: code changes must not
# reinstall trafilatura. If the layer is unavailable the connector degrades
# softly (skip + log) — see sources/web_pages.py.
COPY requirements-web.txt .
RUN pip install --no-cache-dir -r requirements-web.txt

# Extractor deps (PDF/Office documents, TB-49) in their own layer: code changes
# must not reinstall pypdf/python-docx/openpyxl/python-pptx. If a library is
# unavailable the extractor degrades softly (skip + log) — see extractors/.
COPY requirements-extractors.txt .
RUN pip install --no-cache-dir -r requirements-extractors.txt

COPY app.py .
# Shared lexical-channel module (must be byte-for-byte identical to the one in ../api)
COPY hybrid.py .
# Document extractor layer (TB-49): pdf/docx/xlsx/pptx, lazy imports
COPY extractors/ extractors/
# Sources package (stage 4): registry + youtrack/kiwi/web/youtrack-att connectors
COPY sources/ sources/
CMD ["python", "app.py"]