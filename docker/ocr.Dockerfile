# RAG local OCR sidecar (optional service, compose profile "ocr") — build
# context is the repository ROOT (docker compose: context: .,
# dockerfile: docker/ocr.Dockerfile).
#
# Speaks the same contract as the external OCR client in
# rag/indexer/extractors/ocr.py: multipart POST with one file part, JSON
# {"text": ...} reply — the indexer works unchanged, it only needs
# RAG_OCR_URL pointed here. The engine and its helpers are system packages
# invoked as subprocesses (the same pattern as git in the indexer image);
# the service code itself is stdlib only.
FROM python:3.12-slim
LABEL org.opencontainers.image.licenses="Apache-2.0"

# tesseract-ocr: the OCR engine (Apache-2.0) with the English and Russian
# data packs; poppler-utils: pdftoppm rasterizes scanned PDF pages
# (GPL-2.0+); webp: dwebp converts .webp attachments, which tesseract
# cannot read directly (BSD-3-Clause). All are separate works under their
# own licenses, invoked as subprocesses — see THIRD_PARTY_NOTICES.
RUN apt-get update \
 && apt-get install -y --no-install-recommends \
      tesseract-ocr tesseract-ocr-eng tesseract-ocr-rus poppler-utils webp \
 && rm -rf /var/lib/apt/lists/* \
 && tesseract --version \
 && command -v pdftoppm dwebp

WORKDIR /app

# License files shipped with the image.
COPY LICENSE NOTICE THIRD_PARTY_NOTICES ./

# Only the sidecar package: it imports nothing else from rag (stdlib only),
# and rag/__init__.py is a lightweight docstring + version.
COPY rag/__init__.py rag/__init__.py
COPY rag/ocr/ rag/ocr/

EXPOSE 8000
CMD ["python", "-m", "rag.ocr"]
