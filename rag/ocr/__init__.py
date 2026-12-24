"""Local OCR sidecar service (optional, compose profile ``ocr``).

Tesseract behind a small stdlib HTTP endpoint that speaks the same contract
as the external OCR client (``rag.indexer.extractors.ocr``), so scanned PDFs
and image attachments can be recognized in-stack without any third-party
service. Start: ``python -m rag.ocr`` (see ``docker/ocr.Dockerfile``).
"""
