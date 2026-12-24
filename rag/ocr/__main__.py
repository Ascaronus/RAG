"""Entry point of the local OCR sidecar: ``python -m rag.ocr``.

Configuration comes from the environment (see docker-compose.yml and
.env.example): OCR_HOST, OCR_PORT, OCR_LANG, OCR_DPI, OCR_TIMEOUT,
OCR_MAX_PAGES, OCR_MAX_BODY_MB, OCR_CONCURRENCY, OCR_QUEUE_WAIT_SEC.
"""
import os

from rag.ocr.server import run_server


def _int_env(name: str, default: int) -> int:
    raw = (os.environ.get(name) or "").strip()
    if not raw:
        return default
    try:
        return int(raw)
    except ValueError:
        print(f"[ocr] invalid {name}={raw!r}, using {default}", flush=True)
        return default


def main() -> None:
    run_server(
        host=(os.environ.get("OCR_HOST") or "0.0.0.0").strip(),
        port=_int_env("OCR_PORT", 8000),
        lang=(os.environ.get("OCR_LANG") or "").strip() or "rus+eng",
        dpi=_int_env("OCR_DPI", 300),
        timeout=_int_env("OCR_TIMEOUT", 120),
        max_pages=_int_env("OCR_MAX_PAGES", 100),
        max_body_bytes=_int_env("OCR_MAX_BODY_MB", 50) * 1024 * 1024,
        concurrency=_int_env("OCR_CONCURRENCY", 1),
        queue_wait=float(_int_env("OCR_QUEUE_WAIT_SEC", 10)),
    )


if __name__ == "__main__":
    main()
