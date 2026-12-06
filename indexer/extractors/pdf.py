"""Извлечение текста из PDF: pypdf -> текст постранично.

Импорт pypdf — ЛЕНИВЫЙ: его отсутствие не роняет индексатор (ExtractorUnavailable,
отдельный слой образа, см. indexer/Dockerfile). Суммарный текст короче MIN_CHARS —
детерминированный пропуск (NoTextLayer): OCR вне объёма задачи TB-49.
"""
import io

from . import MIN_CHARS, ExtractorError, ExtractorUnavailable, NoTextLayer


def extract_pdf(body: bytes) -> str:
    """Байты PDF -> склеенный текст всех страниц (разделитель — пустая строка).

    Исключения:
        ExtractorUnavailable — pypdf не установлен;
        ExtractorError       — PDF зашифрован или битый (нечитаемый);
        NoTextLayer          — суммарный текст короче MIN_CHARS (скан без текстового слоя).
    """
    try:
        from pypdf import PdfReader
    except ImportError:
        raise ExtractorUnavailable(
            "pypdf не установлен — отдельный слой образа, см. indexer/Dockerfile"
        ) from None
    try:
        reader = PdfReader(io.BytesIO(body))
        if reader.is_encrypted:
            raise ExtractorError("PDF зашифрован")
        pages = [page.extract_text() or "" for page in reader.pages]
    except ExtractorError:
        raise
    except Exception as e:
        # Любое исключение библиотеки (PdfReadError, разбор, потоки контента) — файл битый
        raise ExtractorError(f"PDF нечитаемый: {e}") from None
    text = "\n\n".join(pages).strip()
    if len(text) < MIN_CHARS:
        raise NoTextLayer("PDF без текстового слоя (скан) — OCR вне объёма")
    return text
