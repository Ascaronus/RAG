"""Слой экстракторов документов (PDF/Office): байты вложения -> текст для корпуса.

Задача TB-49: индексация вложений задач YouTrack — PDF-спецификации и Office-
документы (.docx/.xlsx/.pptx). Публичный API пакета:

- extract(body, filename) — диспетч по расширению (регистронезависимо);
- available_exts() — расширения, для которых библиотека импортируется сейчас
  (источник вызывает её раз в цикл и пропускает файлы без библиотеки);
- MIN_CHARS — порог «пустого» извлечённого текста, та же семантика, что
  RAG_WEB_MIN_CHARS у веб-коннектора.

Импорты библиотек (pypdf/python-docx/openpyxl/python-pptx) — ЛЕНИВЫЕ, внутри
функций-экстракторов: отсутствие любой из них не роняет индексатор, а мягко
деградирует (ExtractorUnavailable + лог на стороне источника). Битые файлы —
детерминированный пропуск (ExtractorError), сканы без текстового слоя —
NoTextLayer (OCR вне объёма задачи).
"""
import os

MIN_CHARS = 200
SUPPORTED_EXTS = {".pdf", ".docx", ".xlsx", ".pptx"}

# расширение -> имя импортируемого модуля (для пробного импорта available_exts)
_MODULE_BY_EXT = {
    ".pdf": "pypdf",
    ".docx": "docx",
    ".xlsx": "openpyxl",
    ".pptx": "pptx",
}


class ExtractorError(Exception):
    """Файл битый/нечитаемый — детерминированный пропуск без ретраев."""


class ExtractorUnavailable(Exception):
    """Библиотека не установлена — мягкая деградация: источник пропускает файл с логом."""


class NoTextLayer(Exception):
    """PDF-скан без текстового слоя — OCR вне объёма задачи."""


def available_exts() -> set[str]:
    """Подмножество SUPPORTED_EXTS, для которых библиотека импортируется ПРЯМО СЕЙЧАС.

    Пробный импорт внутри функции: ImportError -> расширение отсутствует.
    Источник вызывает её раз в цикл и не пытается извлекать форматы без библиотек.
    """
    result: set[str] = set()
    for ext, module in _MODULE_BY_EXT.items():
        try:
            __import__(module)
        except ImportError:
            continue
        result.add(ext)
    return result


def extract(body: bytes, filename: str) -> str:
    """Извлечь текст из байтов вложения по расширению filename.

    Регистронезависимо; нет точки или расширение не из SUPPORTED_EXTS -> ValueError.
    Результат всегда .strip(); порог MIN_CHARS для PDF проверяется внутри
    экстрактора (NoTextLayer), для Office короткий текст отдаётся как есть —
    источник сам фильтрует его по MIN_CHARS (семантика RAG_WEB_MIN_CHARS).
    """
    ext = os.path.splitext(filename)[1].lower()
    if ext not in SUPPORTED_EXTS:
        raise ValueError(f"неподдерживаемый тип вложения: {filename!r} (расширение {ext or 'отсутствует'})")
    if ext == ".pdf":
        from .pdf import extract_pdf

        return extract_pdf(body).strip()
    from .office import extract_docx, extract_pptx, extract_xlsx

    fn = {".docx": extract_docx, ".xlsx": extract_xlsx, ".pptx": extract_pptx}[ext]
    return fn(body).strip()
