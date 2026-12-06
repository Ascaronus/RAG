"""Извлечение текста из Office-документов (.docx/.xlsx/.pptx).

Три экстрактора: extract_docx (python-docx), extract_xlsx (openpyxl),
extract_pptx (python-pptx). Импорты библиотек — ЛЕНИВЫЕ внутри функций:
отсутствие любой не роняет индексатор (ExtractorUnavailable, отдельный слой
образа, см. indexer/Dockerfile). Битый файл (не zip / не парсится) —
детерминированный пропуск (ExtractorError).

Ограничения v1 (осознанные, отмечено в задаче TB-49):
- .docx: текстовые boxes (figd/drawing) не извлекаем — только абзацы и таблицы
  тела документа, в порядке следования в теле;
- .pptx: таблицы внутри слайдов не извлекаем — только текстовые frame'ы shape'ов
  и заметки к слайдам.
"""
import io

from . import ExtractorError, ExtractorUnavailable


def extract_docx(body: bytes) -> str:
    """Байты .docx -> текст: абзацы и таблицы в порядке следования в теле документа.

    Таблицы: каждая строка — ячейки через " | ". Пустые абзацы пропускаются.
    """
    try:
        from docx import Document
        from docx.oxml.ns import qn
        from docx.table import Table
        from docx.text.paragraph import Paragraph
    except ImportError:
        raise ExtractorUnavailable(
            "python-docx не установлен — отдельный слой образа, см. indexer/Dockerfile"
        ) from None
    try:
        doc = Document(io.BytesIO(body))
        parts: list[str] = []
        # Порядок как в документе: итерируем дочерние элементы тела (w:p и w:tbl),
        # а не отдельные списки doc.paragraphs/doc.tables — они теряют чередование.
        for child in doc.element.body:
            if child.tag == qn("w:p"):
                text = Paragraph(child, doc).text.strip()
                if text:  # пустые абзацы пропускаем
                    parts.append(text)
            elif child.tag == qn("w:tbl"):
                for row in Table(child, doc).rows:
                    parts.append(" | ".join(cell.text.strip() for cell in row.cells))
    except Exception as e:
        # Битый файл (не zip / не парсится) — детерминированный пропуск
        raise ExtractorError(f"DOCX нечитаемый: {e}") from None
    return "\n\n".join(parts)


def extract_xlsx(body: bytes) -> str:
    """Байты .xlsx -> текст: заголовок листа, затем непустые строки ячеек через " | ".

    data_only=True — кэшированные значения формул (не сами формулы).
    """
    try:
        from openpyxl import load_workbook
    except ImportError:
        raise ExtractorUnavailable(
            "openpyxl не установлен — отдельный слой образа, см. indexer/Dockerfile"
        ) from None
    try:
        wb = load_workbook(io.BytesIO(body), read_only=True, data_only=True)
    except Exception as e:
        # Битый файл (не zip / не парсится) — детерминированный пропуск
        raise ExtractorError(f"XLSX нечитаемый: {e}") from None
    parts: list[str] = []
    try:
        for ws in wb.worksheets:
            parts.append(f"=== Лист: {ws.title} ===")
            for row in ws.iter_rows(values_only=True):
                # None -> пустая строка, не "None"
                cells = ["" if value is None else str(value) for value in row]
                if any(cell.strip() for cell in cells):  # пустые строки пропускаем
                    parts.append(" | ".join(cells))
    except Exception as e:
        raise ExtractorError(f"XLSX нечитаемый при чтении: {e}") from None
    finally:
        wb.close()
    return "\n\n".join(parts)


def extract_pptx(body: bytes) -> str:
    """Байты .pptx -> текст: заголовок слайда, текстовые frame'ы shape'ов, заметки.

    Таблицы внутри слайдов (GraphicFrame) в v1 не извлекаем — только shape'ы
    с has_text_frame и notes_slide.
    """
    try:
        from pptx import Presentation
    except ImportError:
        raise ExtractorUnavailable(
            "python-pptx не установлен — отдельный слой образа, см. indexer/Dockerfile"
        ) from None
    try:
        prs = Presentation(io.BytesIO(body))
    except Exception as e:
        # Битый файл (не zip / не парсится) — детерминированный пропуск
        raise ExtractorError(f"PPTX нечитаемый: {e}") from None
    parts: list[str] = []
    try:
        for n, slide in enumerate(prs.slides, 1):
            parts.append(f"=== Слайд {n} ===")
            for shape in slide.shapes:
                # v1: таблицы (GraphicFrame) и картинки пропускаем — только текстовые frame'ы
                if not getattr(shape, "has_text_frame", False):
                    continue
                text = shape.text_frame.text.strip()
                if text:
                    parts.append(text)
            if slide.has_notes_slide:
                notes = slide.notes_slide.notes_text_frame.text.strip()
                if notes:  # пустые заметки не выводим
                    parts.append(f"Заметки: {notes}")
    except Exception as e:
        raise ExtractorError(f"PPTX нечитаемый при чтении: {e}") from None
    return "\n\n".join(parts)
