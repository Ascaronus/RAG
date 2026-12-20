# Провайдеры поисковых компонентов

Независимость поисковых компонентов: каждый заменяемый элемент пайплайна
извлечения (эмбеддинги, реранкер, обработчики документов) описан интерфейсом
(protocol) и создаётся через реестр, а не через жёсткий импорт конкретного
бэкенда. Замена компонента не требует правок поискового ядра; поведение по
умолчанию (локальная модель, локальный реранкер, встроенный слой экстракторов)
не меняется ни на байт.

Пакет: [`rag/providers/`](../rag/providers/) — лёгкий в импорте: fastembed,
onnxruntime и api-пакет импортируются лениво, внутри конструкторов/фабрик.

## Реестр провайдеров

[`registry.py`](../rag/providers/registry.py) — отображение `kind -> name ->
фабрика` по образцу реестра источников (`rag/indexer/sources/registry.py`):

| Функция | Назначение |
|---|---|
| `register_provider(kind, name)` | декоратор регистрации фабрики (повторная регистрация заменяет) |
| `create_provider(kind, name, **kwargs)` | создание провайдера; неизвестный kind/name — `None` |
| `provider_names(kind)` / `provider_kinds()` | имена/категории в порядке регистрации |
| `ProviderError(RuntimeError)` | сбой работающего провайдера (запрос, ответ) |
| `ProviderConfigError(ValueError)` | ошибка конфигурации — падение сразу, без тихого отката |

Отличие от реестра источников: неизвестное имя — по-прежнему `None`, но
известному имени с битой конфигурацией фабрика бросает `ProviderConfigError`
(fail-fast на старте, а не молчаливое исчезновение компонента).

Зарегистрированные категории: `embedding` (`fastembed`, `openai`), `reranker`
(`cross_encoder`), `processor` (`extractors`).

## Embedding-провайдеры

Интерфейс `EmbeddingProvider` — контракт fastembed, поэтому вызывающий код
(`list(model.embed(batch))`, проверка размерности) не меняется:

```python
class EmbeddingProvider(Protocol):
    name: str
    dim: int

    def embed(self, texts: Iterable[str]) -> Iterable[Sequence[float]]: ...
```

### fastembed (по умолчанию)

Локальная ONNX-модель (`EMBED_MODEL`), как исторически. `FastEmbedProvider`
строит сессию сразу в конструкторе — индексатор по-прежнему грузит модель на
старте; параметр `embedding=` инъектирует готовую сессию (тесты).

### Внешний API (openai-совместимый)

`OpenAICompatProvider` — внешняя эмбеддинг--endpoint'а, совместимая с
OpenAI (Ollama, vLLM, LocalAI, text-embeddings-inference и т. п.): POST
`{"model": ..., "input": [тексты]}` → `{"data": [{"index", "embedding"}]}`.
Транспорт инъектируется (тесты — без сети); пакет — только stdlib (urllib).

| Переменная | По умолчанию | Назначение |
|---|---|---|
| `RAG_EMBED_PROVIDER` | `fastembed` | `fastembed` (локальная модель) или `openai` (внешний API) |
| `RAG_EMBED_API_URL` | пусто | полный URL эндпоинта (POST /embeddings); обязателен для `openai` |
| `RAG_EMBED_API_MODEL` | пусто | имя модели в теле запроса; обязательно для `openai` |
| `RAG_EMBED_API_KEY` | пусто | Bearer-токен; только заголовок запроса, никогда не логируется |
| `RAG_EMBED_API_BATCH` | 32 | максимум текстов на один запрос |
| `RAG_EMBED_API_TIMEOUT` | 60 | таймаут одного запроса, с |

Гарантии и семантика:

- батчи режутся по `RAG_EMBED_API_BATCH`, порядок векторов восстанавливается
  по полю `index` из ответа;
- размерность вектора сверяется с `EMBED_DIM`: несовпадение — явная ошибка
  «endpoint model and config diverged» (цикл индексации не пишет векторы
  чужой размерности);
- не-2xx, нечитаемый JSON, несовпадение длины батча, сетевые ошибки —
  `EmbedProviderError` с коротким сообщением: тело ответа, тексты запроса и
  API-ключ в сообщения не попадают;
- пустой список текстов — пустой ответ без запроса;
- фабрика `get_embedding_provider(model_name=None, dim=None)` кэширует по
  имени модели: один экземпляр на запись плана `RAG_EMBED_MODELS`, повторный
  вызов с тем же именем возвращает тот же экземпляр (одиночная модель —
  прежний синглтон); неизвестное
  значение `RAG_EMBED_PROVIDER`, пустые URL/модель или некорректные
  batch/timeout — `ProviderConfigError` (сервис не стартует с молча неверным
  эндпоинтом).

Переключение провайдера не требует пересортировки корпуса; смена модели/
размерности — только с переиндексацией (как и смена `EMBED_MODEL`).

## Реранкер

Интерфейс `RerankerProvider`: `scores(query, texts) -> list[float]` и
`loaded() -> bool`. Адаптер `CrossEncoderProvider` оборачивает существующий
ONNX cross-encoder (`rag/api/services/rerank.py`, ленивый импорт — процесс
индексатора не тянет api-пакет). Регистрация: `reranker/cross_encoder`.

**Search provider interface уже существует** — это `VectorStore`
([`rag/store.py`](../rag/store.py)): бэкенд-нейтральный набор операций, который
используют оба сервиса; за одним протоколом — Qdrant и SQLite. Выбор бэкенда —
`RAG_VECTOR_BACKEND`. Дублировать интерфейс в `rag/providers/` не стало.

## Обработчики документов

Интерфейс `DocumentProcessor`: `extensions() -> set[str]`, `available() ->
bool`, `extract(body, filename) -> str`. Встроенный процессор `extractors`
делегирует слою экстракторов (`rag/indexer/extractors/` — см.
[INDEXING.md](INDEXING.md), раздел «Извлечение текста»): форматы, ленивые
библиотеки, блок метаданных документа (`=== Document metadata ===`), маркеры
страниц PDF (`=== Page N ===`), постраничный OCR сканированных страниц и OCR
встроенных изображений DOCX.

### Подключаемые пользовательские обработчики

```python
from rag.providers import register_processor

class WikiProcessor:
    name = "wiki"

    def extensions(self):
        return {".wiki"}

    def available(self):
        return True  # False -> источник пропустит формат мягко

    def extract(self, body: bytes, filename: str) -> str:
        return decode_wiki(body)

register_processor(WikiProcessor())
```

После регистрации:

- `extract()` диспетчеризации `rag.indexer.extractors` сначала спрашивает
  кастомный процессор — он имеет приоритет над встроенной диспетчеризацией и
  может покрывать расширения вне `SUPPORTED_EXTS`;
- `available_exts()` включает расширения кастомных процессоров — источники
  (S3, локальные файлы, Google Drive и т. д.) маршрутизируют такие файлы в
  извлечение автоматически;
- повторная регистрация того же расширения перекрывает предыдущую;
  `reset_processors()` очищает реестр (тесты).

## Выбор технологий обработки документов (роадмап, раздел 2)

Тяжёлые обработчики (Docling, Tesseract, PaddleOCR, Apache Tika) сознательно
НЕ вшиваются в базовый образ: обязательные системные требования RAG не
растут. Точка интеграции любой внешней системы обработки — HTTP-эндпоинты с
инъектируемым транспортом:

| Система | Как подключается |
|---|---|
| Tesseract OCR / PaddleOCR | sidecar-контейнер, отдающий multipart-контракт `RAG_OCR_URL` (поле `file`, ответ `text/plain` или JSON `{"text": ...}`); контракт уже обслуживает постраничный OCR PDF и встроенные изображения DOCX |
| Docling / Apache Tika | отдельный сервис + собственный `DocumentProcessor` через `register_processor` (или внешний OCR-контракт, если нужен только текст); через эту же точку подключаются многоколоночная вёрстка, таблицы внутри PDF и математические формулы |
| Данные диаграмм и графиков (PPTX/XLSX) | собственный `DocumentProcessor` через `register_processor`: chart-API python-pptx/openpyxl уже есть в образе индексатора, стратегия извлечения (series/categories/values) — на стороне подключаемого процессора |
| Внешние embedding-API | `RAG_EMBED_PROVIDER=openai` (OpenAI-совместимый протокол) |

Критерии выбора конкретной библиотеки (качество, лицензия, производительность,
потребление ресурсов) относятся к развёртыванию, а не к ядру: ядро даёт
интерфейсы и не дублирует функциональность между библиотеками.