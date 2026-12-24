# Примеры плагинов (Plugin SDK)

Готовые пакеты-примеры сторонних плагинов для RAG: как устроен пакет, как
объявить entry point и зарегистрировать компоненты через публичный слой
[`rag.sdk`](../../rag/sdk.py). Полный гайд — [docs/PLUGIN-SDK.md](../../docs/PLUGIN-SDK.md).

## Что такое плагин

Плагин — установленный Python-пакет, объявивший entry point'ы в группе
`rag.plugins`. Каждый entry point — callable без аргументов: загрузчик
вызывает его на старте индексатора (и панели управления), а плагин
регистрирует свои компоненты в публичных реестрах как побочный эффект —
тот же паттерн, что у встроенных коннекторов. Сбой плагина стек не роняет:
ошибка логируется как предупреждение, плагин пропускается.

## Структура примеров

```
examples/plugins/
├── echo-source/            # пример коннектора источника
│   ├── pyproject.toml      # пакет + entry point группы "rag.plugins"
│   └── src/echo_source/
│       ├── __init__.py
│       └── rag_plugin.py   # EchoSource + register()
└── wiki-processor/         # пример обработчика документов
    ├── pyproject.toml
    └── src/wiki_processor/
        ├── __init__.py
        └── rag_plugin.py   # WikiProcessor + register()
```

Оба пакета — src-layout: код пакета лежит в `src/`, setuptools находит его
через `[tool.setuptools.packages.find] where = ["src"]`. Runtime-зависимости
не объявлены: стек RAG предоставляет хост-образ (образ индексатора), плагин
только расширяет его.

### echo-source — коннектор источника

`EchoSource` наследуется от `sdk.Source` и отдаёт два демо-документа
(`sdk.Doc` со стабильными id). Функция `register()` снабжена декоратором
`@sdk.plugin_api(sdk.PLUGIN_API_VERSION)` и внутри регистрирует фабрику
через `@sdk.register_source("echo-source")`. После установки плагина
источник участвует в цикле индексации наравне со встроенными: в логе
появится его ключ состояния `echo-source:echo`, документы находятся
фильтром `{"filters": {"source": "echo-source"}}`.

### wiki-processor — обработчик документов

`WikiProcessor` реализует протокол `DocumentProcessor` структурно
(`name`, `extensions() -> {".wiki"}`, `available()`, `extract(body,
filename)` — демо-декодирование utf-8 с заменой ошибок). `register()`
вызывает `sdk.register_processor(WikiProcessor())`: расширения
процессора попадают в `available_exts()`, источники маршрутизируют
`.wiki`-вложения в извлечение автоматически, а `extract()` имеет
приоритет над встроенной диспетчеризацией.

## Как установить и проверить

Установка — в окружение, где работает индексатор (venv, контейнер или
образ, собранный из `docker/indexer.Dockerfile`):

```bash
cd examples/plugins/echo-source
pip install .
```

После установки пересоздайте контейнер индексатора (или перезапустите
`python -m rag.indexer`). Проверка — лог запуска:

```
plugins: loaded 1 plugin(s), 0 failed
```

Плагин с несовместимой версией контракта или с ошибкой пропускается с
предупреждением в том же логе — остальная система продолжает работать.

## Как добавить свой плагин

1. Скопируйте один из примеров и переименуйте пакет (`src/<package>/`).
2. В `pyproject.toml`: имя пакета, версия и entry point:

   ```toml
   [project.entry-points."rag.plugins"]
   my-connector = my_package.rag_plugin:register
   ```

3. В `rag_plugin.py` импортируйте публичный слой и зарегистрируйте
   компоненты; декорируйте `register()` декоратором версии контракта:

   ```python
   from rag import sdk

   @sdk.plugin_api(sdk.PLUGIN_API_VERSION)
   def register():
       @sdk.register_source("my-connector")
       def create(env): ...
   ```

4. Версионирование: номер `PLUGIN_API_VERSION` меняется только на
   breaking changes контракта; плагин, задекларировавший другую версию,
   пропускается загрузчиком с предупреждением. Callable без декоратора
   работает по-прежнему (историческое поведение, версия 1).
5. Чек-лист стороннего разработчика — в [docs/PLUGIN-SDK.md](../../docs/PLUGIN-SDK.md).
