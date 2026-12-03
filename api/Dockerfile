FROM python:3.12-slim

# BPE-файлы токенизатора прогреются на сборке (tiktoken тянет их с azureedge);
# все версии пинятся явно — образ обязан собираться одинаково без сети на runner'е.
ENV TIKTOKEN_CACHE_DIR=/tiktoken-cache
RUN mkdir -p /tiktoken-cache \
 && pip install --no-cache-dir fastapi==0.119.0 uvicorn==0.32.1 \
      fastembed==0.8.0 tiktoken==0.12.0 \
 && python -c "import tiktoken; tiktoken.get_encoding('cl100k_base'); tiktoken.get_encoding('o200k_base')"

WORKDIR /app
COPY app.py .
# общий модуль lexical-канала (должен быть байт-в-байт тем же, что в ../indexer)
COPY hybrid.py .

EXPOSE 8080
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8080"]
