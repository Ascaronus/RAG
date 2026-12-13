# RAG API — build context is the repository ROOT (docker compose:
# context: ., dockerfile: docker/api.Dockerfile).
FROM python:3.12-slim
LABEL org.opencontainers.image.licenses="Apache-2.0"

# The tokenizer's BPE files are warmed up at build time (tiktoken pulls them from azureedge);
# all versions are explicitly pinned — the image must build identically on the runner without network.
ENV TIKTOKEN_CACHE_DIR=/tiktoken-cache
RUN apt-get update \
 && apt-get install -y --no-install-recommends curl \
 && rm -rf /var/lib/apt/lists/* \
 && mkdir -p /tiktoken-cache \
 && pip install --no-cache-dir fastapi==0.119.0 uvicorn==0.32.1 \
      fastembed==0.8.0 tiktoken==0.12.0 onnxruntime==1.20.1 tokenizers==0.21.0 \
 && python -c "import tiktoken; tiktoken.get_encoding('cl100k_base'); tiktoken.get_encoding('o200k_base')"

WORKDIR /app

# License files shipped with the image.
COPY LICENSE NOTICE THIRD_PARTY_NOTICES ./

# The single shared package (config/qdrant/lexical/secrets/chunking + api + indexer + mcp).
# Copying the whole package keeps one source of truth; the heavy pip layers above
# still cache independently of code changes.
COPY rag/ rag/

# Stage-2 reranker (TB-50): optional cross-encoder pass, off by default.
# Weights are NOT in git. Downloaded at build time from the pinned HF repo
# (SugoLabs/mmarco-mMiniLMv2-L12-H384-v1, Apache-2.0). The download is
# best-effort: if it fails the build still succeeds — the stage stays off
# (RAG_RERANK=none) and the API degrades softly to the stage-1 order. To override
# the location, mount a directory with tokenizer.json + model.onnx over
# /app/rerank-model and set RERANK_MODEL_DIR.
ENV RERANK_MODEL_DIR=/app/rerank-model
RUN mkdir -p /app/rerank-model \
 && { curl -fsSL -o /app/rerank-model/tokenizer.json \
        "https://huggingface.co/SugoLabs/mmarco-mMiniLMv2-L12-H384-v1/resolve/main/tokenizer.json" \
      && curl -fsSL -o /app/rerank-model/model.onnx \
        "https://huggingface.co/SugoLabs/mmarco-mMiniLMv2-L12-H384-v1/resolve/main/onnx/model_quantized.onnx" \
      && test -s /app/rerank-model/model.onnx \
      && echo "reranker model installed" \
      || (rm -rf /app/rerank-model && echo "reranker model download skipped — stage stays off"); }

EXPOSE 8080
CMD ["uvicorn", "rag.api.main:app", "--host", "0.0.0.0", "--port", "8080"]
