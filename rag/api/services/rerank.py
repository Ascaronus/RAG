"""Stage-2 reranker: multilingual cross-encoder over the stage-1 candidates (TB-50).

Why a separate module: the reranker is an OPTIONAL second stage behind the
hybrid retrieval (dense + lexical + RRF + path bonus). Stage 1 stays exactly as
it was; this module only re-orders the top-N candidates by a cross-encoder
score and (in blend mode) multiplies the RRF score by it.

Model: `cross-encoder/mmarco-mMiniLMv2-L12-H384-v1` (XLM-RoBERTa
sequence-classification, 118M params, multilingual, Apache-2.0) exported to
ONNX int8 by SugoLabs. The weights are NOT in git: they are downloaded at
build time from the pinned HF revision into the image (see api/Dockerfile)
or mounted from the host cache (RERANK_MODEL_DIR).

The model is a scoring function, not a generator: retrieval-only architecture
is preserved (no LLM anywhere in the stack).

Contract:
  rerank(query, items, top_n) -> (ordered_items, stats)
    items: list of dicts with at least "text" (str) and "rrf" (float);
    the function must not mutate the input dicts in place beyond adding keys.
  mode "blend": rrf' = rrf * (1 + weight * sigmoid(logit)); order by rrf'.
  mode "ce":    order by sigmoid(logit) only (rrf ignored).
  mode "none":  identity (stage-1 order), no model loaded.

Latency note (staging measurement, 48-case golden set, 1 CPU thread):
  mmarco-int8 ~74 ms/pair at batch 30; bge-reranker-base int8 ~245 ms/pair.
  At N=30 the rerank stage adds ~2.2 s per /search request — this is why the
  stage is OFF by default and the blend weight is tuned on the golden set.
"""
import math
import os

# Default model location inside the api image (see api/Dockerfile).
DEFAULT_MODEL_DIR = os.environ.get("RERANK_MODEL_DIR", "/app/rerank-model")

# the last model load/inference error: the stage degrades softly, so the
# failure must stay visible in /status until a later run succeeds (TB-55)
_last_error: str | None = None


def last_error() -> str | None:
    return _last_error


def _set_error(msg: str):
    global _last_error
    _last_error = str(msg)[:300]


def _clear_error():
    global _last_error
    _last_error = None


def model_available() -> bool:
    """Whether the model files are present in the configured directory, i.e.
    the stage CAN load. A pure file check: /status must stay fast and must
    not trigger the (lazy) session load."""
    return (os.path.isfile(os.path.join(DEFAULT_MODEL_DIR, "tokenizer.json"))
            and os.path.isfile(os.path.join(DEFAULT_MODEL_DIR, "model.onnx")))

# Pinned upstream revision of the ONNX export (SugoLabs/mmarco-mMiniLMv2-L12-H384-v1,
# main @ 2026-02). The build downloads exactly these files.
MODEL_FILES = {
    "onnx": "onnx/model_quantized.onnx",
    "tokenizer": "tokenizer.json",
}

# XLM-RoBERTa special ids (same for all mmarco/bge exports).
BOS_ID = 0
SEP_ID = 2
PAD_ID = 1


class CrossEncoder:
    """ONNX sequence-classification reranker: sigmoid score per (query, text).

    Lazy: the session is created on first use, so a deployment with the stage
    disabled never pays for the model load.
    """

    def __init__(self, model_dir: str = DEFAULT_MODEL_DIR, max_length: int = 256):
        self.model_dir = model_dir
        self.max_length = max_length
        self._tok = None
        self._sess = None
        self._inames: set[str] = set()

    # -- lazy loading ---------------------------------------------------------

    def _load(self):
        if self._sess is not None:
            return
        import onnxruntime as ort
        from tokenizers import Tokenizer

        tok_path = os.path.join(self.model_dir, "tokenizer.json")
        onnx_path = os.path.join(self.model_dir, "model.onnx")
        if not os.path.exists(tok_path) or not os.path.exists(onnx_path):
            raise FileNotFoundError(
                f"reranker model not found in {self.model_dir} "
                f"(need tokenizer.json and model.onnx)")
        self._tok = Tokenizer.from_file(tok_path)
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 1
        opts.inter_op_num_threads = 1
        self._sess = ort.InferenceSession(
            onnx_path, sess_options=opts, providers=["CPUExecutionProvider"])
        self._inames = {i.name for i in self._sess.get_inputs()}

    def loaded(self) -> bool:
        """Whether the ONNX session is created (the model is in memory)."""
        return self._sess is not None

    # -- encoding -------------------------------------------------------------

    def _encode(self, query: str, text: str) -> list[int]:
        """[BOS] query [SEP] text [SEP], truncated to max_length (XLM-R pair)."""
        qids = self._tok.encode(query, add_special_tokens=False).ids
        dids = self._tok.encode(text, add_special_tokens=False).ids
        full = [BOS_ID] + qids + [SEP_ID] + dids + [SEP_ID]
        if len(full) > self.max_length:
            full = full[: self.max_length - 1] + [SEP_ID]
        return full

    def _batch(self, pairs: list[tuple[str, str]]):
        import numpy as np

        enc = [self._encode(q, t) for q, t in pairs]
        width = max(len(x) for x in enc)
        ids = np.full((len(enc), width), PAD_ID, dtype=np.int64)
        mask = np.zeros((len(enc), width), dtype=np.int64)
        for i, row in enumerate(enc):
            ids[i, : len(row)] = row
            mask[i, : len(row)] = 1
        feed = {"input_ids": ids, "attention_mask": mask}
        return {k: v for k, v in feed.items() if k in self._inames}

    # -- scoring --------------------------------------------------------------

    def scores(self, query: str, texts: list[str]) -> list[float]:
        """sigmoid(logit) per text; higher = more relevant. Empty list in, empty out."""
        if not texts:
            return []
        self._load()
        import numpy as np

        out: list[float] = []
        # One batch: N is bounded by the caller (top-N candidates), and a single
        # ONNX run is faster than N small runs on one thread.
        logits = np.asarray(self._sess.run(None, self._batch([(query, t) for t in texts]))[0])
        logits = logits.reshape(-1)
        for lg in logits:
            out.append(1.0 / (1.0 + math.exp(-float(lg))))
        return out


def rerank(query: str, items: list[dict], top_n: int, mode: str,
           weight: float, model: CrossEncoder | None = None) -> tuple[list[dict], dict]:
    """Re-order stage-1 candidates. Returns (ordered, stats); never raises on a
    model failure — the caller falls back to the stage-1 order and logs."""
    stats = {"mode": mode, "n": min(top_n, len(items)), "scored": 0, "error": None}
    if mode == "none" or not items or top_n <= 0:
        return items, stats
    top = items[:top_n]
    rest = items[top_n:]
    texts = []
    for it in top:
        t = it.get("text") or ""
        if not t:
            # no chunk text (lex-only before hydration): score by title+path
            t = f"{it.get('title') or ''}\n{it.get('path') or ''}"
        texts.append(t)
    try:
        ce = model or CrossEncoder()
        cs = ce.scores(query, texts)
    except Exception as exc:  # model missing / ONNX error — soft degradation
        stats["error"] = f"{type(exc).__name__}: {exc}"
        _set_error(stats["error"])  # stays visible in /status until a success
        return items, stats
    stats["scored"] = len(cs)
    _clear_error()  # a successful run resets the remembered failure (TB-55)
    for it, s in zip(top, cs):
        it["rerank_score"] = round(s, 6)
    if mode == "ce":
        ordered = sorted(top, key=lambda x: -x["rerank_score"]) + rest
    else:  # blend: multiplicative boost of the RRF score by the CE probability
        for it in top:
            it["rrf"] = it["rrf"] * (1.0 + weight * it["rerank_score"])
        ordered = sorted(top, key=lambda x: -x["rrf"]) + rest
    return ordered, stats
