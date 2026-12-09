"""Reranker state (TB-55 item 13): availability, load memory, last error."""
import pytest

from rag.api.services import rerank


@pytest.fixture(autouse=True)
def clean_error():
    rerank._last_error = None
    yield
    rerank._last_error = None


class FakeCE:
    def scores(self, query, texts):
        return [0.9] * len(texts)


def _items():
    return [{"id": "1", "text": "hello", "rrf": 0.5, "title": "t", "path": "p"},
            {"id": "2", "text": "world", "rrf": 0.4, "title": "t2", "path": "p2"}]


def test_model_available_file_check(tmp_path, monkeypatch):
    monkeypatch.setattr(rerank, "DEFAULT_MODEL_DIR", str(tmp_path))
    assert rerank.model_available() is False
    (tmp_path / "tokenizer.json").write_text("{}")
    assert rerank.model_available() is False  # onnx still missing
    (tmp_path / "model.onnx").write_bytes(b"x")
    assert rerank.model_available() is True


def test_crossencoder_not_loaded_initially():
    ce = rerank.CrossEncoder(model_dir="/nonexistent-dir-xyz")
    assert ce.loaded() is False


def test_last_error_set_on_failure_and_cleared_on_success(tmp_path, monkeypatch):
    monkeypatch.setattr(rerank, "DEFAULT_MODEL_DIR", str(tmp_path))  # no files
    items = _items()
    ordered, stats = rerank.rerank("q", items, top_n=2, mode="ce",
                                   weight=1.0, model=None)
    # soft degradation: stage-1 order kept, error reported, memory set
    assert [i["id"] for i in ordered] == ["1", "2"]
    assert stats["error"]
    assert rerank.last_error() == stats["error"]
    # a successful run clears the memory
    ordered, stats = rerank.rerank("q", _items(), top_n=2, mode="ce",
                                   weight=1.0, model=FakeCE())
    assert stats["error"] is None
    assert rerank.last_error() is None
