"""Search in the three modes, and the query cache."""

from pathlib import Path

import numpy as np
import pytest
from numpy.typing import NDArray

from src.indexing.indexer import index_corpus
from src.retrieval import embeddings
from src.retrieval.retriever import Retriever


class FakeEmbedder:
    """Two dimensions: about memory, or not."""

    def embed(
        self, texts: list[str], show_progress: bool = False
    ) -> NDArray[np.float32]:
        about = ["memory" in t.lower() or "RAM" in t for t in texts]
        return np.array([[a, not a] for a in about], dtype=np.float32)


@pytest.fixture
def retriever(
    raw: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> Retriever:
    monkeypatch.setattr(embeddings, "Embedder", FakeEmbedder)
    index_corpus(raw, tmp_path / "out", semantic=True)
    return Retriever(tmp_path / "out")


def names(retriever: Retriever, query: str, mode: str) -> list[str]:
    sources = retriever.search(query, 5, mode)  # type: ignore[arg-type]
    return [Path(source.file_path).name for source in sources]


def test_bm25_finds_a_split_name(retriever: Retriever) -> None:
    assert names(retriever, "block pool", "bm25") == ["pool.py"]


def test_semantic_finds_a_meaning_without_shared_words(
    retriever: Retriever,
) -> None:
    assert names(retriever, "RAM", "bm25") == []
    assert names(retriever, "RAM", "semantic")[0] == "gpu.md"
    assert names(retriever, "RAM", "hybrid")[0] == "gpu.md"


@pytest.mark.parametrize("query, k", [("", 5), ("  ", 5), ("pool", 0)])
def test_nothing_to_search(retriever: Retriever, query: str, k: int) -> None:
    assert retriever.search(query, k) == []


@pytest.mark.parametrize("k", [-1, 1.5, "five", True, None])
def test_wrong_k_is_refused(retriever: Retriever, k: object) -> None:
    with pytest.raises(ValueError, match="k must be"):
        retriever.search("pool", k)  # type: ignore[arg-type]


def test_semantic_needs_vectors(raw: Path, tmp_path: Path) -> None:
    index_corpus(raw, tmp_path / "plain")
    with pytest.raises(ValueError, match="no vectors"):
        Retriever(tmp_path / "plain").search("pool", 5, "semantic")


def test_repeated_query_does_not_load_the_index(
    retriever: Retriever, monkeypatch: pytest.MonkeyPatch
) -> None:
    first = retriever.search("block pool", 5)
    again = Retriever(retriever.directory)
    monkeypatch.setattr(again, "_load", lambda: pytest.fail("loaded"))
    assert again.search("block pool", 5) == first


def test_new_index_replaces_cached_results(
    retriever: Retriever, raw: Path
) -> None:
    assert names(retriever, "block pool", "bm25") == ["pool.py"]
    (raw / "pool.py").unlink()
    index_corpus(raw, retriever.directory)
    assert names(retriever, "block pool", "bm25") == []


def test_damaged_cache_does_not_stop_a_search(retriever: Retriever) -> None:
    retriever.cache.path.write_bytes(b"not a database" * 100)
    assert names(retriever, "block pool", "bm25") == ["pool.py"]
