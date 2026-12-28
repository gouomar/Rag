"""Search the saved index."""

from pathlib import Path
from typing import TYPE_CHECKING, Literal, get_args

import numpy as np
from numpy.typing import NDArray

from src.indexing.indexer import INDEX_FILE, Index, load_index
from src.indexing.tokenizer import tokenize
from src.models import MinimalSource
from src.retrieval.cache import QueryCache
from src.retrieval.fusion import fuse

if TYPE_CHECKING:
    from src.retrieval.embeddings import Embedder

Mode = Literal["bm25", "semantic", "hybrid"]
CANDIDATES = 100  # how many chunks each ranking gives to the hybrid mode


def best_first(scores: NDArray[np.float32], count: int) -> list[int]:
    """Return the positions of the best scores. Ties keep the index order."""
    return [int(i) for i in np.argsort(-scores, kind="stable")[:count]]


def check_arguments(k: int, mode: str) -> None:
    """Refuse values that come from a typing mistake."""
    if not isinstance(k, int) or isinstance(k, bool) or k < 0:
        raise ValueError(f"k must be a whole number, 0 or more, not {k!r}")
    if mode not in get_args(Mode):
        raise ValueError(f"mode must be one of {', '.join(get_args(Mode))}")


class Retriever:
    """Finds the best chunks, loading each part only when it is needed."""

    def __init__(self, processed_directory: Path) -> None:
        """Remember where the index is. Nothing is loaded yet."""
        self.directory = processed_directory
        self.cache = QueryCache(processed_directory)
        self._index: Index | None = None
        self._version = ""
        self._embedder: "Embedder | None" = None

    def version(self) -> str:
        """Identify the index on disk, without reading it.

        Every indexing run replaces the file, so its time changes.
        """
        try:
            status = (self.directory / INDEX_FILE).stat()
        except FileNotFoundError:
            raise FileNotFoundError(
                f"no index in {self.directory}, run index first"
            ) from None
        return f"{status.st_mtime_ns}-{status.st_ino}-{status.st_size}"

    def search(
        self, query: str, k: int, mode: Mode = "bm25"
    ) -> list[MinimalSource]:
        """Return the k best sources, using the saved results if possible."""
        check_arguments(k, mode)
        version = self.version()
        saved = self.cache.get(version, query, k, mode)
        if saved is not None:
            return saved
        sources = self.search_uncached(query, k, mode)
        self.cache.put(version, query, k, mode, sources)
        return sources

    def search_uncached(
        self, query: str, k: int, mode: Mode = "bm25"
    ) -> list[MinimalSource]:
        """Return the k best sources, best first."""
        check_arguments(k, mode)
        index = self._load()
        if not query.strip() or k == 0:
            return []
        if mode == "bm25":
            ranking = self._rank_words(index, query, k)
        elif mode == "semantic":
            ranking = self._rank_meaning(index, query, k)
        else:
            count = max(k, CANDIDATES)
            ranking = fuse([
                self._rank_words(index, query, count),
                self._rank_meaning(index, query, count),
            ])
        return [index.sources[i] for i in ranking[:k]]

    def _load(self) -> Index:
        """Load the index once, and again only if the file was replaced."""
        version = self.version()
        if self._index is None or version != self._version:
            self._index = load_index(self.directory)
            self._version = version
        return self._index

    def _rank_words(self, index: Index, query: str, count: int) -> list[int]:
        """Rank with BM25, leaving out chunks that share no word."""
        scores = index.bm25.scores(tokenize(query))
        return [i for i in best_first(scores, count) if scores[i] > 0]

    def _rank_meaning(self, index: Index, query: str, count: int) -> list[int]:
        """Rank by similarity between the question and chunk vectors."""
        if index.vectors is None:
            raise ValueError("the index has no vectors, run index --semantic")
        if self._embedder is None:
            from src.retrieval.embeddings import Embedder

            self._embedder = Embedder()
        return best_first(
            index.vectors @ self._embedder.embed([query])[0], count
        )
