"""What is saved in data/processed, and how to save and load it."""

import pickle
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from src.files import write_atomic
from src.indexing.bm25 import BM25
from src.models import MinimalSource

INDEX_FILE = "index.pkl"  # what a search needs
FILES_FILE = "files.pkl"  # what the next indexing can reuse
# Change this number when chunking or tokenizing changes, so that work saved
# by the old code is not reused.
FORMAT = 1


@dataclass
class IndexedFile:
    """Everything computed from one file, and from no other file."""

    digest: str
    sources: list[MinimalSource]
    word_counts: list[Counter[str]]
    vectors: NDArray[np.float32] | None = None


@dataclass
class Index:
    """What a search needs. Entry 5 is the same chunk in every part."""

    sources: list[MinimalSource]
    bm25: BM25
    vectors: NDArray[np.float32] | None


def save_index(processed_directory: Path, index: Index) -> None:
    """Save what a search needs."""
    data = pickle.dumps(index, pickle.HIGHEST_PROTOCOL)
    write_atomic(processed_directory / INDEX_FILE, data)


def load_index(processed_directory: Path) -> Index:
    """Load the saved index.

    A pickle can run code when it is loaded: only load your own.
    """
    data = (processed_directory / INDEX_FILE).read_bytes()
    try:
        index = pickle.loads(data)
    except Exception as error:  # a damaged pickle can raise anything
        raise ValueError("the index is damaged, run index again") from error
    if not isinstance(index, Index):
        raise ValueError("the index is not valid, run index again")
    return index


def save_files(
    processed_directory: Path,
    max_chunk_size: int,
    files: dict[str, IndexedFile],
) -> None:
    """Save the work that the next indexing can reuse."""
    saved = ((FORMAT, max_chunk_size), files)
    data = pickle.dumps(saved, pickle.HIGHEST_PROTOCOL)
    write_atomic(processed_directory / FILES_FILE, data)


def load_files(
    processed_directory: Path, max_chunk_size: int
) -> dict[str, IndexedFile]:
    """Load the work of the last run, or {} if it cannot be reused."""
    try:
        data = (processed_directory / FILES_FILE).read_bytes()
        settings, files = pickle.loads(data)
    except Exception:  # missing or damaged: only costs a full rebuild
        return {}
    if settings != (FORMAT, max_chunk_size):
        return {}
    return dict(files)
