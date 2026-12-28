"""Build the index, save it, and load it back."""

import hashlib
import pickle
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray
from tqdm import tqdm

from src.chunking import STRATEGIES, chunk_file
from src.files import decode, read_source, write_atomic
from src.indexing.bm25 import BM25
from src.indexing.tokenizer import tokenize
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


@dataclass
class IndexReport:
    """What one indexing run did."""

    chunks: int
    files: int
    files_processed: int


def find_source_files(raw_directory: Path) -> list[Path]:
    """List the files we know how to chunk, in a stable order."""
    return sorted(
        path
        for path in raw_directory.rglob("*")
        if path.suffix.lower() in STRATEGIES and path.is_file()
    )


def searchable_text(source: MinimalSource, text: str) -> str:
    """Add the file path to a chunk: questions often name the module."""
    return f"{source.file_path}\n{text}"


def process_file(path: Path, data: bytes, max_chunk_size: int) -> IndexedFile:
    """Chunk one file and count the words of each chunk."""
    text = decode(data)
    sources = []
    word_counts = []
    for start, end in chunk_file(str(path), text, max_chunk_size):
        source = MinimalSource(
            file_path=str(path),
            first_character_index=start,
            last_character_index=end,
        )
        sources.append(source)
        words = tokenize(searchable_text(source, text[start:end]))
        word_counts.append(Counter(words))
    return IndexedFile(hashlib.sha256(data).hexdigest(), sources, word_counts)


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


def update_files(
    raw_directory: Path, known: dict[str, IndexedFile], max_chunk_size: int
) -> tuple[dict[str, IndexedFile], int]:
    """Process new and changed files, and reuse the others.

    Deleted files disappear by themselves: only files found now are kept.
    Returns the files, and how many had to be processed.
    """
    files = {}
    processed = 0
    for path in tqdm(find_source_files(raw_directory), desc="Indexing"):
        data = path.read_bytes()
        entry = known.get(str(path))
        if entry is None or entry.digest != hashlib.sha256(data).hexdigest():
            entry = process_file(path, data, max_chunk_size)
            processed += 1
        files[str(path)] = entry
    return files, processed


def add_vectors(files: dict[str, IndexedFile]) -> None:
    """Embed the chunks of every file that has no vectors yet."""
    missing = [entry for entry in files.values() if entry.vectors is None]
    texts = [
        searchable_text(source, read_source(source))
        for entry in missing
        for source in entry.sources
    ]
    if not texts:
        return
    # Imported here: a BM25-only run must not load PyTorch.
    from src.retrieval.embeddings import Embedder

    vectors = Embedder().embed(texts, show_progress=True)
    start = 0
    for entry in missing:
        end = start + len(entry.sources)
        entry.vectors = vectors[start:end].copy()
        start = end


def build_index(files: dict[str, IndexedFile], semantic: bool) -> Index:
    """Join the files into one index.

    BM25 is always recomputed: its averages depend on every file, so one
    changed file changes all the weights.
    """
    entries = list(files.values())
    sources = [source for entry in entries for source in entry.sources]
    if not sources:
        raise ValueError("no text to index in the raw directory")
    bm25 = BM25([counts for entry in entries for counts in entry.word_counts])
    vectors = None
    if semantic:
        vectors = np.concatenate(
            [e.vectors for e in entries if e.vectors is not None and e.sources]
        )
    return Index(sources, bm25, vectors)


def save_pickle(path: Path, value: Any) -> None:
    """Save a Python object in one step."""
    write_atomic(path, pickle.dumps(value, pickle.HIGHEST_PROTOCOL))


def index_corpus(
    raw_directory: Path,
    processed_directory: Path,
    max_chunk_size: int = 2000,
    semantic: bool = False,
    full: bool = False,
) -> IndexReport:
    """Build and save the index, processing only what changed.

    full=True ignores the work saved by the last run.
    """
    if not raw_directory.is_dir():
        raise FileNotFoundError(f"raw directory not found: {raw_directory}")

    known = {} if full else load_files(processed_directory, max_chunk_size)
    files, processed = update_files(raw_directory, known, max_chunk_size)
    if semantic:
        add_vectors(files)
    index = build_index(files, semantic)

    save_pickle(processed_directory / INDEX_FILE, index)
    save_pickle(
        processed_directory / FILES_FILE, ((FORMAT, max_chunk_size), files)
    )
    return IndexReport(len(index.sources), len(files), processed)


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
