"""Find files that the indexer can read and chunk."""

import json
import pickle
from pathlib import Path
from typing import Iterator, List, Optional, Tuple

from rank_bm25 import BM25Okapi
from tqdm import tqdm

from src.chunking import chunk_file
from src.indexing.bm25 import build_bm25, search_bm25
from src.models import (
    MinimalSearchResults,
    MinimalSource,
    RagDataset,
    StudentSearchResults,
)

_SUPPORTED_EXTENSIONS = (".py", ".md", ".rst", ".txt")
_MAX_FILE_SIZE = 5 * 1024 * 1024


def _markdown_heading_contexts(
    text: str, spans: List[Tuple[int, int]]
) -> List[str]:
    """Find the most recent Markdown heading for each chunk."""
    contexts: List[str] = []
    heading = ""
    line_start = 0

    for start, _ in spans:
        while line_start <= start and line_start < len(text):
            line_end = text.find("\n", line_start)
            if line_end == -1:
                line_end = len(text)
            line = text[line_start:line_end].lstrip()
            if line.startswith("#"):
                title = line.lstrip("# ").rstrip("# ").strip()
                if title:
                    heading = title
            line_start = line_end + 1
        contexts.append(heading)

    return contexts


def find_source_files(raw_directory: Path) -> Iterator[Path]:
    """Find supported files no larger than 5 MB under the raw directory.

    The indexer skips other files so a large or irrelevant file cannot stop
    indexing. Returned paths stay relative when raw_directory is relative.
    """
    for path in raw_directory.rglob("*"):
        if (
            not path.is_file()
            or path.suffix.lower() not in _SUPPORTED_EXTENSIONS
        ):
            continue
        try:
            if path.stat().st_size <= _MAX_FILE_SIZE:
                yield path
        except OSError:
            continue


def read_chunks(
    raw_directory: Path, max_chunk_size: int
) -> Iterator[Tuple[MinimalSource, str]]:
    """Read supported files and yield each chunk with its location.

    Chunk text is yielded for building BM25, then can be discarded. File paths
    stay relative when raw_directory is relative, matching the corpus layout.
    """
    source_files = list(find_source_files(raw_directory))
    for path in tqdm(source_files, desc="Indexing files"):
        try:
            text = path.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue

        spans = chunk_file(str(path), text, max_chunk_size)
        heading_contexts = (
            _markdown_heading_contexts(text, spans)
            if path.suffix.lower() == ".md"
            else [""] * len(spans)
        )
        for (start, end), heading_context in zip(spans, heading_contexts):
            source = MinimalSource(
                file_path=str(path),
                first_character_index=start,
                last_character_index=end,
            )
            chunk_text = text[start:end]
            if heading_context:
                chunk_text = f"{heading_context}\n{chunk_text}"
            yield source, chunk_text


def save_index(
    sources: List[MinimalSource],
    bm25: Optional[BM25Okapi],
    processed_directory: Path,
) -> None:
    """Save source locations and BM25 data in matching order."""
    processed_directory.mkdir(parents=True, exist_ok=True)

    with (processed_directory / "index.json").open(
        "w", encoding="utf-8"
    ) as file:
        json.dump([source.model_dump() for source in sources], file, indent=2)

    with (processed_directory / "bm25.pkl").open("wb") as file:
        pickle.dump(bm25, file)


def load_index(
    processed_directory: Path,
) -> Tuple[List[MinimalSource], Optional[BM25Okapi]]:
    """Load the source locations and matching BM25 data."""
    with (processed_directory / "index.json").open(encoding="utf-8") as file:
        sources = [
            MinimalSource.model_validate(item) for item in json.load(file)
        ]

    with (processed_directory / "bm25.pkl").open("rb") as file:
        bm25 = pickle.load(file)

    if bm25 is not None and len(sources) != bm25.corpus_size:
        raise ValueError("Index files do not match; rebuild the index")
    return sources, bm25


def index_corpus(
    raw_directory: Path,
    processed_directory: Path,
    max_chunk_size: int = 2000,
) -> int:
    """Build and save the BM25 index; return the number of indexed chunks."""
    if max_chunk_size <= 0:
        raise ValueError("max_chunk_size must be positive")
    if not raw_directory.is_dir():
        raise FileNotFoundError(f"Raw directory not found: {raw_directory}")

    sources, bm25 = build_bm25(read_chunks(raw_directory, max_chunk_size))
    save_index(sources, bm25, processed_directory)
    return len(sources)


def search_index(
    query: str, k: int, processed_directory: Path
) -> List[MinimalSource]:
    """Load the saved index and search one query."""
    if not query.strip() or k <= 0:
        return []
    sources, bm25 = load_index(processed_directory)
    return search_bm25(query, sources, bm25, k)


def search_dataset_file(
    dataset_path: Path,
    save_directory: Path,
    processed_directory: Path,
    k: int = 5,
) -> Path:
    """ The CLI needs one search output for a whole question dataset.
    Load the index once, search each question, and save the results JSON.
    """
    dataset = RagDataset.model_validate_json(
        dataset_path.read_text(encoding="utf-8")
    )
    sources, bm25 = load_index(processed_directory)
    results: List[MinimalSearchResults] = []

    for question in tqdm(dataset.rag_questions, desc="Searching questions"):
        retrieved = search_bm25(question.question, sources, bm25, k)
        results.append(
            MinimalSearchResults(
                question_id=question.question_id,
                question=question.question,
                retrieved_sources=retrieved,
            )
        )

    output = StudentSearchResults(search_results=results, k=k)
    save_directory.mkdir(parents=True, exist_ok=True)
    output_path = save_directory / dataset_path.name
    output_path.write_text(output.model_dump_json(indent=2), encoding="utf-8")
    return output_path
