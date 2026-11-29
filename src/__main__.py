"""Command-line interface for the RAG project."""

import json
import uuid
from pathlib import Path

import fire

from src.indexing.indexer import (
    index_corpus,
    search_dataset_file,
    search_index,
)
from src.models import MinimalSearchResults, StudentSearchResults
from src.evaluation import evaluate_files


def index(
    max_chunk_size: int = 2000,
    raw_directory: str = "data/raw",
    processed_directory: str = "data/processed",
) -> None:
    """Build the BM25 index from the raw source files."""
    try:
        chunk_count = index_corpus(
            Path(raw_directory), Path(processed_directory), max_chunk_size
        )
        print(f"Indexed {chunk_count} chunks in {processed_directory}")
    except (OSError, ValueError) as error:
        print(f"Indexing failed: {error}")


def search(
    query: str, k: int = 5, processed_directory: str = "data/processed"
) -> None:
    """Print the top-k source locations for one query as JSON."""
    try:
        results = search_index(query, k, Path(processed_directory))
        item = MinimalSearchResults(
            question_id=str(uuid.uuid4()),
            question=query,
            retrieved_sources=results,
        )
        output = StudentSearchResults(search_results=[item], k=k)
        print(json.dumps(output.model_dump(), indent=2))
    except (OSError, ValueError) as error:
        print(f"Search failed: {error}")


def search_dataset(
    dataset_path: str,
    k: int = 5,
    save_directory: str = "data/output/search_results",
    processed_directory: str = "data/processed",
) -> None:
    """Search a JSON dataset and save the results."""
    try:
        output_path = search_dataset_file(
            Path(dataset_path),
            Path(save_directory),
            Path(processed_directory),
            k,
        )
        print(f"Saved search results to {output_path}")
    except (OSError, ValueError) as error:
        print(f"Dataset search failed: {error}")


def evaluate(student_search_results_path: str, dataset_path: str) -> None:
    """Report recall@1, @3, @5, and @10 for saved search results."""
    try:
        recalls = evaluate_files(
            Path(student_search_results_path), Path(dataset_path)
        )
        print("Recall@k")
        for k, recall in recalls.items():
            print(f"Recall@{k}: {recall:.3f}")
    except (OSError, ValueError) as error:
        print(f"Evaluation failed: {error}")


def main() -> None:
    """Run the command selected by the user."""
    fire.Fire(
        {
            "index": index,
            "search": search,
            "search_dataset": search_dataset,
            "evaluate": evaluate,
        }
    )


if __name__ == "__main__":
    main()
