"""Command line: uv run python -m src <command>."""

import sys
from pathlib import Path

import fire
from fire.decorators import SetParseFns

from src.evaluation.metrics import evaluate_files
from src.indexing.indexer import index_corpus
from src.models import StudentSearchResults, StudentSearchResultsAndAnswer
from src.pipeline import Pipeline
from src.retrieval.retriever import Mode

PROCESSED = "data/processed"


def index(
    max_chunk_size: int = 2000,
    semantic: bool = False,
    full: bool = False,
    raw_directory: str = "data/raw",
    processed_directory: str = PROCESSED,
) -> None:
    """Index the corpus, processing only the files that changed.

    --semantic also builds the vectors. --full rebuilds everything.
    """
    report = index_corpus(
        Path(raw_directory),
        Path(processed_directory),
        max_chunk_size,
        semantic,
        full,
    )
    print(
        f"{report.chunks} chunks from {report.files} files "
        f"({report.files_processed} new or changed)"
    )
    print(f"Ingestion complete! Indices saved under {processed_directory}/")


def search(
    query: str,
    k: int = 5,
    mode: Mode = "bm25",
    processed_directory: str = PROCESSED,
) -> None:
    """Print the k best sources of one question, as JSON."""
    result = Pipeline(Path(processed_directory)).search(query, k, mode)
    output = StudentSearchResults(search_results=[result], k=k)
    print(output.model_dump_json(indent=2))


def search_dataset(
    dataset_path: str,
    save_directory: str,
    k: int = 10,
    mode: Mode = "bm25",
    processed_directory: str = PROCESSED,
) -> None:
    """Search every question of a dataset and save the results."""
    path = Pipeline(Path(processed_directory)).search_dataset(
        Path(dataset_path), Path(save_directory), k, mode
    )
    print(f"Saved student_search_results to {path}")


def answer(
    query: str,
    k: int = 5,
    mode: Mode = "bm25",
    processed_directory: str = PROCESSED,
) -> None:
    """Print the answer to one question and its sources, as JSON."""
    pipeline = Pipeline(Path(processed_directory))
    result = pipeline.answer(pipeline.search(query, k, mode))
    output = StudentSearchResultsAndAnswer(search_results=[result], k=k)
    print(output.model_dump_json(indent=2))


def answer_dataset(
    student_search_results_path: str, save_directory: str
) -> None:
    """Answer every question of a search results file."""
    path = Pipeline(Path(PROCESSED)).answer_dataset(
        Path(student_search_results_path), Path(save_directory)
    )
    print(f"Saved student_search_results_and_answer to {path}")


def evaluate(student_search_results_path: str, dataset_path: str) -> None:
    """Print recall@1, @3, @5 and @10 of saved search results."""
    recalls = evaluate_files(
        Path(student_search_results_path), Path(dataset_path)
    )
    for k, recall in recalls.items():
        print(f"Recall@{k}: {recall:.3f}")


def serve(
    port: int = 8000,
    host: str = "127.0.0.1",
    processed_directory: str = PROCESSED,
) -> None:
    """Start the HTTP API, reachable from this machine only by default."""
    import uvicorn

    from src.api import create_app

    uvicorn.run(create_app(Path(processed_directory)), host=host, port=port)


# Fire reads 123 or [a] as Python values. A question must stay text.
as_text = SetParseFns(query=str)

COMMANDS = {
    "index": index,
    "search": as_text(search),
    "search_dataset": search_dataset,
    "answer": as_text(answer),
    "answer_dataset": answer_dataset,
    "evaluate": evaluate,
    "serve": serve,
}


def main() -> None:
    """Run a command. Every error ends here, as one message and no traceback.

    The stages raise errors, and only this function decides how to show them.
    """
    try:
        fire.Fire(COMMANDS)
    except KeyboardInterrupt:
        sys.exit("Interrupted")
    except Exception as error:
        sys.exit(f"Error: {error}")


if __name__ == "__main__":
    main()
