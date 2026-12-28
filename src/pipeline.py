"""Join retrieval and generation. Used by the CLI and by the HTTP API."""

import uuid
from pathlib import Path
from typing import TYPE_CHECKING

from tqdm import tqdm

from src.files import write_atomic
from src.models import (
    MinimalAnswer,
    MinimalSearchResults,
    RagDataset,
    StudentSearchResults,
    StudentSearchResultsAndAnswer,
)
from src.retrieval.retriever import Mode, Retriever

if TYPE_CHECKING:
    from src.generation.generator import Generator


class Pipeline:
    """The whole RAG system. The language model loads on first use."""

    def __init__(self, processed_directory: Path) -> None:
        """Prepare the search over one saved index."""
        self.retriever = Retriever(processed_directory)
        self._generator: "Generator | None" = None

    def search(
        self, query: str, k: int, mode: Mode = "bm25"
    ) -> MinimalSearchResults:
        """Find the sources of one question."""
        return MinimalSearchResults(
            question_id=str(uuid.uuid4()),
            question=query,
            retrieved_sources=self.retriever.search(query, k, mode),
        )

    def answer(self, result: MinimalSearchResults) -> MinimalAnswer:
        """Answer one question from the sources already found."""
        # Imported here: a search must not wait for PyTorch.
        from src.generation.generator import NO_SOURCES, Generator

        text = NO_SOURCES
        if result.retrieved_sources:
            if self._generator is None:
                self._generator = Generator()
            text = self._generator.answer(
                result.question, result.retrieved_sources
            )
        return MinimalAnswer(**result.model_dump(), answer=text)

    def search_dataset(
        self, dataset_path: Path, save_directory: Path, k: int, mode: Mode
    ) -> Path:
        """Search every question of a file and save the results."""
        dataset = RagDataset.model_validate_json(dataset_path.read_bytes())
        results = [
            MinimalSearchResults(
                question_id=question.question_id,
                question=question.question,
                retrieved_sources=self.retriever.search_uncached(
                    question.question, k, mode
                ),
            )
            for question in tqdm(dataset.rag_questions, desc="Searching")
        ]
        output = StudentSearchResults(search_results=results, k=k)
        path = save_directory / dataset_path.name
        write_atomic(path, output.model_dump_json(indent=2).encode())
        return path

    def answer_dataset(self, results_path: Path, save_directory: Path) -> Path:
        """Answer every question of a search results file."""
        results = StudentSearchResults.model_validate_json(
            results_path.read_bytes()
        )
        answers = [
            self.answer(result)
            for result in tqdm(results.search_results, desc="Answering")
        ]
        output = StudentSearchResultsAndAnswer(
            search_results=answers, k=results.k
        )
        path = save_directory / results_path.name
        write_atomic(path, output.model_dump_json(indent=2).encode())
        return path
