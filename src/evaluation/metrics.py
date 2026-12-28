"""Measure retrieval with recall@k, as the subject defines it."""

from pathlib import Path

from src.models import (
    AnsweredQuestion,
    MinimalSource,
    RagDataset,
    StudentSearchResults,
)

IOU_THRESHOLD = 0.05
K_VALUES = (1, 3, 5, 10)


def sources_match(found: MinimalSource, expected: MinimalSource) -> bool:
    """Tell whether both are in the same file and overlap by 5 % or more.

    The overlap is what they share, divided by what they cover together.
    """
    if found.file_path != expected.file_path:
        return False
    starts = (found.first_character_index, expected.first_character_index)
    ends = (found.last_character_index, expected.last_character_index)
    shared = max(0, min(ends) - max(starts))
    covered = max(ends) - min(starts)
    return covered > 0 and shared / covered >= IOU_THRESHOLD


def question_recall(
    question: AnsweredQuestion, found: list[MinimalSource], k: int
) -> float:
    """Return the share of the expected sources in the first k found."""
    hits = [
        any(sources_match(source, expected) for source in found[:k])
        for expected in question.sources
    ]
    return sum(hits) / len(hits)


def recall_at_k(
    results: StudentSearchResults, dataset: RagDataset, k: int
) -> float:
    """Average the recall of every question that has expected sources.

    A question missing from the results counts as 0.
    """
    found = {
        result.question_id: result.retrieved_sources
        for result in results.search_results
    }
    recalls = [
        question_recall(question, found.get(question.question_id, []), k)
        for question in dataset.rag_questions
        if isinstance(question, AnsweredQuestion) and question.sources
    ]
    return sum(recalls) / len(recalls) if recalls else 0.0


def evaluate_files(results_path: Path, dataset_path: Path) -> dict[int, float]:
    """Compare a search results file with the answered questions."""
    results = StudentSearchResults.model_validate_json(
        results_path.read_bytes()
    )
    dataset = RagDataset.model_validate_json(dataset_path.read_bytes())
    return {k: recall_at_k(results, dataset, k) for k in K_VALUES}
