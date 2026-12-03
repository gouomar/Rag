"""Measure retrieval recall against answered questions."""

from pathlib import Path
from typing import Dict

from src.models import (
    AnsweredQuestion,
    MinimalSource,
    RagDataset,
    StudentSearchResults,
)

_IOU_THRESHOLD = 0.05
_K_VALUES = (1, 3, 5, 10)


def sources_match(retrieved: MinimalSource, expected: MinimalSource) -> bool:
    """Why: A hit must point to the expected source location.

    How: Require the same path and at least 5 percent span IoU.
    """
    if retrieved.file_path != expected.file_path:
        return False

    overlap_start = max(
        retrieved.first_character_index, expected.first_character_index
    )
    overlap_end = min(
        retrieved.last_character_index, expected.last_character_index
    )
    overlap = max(0, overlap_end - overlap_start)

    union_start = min(
        retrieved.first_character_index, expected.first_character_index
    )
    union_end = max(
        retrieved.last_character_index, expected.last_character_index
    )
    union = union_end - union_start
    return union > 0 and overlap / union >= _IOU_THRESHOLD


def recall_at_k(
    results: StudentSearchResults, dataset: RagDataset, k: int
) -> float:
    """Measure how many expected sources retrieval finds.

    Score each answered question's top-k results and average its recall.
    """
    results_by_id = {
        result.question_id: result for result in results.search_results
    }
    recalls: list[float] = []

    for question in dataset.rag_questions:
        if not isinstance(question, AnsweredQuestion) or not question.sources:
            continue

        result = results_by_id.get(question.question_id)
        top_sources = result.retrieved_sources[:k] if result else []
        found = 0
        for expected in question.sources:
            for retrieved in top_sources:
                if sources_match(retrieved, expected):
                    found += 1
                    break
        recalls.append(found / len(question.sources))

    return sum(recalls) / len(recalls) if recalls else 0.0


def evaluate_files(
    student_results_path: Path, dataset_path: Path
) -> Dict[int, float]:
    """Why: Check retrieval against the supplied correct sources.

    How: Validate both JSON files and calculate recall at 1, 3, 5, and 10.
    """
    results = StudentSearchResults.model_validate_json(
        student_results_path.read_text(encoding="utf-8")
    )
    dataset = RagDataset.model_validate_json(
        dataset_path.read_text(encoding="utf-8")
    )
    return {k: recall_at_k(results, dataset, k) for k in _K_VALUES}
