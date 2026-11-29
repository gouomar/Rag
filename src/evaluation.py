"""Measure retrieval recall against answered questions."""

from pathlib import Path
from typing import Dict, List

from src.models import AnsweredQuestion, MinimalSource, RagDataset
from src.models import StudentSearchResults

_IOU_THRESHOLD = 0.05
_K_VALUES = (1, 3, 5, 10)


def sources_match(retrieved: MinimalSource, expected: MinimalSource) -> bool:
    """Check that paths match and spans overlap by at least 5 percent."""
    if retrieved.file_path != expected.file_path:
        return False

    overlap = max(
        0,
        min(retrieved.last_character_index, expected.last_character_index)
        - max(retrieved.first_character_index, expected.first_character_index),
    )
    union = max(
        retrieved.last_character_index, expected.last_character_index
    ) - min(retrieved.first_character_index, expected.first_character_index)
    return union > 0 and overlap / union >= _IOU_THRESHOLD


def recall_at_k(
    results: StudentSearchResults, dataset: RagDataset, k: int
) -> float:
    """Average the share of expected sources found in each question's top-k."""
    retrieved_by_id = {
        result.question_id: result for result in results.search_results
    }
    recalls: List[float] = []

    for question in dataset.rag_questions:
        if not isinstance(question, AnsweredQuestion) or not question.sources:
            continue

        result = retrieved_by_id.get(question.question_id)
        retrieved = result.retrieved_sources[:k] if result else []
        found = sum(
            any(sources_match(source, expected) for source in retrieved)
            for expected in question.sources
        )
        recalls.append(found / len(question.sources))

    return sum(recalls) / len(recalls) if recalls else 0.0


def evaluate_files(
    student_results_path: Path, dataset_path: Path
) -> Dict[int, float]:
    """Check retrieval against the supplied correct sources.

     Validate both JSON files and calculate recall at 1, 3, 5, and 10.
    """
    results = StudentSearchResults.model_validate_json(
        student_results_path.read_text(encoding="utf-8")
    )
    dataset = RagDataset.model_validate_json(
        dataset_path.read_text(encoding="utf-8")
    )
    return {k: recall_at_k(results, dataset, k) for k in _K_VALUES}
