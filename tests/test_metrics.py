"""Recall@k, with the rules of the subject."""

import pytest

from src.evaluation.metrics import recall_at_k, sources_match
from src.models import (
    AnsweredQuestion,
    MinimalSearchResults,
    MinimalSource,
    RagDataset,
    StudentSearchResults,
)


def span(path: str, start: int, end: int) -> MinimalSource:
    return MinimalSource(
        file_path=path, first_character_index=start, last_character_index=end
    )


@pytest.mark.parametrize("found, expected", [
    (span("a.md", 0, 100), True),
    (span("a.md", 95, 195), False),  # overlap 5 of 195: under 5 %
    (span("a.md", 90, 190), True),  # overlap 10 of 190: over 5 %
    (span("a.md", 100, 200), False),
    (span("b.md", 0, 100), False),
])
def test_match(found: MinimalSource, expected: bool) -> None:
    assert sources_match(found, span("a.md", 0, 100)) is expected


def test_recall_is_the_share_of_sources_found() -> None:
    a, b = span("a.md", 0, 100), span("b.md", 0, 100)
    dataset = RagDataset(rag_questions=[AnsweredQuestion(
        question_id="1", question="?", sources=[a, b], answer=""
    )])
    results = StudentSearchResults(k=2, search_results=[MinimalSearchResults(
        question_id="1", question="?", retrieved_sources=[a, b]
    )])
    assert recall_at_k(results, dataset, 0) == 0
    assert recall_at_k(results, dataset, 1) == 0.5
    assert recall_at_k(results, dataset, 2) == 1
