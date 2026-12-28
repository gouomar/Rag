"""Compare the search modes, and look at the questions they miss.

Uses the semantic index built by benchmarks.speed.
"""

import os
from typing import get_args

from benchmarks.common import (
    WORKSPACE,
    interval,
    load_questions,
    save,
)
from src.evaluation.metrics import K_VALUES, question_recall
from src.models import AnsweredQuestion, MinimalSource
from src.retrieval.retriever import Mode, Retriever

DEPTH = 100  # how far to look for a missed source


def rank_of_file(
    question: AnsweredQuestion, found: list[MinimalSource]
) -> str:
    """Tell where the first expected source is."""
    for rank, source in enumerate(found, start=1):
        if question_recall(question, [source], 1) > 0:
            return "ranked 6 to 10" if rank <= 10 else "ranked 11 to 100"
    paths = {source.file_path for source in question.sources}
    if any(source.file_path in paths for source in found):
        return "right file, wrong chunk"
    return "file not in the first 100"


def main() -> None:
    """Search every public question in every mode."""
    retriever = Retriever(WORKSPACE.resolve() / "data/processed")
    results: dict[str, dict[str, object]] = {}
    for name in ("docs", "code"):
        questions = load_questions(name)
        at_5: dict[str, list[float]] = {}
        for mode in get_args(Mode):
            found = [
                retriever.search_uncached(q.question, DEPTH, mode)
                for q in questions
            ]
            scores = {
                k: [question_recall(q, f, k) for q, f in zip(questions, found)]
                for k in K_VALUES
            }
            at_5[mode] = scores[5]
            row: dict[str, object] = {
                f"@{k}": round(sum(v) / len(v), 3) for k, v in scores.items()
            }
            row["@5_interval"] = interval(scores[5])
            pairs = list(zip(at_5["bm25"], scores[5]))
            row["better_than_bm25"] = sum(new > old for old, new in pairs)
            row["worse_than_bm25"] = sum(new < old for old, new in pairs)
            causes: dict[str, int] = {}
            missed = []
            for question, sources, score in zip(questions, found, scores[5]):
                if score == 0:
                    cause = rank_of_file(question, sources)
                    causes[cause] = causes.get(cause, 0) + 1
                    missed.append(f"{cause}: {question.question}")
            row["missed_at_5"] = causes
            if mode == "bm25":
                row["missed_questions"] = missed
            results[f"{name} {mode}"] = row
        results[f"{name} bm25"]["missed_by_all_modes"] = sum(
            not any(values) for values in zip(*at_5.values())
        )
    save("modes", results)


if __name__ == "__main__":
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    main()
