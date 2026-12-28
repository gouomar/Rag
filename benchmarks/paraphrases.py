"""Search modes on questions written without the words of the code.

The public questions quote exact names, which helps word search. Here 30 of
them, picked at random, were rewritten in everyday words. The expected sources
do not change. They were written by an AI, before any score was seen.

Uses the semantic index built by benchmarks.speed.
"""

import json
from pathlib import Path
from typing import get_args

from benchmarks.common import (
    WORKSPACE,
    interval,
    load_questions,
    save,
)
from src.evaluation.metrics import K_VALUES, question_recall
from src.retrieval.retriever import Mode, Retriever


def main() -> None:
    """Compare each question with its rewritten version, in every mode."""
    path = Path("benchmarks/paraphrases.json")
    rewritten = json.loads(path.read_text(encoding="utf-8"))
    questions = [
        question
        for name in ("docs", "code")
        for question in load_questions(name)
        if question.question_id[:8] in rewritten
    ]
    retriever = Retriever(WORKSPACE.resolve() / "data/processed")
    results: dict[str, object] = {"questions": len(questions)}
    for mode in get_args(Mode):
        for version in ("original", "rewritten"):
            found = [
                retriever.search_uncached(
                    rewritten[q.question_id[:8]]
                    if version == "rewritten" else q.question,
                    max(K_VALUES),
                    mode,
                )
                for q in questions
            ]
            row: dict[str, object] = {}
            for k in K_VALUES:
                values = [
                    question_recall(q, f, k)
                    for q, f in zip(questions, found)
                ]
                row[f"@{k}"] = round(sum(values) / len(values), 3)
                if k == 5:
                    row["@5_interval"] = interval(values)
            results[f"{mode}, {version}"] = row
    save("paraphrases", results)


if __name__ == "__main__":
    main()
