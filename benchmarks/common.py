"""Shared by the benchmarks: questions, scores and result files."""

import json
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from src.models import AnsweredQuestion, RagDataset

QUESTIONS = Path("data/datasets/AnsweredQuestions")
RESULTS = Path("benchmarks/results")
# A copy of the corpus that the benchmarks may change, and its index.
WORKSPACE = Path("data/output/benchmark")


def load_questions(name: str) -> list[AnsweredQuestion]:
    """Load the public questions: "docs" or "code"."""
    data = (QUESTIONS / f"dataset_{name}_public.json").read_bytes()
    questions = RagDataset.model_validate_json(data).rag_questions
    return [q for q in questions if isinstance(q, AnsweredQuestion)]


def interval(values: list[float]) -> tuple[float, float]:
    """Return the 95 % interval of a mean, by resampling the questions."""
    random = np.random.default_rng(0)
    sample: NDArray[np.float64] = random.choice(
        np.array(values), size=(10_000, len(values))
    )
    low, high = np.percentile(sample.mean(axis=1), [2.5, 97.5])
    return round(float(low), 3), round(float(high), 3)


def save(name: str, results: Any) -> None:
    """Write the results, so that the document can be checked."""
    RESULTS.mkdir(parents=True, exist_ok=True)
    text = json.dumps(results, indent=2)
    (RESULTS / f"{name}.json").write_text(text + "\n", encoding="utf-8")
    print(text)
