"""Compare answers without retrieval, and with more or less context.

The score is the share of the words of the reference answer that the answer
contains. It is a rough guide: it sees missing facts, not wrong ones. The
answers are saved so that they can be read.
"""

import random
import statistics
import time
from pathlib import Path

from benchmarks.common import interval, load_questions, save
from src.generation.generator import Generator
from src.indexing.tokenizer import tokenize
from src.models import AnsweredQuestion
from src.retrieval.retriever import Retriever

PER_DATASET = 10
BUDGETS = (1000, 2000, 4000)
COMMON_WORDS = set(
    "a an and are as at be by for from in is it of on or that the this to "
    "with you can using use used vllm v llm".split()
)


def pick_questions() -> list[AnsweredQuestion]:
    """Pick the same random questions at every run."""
    chooser = random.Random(0)
    return [
        question
        for name in ("docs", "code")
        for question in chooser.sample(load_questions(name), PER_DATASET)
    ]


def word_recall(answer: str, reference: str) -> float:
    """Return the share of the reference's useful words in the answer."""
    expected = set(tokenize(reference)) - COMMON_WORDS
    return len(expected & set(tokenize(answer))) / max(len(expected), 1)


def main() -> None:
    """Answer the same questions in every setting."""
    questions = pick_questions()
    retriever = Retriever(Path("data/processed"))
    generator = Generator()
    results: dict[str, object] = {}
    texts: list[dict[str, str]] = [
        {"question": q.question, "reference": q.answer} for q in questions
    ]
    for budget in (0, *BUDGETS):
        setting = f"{budget} tokens" if budget else "no retrieval"
        generator.context_tokens = budget
        seconds = []
        scores = []
        for question, text in zip(questions, texts):
            sources = retriever.search_uncached(question.question, 10)
            start = time.perf_counter()
            if budget:
                answer = generator.answer(question.question, sources)
            else:
                answer = generator.write([{
                    "role": "user",
                    "content": "Answer in a few sentences this question about "
                               f"the vLLM codebase: {question.question}",
                }])
            seconds.append(time.perf_counter() - start)
            scores.append(word_recall(answer, question.answer))
            text[setting] = answer
        results[setting] = {
            "word_recall": round(statistics.mean(scores), 3),
            "interval": interval(scores),
            "median_seconds": round(statistics.median(seconds), 1),
            "slowest_seconds": round(max(seconds), 1),
        }
        print(setting, results[setting], flush=True)
    save("answers", {"settings": results, "answers": texts})


if __name__ == "__main__":
    main()
