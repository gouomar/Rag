"""BM25: score every chunk against a question."""

import math
from collections import Counter, defaultdict

import numpy as np
from numpy.typing import NDArray

# Standard values, not tuned on the public questions.
K1 = 1.5  # how fast repeating a word stops counting
B = 0.75  # how much long chunks are penalised


class BM25:
    """An inverted index: word -> the chunks that contain it, with a weight.

    weight = idf * count * (K1 + 1) / (count + penalty)
    penalty = K1 * (1 - B + B * length / average length)
    idf = log(1 + (chunks - containing + 0.5) / (containing + 0.5))

    Nothing in a weight depends on the question, so all of them are computed
    when indexing. A search only adds up the weights of the question's words.
    """

    def __init__(self, word_counts: list[Counter[str]]) -> None:
        """Compute the weights. word_counts[5] holds the words of chunk 5."""
        self.size = len(word_counts)
        lengths = [counts.total() for counts in word_counts]
        average = sum(lengths) / max(self.size, 1) or 1.0
        penalties = [K1 * (1 - B + B * size / average) for size in lengths]

        postings: dict[str, list[tuple[int, int]]] = defaultdict(list)
        for chunk, counts in enumerate(word_counts):
            for word, count in counts.items():
                postings[word].append((chunk, count))

        # All the words share two long arrays; ranges tells where each word is.
        # Two arrays load from disk much faster than one small list per word.
        chunks: list[int] = []
        weights: list[float] = []
        self.ranges: dict[str, tuple[int, int]] = {}
        for word, entries in postings.items():
            containing = len(entries)
            idf = math.log(
                1 + (self.size - containing + 0.5) / (containing + 0.5)
            )
            start = len(chunks)
            for chunk, count in entries:
                chunks.append(chunk)
                weights.append(
                    idf * count * (K1 + 1) / (count + penalties[chunk])
                )
            self.ranges[word] = (start, len(chunks))
        self.chunks = np.array(chunks, dtype=np.int32)
        self.weights = np.array(weights, dtype=np.float32)

    def scores(self, words: list[str]) -> NDArray[np.float32]:
        """Return one score per chunk. 0 means that no word matches."""
        scores = np.zeros(self.size, dtype=np.float32)
        for word in words:
            start, end = self.ranges.get(word, (0, 0))
            # A chunk appears once per word, so += never misses one.
            scores[self.chunks[start:end]] += self.weights[start:end]
        return scores
