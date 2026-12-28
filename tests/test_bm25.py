"""BM25 against scores computed by hand."""

import math
from collections import Counter

import pytest

from src.indexing.bm25 import BM25


def test_score_matches_the_formula() -> None:
    bm25 = BM25([Counter(["pool", "pool", "a"]), Counter(["a"])])
    # "pool": in 1 chunk of 2, twice. Length 3, average length 2.
    idf = math.log(1 + (2 - 1 + 0.5) / (1 + 0.5))
    penalty = 1.5 * (1 - 0.75 + 0.75 * 3 / 2)
    expected = idf * 2 * 2.5 / (2 + penalty)
    assert bm25.scores(["pool"]) == pytest.approx([expected, 0])


def test_rare_word_counts_more_than_common_word() -> None:
    bm25 = BM25([Counter(["rare", "a"]), Counter(["a", "b"])])
    assert bm25.scores(["rare"])[0] > bm25.scores(["a"])[0]


def test_unknown_word_scores_zero() -> None:
    assert BM25([Counter(["a"])]).scores(["zzz"]).tolist() == [0]
