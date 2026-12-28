"""Hybrid retrieval: join two rankings into one."""

from collections import defaultdict

# Usual value from the original paper (Cormack et al., 2009), not tuned.
RANK_CONSTANT = 60


def fuse(rankings: list[list[int]]) -> list[int]:
    """Join rankings with Reciprocal Rank Fusion, best first.

    Why: BM25 scores and cosine similarities have different scales, so they
    cannot be added. Ranks can: each ranking gives 1 / (60 + rank).

    >>> fuse([[1, 2, 3], [3, 1]])
    [1, 3, 2]
    >>> fuse([[], [7]])
    [7]
    """
    scores: dict[int, float] = defaultdict(float)
    for ranking in rankings:
        for rank, chunk in enumerate(ranking, start=1):
            scores[chunk] += 1 / (RANK_CONSTANT + rank)
    return sorted(scores, key=lambda chunk: scores[chunk], reverse=True)
