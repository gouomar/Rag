"""Tokenize chunks and build the lexical BM25 index."""

import re
from typing import Iterator, List, Optional, Tuple

from rank_bm25 import BM25Okapi

from src.models import MinimalSource


def tokenize(text: str) -> List[str]:
    """Split words and identifiers, keeping both parts and joined names."""
    tokens: List[str] = []
    for word in re.findall(r"[A-Za-z0-9]+", text):
        # Split "asyncEngine" and "LLMEngine" into their word parts.
        split = re.sub(r"([a-z])([A-Z])", r"\1 \2", word)
        split = re.sub(r"([A-Z])([A-Z][a-z])", r"\1 \2", split)
        parts = split.lower().split()
        tokens.extend(parts)
        if len(parts) > 1:
            tokens.append(word.lower())
    return tokens


# NOTES: tokenize("AsyncLLMEngine")
#
# 1. findall   -> grab letter/digit runs      ['AsyncLLMEngine']
# 2. ([a-z])([A-Z])        small|Capital      'Async LLMEngine'
# 3. ([A-Z])([A-Z][a-z])   end of acronym     'Async LLM Engine'
# 4. lower().split()                          ['async', 'llm', 'engine']
# 5. extend(parts)         add the pieces
# 6. len(parts) > 1        was it split? yes, so also add the joined name
#                          (if only 1 part, it would be a duplicate)
#
# Result: ['async', 'llm', 'engine', 'asyncllmengine']
#
# Regex: [a-z] small letter | [A-Z] capital | + one or more
#        ( ) remember a piece | \1 \2 paste back group 1 / 2


def build_bm25(
    chunks: Iterator[Tuple[MinimalSource, str]],
) -> Tuple[List[MinimalSource], Optional[BM25Okapi]]:
    """Build BM25 data and matching source locations from text chunks.

    Source locations and tokenized chunks are appended together, keeping their
    order aligned. Chunk text is only used here and is not returned.
    """
    sources: List[MinimalSource] = []
    corpus: List[List[str]] = []

    for source, text in chunks:
        tokens = tokenize(text)
        if tokens:
            sources.append(source)
            corpus.append(tokens)

    if not corpus:
        return sources, None
    return sources, BM25Okapi(corpus)


def search_bm25(
    query: str,
    sources: List[MinimalSource],
    bm25: Optional[BM25Okapi],
    k: int,
) -> List[MinimalSource]:
    """Return the top-k source locations with a positive BM25 score."""
    tokens = tokenize(query)
    if not tokens or k <= 0 or bm25 is None:
        return []

    scores = bm25.get_scores(tokens)
    ranked = sorted(
        range(len(scores)), key=lambda index: scores[index], reverse=True
    )
    return [sources[index] for index in ranked[:k] if scores[index] > 0]
