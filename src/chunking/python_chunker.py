"""Simple line-scan Python chunker: cuts at def, async def, and class."""

from typing import List

from src.chunking.spans import Span, merge_spans, split_by_lines

_PREFIXES = ("def ", "async def ", "class ")


def chunk_python(text: str, max_chunk_size: int) -> List[Span]:
    """Why: Keeps functions/classes intact so BM25 matches names and bodies.
    How: Cuts at def/async def/class, splits big blocks, merges tiny ones.
    """
    if max_chunk_size <= 0:
        raise ValueError("max_chunk_size must be positive")
    if not text:
        return []

    cuts: List[int] = [0]
    pos = 0
    for line in text.splitlines(keepends=True):
        # lstrip catches indented methods too; pos > 0 avoids duplicate 0.
        if pos > 0 and line.lstrip(" \t").startswith(_PREFIXES):
            cuts.append(pos)
        pos += len(line)
    cuts.append(len(text))

    # Pair adjacent cuts: [0, 18, 50] -> (0, 18), (18, 50).
    spans: List[Span] = []
    for start, end in zip(cuts, cuts[1:]):
        if (end - start) <= max_chunk_size:
            spans.append((start, end))
        else:
            spans.extend(split_by_lines(text, start, end, max_chunk_size))

    return merge_spans(spans, max_chunk_size)
