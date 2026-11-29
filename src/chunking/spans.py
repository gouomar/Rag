"""Span helpers: split oversized blocks and merge tiny neighbors."""

from typing import List, Tuple

Span = Tuple[int, int]


def split_by_lines(
    text: str, start: int, end: int, max_size: int
) -> List[Span]:
    """A block or line over max_size makes the whole output invalid.
    Walks lines keeping newlines, hard-cuts huge lines, then merges.
    """
    if max_size <= 0:
        raise ValueError("max_size must be positive")

    spans: List[Span] = []
    pos = start
    for line in text[start:end].splitlines(keepends=True):
        line_end = pos + len(line)
        # Hard-cut a single line if it exceeds max_size on its own.
        while pos + max_size < line_end:
            spans.append((pos, pos + max_size))
            pos += max_size
        spans.append((pos, line_end))
        pos = line_end
    return merge_spans(spans, max_size)


def merge_spans(spans: List[Span], max_size: int) -> List[Span]:
    """ Avoids tiny 1-line chunks (like imports) that lack search context.
    Glues adjacent spans together while end - prev_start <= max_size.
    """
    merged: List[Span] = []
    for start, end in spans:
        # Contiguous spans: total merged length is end - prev_start.
        if merged and (end - merged[-1][0]) <= max_size:
            merged[-1] = (merged[-1][0], end)
        else:
            merged.append((start, end))
    return merged
