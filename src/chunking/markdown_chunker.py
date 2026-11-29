"""Split Markdown and text into heading-based character spans."""

from typing import List

from src.chunking.spans import Span, merge_spans, split_by_lines


def chunk_markdown(text: str, max_chunk_size: int) -> List[Span]:
    """Make bounded chunks for Markdown and text files.

    Headings keep related text together for better search matches. Oversized
    sections are split by lines, then merge_spans joins neighboring pieces when
    they still fit the size limit, avoiding unnecessarily small chunks.
    """
    if max_chunk_size <= 0:
        raise ValueError("max_chunk_size must be positive")
    if not text:
        return []

    cuts = [0]
    position = 0
    for line in text.splitlines(keepends=True):
        if position and line.lstrip().startswith("#"):
            cuts.append(position)
        position += len(line)
    cuts.append(len(text))

    spans: List[Span] = []
    for start, end in zip(cuts, cuts[1:]):
        if end - start <= max_chunk_size:
            spans.append((start, end))
        else:
            spans.extend(split_by_lines(text, start, end, max_chunk_size))

    return merge_spans(spans, max_chunk_size)
