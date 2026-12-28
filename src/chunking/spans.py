r"""Span helpers: find cuts, pair them, split big spans, merge tiny ones.

A span is (start, end): the chunk is text[start:end].
"""

from collections.abc import Callable

Span = tuple[int, int]


def find_cuts(text: str, starts_chunk: Callable[[str], bool]) -> list[int]:
    r"""Return 0, the start of each line that opens a chunk, and the end.

    Used by: chunk_python and chunk_markdown, each with its own rule.

    >>> find_cuts("# A\nhi\n# B\n", lambda line: line.startswith("#"))
    [0, 7, 11]
    """
    cuts = [0]
    pos = 0  # where the current line starts
    for line in text.splitlines(keepends=True):
        if pos > 0 and starts_chunk(line):  # 0 is already in cuts
            cuts.append(pos)
        pos += len(line)
    cuts.append(len(text))
    return cuts


def merge_spans(spans: list[Span], max_size: int) -> list[Span]:
    """Merge neighbouring spans while the result fits in max_size.

    >>> merge_spans([(0, 11), (11, 34), (34, 56)], 40)
    [(0, 34), (34, 56)]
    >>> merge_spans([(0, 11), (11, 34), (34, 56)], 30)
    [(0, 11), (11, 34), (34, 56)]
    >>> merge_spans([], 30)
    []
    """
    merged: list[Span] = []
    for start, end in spans:
        if merged and end - merged[-1][0] <= max_size:
            merged[-1] = (merged[-1][0], end)
        else:
            merged.append((start, end))

    return merged


def split_by_lines(
    text: str, start: int, end: int, max_size: int
) -> list[Span]:
    r"""Split one span that is too big, cutting between lines.

    Why: merge_spans can only make spans bigger, never smaller.
    Used by: cuts_to_spans, for each span longer than max_size.
    start and end are positions in the whole file, and so are the results.

    >>> split_by_lines("aaaa\nbbbb\ncccc\n", 0, 15, 10)
    [(0, 10), (10, 15)]
    >>> split_by_lines("aaaa\nbbbb\ncccc\n", 5, 15, 5)
    [(5, 10), (10, 15)]
    >>> split_by_lines("abcdefgh", 0, 8, 3)
    [(0, 3), (3, 6), (6, 8)]
    """
    spans: list[Span] = []
    pos = start  # position in the whole file, so we don't begin at 0
    for line in text[start:end].splitlines(keepends=True):
        line_end = pos + len(line)
        # Rare: the line alone is too big, so cut pieces of max_size from it.
        while line_end - pos > max_size:
            spans.append((pos, pos + max_size))
            pos += max_size
        # The line, or what is left of it.
        spans.append((pos, line_end))
        pos = line_end
    # One span per line is too small: group them.
    return merge_spans(spans, max_size)


def cuts_to_spans(text: str, cuts: list[int], max_size: int) -> list[Span]:
    r"""Turn cut positions into spans that all fit in max_size.

    Used by: chunk_python and chunk_markdown, once they know where to cut.
    cuts goes from 0 to len(text), in increasing order.

    >>> cuts_to_spans("aaaa\nbbbb\ncccc\n", [0, 5, 10, 15], 10)
    [(0, 10), (10, 15)]
    >>> cuts_to_spans("aaaa\nbbbb\ncccc\n", [0, 15], 10)
    [(0, 10), (10, 15)]
    """
    spans: list[Span] = []
    # Pair each cut with the next: [0, 11, 34] -> (0, 11), (11, 34).
    for start, end in zip(cuts, cuts[1:]):
        if end - start <= max_size:
            spans.append((start, end))
        else:
            # Too big: add all the smaller spans it is split into.
            spans.extend(split_by_lines(text, start, end, max_size))
    return merge_spans(spans, max_size)
