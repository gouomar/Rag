r"""Markdown and plain text strategy: cut at headings."""

from src.chunking.spans import Span, cuts_to_spans


def chunk_markdown(text: str, max_chunk_size: int) -> list[Span]:
    r"""Find where headings start, then build the spans.

    Used by: chunk_file, for .md and .txt files.

    >>> chunk_markdown("# A\nhi\n## B\nyo\n", 10)
    [(0, 7), (7, 15)]
    >>> chunk_markdown("no heading\n", 20)
    [(0, 11)]
    """
    cuts = [0]
    pos = 0  # where the current line starts
    for line in text.splitlines(keepends=True):
        # A heading starts with "#". pos > 0: 0 is already in cuts.
        if pos > 0 and line.startswith("#"):
            cuts.append(pos)
        pos += len(line)
    cuts.append(len(text))
    return cuts_to_spans(text, cuts, max_chunk_size)
