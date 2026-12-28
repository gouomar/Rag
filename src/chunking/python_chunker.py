r"""Python strategy: cut at def, async def and class."""

from src.chunking.spans import Span, cuts_to_spans, find_cuts

_PREFIXES = ("def ", "async def ", "class ")


def chunk_python(text: str, max_chunk_size: int) -> list[Span]:
    r"""Find where functions and classes start, then build the spans.

    Used by: chunk_file, for .py files.

    >>> chunk_python("import os\n\ndef a():\n    return 1\n", 25)
    [(0, 11), (11, 33)]
    >>> chunk_python("def a():\n    return 1\n", 25)
    [(0, 22)]
    """
    # lstrip: methods are indented.
    cuts = find_cuts(text, lambda line: line.lstrip().startswith(_PREFIXES))
    return cuts_to_spans(text, cuts, max_chunk_size)
