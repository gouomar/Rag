r"""Python strategy: cut at def, async def and class."""

from src.chunking.spans import Span, cuts_to_spans

_PREFIXES = ("def ", "async def ", "class ")


def chunk_python(text: str, max_chunk_size: int) -> list[Span]:
    r"""Find where functions and classes start, then build the spans.

    Used by: chunk_file, for .py files.

    >>> chunk_python("import os\n\ndef a():\n    return 1\n", 25)
    [(0, 11), (11, 33)]
    >>> chunk_python("def a():\n    return 1\n", 25)
    [(0, 22)]
    """
    cuts = [0]
    pos = 0  # where the current line starts
    for line in text.splitlines(keepends=True):
        # lstrip: methods are indented. pos > 0: 0 is already in cuts.
        if pos > 0 and line.lstrip().startswith(_PREFIXES):
            cuts.append(pos)
        pos += len(line)
    cuts.append(len(text))
    return cuts_to_spans(text, cuts, max_chunk_size)
