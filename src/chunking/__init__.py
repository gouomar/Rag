r"""Chunking: pick a strategy from the file extension."""

from pathlib import Path

from src.chunking.markdown_chunker import chunk_markdown
from src.chunking.python_chunker import chunk_python
from src.chunking.spans import Span

# To support a new file type, write its chunker and add one line here.
STRATEGIES = {
    ".py": chunk_python,
    ".md": chunk_markdown,
    ".txt": chunk_markdown,
}


def chunk_file(file_path: str, text: str, max_chunk_size: int) -> list[Span]:
    r"""Split one file into spans. The file is never opened here.

    Returns [] if the text is empty or the file type is unknown.

    >>> chunk_file("notes.md", "# A\nhi\n", 100)
    [(0, 7)]
    >>> chunk_file("photo.png", "data", 100)
    []
    >>> chunk_file("empty.py", "", 100)
    []
    """
    if not 0 < max_chunk_size <= 2000:  # the moulinette rejects over 2000
        raise ValueError("max_chunk_size must be between 1 and 2000")

    strategy = STRATEGIES.get(Path(file_path).suffix.lower())
    if strategy is None or not text:
        return []
    return strategy(text, max_chunk_size)
