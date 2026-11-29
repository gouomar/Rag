
from typing import List

from src.chunking.python_chunker import chunk_python
from src.chunking.markdown_chunker import chunk_markdown
from src.chunking.spans import Span


def chunk_file(file_path: str, text: str, max_chunk_size: int) -> List[Span]:
    if file_path.endswith(".py"):
        return chunk_python(text, max_chunk_size)
    if file_path.endswith((".md", ".rst", ".txt")):
        return chunk_markdown(text, max_chunk_size)
    return []


__all__ = ["chunk_file", "chunk_markdown", "chunk_python"]
