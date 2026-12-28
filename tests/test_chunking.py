"""Rules that every chunk must obey, whatever the file."""

import pytest

from src.chunking import chunk_file

TEXTS = [
    "",
    "one line without end",
    "# A\ntext\n## B\n" + "word " * 100,
    "def a():\n    pass\n\n\nclass B:\n    def c(self):\n        pass\n",
    "x" * 500,
    "a\r\nb\r\n# c\r\n" * 20,
]


@pytest.mark.parametrize("name", ["a.py", "a.md", "a.txt"])
@pytest.mark.parametrize("text", TEXTS)
@pytest.mark.parametrize("size", [1, 40, 2000])
def test_chunks_rebuild_the_file(name: str, text: str, size: int) -> None:
    spans = chunk_file(name, text, size)
    assert "".join(text[start:end] for start, end in spans) == text
    assert all(0 < end - start <= size for start, end in spans)


@pytest.mark.parametrize("size", [0, -1, 2001])
def test_wrong_size_is_refused(size: int) -> None:
    with pytest.raises(ValueError):
        chunk_file("a.py", "text", size)
