"""The only place that reads the corpus and writes result files."""

import os
from pathlib import Path

from src.models import MinimalSource


def decode(data: bytes) -> str:
    r"""Turn the bytes of a file into text.

    Why: positions must mean the same thing when indexing and when answering.
    Decoding bytes keeps "\r\n" as it is; opening in text mode would not.

    >>> decode(b"a\r\nb")
    'a\r\nb'
    """
    return data.decode("utf-8", errors="replace")


def read_source(source: MinimalSource) -> str:
    """Return the text that a source points to."""
    text = decode(Path(source.file_path).read_bytes())
    return text[source.first_character_index:source.last_character_index]


def write_atomic(path: Path, data: bytes) -> None:
    """Write a file completely, or leave the old one untouched.

    Why: a program stopped halfway must not leave half a file behind.
    Renaming is one single step for the operating system.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    try:
        temporary.write_bytes(data)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)
