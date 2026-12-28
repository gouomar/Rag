"""Measure what each part of the word search brings, and the chunk size."""

import re
from collections import Counter
from collections.abc import Callable
from pathlib import Path

from rank_bm25 import BM25Okapi

from benchmarks.common import interval, load_questions, save
from src.chunking import chunk_file
from src.evaluation.metrics import K_VALUES, question_recall
from src.files import decode
from src.indexing.bm25 import BM25
from src.indexing.indexer import find_source_files
from src.indexing.tokenizer import tokenize
from src.models import MinimalSource
from src.retrieval.retriever import best_first

Tokenizer = Callable[[str], list[str]]
Chunk = tuple[MinimalSource, str]


def simple_words(text: str) -> list[str]:
    """Cut into words, without splitting names."""
    return re.findall(r"[a-z0-9_]+", text.lower())


def split_names(text: str) -> list[str]:
    """Split names, but not acronyms: LLMEngine stays whole."""
    words = []
    for name in re.findall(r"[A-Za-z0-9_]+", text):
        spaced = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", name)
        parts = spaced.replace("_", " ").lower().split()
        words += parts + ([name.lower()] if len(parts) > 1 else [])
    return words


def read_chunks(size: int) -> list[Chunk]:
    """Chunk the whole corpus."""
    chunks = []
    for path in find_source_files(Path("data/raw")):
        text = decode(path.read_bytes())
        for start, end in chunk_file(str(path), text, size):
            source = MinimalSource(
                file_path=str(path),
                first_character_index=start,
                last_character_index=end,
            )
            chunks.append((source, text[start:end]))
    return chunks


def with_path(chunks: list[Chunk]) -> list[str]:
    """Add the file path to each chunk."""
    return [f"{source.file_path}\n{text}" for source, text in chunks]


def with_heading(chunks: list[Chunk]) -> list[str]:
    """Add the path, and the last heading above each Markdown chunk."""
    texts = []
    heading, path = "", ""
    for source, text in chunks:
        if source.file_path != path:
            heading, path = "", source.file_path
        texts.append(f"{path}\n{heading}\n{text}")
        if path.endswith(".md"):
            found = re.findall(r"^#+ (.*)$", text, flags=re.MULTILINE)
            heading = found[-1] if found else heading
    return texts


def measure(
    chunks: list[Chunk],
    texts: list[str],
    tokenizer: Tokenizer,
    library: bool = False,
) -> dict[str, object]:
    """Index the texts, search every public question, return the recalls."""
    words = [tokenizer(text) for text in texts]
    if library:
        scores = BM25Okapi(words).get_scores
    else:
        scores = BM25([Counter(w) for w in words]).scores
    result: dict[str, object] = {"chunks": len(chunks)}
    for name in ("docs", "code"):
        questions = load_questions(name)
        found = [
            [chunks[i][0] for i in best_first(scores(tokenizer(q.question)),
                                              max(K_VALUES))]
            for q in questions
        ]
        for k in K_VALUES:
            values = [
                question_recall(q, f, k)
                for q, f in zip(questions, found)
            ]
            result[f"{name}@{k}"] = round(sum(values) / len(values), 3)
            if k == 5:
                result[f"{name}@5_interval"] = interval(values)
    return result


def main() -> None:
    """Add one idea at a time, then change the chunk size."""
    chunks = read_chunks(2000)
    plain = [text for _, text in chunks]
    paths = with_path(chunks)
    save("retrieval", {
        "steps": {
            "simple words": measure(chunks, plain, simple_words),
            "+ split names": measure(chunks, plain, split_names),
            "+ file path": measure(chunks, paths, split_names),
            "+ split acronyms (final)": measure(chunks, paths, tokenize),
            "final + last heading": measure(
                chunks, with_heading(chunks), tokenize
            ),
            "final with the rank_bm25 library": measure(
                chunks, paths, tokenize, library=True
            ),
        },
        "chunk_size": {
            str(size): measure(small, with_path(small), tokenize)
            for size in (500, 1000, 1500)
            for small in [read_chunks(size)]
        },
    })


if __name__ == "__main__":
    main()
