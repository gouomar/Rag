"""Indexing: exact positions, and updates equal to a full rebuild."""

import pickle
from pathlib import Path

import pytest

from src.files import decode, read_source
from src.indexing.indexer import find_source_files, index_corpus
from src.indexing.storage import INDEX_FILE, load_index


def test_unknown_file_types_are_skipped(raw: Path) -> None:
    names = [path.name for path in find_source_files(raw)]
    assert names == ["gpu.md", "lora.md", "pool.py"]


def test_sources_give_back_the_exact_text(raw: Path, tmp_path: Path) -> None:
    index_corpus(raw, tmp_path / "out", 20)
    sources = load_index(tmp_path / "out").sources
    path = raw / "pool.py"
    text = "".join(
        read_source(s) for s in sources if s.file_path == str(path)
    )
    assert text == decode(path.read_bytes())


def test_unchanged_corpus_processes_nothing(raw: Path, tmp_path: Path) -> None:
    assert index_corpus(raw, tmp_path / "out").files_processed == 3
    assert index_corpus(raw, tmp_path / "out").files_processed == 0


def test_another_chunk_size_processes_everything(
    raw: Path, tmp_path: Path
) -> None:
    index_corpus(raw, tmp_path / "out", 2000)
    assert index_corpus(raw, tmp_path / "out", 20).files_processed == 3


def test_update_equals_full_rebuild(raw: Path, tmp_path: Path) -> None:
    index_corpus(raw, tmp_path / "updated")
    (raw / "pool.py").write_text("class Pool:\n    pass\n")  # change
    (raw / "docs" / "gpu.md").unlink()  # delete
    (raw / "a_new.txt").write_text("a new file")  # add
    report = index_corpus(raw, tmp_path / "updated")
    index_corpus(raw, tmp_path / "rebuilt")

    updated = load_index(tmp_path / "updated")
    rebuilt = load_index(tmp_path / "rebuilt")
    assert report.files_processed == 2
    assert updated.sources == rebuilt.sources
    assert updated.bm25.ranges == rebuilt.bm25.ranges
    assert updated.bm25.chunks.tolist() == rebuilt.bm25.chunks.tolist()
    assert updated.bm25.weights.tolist() == rebuilt.bm25.weights.tolist()


def test_damaged_saved_work_is_ignored(raw: Path, tmp_path: Path) -> None:
    index_corpus(raw, tmp_path / "out")
    (tmp_path / "out" / "files.pkl").write_bytes(b"broken")
    assert index_corpus(raw, tmp_path / "out").files_processed == 3


@pytest.mark.parametrize("data", [b"", b"broken", pickle.dumps([1, 2])])
def test_damaged_index_gives_a_clear_error(
    tmp_path: Path, data: bytes
) -> None:
    (tmp_path / INDEX_FILE).write_bytes(data)
    with pytest.raises(ValueError, match="run index again"):
        load_index(tmp_path)


def test_empty_corpus_is_refused(tmp_path: Path) -> None:
    (tmp_path / "empty").mkdir()
    with pytest.raises(ValueError, match="no text to index"):
        index_corpus(tmp_path / "empty", tmp_path / "out")
