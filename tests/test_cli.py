"""A mistake must give one clear message, never a traceback."""

import json
import sys
from pathlib import Path

import pytest

from src.__main__ import main
from src.indexing.indexer import index_corpus


def run(monkeypatch: pytest.MonkeyPatch, *arguments: str) -> None:
    monkeypatch.setattr(sys, "argv", ["src", *arguments])
    main()


@pytest.mark.parametrize("query", ["pool", "123", "[1, 2]", "", "zzz"])
def test_search_keeps_the_question_as_text(
    raw: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    query: str,
) -> None:
    index_corpus(raw, tmp_path / "out")
    capsys.readouterr()
    run(monkeypatch, "search", query,
        f"--processed_directory={tmp_path / 'out'}")
    output = json.loads(capsys.readouterr().out)
    assert output["search_results"][0]["question"] == query


@pytest.mark.parametrize("arguments", [
    ["search", "pool"],
    ["search", "pool", "--k=-1"],
    ["search", "pool", "--k=abc"],
    ["index", "--raw_directory=missing"],
    ["index", "--raw_directory=raw", "--max_chunk_size=0"],
    ["index", "--raw_directory=raw", "--max_chunk_size=5000"],
    ["index", "--raw_directory=raw", "--max_chunk_size=abc"],
    ["search_dataset", "missing.json", "out"],
    ["search_dataset", "broken.json", "out"],
    ["answer_dataset", "broken.json", "out"],
    ["evaluate", "broken.json", "missing.json"],
])
def test_mistakes_exit_with_a_message(
    raw: Path, monkeypatch: pytest.MonkeyPatch, arguments: list[str]
) -> None:
    monkeypatch.chdir(raw.parent)
    Path("broken.json").write_text('{"rag_questions": [')
    with pytest.raises(SystemExit) as stop:
        run(monkeypatch, *arguments)
    assert str(stop.value).startswith("Error: ")
