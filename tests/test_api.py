"""The HTTP API, with a fake language model."""

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from src.api import create_app
from src.generation import generator
from src.generation.prompt import NO_SOURCES
from src.indexing.indexer import index_corpus
from src.models import MinimalSource


class FakeGenerator:
    """Answers with the number of sources."""

    def answer(self, question: str, sources: list[MinimalSource]) -> str:
        return f"{len(sources)} source"


@pytest.fixture
def client(
    raw: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> TestClient:
    monkeypatch.setattr(generator, "Generator", FakeGenerator)
    index_corpus(raw, tmp_path / "out")
    return TestClient(create_app(tmp_path / "out"))


def test_search_and_answer(client: TestClient) -> None:
    body = {"query": "block pool"}
    found = client.post("/search", json=body).json()
    assert found["retrieved_sources"][0]["file_path"].endswith("pool.py")
    assert client.post("/answer", json=body).json()["answer"] == "1 source"


def test_question_without_source_does_not_use_the_model(
    client: TestClient,
) -> None:
    reply = client.post("/answer", json={"query": "zzz"}).json()
    assert reply["answer"] == NO_SOURCES


@pytest.mark.parametrize("body, status", [
    ({}, 422),
    ({"query": ""}, 422),
    ({"query": "pool", "k": -1}, 422),
    ({"query": "pool", "mode": "magic"}, 422),
    ({"query": "pool", "mode": "semantic"}, 400),
])
def test_bad_requests(
    client: TestClient, body: dict[str, object], status: int
) -> None:
    assert client.post("/search", json=body).status_code == status


def test_missing_index(tmp_path: Path) -> None:
    client = TestClient(create_app(tmp_path))
    assert client.get("/health").status_code == 503
