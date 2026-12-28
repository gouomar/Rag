"""Local HTTP API over the same pipeline as the CLI."""

from pathlib import Path
from threading import Lock

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from src.models import MinimalAnswer, MinimalSearchResults
from src.pipeline import Pipeline
from src.retrieval.retriever import Mode


class Query(BaseModel):
    """Body of a request."""

    query: str = Field(min_length=1)
    k: int = Field(default=5, ge=0, le=100)
    mode: Mode = "bm25"


def create_app(processed_directory: Path) -> FastAPI:
    """Build the API. The index stays in memory between requests."""
    app = FastAPI(title="RAG against the machine")
    pipeline = Pipeline(processed_directory)
    # One answer already uses every CPU core, so answers wait for their turn.
    model_lock = Lock()

    @app.exception_handler(FileNotFoundError)
    def missing_file(request: Request, error: Exception) -> JSONResponse:
        """The index, or a source file, is not there."""
        return JSONResponse({"detail": str(error)}, status_code=503)

    @app.exception_handler(ValueError)
    def bad_value(request: Request, error: Exception) -> JSONResponse:
        """For example, a semantic search on an index without vectors."""
        return JSONResponse({"detail": str(error)}, status_code=400)

    @app.get("/health")
    def health() -> dict[str, str]:
        """Tell whether an index is ready."""
        pipeline.retriever.version()
        return {"status": "ok"}

    # Plain "def": FastAPI runs these in threads, so a slow answer does not
    # block a search.
    @app.post("/search")
    def search(body: Query) -> MinimalSearchResults:
        """Return the best sources."""
        return pipeline.search(body.query, body.k, body.mode)

    @app.post("/answer")
    def answer(body: Query) -> MinimalAnswer:
        """Return the best sources and an answer."""
        result = pipeline.search(body.query, body.k, body.mode)
        with model_lock:
            return pipeline.answer(result)

    return app
