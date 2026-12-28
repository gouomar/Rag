"""Time indexing, searching, caching and the HTTP API.

Each command runs in a new process, as a user would run it, inside a copy of
the corpus. The copy and its semantic index are reused by benchmarks.modes.
"""

import json
import os
import shutil
import statistics
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

from benchmarks.common import WORKSPACE, load_questions, save

REPOSITORY = Path.cwd()
ENVIRONMENT = {**os.environ, "PYTHONPATH": str(REPOSITORY)}
PORT = 8765
CHANGED_FILE = WORKSPACE / "data/raw/vllm-0.10.1/vllm/config/__init__.py"


def run(*arguments: str) -> float:
    """Run one command and return its seconds."""
    start = time.perf_counter()
    subprocess.run(
        [sys.executable, "-m", "src", *arguments],
        cwd=WORKSPACE, env=ENVIRONMENT, check=True, capture_output=True,
    )
    return round(time.perf_counter() - start, 3)


def median_run(*arguments: str) -> float:
    """Return the median seconds of five runs."""
    return statistics.median(run(*arguments) for _ in range(5))


def forget_queries() -> None:
    """Empty the query cache."""
    (WORKSPACE / "data/processed/queries.sqlite").unlink(missing_ok=True)


def index_times(*options: str) -> dict[str, float]:
    """Time a full index, then updates after 0 and 1 changed file."""
    full = run("index", "--full", *options)
    unchanged = run("index", *options)
    with CHANGED_FILE.open("a", encoding="utf-8") as file:
        file.write("\n# changed by the benchmark\n")
    return {
        "full": full,
        "nothing_changed": unchanged,
        "one_file_changed": run("index", *options),
    }


def search_times(mode: str) -> dict[str, float]:
    """Time one search in a new process, new and then repeated."""
    command = ("search", "How do I load a LoRA adapter?", f"--mode={mode}")
    first = []
    for _ in range(5):
        forget_queries()
        first.append(run(*command))
    return {"new": statistics.median(first), "repeated": median_run(*command)}


def ask_api(path: str, body: dict[str, object] | None = None) -> float:
    """Send one request and return its milliseconds."""
    request = urllib.request.Request(
        f"http://127.0.0.1:{PORT}{path}",
        data=json.dumps(body).encode() if body else None,
        headers={"Content-Type": "application/json"},
    )
    start = time.perf_counter()
    with urllib.request.urlopen(request, timeout=60) as response:
        response.read()
    return (time.perf_counter() - start) * 1000


def api_times() -> dict[str, dict[str, float]]:
    """Time searches in a running server, new and then repeated."""
    forget_queries()
    server = subprocess.Popen(
        [sys.executable, "-m", "src", "serve", f"--port={PORT}"],
        cwd=WORKSPACE, env=ENVIRONMENT,
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    try:
        for _ in range(100):
            try:
                ask_api("/health")
                break
            except OSError:
                time.sleep(0.2)
        questions = [q.question for q in load_questions("docs")]
        times = {}
        for mode in ("bm25", "hybrid"):
            ask_api("/search", {"query": "warm up", "mode": mode})
            bodies: list[dict[str, object]] = [
                {"query": question, "mode": mode} for question in questions
            ]
            times[mode] = {
                name: round(
                    statistics.median(ask_api("/search", b) for b in bodies), 1
                )
                for name in ("new_ms", "repeated_ms")
            }
        return times
    finally:
        server.terminate()
        server.wait()


def main() -> None:
    """Run every measure, one at a time."""
    shutil.rmtree(WORKSPACE, ignore_errors=True)
    shutil.copytree("data/raw", WORKSPACE / "data/raw")
    original = CHANGED_FILE.read_bytes()

    results: dict[str, object] = {}
    plain = index_times()
    size = (WORKSPACE / "data/processed/index.pkl").stat().st_size
    CHANGED_FILE.write_bytes(original)
    semantic = index_times("--semantic")
    CHANGED_FILE.write_bytes(original)
    run("index", "--semantic")
    semantic_size = (WORKSPACE / "data/processed/index.pkl").stat().st_size

    results["index_s"] = {
        "bm25": plain,
        "with_vectors": semantic,
    }
    results["index_mb"] = {
        "bm25": round(size / 1e6, 1),
        "with_vectors": round(semantic_size / 1e6, 1),
    }
    results["one_search_s"] = {
        mode: search_times(mode) for mode in ("bm25", "semantic", "hybrid")
    }
    questions = Path("data/datasets/UnansweredQuestions").resolve()
    results["100_docs_questions_s"] = {
        mode: median_run(
            "search_dataset", str(questions / "dataset_docs_public.json"),
            "results", f"--mode={mode}",
        )
        for mode in ("bm25", "hybrid")
    }
    results["api_search"] = api_times()
    save("speed", results)


if __name__ == "__main__":
    main()
