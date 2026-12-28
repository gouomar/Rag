.PHONY: install run debug clean lint lint-strict test bench

install:
	uv sync

run:
	uv run python -m src

debug:
	uv run python -m pdb -m src

clean:
	find . -path ./.venv -prune -o -type d -name __pycache__ -prune -exec rm -rf {} +
	rm -rf .mypy_cache .pytest_cache

lint:
	uv run flake8 .
	uv run mypy . --warn-return-any --warn-unused-ignores --ignore-missing-imports --disallow-untyped-defs --check-untyped-defs

lint-strict:
	uv run flake8 .
	uv run mypy . --strict

test:
	uv run pytest -q

bench:
	uv run python -m benchmarks.retrieval
	uv run python -m benchmarks.speed
	uv run python -m benchmarks.modes
	uv run python -m benchmarks.paraphrases
	uv run python -m benchmarks.answers
