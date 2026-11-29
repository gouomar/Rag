*This project has been created as part of the 42 curriculum by gomar.*

# RAG against the machine

## Description

This project builds a small Retrieval-Augmented Generation system for answering
questions about a codebase. It is being developed in stages. The current code
contains the required Pydantic data models and a line-based Python chunker.

## Instructions

Install dependencies with `uv sync`. Run the project with
`uv run python -m src <command>` once the CLI is implemented. The CLI and the
full indexing and answering pipeline are still in progress.

Common project commands are available through `make install`, `make run`,
`make debug`, `make clean`, and `make lint`.

## System architecture

The planned pipeline has four steps: split source files into chunks, rank
chunks for a question with BM25, provide the best chunks as context, and
generate a grounded answer with Qwen/Qwen3-0.6B. The current implementation
covers the Pydantic models and Python chunking only.

## Chunking strategy

Python files are split at lines beginning with `def`, `async def`, and `class`.
Markdown and text files are split at heading lines. Oversized blocks are cut by
line, with long lines cut to respect the maximum chunk size. Both chunkers
return character spans into the original file.

## Retrieval method

BM25 is the planned lexical retrieval method. Retrieval is not implemented yet.

## Performance analysis

Recall@k and indexing performance have not been measured yet because indexing
and retrieval are not implemented.

## Design decisions

The implementation favors small functions and simple data flow. Chunkers use
character spans so results can point back to exact source locations. Python
code is split without parsing it into an AST.

## Challenges

The main constraint is preserving exact file paths and character offsets while
keeping every retrieved chunk within the subject's 2000-character limit.

## Example usage

The required command format will be `uv run python -m src <command>`. Commands
will be documented here as they are implemented.

## Resources

- [Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks](https://arxiv.org/abs/2005.11401)
- [Pydantic documentation](https://docs.pydantic.dev/)
- [uv documentation](https://docs.astral.sh/uv/)

AI was used to inspect the project requirements and help prepare project setup
files and documentation. The implementation is being built incrementally and
should be reviewed and understood by the project author.
