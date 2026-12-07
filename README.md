*This project has been created as part of the 42 curriculum by gomar.*

# RAG against the machine

## Description

This project builds a Retrieval-Augmented Generation (RAG) system for answering
questions about the vLLM codebase. It indexes source files, retrieves relevant
chunks with BM25, and uses the local `Qwen/Qwen3-0.6B` model to write answers
from those chunks. Search quality can be measured with Recall@k against a
question dataset that includes expected source locations.

## Instructions

Install the project dependencies with:

```bash
uv sync
```

The first answer command may download the Qwen model, so it needs network access
and enough disk space. The model runs locally on CPU.

The CLI is built with Python Fire. Run commands from the project root with
`uv run python -m src <command>`.

### Build the index

Put the source corpus under `data/raw/`, then run:

```bash
uv run python -m src index --max_chunk_size 2000
```

The BM25 data and source locations are written to `data/processed/`. The
`raw_directory` and `processed_directory` arguments can change those paths.

### Search

Search one question and print JSON to the terminal:

```bash
uv run python -m src search "What HTTP endpoint loads a LoRA adapter?" --k 5
```

Search a dataset and save the JSON results:

```bash
uv run python -m src search_dataset \
  --dataset_path data/questions.json \
  --k 5 \
  --save_directory data/output/search_results
```

### Generate answers

Answer one question:

```bash
uv run python -m src answer "What HTTP endpoint loads a LoRA adapter?" --k 5
```

Generate answers for saved search results:

```bash
uv run python -m src answer_dataset \
  --student_search_results_path data/output/search_results/questions.json \
  --save_directory data/output/answers
```

Batch answering loads Qwen once and reuses it for the questions. It reads the
retrieved character spans from the original corpus files to build model context.

### Evaluate retrieval

Compare saved search results with a ground-truth dataset:

```bash
uv run python -m src evaluate \
  --student_search_results_path data/output/search_results/questions.json \
  --dataset_path data/questions.json
```

The command reports Recall@1, @3, @5, and @10. The official evaluation uses the
provided moulinette separately.

Common project commands are also available through `make install`, `make run`,
`make debug`, `make clean`, and `make lint`.

## System architecture

```text
data/raw/ -> file selection -> Python or Markdown/text chunker
          -> chunk text -> tokenize -> BM25 index
          -> source locations + BM25 data in data/processed/

question -> BM25 ranking -> top-k source locations -> read source spans
          -> Qwen prompt -> answer JSON
```

The index stores chunk locations in `index.json` and BM25 ranking data in
`bm25.pkl`. Their entries use the same order, so each BM25 result points to its
matching source location. Chunk text is used to build BM25 and later read from
the original files when preparing the answer context.

The CLI provides `index`, `search`, `search_dataset`, `answer`,
`answer_dataset`, and `evaluate` commands. Long indexing, batch-search, and
batch-answer operations display progress with tqdm.

## Chunking strategy

Python files and Markdown/text files use separate chunkers. The Python
chunker starts chunks at lines containing definitions such as functions,
methods, and classes.
The Markdown/text chunker uses headings as natural boundaries. Large blocks are
split further so chunks do not exceed the configured character limit, which
defaults to 2000. Each chunk is represented by a character span into its
original file; parsing Python with an AST is not required for this project.

The indexer currently reads supported `.py`, `.md`, `.rst`, and `.txt` files
up to 5 MB, skipping other or larger files.

## Retrieval method

Retrieval uses BM25, a lexical ranking method. Text is tokenized into
lowercase words; camel-case identifiers are split into their parts while the
joined identifier is also kept. At query time, BM25 scores each indexed chunk
and returns up to the requested number of positive-score source locations.

## Performance analysis

The last local development run indexed 1,969 files into 13,243 chunks in about
2 seconds. The measured Recall@5 was 0.820 for documentation questions and
0.545 for code questions, above the subject targets of 0.80 and 0.50. These
figures are development measurements and should be checked again with the final
corpus and evaluation setup. Indexing speed depends on the machine and storage.

## Design decisions

- Keep the pipeline small: chunk text is used to build BM25, while the saved
  index keeps source locations and BM25 data.
- Keep file paths relative to the project root so they match the corpus paths
  expected by evaluation.
- Use character offsets to retrieve the original source text for the model and
  to report source locations in search output.
- Keep Python chunking line-based and avoid AST parsing to reduce complexity.
- Load the model only when an answer needs generation; batch answering reuses
  one loaded model.

## Challenges

The main retrieval challenge is keeping source paths and character spans exact
while limiting chunk size. Search queries may use natural-language wording
while code uses identifiers, so tokenization keeps both camel-case parts and
the original joined identifier. Answer generation also needs the source text
again even though the index stores only locations and BM25 data.

## Example usage

```bash
uv run python -m src index --max_chunk_size 2000
uv run python -m src search "What HTTP endpoint loads a LoRA adapter?" --k 5
uv run python -m src answer "What HTTP endpoint loads a LoRA adapter?" --k 5
```

## Resources

- [Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks](https://arxiv.org/abs/2005.11401)
- [rank-bm25](https://github.com/dorianbrown/rank_bm25)
- [Pydantic documentation](https://docs.pydantic.dev/)
- [Transformers documentation](https://huggingface.co/docs/transformers)
- [uv documentation](https://docs.astral.sh/uv/)

AI was used to help inspect the subject requirements, discuss implementation
choices, explain code and debug commands, and draft parts of the project and
documentation. The implementation was reviewed and refined with the goal that
the project author can explain its logic and design.
