# RAG Bonus — Architecture & Design Choices

> **This document is your blueprint.** We walk through the system piece by piece.
> For each part you get: what it does, why it exists, the choices you can make,
> and the trade-offs. You pick, we build.

---

## 1. The Big Picture

The system does **one job**: take a question about the vLLM codebase, find the
right code/doc snippets, and generate an answer grounded in them.

```
 ┌─────────────────────────────────────────────────────────────────────────┐
 │                        RAG Pipeline (4 Stages)                         │
 │                                                                        │
 │   ┌──────────┐    ┌───────────┐    ┌───────────┐    ┌──────────────┐   │
 │   │ INDEXING  │───>│ RETRIEVAL │───>│ AUGMENTING│───>│  GENERATING  │   │
 │   │ chunk +   │    │ score +   │    │ read back │    │ Qwen3-0.6B   │   │
 │   │ persist   │    │ rank      │    │ + format  │    │ → answer     │   │
 │   └──────────┘    └───────────┘    └───────────┘    └──────────────┘   │
 │        │                │                                               │
 │        │                │          ┌─────────────────────────────────┐  │
 │        │                └─────────>│ EVALUATION: recall@k            │  │
 │        │                           └─────────────────────────────────┘  │
 │        │                                                                │
 │   ┌────┴────────────────────────────────────────────────────────────┐   │
 │   │                     BONUS FEATURES                              │   │
 │   │  B1: Semantic Embeddings    B2: Hybrid Retrieval                │   │
 │   │  B3: Incremental Indexing   B4: Caching                        │   │
 │   │  B5: Local HTTP API                                             │   │
 │   └─────────────────────────────────────────────────────────────────┘   │
 └─────────────────────────────────────────────────────────────────────────┘
```

**Key constraint**: every source must be ≤ 2000 characters. One over-long
source = your whole output is invalid.

---

## 2. Data Models — The Spine of Everything

The models define the **contract** between every stage. If the models are right,
each stage can be built and tested independently. This is the first thing to
nail.

```mermaid
classDiagram
    class MinimalSource {
        +str file_path
        +int first_character_index
        +int last_character_index
    }

    class UnansweredQuestion {
        +str question_id
        +str question
    }

    class AnsweredQuestion {
        +str question_id
        +str question
        +List~MinimalSource~ sources
        +str answer
    }

    class RagDataset {
        +List~AnsweredQuestion | UnansweredQuestion~ rag_questions
    }

    class MinimalSearchResults {
        +str question_id
        +str question
        +List~MinimalSource~ retrieved_sources
    }

    class MinimalAnswer {
        +str question_id
        +str question
        +List~MinimalSource~ retrieved_sources
        +str answer
    }

    class StudentSearchResults {
        +List~MinimalSearchResults~ search_results
        +int k
    }

    class StudentSearchResultsAndAnswer {
        +List~MinimalAnswer~ search_results
        +int k
    }

    UnansweredQuestion <|-- AnsweredQuestion : inherits
    MinimalSearchResults <|-- MinimalAnswer : inherits
    MinimalSource --* AnsweredQuestion : sources
    MinimalSource --* MinimalSearchResults : retrieved_sources
    AnsweredQuestion --* RagDataset
    UnansweredQuestion --* RagDataset
    MinimalSearchResults --* StudentSearchResults
    MinimalAnswer --* StudentSearchResultsAndAnswer
```

### Why inheritance matters here

| Relationship | Why |
|---|---|
| `AnsweredQuestion` extends `UnansweredQuestion` | A question starts unanswered. An answered one is just the same thing + sources + answer. |
| `MinimalAnswer` extends `MinimalSearchResults` | An answer is just search results + the generated text. Same structure, one extra field. |
| `StudentSearchResults` / `StudentSearchResultsAndAnswer` | These are the **output files** the grader reads. They wrap a list of results + `k`. |

> **Decision for you**: These 8 models are mandatory and their fields are fixed
> by the subject. You **can** add extra fields (e.g., `score` in search results),
> but you **cannot** remove or rename any.

---

## 3. Stage 1: INDEXING — Chunk the Codebase

### What it does

Walk every `.py`, `.md`, `.rst`, `.txt` file in `data/raw/`, split each into
chunks ≤ 2000 chars, and persist an index.

### Internal data flow

```
 data/raw/vllm-0.10.1/
        │
        │  walk + filter (.py .md .rst .txt, ≤ 5MB)
        ▼
 ┌────────────┐      ┌──────────────────────┐
 │  .py file  │─────>│  Python Chunker      │──┐
 └────────────┘      └──────────────────────┘  │
                                                ├──> List[MinimalSource] ──> persist
 ┌────────────┐      ┌──────────────────────┐  │    (text used in RAM for BM25/vectors,
 │ .md/.rst/  │─────>│  Markdown Chunker    │──┘     then discarded)
 │  .txt file │      └──────────────────────┘
 └────────────┘
```

### Choice 1: Python Chunking Strategy

| Option | How it works | Pros | Cons |
|---|---|---|---|
| **A. AST-aware** (old project used this) | Parse with `ast`, cut at top-level `def`/`class` | Chunk boundaries respect code structure; function names stay in chunk → BM25 matches them | Needs `ast.parse()` → fails on bad syntax, needs fallback |
| **B. Regex-based** | Split at lines starting with `def ` or `class ` | No parser needed, works on any file | Catches false positives (`def` in strings/comments), misses decorators |
| **C. Line-based with fixed size** | Cut every N lines | Dead simple | Cuts mid-function, kills BM25 relevance |
| **D. Indentation-aware** | Split when indentation returns to 0 (top-level block boundary) | Simpler than AST, still respects structure | Doesn't handle nested classes well, tabs vs spaces |

> **My take**: **Line-scan on `def` / `async def` / `class`** (no `ast`, no `re`)
> is the cleanest engineering call: ~15 lines, works on broken syntax
> automatically, zero dependencies/recursion, and virtually identical recall@5.

### Choice 2: Markdown/Text Chunking Strategy

| Option | How it works | Pros | Cons |
|---|---|---|---|
| **A. Header-split** | Cut at `# ` lines | Natural document boundaries, header text in chunk | Files without headers need fallback |
| **B. Paragraph-split** | Cut at double newlines | Works for any text | Paragraphs can be tiny or huge |
| **C. Fixed-size sliding window** | Every N chars with overlap | Uniform chunks, no info lost at boundary | No semantic boundaries, duplicate text from overlap |

> **My take**: **A (Header-split) with line-based fallback** for headerless files.
> Keeps it simple, works well for docs. The old project did this correctly.

### Choice 3: Span Mechanics (the core idea)

Both chunkers produce `(start, end)` character offsets ("spans"). The pipeline:

```
 1. CUT at natural boundaries   →  spans might be too big or too small
 2. SPLIT oversized spans       →  cut by lines until every span ≤ max_size
 3. MERGE small neighbors       →  glue adjacent spans if combined ≤ max_size
```

> **This is non-negotiable.** Contiguous spans mean no character is lost and
> every chunk is ≤ 2000 chars by construction. This is what makes the output
> valid.

### Choice 4: Index Persistence Format

| Option | How it works | Pros | Cons |
|---|---|---|---|
| **A. JSON + pickle** (old project) | `index.json` for chunks, `bm25.pkl` for the fitted BM25 | Simple, BM25 object preserved exactly | Pickle is fragile across Python/library versions |
| **B. JSON only** | Store chunks as JSON, rebuild BM25 at load time | No pickle, fully portable | BM25 rebuild on every load (~1-2s for 13k chunks) |
| **C. SQLite** | Store chunks in a DB table | Queryable, supports incremental updates (Bonus 3) | Heavier, overkill for mandatory part |

> **My take**: **A for now**, but if you're doing Bonus 3 (incremental indexing),
> **C (SQLite)** becomes attractive because you can update one file without
> rewriting everything. We can start with A and migrate later.

---

## 4. Stage 2: RETRIEVAL — Find the Right Chunks

### What it does

Given a question string, score every chunk and return the top-k as
`MinimalSource` (file_path + character range).

### Choice 5: Lexical Retrieval Algorithm (mandatory — pick one)

| Option | How it works | Pros | Cons |
|---|---|---|---|
| **A. BM25** | Probabilistic model: TF × IDF with document length normalization | Best out-of-box lexical ranking; `rank_bm25` library is 1 file | Needs tokenizer, pickle for persistence |
| **B. TF-IDF** | Term frequency × inverse doc frequency, cosine similarity | sklearn makes it easy, sparse matrix is fast | Slightly worse ranking than BM25 for this task |

> **My take**: **BM25.** Better ranking, tiny dependency, well understood.
> The subject says pick one — BM25 is the stronger choice.

### Choice 6: Tokenizer Design

This is **quietly the most important decision for recall**. Questions say "lora",
code says `LoRA` or `lora_request`. If your tokenizer doesn't bridge that gap,
recall tanks.

| Strategy | Example: `AsyncLLMEngine` | Pros | Cons |
|---|---|---|---|
| **A. Split on non-alphanum only** | `asyncllmengine` | Simplest | `llm` query won't match |
| **B. camelCase + snake_case split** | `async`, `llm`, `engine` | Matches subwords | Loses the full identifier |
| **C. Split + keep joined** (old project) | `async`, `llm`, `engine`, `asyncllmengine` | Matches both subwords AND full identifiers | Slightly more tokens per chunk |
| **D. Stemming (Porter/Snowball)** | `async`, `llm`, `engin` | Handles plurals, verb forms | Can over-stem code identifiers |

> **My take**: **C (split + keep joined)** is the sweet spot. It directly fixes
> the vocabulary mismatch problem. Adding stemming (D) on top is optional — test
> it, it may hurt code identifiers.

### Bonus 1: Semantic Embeddings (Vector Index)

| Option | How it works | Pros | Cons |
|---|---|---|---|
| **all-MiniLM-L6-v2** (suggested by subject) | 384-dim embeddings, ~80MB model | Fast on CPU, small, good quality | Still needs ~2s to embed a query |
| **all-MiniLM-L12-v2** | 384-dim, 12 layers | Slightly better quality | 2× slower |
| **TF-IDF vectors** (not real semantic) | Sparse vectors from TF-IDF | No model download | Not semantic at all, doesn't add value over BM25 |

**Storage for vectors:**

| Option | Pros | Cons |
|---|---|---|
| **NumPy .npy file** | Zero dependencies, fast load | No built-in search, need manual cosine sim |
| **FAISS (faiss-cpu)** | Optimized ANN search, battle-tested | Extra dependency (~50MB) |
| **Simple cosine in NumPy** | Zero deps beyond numpy | O(n) brute force, fine for 13k chunks |

> **My take**: `all-MiniLM-L6-v2` + NumPy `.npy` file + brute-force cosine
> similarity. For 13k chunks × 384 dims, brute-force takes ~2ms. FAISS is
> overkill. Keep it simple.

### Bonus 2: Hybrid Retrieval (combine lexical + semantic)

| Fusion Method | How it works | Pros | Cons |
|---|---|---|---|
| **A. Reciprocal Rank Fusion (RRF)** | `score = Σ 1/(k + rank)` per method | No score normalization needed, robust | The `k` constant needs tuning (60 is standard) |
| **B. Linear combination** | `score = α·bm25_norm + (1-α)·cosine` | Tunable weight | Need to normalize BM25 scores (they're unbounded) |
| **C. Re-ranking** | Use BM25 top-N, then re-rank by embedding similarity | Semantic only applied to small set | Two-pass, slightly more code |

> **My take**: **A (RRF)** is the industry standard for hybrid. It's 10 lines of
> code, no normalization headaches, and it just works. The formula:
>
> ```python
> def rrf(bm25_ranks, semantic_ranks, k=60):
>     scores = {}
>     for rank, doc_id in enumerate(bm25_ranks):
>         scores[doc_id] = scores.get(doc_id, 0) + 1 / (k + rank + 1)
>     for rank, doc_id in enumerate(semantic_ranks):
>         scores[doc_id] = scores.get(doc_id, 0) + 1 / (k + rank + 1)
>     return sorted(scores, key=scores.get, reverse=True)
> ```

---

## 5. Stage 3: AUGMENTING — Build the Prompt

### What it does

Read the actual text back from the source files using the character ranges, and
format it as context for the model.

```
 retrieved sources (file_path + char range)
         │
         │  read text[first:last] from each file
         ▼
 "[Source 1]\n<snippet>\n\n[Source 2]\n<snippet>..."
         │
         │  truncate to fit token budget
         ▼
 system prompt + context + question → model
```

### Choice 7: Context Budget

| Budget | Tokens (≈) | Pros | Cons |
|---|---|---|---|
| **4000 chars** (~1200 tokens) | Very short | Fast generation, model stays focused | Might miss relevant info |
| **6000 chars** (~1800 tokens) | Medium | Good balance for Qwen3-0.6B | — |
| **8000 chars** (~2400 tokens) | Generous | More context available | Small model gets confused with too much |

> **My take**: **6000 chars**. Qwen3-0.6B has a small attention span. More
> context = more noise for this model. This was tested in the old project.

### Choice 8: Prompt Design

| Approach | Pros | Cons |
|---|---|---|
| **A. System + User (chat template)** | Model was trained for this format | Need to use `apply_chat_template` |
| **B. Single raw prompt** | Simpler | Model may not follow instructions as well |

> **My take**: **A.** Use the chat template. Qwen3 was fine-tuned with system/user
> roles — use them.

---

## 6. Stage 4: GENERATING — Get the Answer

### What it does

Feed the prompt to Qwen3-0.6B, decode the output, clean it.

### Choice 9: Generation Parameters

| Parameter | Options | Recommendation |
|---|---|---|
| Sampling | `do_sample=True` (random) vs `do_sample=False` (greedy) | **Greedy** — deterministic, same question → same answer |
| Max tokens | 128 / 256 / 512 | **256** — enough for a concise answer |
| Thinking mode | On / Off | **Off** — Qwen3's `<think>` wastes tokens, clean it if it leaks |
| Temperature | 0.0–1.0 | **N/A with greedy** — but 0.0 if you use sampling |

---

## 7. The 5 Bonus Features — Where They Plug In

```mermaid
flowchart LR
    subgraph Mandatory["Mandatory Pipeline"]
        A["Indexing"] --> B["BM25 Retrieval"]
        B --> C["Augmenting"]
        C --> D["Generating"]
    end

    subgraph Bonus["Bonus Features"]
        B1["B1: Semantic\nEmbeddings"] -.-> B
        B2["B2: Hybrid\nRetrieval"] -.-> B
        B3["B3: Incremental\nIndexing"] -.-> A
        B4["B4: Caching"] -.-> A
        B4 -.-> B
        B5["B5: HTTP API"] -.-> B
        B5 -.-> D
    end

    style Mandatory fill:#1a1a2e,stroke:#e94560,color:#eee
    style Bonus fill:#0f3460,stroke:#16213e,color:#eee
    style B1 fill:#533483,stroke:#e94560,color:#eee
    style B2 fill:#533483,stroke:#e94560,color:#eee
    style B3 fill:#533483,stroke:#e94560,color:#eee
    style B4 fill:#533483,stroke:#e94560,color:#eee
    style B5 fill:#533483,stroke:#e94560,color:#eee
```

### Bonus 3: Incremental Indexing

> When a file changes, re-index only that file.

| Approach | How it works | Pros | Cons |
|---|---|---|---|
| **A. Checksum map (JSON)** | Store `{file_path: sha256}`, on re-index compare hashes | Simple, no new deps | Still rebuilds BM25 from all chunks |
| **B. SQLite + per-file chunks** | Each chunk row has its file_path; delete old rows, insert new | True incremental, BM25 rebuilt from DB | SQLite dependency |
| **C. Timestamp-based** | Compare `mtime` of files vs last index time | Fastest check | Clock skew, unreliable on some filesystems |

> **My take**: **A (checksum map)** is the cleanest. Store the hash of each file
> alongside the index. On re-index: hash all files → delete chunks for changed
> files → re-chunk only those → rebuild BM25. The BM25 rebuild is ~1s, so it's fine.

### Bonus 4: Caching

> Cache the index and query results.

| What to cache | How | Impact |
|---|---|---|
| **Index load** | Keep BM25 + chunks in memory after first load | No re-read from disk per query |
| **Query results** | `{(query, k): results}` dict or `functools.lru_cache` | Repeated questions are instant |
| **File reads for augmenting** | `{file_path: text}` dict | No re-read per source |

> **My take**: A simple in-memory dict for query results + an `lru_cache` on
> file reads. Don't overcomplicate it. For the HTTP API bonus, the index stays
> loaded in the server process naturally.

### Bonus 5: Local HTTP API

> Expose search + answer over HTTP.

| Framework | Pros | Cons |
|---|---|---|
| **FastAPI** | Async, auto-docs (Swagger), Pydantic integration | Extra dependency |
| **Flask** | Minimal, everyone knows it | Sync-only by default, no auto-docs |
| **http.server (stdlib)** | Zero dependencies | Manual JSON parsing, no routing |

> **My take**: **FastAPI.** It natively uses Pydantic models (which you already
> have), auto-generates API docs, and is ~1 extra dependency. Your Pydantic
> models become your API schemas for free.

---

## 8. Proposed Project Structure

```
Rag_bonus/
├── Makefile
├── pyproject.toml
├── README.md
├── src/
│   ├── __init__.py
│   ├── __main__.py              # CLI (Python Fire)
│   ├── models.py                # All 8 pydantic models
│   ├── chunking/
│   │   ├── __init__.py          # chunk_file() — the router
│   │   ├── python_chunker.py    # Line-scan chunking (def/async def/class)
│   │   ├── markdown_chunker.py  # Header-based chunking
│   │   └── spans.py             # split_by_lines, merge_spans
│   ├── indexing/
│   │   ├── __init__.py
│   │   └── indexer.py           # walk files, chunk, persist index
│   ├── retrieval/
│   │   ├── __init__.py
│   │   ├── tokenizer.py         # Shared tokenizer (camelCase split etc.)
│   │   ├── bm25.py              # BM25 index + search
│   │   ├── semantic.py          # [Bonus 1] Embedding index + search
│   │   └── hybrid.py            # [Bonus 2] RRF fusion
│   ├── generation/
│   │   ├── __init__.py
│   │   ├── prompt.py            # Context building + prompt template
│   │   └── generator.py         # Qwen3-0.6B wrapper
│   ├── evaluation/
│   │   ├── __init__.py
│   │   └── metrics.py           # recall@k (IoU ≥ 0.05)
│   ├── cache.py                 # [Bonus 4] Query + file cache
│   ├── api.py                   # [Bonus 5] FastAPI server
│   └── utils.py                 # JSON load/save, CliError
└── data/                        # NOT in git
    ├── raw/vllm-0.10.1/
    ├── processed/
    ├── datasets/
    └── output/
```

### What changed vs the old project

| Change | Why |
|---|---|
| `tokenizer.py` extracted from retriever | Tokenizer is shared between BM25 and semantic — give it its own file |
| `spans.py` instead of `common.py` | Name says what it does |
| `bm25.py` separated from retriever | Retrieval now has 3 backends (bm25 / semantic / hybrid) — each gets a file |
| `cache.py` and `api.py` at top level | Bonus features that wrap the whole pipeline, not one stage |
| `utils.py` instead of `utils/file_io.py` | One file doesn't need a package |

---

## 9. Build Order — The Story

Here's the order I recommend building this. Each step produces something
testable before moving to the next.

```mermaid
flowchart TD
    M["1. models.py\n(8 Pydantic models)"] --> S["2. spans.py\n(split, merge)"]
    S --> PY["3. python_chunker.py\n(def / class scan)"]
    S --> MD["3. markdown_chunker.py\n(header-split)"]
    PY --> CH["4. chunking/__init__.py\n(router)"]
    MD --> CH
    CH --> IX["5. indexer.py\n(walk + chunk + persist)"]
    IX --> TK["6. tokenizer.py\n(camelCase split)"]
    TK --> BM["7. bm25.py\n(fit + search)"]
    BM --> EV["8. metrics.py\n(recall@k)"]
    BM --> PR["9. prompt.py + generator.py\n(augment + generate)"]
    EV --> CLI["10. __main__.py + utils.py\n(CLI + error handling)"]
    PR --> CLI

    CLI --> B1["11. semantic.py\n(Bonus 1)"]
    B1 --> B2["12. hybrid.py\n(Bonus 2)"]
    CLI --> B3["13. Incremental indexing\n(Bonus 3)"]
    CLI --> B4["14. cache.py\n(Bonus 4)"]
    CLI --> B5["15. api.py\n(Bonus 5)"]

    style M fill:#e94560,stroke:#1a1a2e,color:#fff
    style CLI fill:#e94560,stroke:#1a1a2e,color:#fff
    style B1 fill:#533483,stroke:#e94560,color:#fff
    style B2 fill:#533483,stroke:#e94560,color:#fff
    style B3 fill:#533483,stroke:#e94560,color:#fff
    style B4 fill:#533483,stroke:#e94560,color:#fff
    style B5 fill:#533483,stroke:#e94560,color:#fff
```

| Phase | What you build | What you can test |
|---|---|---|
| **1** | Models | `model.model_validate_json(...)` with sample data |
| **2** | Spans | Unit test: split/merge produce correct offsets, no gaps, all ≤ max_size |
| **3** | Chunkers | Feed a real `.py` / `.md` file, verify chunks are correct |
| **4** | Router | `chunk_file()` picks the right chunker |
| **5** | Indexer | Run on `data/raw/`, check chunk count, all ≤ 2000 chars |
| **6** | Tokenizer | `tokenize("AsyncLLMEngine")` → `["async", "llm", "engine", "asyncllmengine"]` |
| **7** | BM25 | Search a question, check sources make sense |
| **8** | Metrics | Recall@k against ground-truth dataset |
| **9** | Generator | Answer one question, check it's grounded |
| **10** | CLI | Full pipeline end-to-end |
| **11-15** | Bonuses | Each adds a feature on top of the working system |

---

## 10. Summary of Decisions to Make

Here's your **decision plate**. For each, pick an option (or tell me your
preference and we discuss).

| # | Decision | Options | My Default Pick |
|---|---|---|---|
| 1 | Python chunking | A: AST / B: Regex / C: Lines / D: Indent | **A** (AST + fallback) |
| 2 | Markdown chunking | A: Headers / B: Paragraphs / C: Sliding window | **A** (Headers + fallback) |
| 3 | Index format | A: JSON+pickle / B: JSON only / C: SQLite | **A** (simplest) |
| 4 | Lexical retrieval | A: BM25 / B: TF-IDF | **A** (BM25) |
| 5 | Tokenizer | A: Simple / B: Split / C: Split+join / D: +Stemming | **C** (split+keep joined) |
| 6 | Semantic model (B1) | all-MiniLM-L6-v2 / L12-v2 | **L6-v2** (smaller) |
| 7 | Vector storage (B1) | NumPy / FAISS | **NumPy** (simple) |
| 8 | Hybrid fusion (B2) | A: RRF / B: Linear / C: Re-rank | **A** (RRF) |
| 9 | Context budget | 4000 / 6000 / 8000 chars | **6000** |
| 10 | Incremental (B3) | A: Checksum / B: SQLite / C: Timestamp | **A** (checksum) |
| 11 | HTTP framework (B5) | FastAPI / Flask / stdlib | **FastAPI** |

---

> **Next step**: Tell me which choices you agree with, which you want to change,
> and which you want to discuss more. Then we start coding — one stage at a time,
> you understand every line before we move on.
