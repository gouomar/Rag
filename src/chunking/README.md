# Chunking Module

Turns a source file's text into a list of **`Span`s** (`Tuple[int, int]`, i.e., `(start, end)` character offsets) where **no span exceeds `max_chunk_size`** (2000 chars by default) and **no character is lost**.

---

## 1. How Everything Works Together

```
  file text (str)
        │
        ▼
  python_chunker.py
   1. Walk lines, record offsets where line starts with def / async def / class
   2. Keep sections <= max_chunk_size; split oversized ones via spans.split_by_lines()
   3. Glue tiny adjacent spans via spans.merge_spans()
        │
        ▼
  List[Span]  ──▶ Indexer slices text[s:e] in RAM for BM25/vectors,
                  and persists only MinimalSource(path, s, e)
```

- **`spans.py`** — Pure character-offset math (`split_by_lines`, `merge_spans`). Knows nothing about Python or Markdown.
- **`python_chunker.py`** — Scans lines for `def `, `async def `, and `class `, then delegates splitting and merging to `spans.py`.
- **`__init__.py`** — Public entry point (`chunk_python`, and later the `chunk_file` router).

---

## 2. Core Design Trick: Work with Spans, Not Strings

Instead of slicing and copying strings repeatedly (which wastes memory and causes off-by-one bugs in `first_character_index` / `last_character_index`), every step passes around **`Span = Tuple[int, int]`**.

This guarantees two invariants by construction:
1. **Contiguous & lossless:** Every span touches the next (`spans[i][1] == spans[i+1][0]`), starting at `0` and ending at `len(text)`.
2. **Size-bounded:** Every span satisfies `end - start <= max_chunk_size` before `merge_spans` runs, and `merge_spans` only merges when `end - prev_start <= max_chunk_size`.

---

## 3. Syntax & Logic Explained

### Line-Scan Cut Points (`chunk_python`)
```python
cuts: List[int] = [0]
pos = 0
for line in text.splitlines(keepends=True):
    if pos > 0 and line.lstrip(" \t").startswith(_PREFIXES):
        cuts.append(pos)
    pos += len(line)
cuts.append(len(text))
```
- **`splitlines(keepends=True)`:** Keeps `\n` / `\r\n` attached to each line so `pos += len(line)` tracks the exact character index in `text`.
- **`line.lstrip(" \t")`:** Strips leading spaces/tabs so both top-level functions (`def foo():`) and indented class methods (`    def bar(self):`) are caught.
- **`startswith(_PREFIXES)`:** Tuple argument `("def ", "async def ", "class ")` checks all three prefixes in one call — no `re` or `ast` needed, and broken Python syntax never crashes.
- **`pos > 0`:** `cuts` already starts with `[0]`. Without `pos > 0`, a file starting with `def main():` on line 1 would make `cuts = [0, 0, ...]`, creating an empty `(0, 0)` span.

### `zip(cuts, cuts[1:])` — Pairwise Segments
```python
for start, end in zip(cuts, cuts[1:]):
```
Pairs each cut point with the next one: `[0, 18, 50, 75]` becomes `(0, 18), (18, 50), (50, 75)`.

### Oversized Single Lines (`split_by_lines`)
If a single line is longer than `max_chunk_size` (e.g., minified code), `while (pos - cur) > max_size:` hard-cuts it every `max_chunk_size` characters so the 2000-char limit is never violated.
