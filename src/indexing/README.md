# Indexing & Simple BM25 (From Scratch)

This folder starts with the core idea of indexing:
1. **`index.json`** holds `List[MinimalSource]` (`file_path`, `first_character_index`, `last_character_index`) — **no raw text**.
2. **`bm25.pkl`** holds our `SimpleBM25` object — word counts per chunk + IDF weights, aligned 1-to-1 with `index.json`.

---

## 1. How `SimpleBM25` & `index.json` Work Together (Colored Mermaid)

```mermaid
flowchart LR
    subgraph IndexTime["1. Build Once"]
        C["Chunks as tokens\n[['import','os'], ['def','load','lora']]"] --> B["SimpleBM25\n• doc_freqs (word counts)\n• idf (word rarity)"]
        S["MinimalSource list\n[a.py 0:320, a.py 320:890]"] --> J["index.json\n(no text!)"]
        B --> P["bm25.pkl"]
    end

    subgraph SearchTime["2. Search Per Query"]
        Q["Query tokens\n['load', 'lora']"] --> G["bm25.get_scores()\n[0.0, 8.7]"]
        P --> G
        G --> W["Best index: 1"]
        W --> L["sources[1] -> a.py 320:890"]
        J --> L
    end

    style IndexTime fill:#1a1a2e,stroke:#e94560,color:#eee
    style SearchTime fill:#0f3460,stroke:#00d2ff,color:#eee
    style P fill:#533483,stroke:#e94560,color:#fff
    style J fill:#533483,stroke:#e94560,color:#fff
```

---

## 2. Parallel-Array Alignment (ASCII)

```
  index.json (sources)               bm25.pkl (SimpleBM25)
  ┌───┬────────────────────────┐     ┌───┬────────────────────────────────┐
  │ 0 │ a.py [0 : 320]         │ <-> │ 0 │ {"import": 1, "os": 1}         │
  │ 1 │ a.py [320 : 890]       │ <-> │ 1 │ {"def": 1, "load": 1, "lora":3}│
  └───┴────────────────────────┘     └───┴────────────────────────────────┘
                                                  │
  bm25.get_scores(["load", "lora"])  ──▶  [0.0, 8.7]
                                                 ▲
                                                 └── index 1 wins -> sources[1]
```

---

## 3. How `SimpleBM25` Turns Words Into One Number

Inside `src/indexing/bm25.py`:
- **`doc_freqs[i]`**: word count dictionary for chunk `i` (e.g. `{"lora": 3, "load": 1}`).
- **`idf[word]`**: rarity weight — `log((N - df + 0.5) / (df + 0.5) + 1)`. Words in few chunks score high; words in every chunk score near `0`.
- **`norm`**: penalizes very long chunks (`1 - b + b * (doc_len / avgdl)`).
- **`get_scores(query_tokens)`**: for each chunk `i`, sums `idf * (tf * (k1 + 1)) / (tf + k1 * norm)` across all matching query words → **one float per chunk**.
