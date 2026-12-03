# RAG Retrieval: Representation, Chunking & Context Budgets Lab

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![scikit-learn](https://img.shields.io/badge/Retrievers-BM25%20%7C%20TF--IDF%20%7C%20LSA-F7931E.svg)](https://scikit-learn.org/)
[![Tests](https://img.shields.io/badge/Tests-unittest-238636.svg)](#verification)

An executable CPU research laboratory accompanying [`article.md`](./article.md). Evaluates **word TF-IDF**, **char TF-IDF**, **48-dim LSA**, and **BM25** across `32` chunking/representation settings (`16/32/64/128` words × `0%/25%` overlap) and `7` context budgets (`k ∈ {1, 2, 5, 10}` and delivered words `∈ {64, 128, 256}`) on `576` source-span-annotated questions (`129,024` measurement rows), paired with an **exact bitmask-DP feasibility oracle** ([`oracle.py`](./oracle.py)) and a **paired document bootstrap** ([`compare.py`](./compare.py)).

> **Scope note:** The core CPU benchmark evaluates classical retrievers on synthetic corpora with half-open source-coordinate annotations; it is **not** a pretrained embedding benchmark. An optional local-only `sentence-transformers` adapter is provided in [`neural.py`](./neural.py) (syntax-checked, not run here).

---

## Key Measured Results (`results.json`, `oracle.json`, `comparison.json`)

### The Budget Reversal (Distributed Evidence, BM25, Zero Overlap)

| Chunk size | Fixed `k = 5` complete | Fixed `128`-word budget complete | Exact bitmask-DP oracle (`128` words) |
| ---: | ---: | ---: | ---: |
| `16` words | `37.15%` | `37.15%` | `100.00%` |
| **`32` words** | — | **`68.75%`** | `100.00%` |
| `64` words | **`91.32%`** | **`1.04%`** | **`90.97%`** *(ranking/packing headroom)* |
| `128` words | — | — | `53.13%` |

- **Paired 32w vs. 64w BM25 contrast at 128 delivered words (`comparison.json`):** **`+67.71%`** (`95%` conditional percentile interval **`[+62.50%, +73.26%]`** across seeds `[+73.96%, +61.46%, +67.71%]`).
- **Overlap tradeoff at 128 words:** `25%` overlap helps `16`-word windows but hurts `32`-word windows because it changes both the chunk inventory and duplicate-word packing cost.

![Full factorial retrieval grid](figures/01_factorial_grid.png)

![Descriptive factor effects](figures/02_effects.png)

![Observed retrieval vs exact bitmask-DP oracle](figures/03_oracle.png)

![Retrieval depth and budget curves](figures/04_depth.png)

![Delivered word cost vs completeness](figures/05_cost.png)

---

## Quickstart

```bash
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python3 -m unittest -v
python3 lab.py
python3 oracle.py
python3 compare.py
python3 figures.py
```

*(Set `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1` to match the recorded run's thread configuration.)*

### Optional: Pretrained Embedding Adapter (`neural.py`)

```bash
pip install sentence-transformers
python3 neural.py --model /path/to/e5-small-v2 --query-prefix 'query: ' --passage-prefix 'passage: '
```

## Verification

[`test_lab.py`](./test_lab.py) runs 8 unit tests covering chunk source-offset math, partial span coverage, duplicate-chunk idempotence, document-ID isolation, strict prefix word budgets, exact bitmask-DP oracle costs (`chunks` and `words`), lexical scorer ordering, and monotonicity.

## Files

| Path | Description |
| --- | --- |
| [`lab.py`](./lab.py) | Corpus generator, chunker, 4 classical retrievers, and 129,024-row factorial sweep |
| [`oracle.py`](./oracle.py) | Exact bitmask-DP minimum-cost evidence coverage oracle |
| [`compare.py`](./compare.py) | Paired within-corpus document bootstrap (`32w` vs `64w` BM25 at `128w`) |
| [`figures.py`](./figures.py) | Regenerates all 5 publication PNGs |
| [`neural.py`](./neural.py) | Optional local-only `sentence-transformers` adapter |
| [`test_lab.py`](./test_lab.py) | Fast CPU unit test suite (8 tests) |
| [`results.json`](./results.json), [`oracle.json`](./oracle.json), [`comparison.json`](./comparison.json), [`query_results.jsonl.gz`](./query_results.jsonl.gz) | Saved factorial, oracle, bootstrap, and per-query results |
| [`figures/`](./figures) | All 5 generated figures (`01_factorial_grid.png` – `05_cost.png`) |
| [`article.md`](./article.md) | Companion technical write-up |
