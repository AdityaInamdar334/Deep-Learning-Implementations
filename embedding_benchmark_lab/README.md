# RTX 3060 6 GB Embedding, Hybrid RRF & Cross-Encoder Reranker Lab

Reproducible hardware benchmark completing the **OCR + ASR + RAG** RTX 3060 6 GB trilogy across **12 first-stage retrievers** (`BM25` + 11 dense GPU models), **all 11 `BM25 + Dense` Hybrid RRF pairings**, a **Weighted RRF sweep**, a **Matryoshka `768→64d` truncation ablation**, and **3 cross-encoder rerankers**.

---

## Headline Results

Full leaderboards, per-regime breakdowns, Matryoshka curve, weighted RRF sweep, and qualitative error audit live in [`results/RESULTS.md`](./results/RESULTS.md) and [`results/summary.md`](./results/summary.md).

| Role | Pipeline | Peak VRAM | Latency (p50) | `R@1` | `MRR@10` | `NDCG@10` |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| **#1 Overall (74/75 #1)** | `bge-large-en-v1.5` → `bge-reranker-v2-m3` | `882 + 1,314 MiB` | `11.2 + 86.7 ms` | **`0.9867`** | **`0.9933`** | **`0.9951`** |
| **#1 Balance** | `bge-large-en-v1.5` → `bge-reranker-base` | `882 + 790 MiB` | `11.2 + 32.3 ms` | **`0.9733`** | **`0.9794`** | **`0.9842`** |
| **#1 Single-Stage Dense** | `bge-large-en-v1.5` / `e5-large-v2` | `882 MiB` | `11.2 ms` | **`0.9467`** | **`0.9733`** | **`0.9803`** |
| **#1 Fast/Small Dense** | `e5-small-v2` (`33.4M`, `384d`) | **`340 MiB`** | **`6.39 ms`** | **`0.9200`** | **`0.9519`** | **`0.9638`** |
| **#1 Zero-Vector-Index** | `bm25-okapi` → `ms-marco-MiniLM-L-6-v2` | **`0 + 258 MiB`** | **`0.15 + 7.92 ms`** | **`0.9600`** | **`0.9644`** | **`0.9667`** |

### Key Takeaways

1. **Unweighted `RRF(BM25 + Dense)` hurt all 11/11 dense models** (`-0.0010` to `-0.0345` NDCG@10) because BM25 lagged on paraphrases (`0.7754` vs `1.0000`).
2. **Don't blindly pair a weak reranker with a strong bi-encoder:** `ms-marco-MiniLM-L-6-v2` boosted `BM25` by **`+10.7 pp` R@1**, yet *regressed* `bge-large-en-v1.5` (`0.9803 → 0.9744`).
3. **Caught & fixed a `transformers 5.x` custom-code bug in `nomic-embed-text-v1.5`** (`NomicBertModel` calling removed `get_extended_attention_mask()`), unlocking its full `768→64d` Matryoshka curve.

---

## Reproducing the Benchmark

```bash
python3.11 -m venv .venv
.venv/bin/pip install -r requirements.txt
# Optional on gcc-less Linux for Triton kernels:
printf '#!/bin/sh\nexec "%s/bin/python" -m ziglang cc "$@"\n' "$(pwd)/.venv" > .venv/bin/zig-cc
chmod +x .venv/bin/zig-cc

# Dataset is already committed in data/, or regenerate deterministically:
.venv/bin/python build_dataset.py

# Full 12-retriever + Hybrid RRF + 3-reranker benchmark
.venv/bin/python bench.py --out-root results
.venv/bin/python summarize.py --root results > results/summary.md
```

---

## Files in This Lab

- [`build_dataset.py`](./build_dataset.py) — Deterministic generator for [`data/corpus.jsonl`](./data/corpus.jsonl) (`120` docs) and [`data/queries.jsonl`](./data/queries.jsonl) (`75` queries across 5 regimes).
- [`metrics.py`](./metrics.py) — Exact `Recall@k`, `MRR@10`, `NDCG@10`, `rrf_fuse`, and 1M-vector index memory calculator.
- [`embed_worker.py`](./embed_worker.py) — Isolated single-model CPU/GPU retriever worker with `zig-cc`, `nomic` `transformers 5.x` shim, and Matryoshka truncation sweep.
- [`rerank_worker.py`](./rerank_worker.py) — Isolated cross-encoder reranker worker over top-20 candidate pools.
- [`bench.py`](./bench.py) — Orchestrator with `psutil` RSS + `nvidia-smi` VRAM polling and Hybrid RRF evaluation.
- [`summarize.py`](./summarize.py) — Markdown leaderboard generator.
- [`results/RESULTS.md`](./results/RESULTS.md) — Complete leaderboards, ablations, and qualitative failure audit.
