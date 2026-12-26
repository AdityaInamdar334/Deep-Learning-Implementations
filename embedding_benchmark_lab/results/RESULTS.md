# RTX 3060 6 GB Embedding, Hybrid RRF & Cross-Encoder Reranker Leaderboard

**Hardware:** NVIDIA GeForce RTX 3060 Laptop GPU (`6,144 MiB` total VRAM, `5,806 MiB` usable in CUDA, Compute Capability `sm_86`, Driver `595.112.07`, CUDA `13.2`, full AC power `AC=1`) · AMD Ryzen 7 5800H (16 logical CPUs) · Linux  
**Runtime Stack:** Python `3.11.18`, `torch==2.16.0+cu132`, `transformers==5.27.1`, `sentence-transformers==6.3.0`, `rank-bm25==0.2.2`, `accelerate==1.16.0`, `einops==0.8.2`, `numpy==2.4.6`, `ziglang==0.17.1` (`zig-cc` wrapper for Triton)  
**Benchmark Suite:** Deterministic **120-document / 75-query** 5-regime corpus committed in [`data/`](../data/) (`exact_lexical`, `semantic_paraphrase`, `technical_systems`, `numeric_financial`, `hard_negatives` × 15 queries each)  
**Total Evaluated Configurations:** **12 first-stage retrievers (`BM25` + 11 dense GPU models) + 11 Hybrid RRF pairings + Weighted RRF sweep + Matryoshka `768→64d` ablation + 3 cross-encoder rerankers**

---

## 1. Executive Summary: Completing the RTX 3060 OCR + ASR + RAG Trilogy

| Winning Role | Recommended Pipeline | Peak VRAM | Latency (p50) | `R@1` | `MRR@10` | `NDCG@10` |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| **#1 Overall Accuracy (74/75 #1!)** | `bge-large-en-v1.5` → **`bge-reranker-v2-m3`** | `882 + 1,314 MiB` | `11.2 + 86.7 ms` | **`0.9867`** | **`0.9933`** | **`0.9951`** |
| **#1 Accuracy / Latency Balance** | `bge-large-en-v1.5` → **`bge-reranker-base`** | `882 + 790 MiB` | `11.2 + 32.3 ms` | **`0.9733`** | **`0.9794`** | **`0.9842`** |
| **#1 Single-Stage Dense (Tie)** | **`bge-large-en-v1.5`** / **`e5-large-v2`** | `882 MiB` | `11.2 ms` (`301–306 doc/s`) | **`0.9467`** | **`0.9733`** | **`0.9803`** |
| **#1 Small/Fast Dense (`33M` Giant-Killer)** | **`e5-small-v2`** *(384d, 732 MB/1M FP16)* | **`340 MiB`** | **`6.39 ms`** (`1,903 doc/s`) | **`0.9200`** | **`0.9519`** | **`0.9638`** |
| **#1 Zero-VRAM Lexical + Ultra-Fast Rerank** | `bm25-okapi` → **`ms-marco-MiniLM-L-6-v2`** | **`0 + 258 MiB`** | **`0.15 + 7.92 ms`** | **`0.9600`** | **`0.9644`** | **`0.9667`** |
| **#1 Ultra-Light Edge Bi-Encoder** | **`all-MiniLM-L6-v2`** *(22.7M, 384d)* | **`312 MiB`** | **`3.71 ms`** (`3,274 doc/s`) | `0.8800` | `0.9260` | `0.9414` |

---

## 2. First-Stage Retriever Leaderboard (12 Models, Sorted by NDCG@10)

| Model | Params | Dim | 1M FP16 RAM | Docs/s | Query p50/p95 (ms) | Peak VRAM (MiB) | Peak RSS (MB) | `R@1` | `R@5` | `R@10` | `MRR@10` | `NDCG@10` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`bge-large-en-v1.5`** | 335.1M | 1024 | 1,953 MB | 305.9 | 11.16 / 12.32 | 882 | 2,424 | **0.9467** | 1.0000 | 1.0000 | **0.9733** | **0.9803** |
| **`e5-large-v2`** | 335.1M | 1024 | 1,953 MB | 301.2 | 11.20 / 12.04 | 882 | 2,423 | **0.9467** | 1.0000 | 1.0000 | **0.9733** | **0.9803** |
| **`bge-m3`** | 567.8M | 1024 | 1,953 MB | 319.8 | 11.71 / 13.05 | 1,334 | 4,776 | **0.9333** | 1.0000 | 1.0000 | **0.9627** | **0.9721** |
| **`e5-small-v2`** | 33.4M | 384 | **732 MB** | 1,903.1 | 6.39 / 7.01 | 340 | 2,009 | **0.9200** | 0.9867 | 1.0000 | **0.9519** | **0.9638** |
| **`gte-modernbert-base`** | 149.0M | 768 | 1,465 MB | 479.7 | 12.45 / 13.02 | 574 | 2,170 | **0.9333** | 0.9733 | 0.9867 | **0.9528** | **0.9610** |
| **`bge-base-en-v1.5`** | 109.5M | 768 | 1,465 MB | 958.4 | 6.20 / 6.85 | 484 | 2,014 | **0.9067** | 1.0000 | 1.0000 | **0.9467** | **0.9603** |
| **`qwen3-embedding-0.6b`** | 595.8M | 1024 | 1,953 MB | 120.7 | 25.28 / 26.03 | 1,374 | 2,391 | **0.8933** | 1.0000 | 1.0000 | **0.9444** | **0.9589** |
| **`e5-base-v2`** | 109.5M | 768 | 1,465 MB | 837.4 | 6.60 / 7.01 | 484 | 2,127 | **0.8933** | 0.9867 | 1.0000 | **0.9356** | **0.9517** |
| **`nomic-embed-text-v1.5`** | 136.7M | 768 | 1,465 MB | 629.5 | 8.89 / 9.61 | 622 | 2,071 | **0.8933** | 0.9867 | 0.9867 | **0.9338** | **0.9472** |
| **`all-MiniLM-L6-v2`** | 22.7M | 384 | **732 MB** | **3,273.6** | **3.71 / 4.23** | **312** | 1,945 | **0.8800** | 0.9867 | 0.9867 | **0.9260** | **0.9414** |
| **`bge-small-en-v1.5`** | 33.4M | 384 | **732 MB** | 1,995.9 | 6.36 / 7.13 | 340 | 1,953 | **0.8800** | 0.9600 | 0.9733 | **0.9133** | **0.9281** |
| **`bm25-okapi`** *(CPU)* | CPU | — | — | **62,390.8** | **0.15 / 0.20** | **0** | **12** | **0.8533** | 0.9600 | 0.9600 | **0.9011** | **0.9162** |

### Per-Regime `NDCG@10` Breakdown

| Model | `exact_lexical` | `semantic_paraphrase` | `technical_systems` | `numeric_financial` | `hard_negatives` |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `bge-large-en-v1.5` | 0.9508 | **1.0000** | 0.9754 | **1.0000** | 0.9754 |
| `e5-large-v2` | **0.9754** | 0.9754 | 0.9754 | **1.0000** | 0.9754 |
| `bge-m3` | **0.9754** | 0.9099 | **1.0000** | **1.0000** | 0.9754 |
| `e5-small-v2` | **0.9754** | 0.8684 | 0.9754 | **1.0000** | **1.0000** |
| `gte-modernbert-base` | 0.9298 | 0.9087 | 0.9667 | **1.0000** | **1.0000** |
| `bge-base-en-v1.5` | 0.9421 | 0.9421 | 0.9508 | **1.0000** | 0.9667 |
| `qwen3-embedding-0.6b` | 0.9508 | 0.9508 | 0.9508 | 0.9754 | 0.9667 |
| `e5-base-v2` | **0.9754** | 0.8325 | 0.9754 | **1.0000** | 0.9754 |
| `nomic-embed-text-v1.5` | 0.9508 | 0.8345 | 0.9754 | 0.9754 | **1.0000** |
| `all-MiniLM-L6-v2` | 0.8595 | 0.8966 | 0.9754 | **1.0000** | 0.9754 |
| `bge-small-en-v1.5` | 0.8175 | 0.8478 | 0.9754 | **1.0000** | **1.0000** |
| `bm25-okapi` | 0.9508 | 0.7754 | 0.9754 | 0.9128 | 0.9667 |

---

## 3. Two-Stage Reranking & Hybrid RRF Results

| Pipeline | Rerank p50/p95 (ms / 20 docs) | Rerank VRAM (MiB) | `R@1` | `R@5` | `R@10` | `MRR@10` | `NDCG@10` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `bge-large-en-v1.5` → **`bge-reranker-v2-m3`** | 86.72 / 99.45 | 1,314 | **0.9867** | **1.0000** | **1.0000** | **0.9933** | **0.9951** |
| `rrf(bm25+bge-large-en-v1.5)` → **`bge-reranker-v2-m3`** | 86.79 / 97.57 | 1,314 | **0.9733** | **1.0000** | **1.0000** | **0.9833** | **0.9875** |
| `bge-large-en-v1.5` → **`bge-reranker-base`** | 32.33 / 33.93 | 790 | **0.9733** | 0.9867 | **1.0000** | **0.9794** | **0.9842** |
| `rrf(bm25+bge-large-en-v1.5)` → **`bge-reranker-base`** | 32.25 / 34.04 | 790 | **0.9733** | 0.9867 | **1.0000** | **0.9793** | **0.9840** |
| `bge-large-en-v1.5` → **`ms-marco-MiniLM-L-6-v2`** | 7.84 / 8.80 | 258 | 0.9467 | 0.9867 | **1.0000** | 0.9661 | 0.9744 |
| `rrf(bm25+bge-large-en-v1.5)` → **`ms-marco-MiniLM-L-6-v2`** | 7.48 / 8.54 | 258 | 0.9467 | 0.9867 | 0.9867 | 0.9644 | 0.9702 |
| `bm25-okapi` → **`bge-reranker-v2-m3`** | 86.18 / 96.75 | 1,314 | **0.9600** | 0.9733 | 0.9733 | **0.9667** | **0.9684** |
| `bm25-okapi` → **`bge-reranker-base`** | 31.89 / 34.62 | 790 | **0.9600** | 0.9733 | 0.9733 | **0.9644** | **0.9667** |
| `bm25-okapi` → **`ms-marco-MiniLM-L-6-v2`** | **7.92 / 9.59** | **258** | **0.9600** | 0.9733 | 0.9733 | **0.9644** | **0.9667** |
| `rrf(bm25+bge-large-en-v1.5)` *(no reranker)* | — | 0 | 0.8933 | 0.9867 | 1.0000 | 0.9363 | 0.9522 |

### Weighted RRF Sweep (`bm25-okapi` vs. `bge-large-en-v1.5`, `k=60`)

| Weights `(w_bm25, w_dense)` | `R@1` | `MRR@10` | `NDCG@10` | `exact_lexical` | `semantic_paraphrase` |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `(0.0, 1.0)` *(pure dense)* | **0.9467** | **0.9733** | **0.9803** | 0.9508 | **1.0000** |
| `(0.2, 0.8)` | 0.9333 | 0.9589 | 0.9691 | **0.9754** | 0.9191 |
| `(0.3, 0.7)` | 0.9200 | 0.9519 | 0.9638 | **0.9754** | 0.8930 |
| `(0.5, 0.5)` *(default RRF)* | 0.8933 | 0.9363 | 0.9522 | **0.9754** | 0.8930 |
| `(0.7, 0.3)` | 0.8933 | 0.9256 | 0.9376 | **0.9754** | 0.8333 |
| `(1.0, 0.0)` *(pure BM25)* | 0.8533 | 0.9011 | 0.9162 | 0.9508 | 0.7754 |

---

## 4. Matryoshka Dimension Truncation (`nomic-embed-text-v1.5`)

| Dim | 1M FP32 RAM | 1M FP16 RAM | 1M INT8 RAM | `R@1` | `R@5` | `MRR@10` | `NDCG@10` |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **768** | 2,930 MB | 1,465 MB | 732 MB | 0.9067 | 0.9867 | 0.9382 | **0.9504** |
| **512** | 1,953 MB | 977 MB | 488 MB | 0.8800 | 0.9733 | 0.9222 | **0.9384** |
| **256** | 977 MB | 488 MB | 244 MB | 0.8400 | 0.9733 | 0.8887 | **0.9097** |
| **128** | 488 MB | 244 MB | 122 MB | 0.7467 | 0.9600 | 0.8242 | **0.8580** |
| **64** | 244 MB | 122 MB | 61 MB | 0.7200 | 0.8933 | 0.7827 | **0.8188** |

*(Note: slight delta between `768d` MRL `0.9504` and base `0.9472` comes from `float32` L2 re-normalization after casting from `bfloat16` embeddings.)*

---

## 5. Key Engineering Findings & Qualitative Audit

1. **The Unweighted RRF Trap (All 11/11 Dense Models Regressed):** Adding unweighted `RRF(BM25 + Dense, k=60)` **lowered overall `NDCG@10` for every single dense model** (`-0.0010` on `all-MiniLM-L6-v2` down to `-0.0345` on `e5-large-v2`). The weighted sweep explains why: BM25 lifted `exact_lexical` (`0.9508 → 0.9754`), but because BM25 missed `semantic_paraphrase` (`0.7754`), even a `0.2` lexical weight demoted rank-1 dense paraphrase hits (`1.0000 → 0.9191`). **Production rule:** Only use naive RRF when reranking will recover the rank order—otherwise tune `w_bm25` or route lexical ID queries separately.
2. **A Weak Reranker Can Hurt a Strong Bi-Encoder:** Reranking `bge-large-en-v1.5` with `ms-marco-MiniLM-L-6-v2` (`7.8 ms`) **regressed `NDCG@10` (`0.9803 → 0.9744`)** by breaking 3 semantic paraphrase queries (`q-sem-04`, `q-sem-10`, `q-sem-11`) that `bge-large` had nailed at #1. Conversely, pairing **`bm25-okapi` → `ms-marco-MiniLM-L-6-v2`** jumped `R@1` from **`0.8533 → 0.9600` (`+10.7 pp`)** in just `7.9 ms` and `258 MiB` VRAM—a killer zero-vector-index architecture!
3. **`bge-large-en-v1.5` → `bge-reranker-v2-m3` Missed Only 1 of 75 Queries at Rank 1:** Its sole miss was `q-hn-13` (*"why does Qwen3-VL NOT suffer the SigLIP2 uint8 patch_embedding bug"*), placing gold `hn-020` at rank #2 right behind its sibling `hn-019` (the LFM2.5-VL SigLIP2 rule). Every other query across all 5 regimes ranked #1 (`74/75` `R@1`, **`0.9951` `NDCG@10`**).
4. **4th Upstream `transformers 5.x` Compatibility Bug Caught (`nomic-embed-text-v1.5`):** `NomicBertModel.forward` calls `self.get_extended_attention_mask(...)`, which was removed in `transformers 5.x`. A 10-line runtime method shim in [`embed_worker.py`](../embed_worker.py) restored full BF16 inference with zero accuracy loss.
5. **`e5-small-v2` (`33.4M`, `340 MiB`) Punches Way Above Its Weight:** At **`0.9638` `NDCG@10`**, `1,903 docs/s`, and `732 MB` per 1M FP16 vectors, `e5-small-v2` outperformed `bge-base` (`109M`), `e5-base` (`109M`), `gte-modernbert-base` (`149M`), `nomic-embed-text-v1.5` (`137M`), and `qwen3-embedding-0.6b` (`596M`) on this technical English corpus.
6. **Practical Scope Note:** This 120-doc / 75-query corpus is intentionally sharp and domain-rich (matching our OCR/ASR/RAG stack) to expose failure modes clearly. Treat absolute scores as controlled head-to-head diagnostics rather than replacements for large-scale MTEB/BEIR evaluations.
