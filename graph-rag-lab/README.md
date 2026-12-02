# Graph Retrieval: Evidence Paths Laboratory

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-TF--IDF-F7931E.svg)](https://scikit-learn.org/)
[![Tests](https://img.shields.io/badge/Tests-unittest-238636.svg)](#verification)

A CPU-only retrieval-completeness laboratory accompanying [`article.md`](./article.md). Evaluates **single-query TF-IDF (`top-5`)**, **iterative per-hop retrieval**, **directed gold-graph traversal**, and **20% edge-dropout graph traversal (`graph_drop20`)** across `1,200` synthetic multi-hop queries (`10` seeds × `30` disjoint 4-hop chains, `300` queries per depth $h \in \{1, 2, 3, 4\}$).

> **Scope note:** This is a controlled retrieval-completeness benchmark, not an end-to-end LLM or dense-embedding evaluation. Iterative retrieval and graph traversal use the known relation plan and gold triples rather than learned extraction; synthetic questions within each chain are not independent, so reported means are descriptive.

---

## Key Measured Results (`results.json`, 10 Seeds / 1,200 Queries)

### Complete Evidence Path Recovery (%)

| Method | 1-hop | 2-hop | 3-hop | 4-hop |
| --- | ---: | ---: | ---: | ---: |
| Single-query TF-IDF (`top-5`) | `100.0%` | `13.3%` | `6.7%` | **`0.0%`** |
| **Iterative per-hop retrieval** | `100.0%` | `100.0%` | `100.0%` | **`100.0%`** |
| **Directed graph traversal (gold)** | `100.0%` | `100.0%` | `100.0%` | **`100.0%`** |
| Graph traversal (`20%` edge drop, $\approx 0.8^h$) | `77.0%` | `60.0%` | `49.0%` | `39.3%` |

### Partial Evidence Recall (%)

| Method | 1-hop | 2-hop | 3-hop | 4-hop |
| --- | ---: | ---: | ---: | ---: |
| Single-query TF-IDF (`top-5`) | `100.0%` | `56.7%` | `37.8%` | `28.3%` |
| Iterative per-hop retrieval | `100.0%` | `100.0%` | `100.0%` | `100.0%` |
| Directed graph traversal (gold) | `100.0%` | `100.0%` | `100.0%` | `100.0%` |
| Graph traversal (`20%` edge drop) | `77.0%` | `60.0%` | `49.0%` | `39.3%` |

*(Because `traverse()` returns evidence only for complete paths, recall equals completeness for `graph_drop20`.)*

![Complete evidence path recovery across hop depth](figures/complete.png)

![Partial evidence recall across hop depth](figures/recall.png)

---

## Quickstart

```bash
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python3 lab.py
```

## Verification

```bash
python3 -m unittest -v
```

[`test_lab.py`](./test_lab.py) runs 5 unit tests verifying gold-graph path recovery across all queries, missing-node handling, strict edge directionality, strict predicate matching, and partial-recall vs. completeness metrics.

## Extensions

Add distractor branches, entity aliases, conflicting relations, or a dense-embedding baseline; compare equal evidence budgets and log retrieval calls and compute separately.

## Files

| Path | Description |
| --- | --- |
| [`lab.py`](./lab.py) | Multi-hop corpus generator, TF-IDF/iterative/graph retrievers, and plotting |
| [`test_lab.py`](./test_lab.py) | Fast CPU unit test suite (5 tests) |
| [`results.json`](./results.json) | Summary and all 4,800 method–query observations |
| [`run.log`](./run.log) & [`tests.log`](./tests.log) | Reference execution and test logs |
| [`figures/`](./figures) | Generated plots (`complete.png`, `recall.png`) |
| [`article.md`](./article.md) | Companion technical essay |
