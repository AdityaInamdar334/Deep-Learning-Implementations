# Local Specialist Agents: A Research Laboratory

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![Typed Handoffs](https://img.shields.io/badge/Boundaries-Immutable%20Receipts-013243.svg)](./workflow.py)
[![Tests](https://img.shields.io/badge/Tests-unittest-238636.svg)](#verification)

A transparent, CPU-only research laboratory accompanying [`article.md`](./article.md). Isolates three mechanisms behind specialist multi-agent architectures: **tool-catalog candidate filtering** (`12,000` synthetic requests × `4` catalog sizes × `4` strategies = `192,000` correlated comparisons), **isolated vs. full logical context accounting**, and **tamper-checked typed handoffs** (`Evidence` → `Analysis` → report) — plus an optional localhost Ollama tool-selection harness ([`live.py`](./live.py)).

> **Scope note:** The offline simulation uses synthetic Gaussian scores (`seed = 42`) and assumed logical token counts — it is **not** a real LLM benchmark. The optional live adapter tests schema-constrained tool selection only (no tool execution) and was syntax-checked without live model runs.

---

## Key Measured Results (`results.json`, `n = 12,000`)

### 1. Tool-Catalog Filtering Across Catalog Sizes

Comparing `full` catalog, `top1` router (`86.1%` recall), `top2` router (`97.6%` recall), and `oracle` domain filter (`100%` recall):

| Total tools (per role) | `full` | `top1` | `top2` | `oracle` *(upper bound)* |
| --- | ---: | ---: | ---: | ---: |
| 6 tools (`2/role`) | `71.4%` | `73.4%` | **`75.2%`** | `84.9%` |
| 12 tools (`4/role`) | `56.8%` | `59.7%` | **`60.2%`** | `69.0%` |
| 24 tools (`8/role`) | `44.6%` | `46.9%` | **`47.2%`** | `54.1%` |
| 48 tools (`16/role`) | `33.4%` | `35.3%` | **`35.4%`** | `41.0%` |

*(Accuracy decomposes exactly as `candidate_recall × conditional_accuracy`.)*

![Tool selection accuracy vs catalog size](figures/tool_selection.png)

![Router recall vs conditional accuracy tradeoff](figures/router.png)

### 2. Logical Context Accounting (`prompt_accounting()`)

| Context strategy | Logical tokens | Reduction |
| --- | ---: | ---: |
| Shared full history (`full`) | `15,780` | — |
| **Isolated specialist handoffs (`isolated`)** | **`4,130`** | **`73.8%` saved** |

![Logical context token accounting](figures/context.png)

---

## Quickstart

```bash
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python3 lab.py
python3 workflow.py
```

### Optional: Live Ollama Tool-Choice Smoke Test (`live.py`)

With a local Ollama server running an installed local instruction model:

```bash
python3 live.py --model YOUR_INSTALLED_MODEL --repeats 3
```

Logs per-request tool choices, timings, returned token counters, and errors to `live_results.json` without executing any selected tool.

## Verification

```bash
python3 -m unittest -v
```

[`test_lab.py`](./test_lab.py) runs 6 unit tests covering end-to-end report generation, tamper detection on immutable `Evidence` and `Analysis` receipts, unknown-route rejection, oracle recall invariants (`accuracy <= candidate_recall`), and logical token accounting (`15,780` vs. `4,130`).

## Files

| Path | Description |
| --- | --- |
| [`lab.py`](./lab.py) | Tool-filtering simulation, context accounting, and figure generation |
| [`workflow.py`](./workflow.py) | Bounded deterministic workflow with tamper-checked `Evidence` / `Analysis` receipts |
| [`live.py`](./live.py) | Optional localhost Ollama schema-constrained tool-selection harness |
| [`test_lab.py`](./test_lab.py) | Fast CPU unit test suite (6 tests) |
| [`results.json`](./results.json), [`run.log`](./run.log), [`tests.log`](./tests.log) | Recorded simulation outputs and test logs |
| [`figures/`](./figures) | All 3 generated plots (`tool_selection.png`, `router.png`, `context.png`) |
| [`article.md`](./article.md) | Companion technical write-up and exercises |
