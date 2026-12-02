# Local Agent Routing Laboratory

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![NumPy](https://img.shields.io/badge/Simulation-Routing%20%26%20Voting-013243.svg)](https://numpy.org/)
[![Tests](https://img.shields.io/badge/Tests-unittest-238636.svg)](#verification)

A reproducible simulation and optional local-Ollama benchmark accompanying [`article.md`](./article.md). Compares **direct execution**, **3-way majority voting**, **revision pipelines**, and a **validation-trained task-type router** across `12,000` held-out tasks spanning `simple`, `parallel`, and `sequential` workloads (`lambda_per_call = 0.04`).

> **Scope note:** Offline simulation numbers are illustrative and do not establish real LLM performance. The optional Ollama harness (`live.py`) uses localhost JSON-schema calls and has not been exercised against a live server in preparing this repository.

---

## Key Measured Results (`results.json`, `n = 12,000`, `test_seed = 999`)

Validation-selected policy (`validation_seed = 123`): `simple → direct`, `parallel → pipeline`, `sequential → direct`.

### Overall Comparison

| Strategy | Accuracy | Mean calls / task | Calls per success |
| --- | ---: | ---: | ---: |
| `direct` | `65.8%` | `1.00` | `1.52` |
| `vote` (3-way majority) | `68.1%` | `3.00` | `4.40` |
| `pipeline` (revision) | `74.7%` | `3.00` | `4.02` |
| **`routed`** | **`77.1%`** | **`1.66`** | **`2.15`** |

- **Routed vs. Pipeline advantage:** `+2.38%` accuracy (`95%` bootstrap CI `[+1.76%, +3.03%]`) at `45%` fewer calls.

### Accuracy by Task Type

| Task type | `direct` | `pipeline` | `vote` | `routed` |
| --- | ---: | ---: | ---: | ---: |
| `simple` | `92.5%` | `83.3%` *(over-revision hurts)* | `98.2%` | `91.9%` (`1.14` calls) |
| `parallel` | `38.9%` | **`79.9%`** | `34.4%` *(voting hurts when $p < 0.5$)* | `73.5%` (`2.69` calls) |
| `sequential` | `66.0%` | `60.9%` | `71.8%` | `65.9%` (`1.15` calls) |

![Cost vs quality frontier across strategies](figures/cost_quality.png)

![Accuracy breakdown by task type](figures/quality_by_type.png)

![Revision probability dynamics](figures/revision.png)

---

## Quickstart

```bash
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python3 lab.py
```

### Optional: Native Local Ollama Benchmark (`live.py`)

With a local Ollama instance running an installed local tag (cloud features disabled):

```bash
python3 live.py --model YOUR_INSTALLED_LOCAL_MODEL --n 20
```

Outputs per-task accuracy, latency, and error counts to `live_results.json` using read-only in-memory arithmetic.

## Verification

```bash
python3 -m unittest -v
```

[`test_lab.py`](./test_lab.py) runs 5 unit tests covering simulation seed reproducibility, router dispatch and call accounting, validation policy fitting, strict ID validation (rejecting duplicates, out-of-range IDs, and booleans), and synthetic gold-label arithmetic.

## Files

| Path | Description |
| --- | --- |
| [`lab.py`](./lab.py) | Simulation of direct, vote, pipeline, and validation-trained routed strategies + plots |
| [`live.py`](./live.py) | Optional localhost Ollama JSON-schema benchmark harness |
| [`test_lab.py`](./test_lab.py) | Fast CPU unit test suite (5 tests) |
| [`results.json`](./results.json), [`run.log`](./run.log), [`tests.log`](./tests.log) | Recorded simulation metrics and logs |
| [`figures/`](./figures) | All 3 generated figures (`cost_quality.png`, `quality_by_type.png`, `revision.png`) |
| [`article.md`](./article.md) | Companion research tutorial |
