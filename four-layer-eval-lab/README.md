# Four-Layer Evaluation Laboratory

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![pytest](https://img.shields.io/badge/Tests-7%20layered%20checks-238636.svg)](#verification)
[![CI Gate](https://img.shields.io/badge/Gate-Fail--Closed-red.svg)](#key-measured-results-resultsjson)

An offline, synthetic fault-injection evaluation harness accompanying [`article.md`](./article.md). Uses a mock 30-day refund assistant (`100` cases × `10` draws per variant) to demonstrate why **Layer 1 structural checks** and **Layer 2 lexical similarity** miss policy reversals that **Layer 3 deterministic policy oracles, paired case-level bootstraps, and judge calibration** catch — backed by a **Layer 4 authorization gate** and fail-closed CI script ([`gate.py`](./gate.py)).

> **Scope note:** This measures the evaluation harness itself under synthetic fault injection, **not** a real language model or production traffic. No API, GPU, or human annotations are required.

---

## Key Measured Results (`results.json`)

### 1. Four-Layer Regression Detection (`100` Cases × `10` Paired Draws)

| Metric | Layer | Baseline | Candidate | Signal |
| --- | :---: | ---: | ---: | --- |
| Structural schema validity | L1 | `100.0%` | `100.0%` | Blind to policy error |
| Jaccard reference similarity ($\ge 0.70$) | L2 | `100.0%` | `100.0%` | Blind to 1-word reversal |
| **Deterministic policy oracle** | **L3** | **`94.8%`** | **`82.8%`** | **$\Delta = -12.0\%$ (`[-14.0%, -10.0%]`)** |
| **All-10 consistency (`all_10`)** | **L3** | **`62.0%`** | **`19.0%`** | **Catches reliability collapse** |
| **CI release gate (`gate.py`)** | **L3** | — | **`block`** | Upper CI bound `< -2%` (exits `1`) |

![Layer-by-layer regression detection](figures/detection.png)

![Paired case-level bootstrap regression distribution](figures/regression.png)

### 2. Judge Calibration Trap (`always_pass_judge`)

On a `90%`-passing suite, a degenerate always-pass judge looks strong on raw agreement while catching zero failures:

| Metric | Value |
| --- | ---: |
| Raw agreement | `90.0%` (`90 TP, 10 FP, 0 TN, 0 FN`) |
| **Cohen's $\kappa$** | **`0.00`** |
| **Failure recall** | **`0.0%`** |

![Judge calibration: agreement vs kappa and failure recall](figures/calibration.png)

---

## Quickstart

```bash
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python3 -m pytest -q
python3 lab.py
python3 figures.py
python3 gate.py                    # Intentionally exits 1 (candidate blocked)
```

## Verification

[`test_lab.py`](./test_lab.py) runs 7 pytest checks tagged by layer (`layer1`–`layer4`):
- `layer1`: strict boolean/schema structure validation (`True` vs `1`).
- `layer2`: lexical reference blindness (`Jaccard >= 0.7` on an inverted policy decision).
- `layer3`: 30-day policy boundary (`cases()[30]` vs `cases()[31]`), fail-closed `gate()` (`block`/`pass`/`inconclusive`), `calibration()` trap (`agreement=0.9, kappa=0, failure_recall=0`), and Wilson CI bounds.
- `layer4`: sandboxed action authorization (`issue_refund` requires confirmation; `delete_account` always denied).

## Extending to a Real LLM

Replace `answer()` with an endpoint adapter; freeze prompt, model snapshot, retrieval index, and decoding settings; persist raw outputs, failures, latency, and token usage without silent retries; and calibrate any LLM judge against an independent, held-out human-labeled split.

## Files

| Path | Description |
| --- | --- |
| [`lab.py`](./lab.py) | Mock refund assistant, 4-layer evaluators, paired bootstrap, and calibration |
| [`gate.py`](./gate.py) | Fail-closed release gate CLI (exits `1` when blocked or inconclusive) |
| [`figures.py`](./figures.py) | Generates `detection.png`, `regression.png`, and `calibration.png` |
| [`test_lab.py`](./test_lab.py) & [`pytest.ini`](./pytest.ini) | 7 layer-tagged pytest checks |
| [`results.json`](./results.json), [`run.log`](./run.log), [`tests.log`](./tests.log) | Recorded 2,000-draw evaluation matrix and logs |
| [`figures/`](./figures) | All 3 generated figures (`detection.png`, `regression.png`, `calibration.png`) |
| [`article.md`](./article.md) | Companion technical write-up |
