# Beyond Chat: Structured AI Interface Laboratory

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![Pydantic](https://img.shields.io/badge/Validation-Strict%20Schemas-E92063.svg)](https://docs.pydantic.dev/)
[![Tests](https://img.shields.io/badge/Tests-unittest-238636.svg)](#verification)

A reproducible evaluation-pipeline laboratory accompanying [`article.md`](./article.md). Isolates **strict schema validation vs. free-form output parsing** under deterministic syntax and semantic fault injection (`240` synthetic ticket records), **local grammar masking vs. globally conditioned probabilities**, and **independent-retry economics** — plus an optional live OpenAI-compatible evaluation harness ([`live.py`](./live.py)).

> **Scope note:** The offline benchmark injects deterministic syntax and semantic faults into synthetic records to test the evaluation pipeline itself — it is **not** empirical evidence about real LLMs or human interface users. No live API endpoint was called in preparing the recorded results.

---

## Key Results (`results.json`)

### 1. Free-Form vs. Schema-Enforced Extraction (`n = 240` Synthetic Records)

Unknown fields are required but nullable (`None`); strict Pydantic validation rejects missing or extra keys. Schema enforcement eliminates syntax/missing-key failures (`50.0% → 100.0%` valid) while leaving underlying semantic errors intact (`16.7%` valid-but-wrong outputs, identical `83.3%` conditional exact match):

| Mode | Valid rate | Exact match | Field accuracy | Conditional exact (given valid) |
| --- | ---: | ---: | ---: | ---: |
| `free` (syntax + semantic faults) | `50.0%` | `41.7%` | `47.9%` | `83.3%` |
| **`schema`** (semantic faults only) | **`100.0%`** | **`83.3%`** | **`95.8%`** | `83.3%` |

![Free vs schema-constrained reliability](figures/reliability.png)

### 2. Local Grammar Masking vs. Global Conditioned Probability (`grammar_example`)

Demonstrating why greedy/local token masking under constrained decoding can distort sequence probabilities relative to exact global conditioning:

| Distribution | Option A | Option B |
| --- | ---: | ---: |
| Local token masking | `0.50` | `0.50` |
| **Globally conditioned** | **`0.10`** | **`0.90`** |

![Local grammar masking vs global conditioned distribution](figures/grammar.png)

### 3. Retry Reliability Curve

Analytical expected success/attempts under independent attempts and unlimited retries:

![Retry curve](figures/retries.png)

---

## Quickstart

```bash
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python3 lab.py
```

### Optional: Live Endpoint Evaluation (`live.py`)

Set `OPENAI_API_KEY` (or point `--base-url` to a trusted local OpenAI-compatible server) to send paired free vs. schema-constrained requests (`--n 20` sends 40 requests; unsupported schemas are recorded as errors rather than silently downgraded):

```bash
python3 live.py --model YOUR_SUPPORTED_MODEL --n 20
# Or local server:
python3 live.py --model YOUR_LOCAL_MODEL --base-url http://localhost:8000/v1 --n 20
```

## Verification

```bash
python3 -m unittest -v
```

[`test_lab.py`](./test_lab.py) runs 6 unit tests covering nullable required fields, strict rejection of extra/missing keys, valid-but-semantically-wrong detection, schema validity metrics, and normalization of the globally conditioned grammar distribution.

## Exercises

- Add evidence spans and verify source-text matching.
- Introduce contradictory messages and explicit abstention.
- Build an editable preview using an allowlisted component catalog.
- Test prompt injection embedded inside untrusted ticket payloads.
- Compare paired exact-match differences using bootstrap resampling (never wire experimental outputs directly to real side effects).

## Files

| Path | Description |
| --- | --- |
| [`lab.py`](./lab.py) | Deterministic fault-injection pipeline, Pydantic schema validator, grammar & retry plots |
| [`live.py`](./live.py) | Optional OpenAI-compatible live evaluation harness |
| [`test_lab.py`](./test_lab.py) | Unit test suite (6 tests) |
| [`dataset.json`](./dataset.json) & [`results.json`](./results.json) | 240 synthetic ticket records and per-record evaluation results |
| [`run.log`](./run.log) & [`tests.log`](./tests.log) | Reference execution and test logs |
| [`figures/`](./figures) | All 3 generated plots (`reliability.png`, `grammar.png`, `retries.png`) |
| [`article.md`](./article.md) | Companion technical essay |
