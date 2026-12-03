# Speculative Decoding Research Laboratory

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-CPU-EE4C2C.svg)](https://pytorch.org/)
[![Tests](https://img.shields.io/badge/Tests-unittest-238636.svg)](#verification)

A CPU-first research companion to [`article.md`](./article.md) (*What If the Fastest Way to Run a Large Language Model Is to Let a Smaller One Guess?*). Verifies **lossless speculative sampling** (`60,000` sequences per method over `81` 4-token paths), benchmarks an **adaptive speculation-length controller** (`120,000` rounds across three acceptance regimes), trains **two tiny causal transformers** to demonstrate exact token parity alongside a no-KV-cache CPU slowdown, and includes an optional vLLM `/v1/completions` harness ([`benchmark.py`](./benchmark.py)).

> **Scope note:** Routing speedups use assigned cost models (not measured GPU wall-clock latency), and `transformer_demo.py` intentionally omits KV caching so its CPU slowdown illustrates why speculative decoding pays off specifically on memory-bandwidth-bound serving.

---

## Key Measured Results

### 1. Exactness of Speculative Sampling (`results.json`, `60,000` Sequences / Method)

Total variation (TV) distance against the exact 81-path target distribution:

| Sampler | TV distance vs. exact target | Notes |
| --- | ---: | --- |
| `baseline` (target only) | `0.0091` | Finite-sample Monte Carlo floor |
| **`exact`** (rejection + positive residual) | **`0.0118`** | Lossless target distribution |
| `incorrect` (omits residual correction) | **`0.2196`** | ~19× distortion from naive resampling |

![Exact speculative decoding algorithm](figures/04_algorithm.png)

![Joint sequence distribution: baseline vs exact vs incorrect](figures/02_joint_distribution.png)

### 2. Adaptive Speculation Length Controller (`120,000` Rounds, Regimes `{0.12, 0.60, 0.92}`)

| Policy | Speedup | Mean $K$ | Accepted / Proposed |
| --- | ---: | ---: | ---: |
| `fixed_0` (no speculation) | `1.00×` | `0.00` | — |
| Best fixed $K$ (`fixed_2`) | `1.39×` | `2.00` | `47.6%` |
| Over-speculating (`fixed_12`) | `0.62×` *(slowdown)* | `12.00` | `24.9%` |
| **`adaptive` controller** | **`1.60×`** | `1.95` | **`67.6%`** |
| `oracle` *(privileged reference)* | `1.64×` | `2.00` | `70.4%` |

![Analytical break-even frontier](figures/01_break_even.png)

![Adaptive speculation length vs fixed K](figures/03_adaptive.png)

### 3. Tiny Causal Transformer Demo (`transformer_results.json`, `32` Prompts × `48` Tokens)

Target (`75,152` params, held-out NLL `0.501`) + Draft (`12,656` params, held-out NLL `1.073`):

| Draft length $K$ | Target calls | Draft calls | Accepted | Exact token match | CPU tok/s *(no KV cache)* |
| ---: | ---: | ---: | ---: | :---: | ---: |
| `0` (baseline) | `1,536` | `0` | `0` | ✅ | `2,774` |
| `1` | `1,051` | `1,022` | `485` | ✅ | `2,415` |
| `2` | `916` | `1,745` | `620` | ✅ | `2,133` |
| `4` | `817` | `2,974` | `719` | ✅ | `1,585` |
| `8` | **`724`** *(−52.9%)* | `4,742` | `812` | ✅ | `1,157` |

![Tiny causal transformer target calls vs CPU throughput](figures/05_transformer.png)

---

## Quickstart

```bash
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python3 -m unittest -v
python3 lab.py
python3 transformer_demo.py
python3 figures.py
```

### Optional: Live vLLM Server Comparison (`benchmark.py`)

```bash
python3 benchmark.py --endpoint baseline=http://localhost:8000 \
    --endpoint speculative=http://localhost:8001 --model target --repeats 3
```

## Verification

[`test_lab.py`](./test_lab.py) runs 7 unit tests verifying exact 81-path normalization, 100% acceptance when `P == Q`, 0% acceptance on disjoint support, sequence length invariants, `K = 0` fallback, zero-cost policy selection, and the core identity $\min(P, Q) + \max(P - Q, 0) = P$.

## Files

| Path | Description |
| --- | --- |
| [`lab.py`](./lab.py) | Exact speculative sampler, naive-bug comparison, and adaptive $K$ routing |
| [`transformer_demo.py`](./transformer_demo.py) | Trains target/draft causal transformers and verifies greedy token parity |
| [`figures.py`](./figures.py) | Regenerates all 5 PNG plots from the JSON outputs |
| [`benchmark.py`](./benchmark.py) | Optional non-streaming vLLM `/v1/completions` harness |
| [`test_lab.py`](./test_lab.py) | Fast CPU unit test suite (7 tests) |
| [`results.json`](./results.json) & [`transformer_results.json`](./transformer_results.json) | Recorded simulation and neural-model outputs |
| [`figures/`](./figures) | All 5 generated figures (`01_break_even.png` – `05_transformer.png`) |
| [`article.md`](./article.md) | Companion research article |
