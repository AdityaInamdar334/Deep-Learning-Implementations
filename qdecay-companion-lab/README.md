# QDecay-Inspired Query-Conditioned Attention Decay Lab

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![NumPy](https://img.shields.io/badge/Dependency-NumPy-013243.svg)](#run)
[![Tests](https://img.shields.io/badge/Tests-6%2F6%20passing-238636.svg)](#run)
[![Paper](https://img.shields.io/badge/Inspired%20by-arXiv%3A2612.49109-b31b1b.svg)](https://arxiv.org/abs/2612.49109)

A synthetic, CPU-only NumPy demonstration inspired by Prakash et al. (2026), [*QDecay*](https://arxiv.org/abs/2612.49109). It isolates why a single static positional decay rate (`ALiBi`-style) forces an unavoidable tradeoff between **local** and **remote** retrieval as context length grows, whereas **query-conditioned decay** resolves both regimes simultaneously without evicting tokens.

## Experimental Setup (`results/metadata.json`)

- **Training (coefficient grid search):** `256` examples per query type (`local`, `remote`) at context length `128`, minimizing attention negative log-likelihood over $\alpha \in [0.00, 1.50]$ (step `0.01`).
- **Evaluation:** `200` independent test examples per query type × 4 context lengths (`128`, `512`, `2,048`, `8,192`), reporting **top-1 accuracy**, **target attention mass**, and **NLL**.
- **Policies compared:**
  - `nope` ($\alpha = 0.00$): content-only attention with zero positional decay.
  - `fixed` ($\alpha = 0.08$): static hand-set positional decay.
  - `fit_shared` ($\alpha = 0.02$): single fitted decay shared across both query types.
  - `fit_query` ($\alpha_{\text{local}} = 0.84$, $\alpha_{\text{remote}} = 0.00$): query-conditioned decay fitted separately per query type.

## Recorded Results (`results/results.csv`)

### Local Retrieval (200 test examples / length)

| Length | `nope` ($\alpha=0$) Acc / Mass / NLL | `fixed` ($\alpha=0.08$) Acc / Mass / NLL | `fit_shared` ($\alpha=0.02$) Acc / Mass / NLL | `fit_query` ($\alpha=0.84$) Acc / Mass / NLL |
| ---: | --- | --- | --- | --- |
| **128** | `0.0%` / `2.78%` / `3.582` | `78.0%` / `23.60%` / `1.445` | `0.0%` / `7.39%` / `2.606` | **`100.0%`** / `75.59%` / `0.284` |
| **512** | `0.0%` / `0.70%` / `4.960` | `78.5%` / `23.59%` / `1.445` | `0.0%` / `6.84%` / `2.683` | **`100.0%`** / `76.42%` / `0.274` |
| **2,048** | `0.0%` / `0.18%` / `6.341` | `70.5%` / `23.66%` / `1.442` | `0.0%` / `6.86%` / `2.680` | **`100.0%`** / `77.08%` / `0.265` |
| **8,192** | `0.0%` / `0.04%` / `7.727` | `76.0%` / `23.53%` / `1.448` | `0.0%` / `6.80%` / `2.688` | **`100.0%`** / `76.59%` / `0.271` |

### Remote Retrieval (200 test examples / length)

| Length | `nope` ($\alpha=0$) Acc / Mass / NLL | `fixed` ($\alpha=0.08$) Acc / Mass / NLL | `fit_shared` ($\alpha=0.02$) Acc / Mass / NLL | `fit_query` ($\alpha=0.0$) Acc / Mass / NLL |
| ---: | --- | --- | --- | --- |
| **128** | `100.0%` / `49.81%` / `0.697` | `0.0%` / `1.23%` / `5.364` | `100.0%` / `29.48%` / `1.260` | **`100.0%`** / `49.81%` / `0.697` |
| **512** | `100.0%` / `19.80%` / `1.620` | `0.0%` / `5.36e-10` / `28.696` | `0.0%` / `0.27%` / `6.827` | **`100.0%`** / `19.80%` / `1.620` |
| **2,048** | `100.0%` / `5.82%` / `2.844` | `0.0%` / `4.12e-37` / `122.759` | `0.0%` / `1.56e-10` / `30.341` | **`100.0%`** / `5.82%` / `2.844` |
| **8,192** | `100.0%` / `1.52%` / `4.187` | `0.0%` / `7.04e-145` / `481.791` | `0.0%` / `7.35e-38` / `120.098` | **`100.0%`** / `1.52%` / `4.187` |

Key takeaway: `fit_shared` ($\alpha = 0.02$) is too weak for local retrieval (`0.0%` at every length) yet still strong enough to crush remote retrieval once length reaches `512+` (`100% → 0%`, NLL `1.26 → 120.10` at `8,192`). Conditioning $\alpha$ on the query type maintains **`100.0%` top-1 accuracy** on both tasks across the full `128 → 8,192` sweep.

## Run

Python 3.10+ with NumPy:

```bash
python3 -m pip install -r requirements.txt
python3 experiment.py
python3 -m unittest -v
```

## Files

- `experiment.py` — synthetic attention score generator, grid-search decay fitting, accuracy/mass/NLL metrics, and length-extrapolation evaluator.
- `test_experiment.py` — 6 unit tests covering non-negativity, zero-decay equivalence, fixed-decay flipping, mass-vs-accuracy distinction, no-eviction preservation, and fitted query coefficients.
- `results/results.csv` — full 32-row measurement table across all lengths, task kinds, and decay policies.
- `results/metadata.json` — fitted coefficients, grid bounds, and Python/NumPy environment.
- `requirements.txt` — minimal dependency (`numpy>=1.24`).

## Scope & Limitations

The toy controller receives explicit one-hot query-type information and fits two scalar coefficients; it does not learn query representations or implement the authors' full Transformer architecture. There is no pretrained model, text benchmark, GPU speed claim, or estimate of real LLM recall. The synthetic tasks are intentionally separable to isolate the decay mechanism cleanly.
