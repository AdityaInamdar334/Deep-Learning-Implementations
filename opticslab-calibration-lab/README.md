# Optical transmission calibration toy lab

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=flat-square&logo=python&logoColor=white)](./lab.py)
[![Dependencies](https://img.shields.io/badge/Core-Stdlib%20Only-10b981?style=flat-square)](./lab.py)
[![Tests](https://img.shields.io/badge/Tests-6%2F6%20passing-2ea44f?style=flat-square)](./test_lab.py)
[![Paper](https://img.shields.io/badge/Inspired%20By-OpticsLab%20(arXiv%3A2612.13082)-B31B1B?style=flat-square)](https://arxiv.org/abs/2612.13082)

A CPU-only, standard-library Python educational experiment motivated by [OpticsLab](https://arxiv.org/abs/2612.13082) (Qian et al., 2026). This is independent synthetic code, not the authors' environment, not an LLM assessment, and not a physical experiment.

---

## Verified Results (`results/summary.csv`, `n = 1,000` Tasks, Seeds `10000–10999`)

| Policy | Mean Reads | Mean Abs Error | Accurate (`<= 0.03`) | 95% Coverage | Strict Pass | Mean Half-Width |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `blind` | 0 | 0.1614 | 9.0% | 12.0% | 9.0% | 0.0400 |
| `raw` | 30 | 0.0842 | 21.4% | 5.7% | 5.7% | 0.0072 |
| `dark_only` | 30 | 0.0489 | 36.7% | 16.6% | 16.6% | 0.0143 |
| **`calibrated`** *(10 dark / 10 bright / 10 sample)* | **30** | **0.0066** | **100.0%** | **94.9%** | **94.9%** | **0.0157** |
| `overconfident_calibrated` | 30 | 0.0066 | 100.0% | **18.3%** | **18.3%** | 0.0020 |

- **Key Takeaway:** Splitting the same 30-read budget across dark, bright-reference, and sample measurements cuts MAE `12.7×` (`0.0842 → 0.0066`) and lifts strict pass rate from `5.7%` to **`94.9%`** (`100%` accurate, `94.9%` empirical coverage), whereas identical point estimates with artificially narrow error bars (`overconfident_calibrated`) collapse strict pass rate to **`18.3%`**.
- **Unit tests:** `6 / 6` passing in `0.050s` ([`test_lab.py`](./test_lab.py)).

## Run

Python 3.10+; no external packages.

    python lab.py --n 1000 --start 10000
    python -m unittest -v

The included results/summary.csv is the 1,000-task run on seeds 10000–10999. The policy does not intentionally inspect hidden parameters; the evaluator uses internal truth directly. This is an illustrative API boundary, not a hardened security sandbox.

## Policies

* Blind midpoint: no observations.
* Raw: 30 sample readings, no gain/offset calibration.
* Dark-only: 15 dark and 15 sample readings.
* Calibrated: 10 dark, 10 bright reference, and 10 sample readings; first-order propagated Gaussian measurement uncertainty.
* Overconfident calibrated: exactly the same measurements and point estimator but artificially narrow interval.

The strict score requires absolute error <= 0.03, coverage of true value, interval half-width <= 0.04, and budget compliance. The thresholds and distributions are designed for the toy example, not the original benchmark.

Random noise is independent by reading in each measurement stream. Fixed detector gain and offset differ by task but do not drift within a task. Noise standard deviation is known. More complex physical systems require additional calibration, diagnostic controls, and validation. A trained agent could be evaluated in a separately sandboxed environment, but no language model is used here.
