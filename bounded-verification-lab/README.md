# Bounded verification tutorial

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=flat-square&logo=python&logoColor=white)](./lab.py)
[![Dependencies](https://img.shields.io/badge/Core-Stdlib%20Only-10b981?style=flat-square)](./lab.py)
[![Tests](https://img.shields.io/badge/Tests-7%2F7%20passing-2ea44f?style=flat-square)](./test_lab.py)
[![Paper](https://img.shields.io/badge/Inspired%20By-arXiv%3A2612.19294-B31B1B?style=flat-square)](https://arxiv.org/abs/2612.19294)

Independent synthetic companion experiment inspired by Yi & Xu (2026), [arXiv:2612.19294](https://arxiv.org/abs/2612.19294).

This is NOT an implementation of Alive2, LLVM verification, or LLM-VeriOpt. The validation horizon here limits integer input values, not symbolic loop unrolling. All four reference functions are positive integer reductions. The finite audit domain is `n = 0..32`.

---

## Verified Results (`results/summary.csv`, `24` Candidates: `4` Exact + `20` Capped)

| Audit Horizon (`n <= H`) | Total Candidates | Accepted | Valid Accepted | Incorrect Accepted | False-Acceptance Share |
| ---: | ---: | ---: | ---: | ---: | ---: |
| **1** | 24 | 24 | 4 | 20 | **83.3%** |
| **2** | 24 | 20 | 4 | 16 | 80.0% |
| **4** | 24 | 16 | 4 | 12 | 75.0% |
| **8** | 24 | 12 | 4 | 8 | 66.7% |
| **16** | 24 | 8 | 4 | 4 | 50.0% |
| **32** | 24 | **4** | **4** | **0** | **0.0%** |

- **Counterexample witnesses ([`results/witnesses.csv`](./results/witnesses.csv)):** Every `capK` candidate fails immediately at `n = K + 1` (e.g., `sum_cap16` returns `136` instead of `153` at `n = 17`).
- **Unit tests:** `7 / 7` passing in `0.009s` ([`test_lab.py`](./test_lab.py)).

## Run

Python 3.10+ and the standard library.

    python lab.py
    python -m unittest -v

Four exact closed-form candidates and twenty deliberately truncated candidates are evaluated. The summary reports approval counts, false approvals against the full finite audit domain, and valid approvals. The witnesses CSV records the first counterexample for each faulty candidate. No speed benchmarks, model training, GPU or external APIs are involved. Python integers do not model LLVM overflow, memory, poison or undefined behavior.

The initial false-acceptance rate is an illustrative consequence of the deliberately chosen candidate family, not a real-world failure estimate.
