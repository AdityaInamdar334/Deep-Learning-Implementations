# River-1-Base Inspired MoE Routing & Occupancy Lab

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![NumPy](https://img.shields.io/badge/Dependency-NumPy-013243.svg)](#run)
[![Verification](https://img.shields.io/badge/Parity-float32%20allclose%20(≤1e-5)-238636.svg)](#recorded-results)

A self-contained CPU NumPy simulation of **conditional Mixture-of-Experts (MoE) computation and batch expert occupancy**, inspired by the River-1-Base architecture. It compares evaluating all experts densely and masking against grouping tokens by their selected experts (`argsort` + `bincount` dispatch) and scattering only selected outputs.

> [!NOTE]
> This is a small CPU simulation of conditional expert dispatch, **not** a River model implementation or production GPU inference benchmark. The dense baseline is deliberately wasteful to isolate conditional compute savings; no River weights are required.

## Recorded Results (`tokens = 512`, `experts = 64`, `top_k = 2`, `d = 64`, `hidden = 128`, `9` repeats)

Dense evaluation computes `32,768` expert-token pairs vs `1,024` for sparse dispatch (`32×` fewer active pairs), with identical router decisions and outputs verified via `np.testing.assert_allclose(..., atol=1e-5, rtol=1e-5)`.

### Sparse Dispatch vs Dense Reference (Single-Threaded BLAS)

| Environment | Dense Median | Sparse Median | Speedup | Max Abs Error |
| --- | ---: | ---: | ---: | ---: |
| **Included `results.json`** *(authoring env)* | `18.101 ms` | **`2.238 ms`** | **`8.09×`** | `3.58e-7` |
| **Apple M5 Pro** *(arm64, 64 GB, single-thread)* | `3.247 ms` | **`0.969 ms`** | **`3.35×`** | `2.38e-7` |

### Uniform Batch Occupancy Model (`E = 1,536` experts, `top_k = 16` / token)

Under independent uniform top-$k$ routing, expected distinct active experts $E \cdot (1 - (1 - k/E)^B)$ rapidly saturates nearly the entire expert pool as batch size $B$ grows:

| Batch Tokens ($B$) | Expected Distinct Experts | Pool Fraction |
| ---: | ---: | ---: |
| **1** | `16.0` | `1.0%` |
| **16** | `236.9` | `15.4%` |
| **64** | `750.1` | `48.8%` |
| **256** | `1,430.8` | `93.1%` |
| **512** | `1,528.8` | `99.5%` |
| **1,024** | `1,536.0` | **`100.0%`** |

## Run

Python 3.10+ with NumPy:

```bash
pip install -r requirements.txt
python3 run.py
python3 run.py --tokens 1024 --experts 128 --topk 4 --out larger.json
```

## Files & Caveats

- `run.py` — dense reference, grouped sparse dispatch/scatter, `float32` parity check, alternating-order timing (`9` repeats), and analytical occupancy curve.
- `results.json` — recorded benchmark output from the authoring environment.
- `requirements.txt` — minimal dependency (`numpy>=1.24`).
- Timing excludes shared router computation and weight initialization, and includes dispatch/scatter for the sparse variant and dense temporary materialization for the dense variant. Real MoE routing is correlated and nonuniform, so actual distinct-expert counts can differ substantially from the uniform occupancy model.
