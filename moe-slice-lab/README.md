# Slice-aware MoE expert locality

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=flat-square&logo=python&logoColor=white)](./slice_lab.py)
[![Dependencies](https://img.shields.io/badge/Core-Stdlib%20Only-10b981?style=flat-square)](./slice_lab.py)
[![Tests](https://img.shields.io/badge/Tests-6%2F6%20passing-2ea44f?style=flat-square)](./test_slice_lab.py)
[![Paper](https://img.shields.io/badge/Inspired%20By-arXiv%3A2612.44757-B31B1B?style=flat-square)](https://arxiv.org/abs/2612.44757)

A dependency-free companion to *Efficient Serving of LLM Agents on MoE Models* (Kim et al., 2026): [arXiv:2612.44757](https://arxiv.org/abs/2612.44757).

This is an educational synthetic routing experiment, not a reproduction of SGLang, a real LLM, a timing benchmark, or a measurement on a physical GPU.

---

## Verified Reference Results (`results/report.json`, 64 Experts, `top_k = 4`, Cache = `16`, Seeds `42–44`)

| Locality | Batch | Policy | Distinct Experts / Batch | Offloaded Reads / Batch | Reads / Token | Activation Hit Rate |
| ---: | ---: | :--- | ---: | ---: | ---: | ---: |
| **0.0** *(control)* | 16 | `mixed_global` | 41.09 | 30.79 | 1.92 | 25.2% |
| **0.0** *(control)* | 16 | `slice_local` | 41.23 | 30.94 | 1.93 | 25.0% |
| **0.5** | 16 | `mixed_global` | 39.59 | 28.09 | 1.76 | 34.1% |
| **0.5** | 16 | `slice_global` | 34.53 | 24.27 | 1.52 | 34.1% |
| **0.5** | 16 | **`slice_local`** | **34.53** | **19.69** | **1.23** | **61.1%** |
| **0.9** | 4 | `mixed_global` | 13.83 | 8.50 | 2.13 | 41.8% |
| **0.9** | 4 | `slice_global` | 11.65 | 6.88 | 1.72 | 41.8% |
| **0.9** | 4 | **`slice_local`** | **11.65** | **1.28** | **0.32 (`6.6×` less)** | **91.9%** |
| **0.9** | 16 | `mixed_global` | 36.12 | 24.44 | 1.53 | 41.8% |
| **0.9** | 16 | `slice_global` | 20.67 | 12.87 | 0.80 | 41.8% |
| **0.9** | 16 | **`slice_local`** | **20.67** | **4.92** | **0.31 (`5.0×` less)** | **91.9%** |
| **0.9** | 32 | `mixed_global` | 48.31 | 33.77 | 1.06 | 41.8% |
| **0.9** | 32 | **`slice_local`** | **25.32** | **9.32** | **0.29 (`3.6×` less)** | **91.9%** |

- **Unit tests:** `6 / 6` passing in `0.022s` ([`test_slice_lab.py`](./test_slice_lab.py)).

## Run

```bash
python -m unittest -v
python slice_lab.py
```

Python 3.10+ and no third-party packages. Run from this directory. Default sweep covers seeds 42, 43, 44; locality probabilities 0, 0.5, 0.9; batches of 4, 16, 32; 64 routed experts; four slices; four distinct experts per simulated token; 16 resident experts per logical worker.

For each seed, the profile and test traces have independent random seeds, 2,048 tokens per slice each. Four experts are hot for every slice, 12 more are hot for each individual slice. Each proposed expert is drawn from that slice's hot set with probability locality or from all 64 otherwise; duplicates are rejected until four distinct experts are selected. This artificially creates (or removes) the correlation being examined.

Three strategies compare the exact same test tokens:
- mixed_global: random mixed batches, one globally profiled cache.
- slice_global: same-slice batches, same global cache.
- slice_local: same-slice batches, equally sized cache profiled separately for each slice.

The cache capacity is per logical worker, not an aggregate fleet memory budget. The local configuration assumes interchangeable workers with their own resident expert sets, and full pregrouped batches. No queue wait, migration, per-layer routing, KV cache, PCIe traffic, communication, GPU compute or latency is modeled.

Metrics: distinct expert IDs per batch, distinct nonresident expert IDs per batch (a proxy for unique expert reads, not byte traffic), reads per token, and activation-weighted cache-hit fraction. A repeated ID counts once in the union but once for each activation in the hit-rate calculation. The cache is static; a miss does not promote an expert. The count remains a proxy even on a real GPU.

```bash
python slice_lab.py --localities 0 .5 .9 --batch-sizes 4 16 32 --cache-capacity 16
python slice_lab.py --cache-capacity 64
```

Output: results/runs.csv (individual seed results) and results/report.json (means and assumptions). The included results were generated with default settings. The no-locality run tests whether the apparent advantage survives when slice labels carry no predictive information. Profile/test independence and matched routing are enforced by the experiment.
