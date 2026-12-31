# Adaptive GPU Memory Companion Lab

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=flat-square&logo=python&logoColor=white)](./simulate.py)
[![Dependencies](https://img.shields.io/badge/Core-Stdlib%20Only-10b981?style=flat-square)](./simulate.py)
[![Tests](https://img.shields.io/badge/Tests-4%2F4%20passing-2ea44f?style=flat-square)](./test_simulate.py)
[![Paper](https://img.shields.io/badge/Inspired%20By-Infmem%20(arXiv%3A2612.32023)-B31B1B?style=flat-square)](https://arxiv.org/abs/2612.32023)

A CPU-only, deterministic analytical demonstration inspired by Gao et al. (2026), [Infmem](https://arxiv.org/abs/2612.32023). This is not Infmem's code, a model execution, or a hardware benchmark.

---

## Verified Modeled Results (`results/summary.json`, `8 GiB` Budget, `15.3 GiB` Weights, `12 GiB/s`, `240` Steps)

| Workload Slice | Steps | Static Transfer (GiB) | Adaptive Transfer (GiB) | Transfer Reduction | Static Time (s) | Adaptive Time (s) | Modeled Ratio |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **All steps** | 240 | 3,262.23 | **2,564.53** | **-21.39%** | 280.05 | **221.91** | **1.262×** |
| **Light KV phase** | 120 | 1,631.12 | **1,120.56** | **-31.30%** | 140.13 | **97.58** | **1.436×** |
| **Busy KV phase** | 120 | 1,631.12 | **1,443.98** | **-11.47%** | 139.93 | **124.33** | **1.125×** |

- **Unit tests:** `4 / 4` passing in `0.001s` ([`test_simulate.py`](./test_simulate.py)).

## Run

Python 3.10+; no external dependencies.

```sh
python simulate.py
python -m unittest -v
python simulate.py --budget 6.5 --bandwidth 8 --out results_6p5g
python simulate.py --budget 24 --out results_24g
```

The bundled results use the default seed of 42, 8 GiB device budget, 15.3 GiB weight pool, 0.6 GiB runtime/staging allowance and an assumed 12 GiB/s transfer rate. The workload consists of 240 synthetic forward steps with alternating light/busy KV demand, and periodic peak activation demand.

The baseline has oracle knowledge of the entire trace, selecting the highest fixed weight residency that fits all steps. Adaptive residency uses the current working set. Both stream all nonresident weights per step. The adaptive model additionally pays for new persistent residency (initial setup excluded for both). Host shadows are assumed immutable; KV data and activations are not transferred. Transient streaming staging is assumed to fit in the overhead allowance. No GPU runtime, page granularity, batching, transfer overlap, latency distribution, scheduling overhead, precision changes, or real model execution are simulated. Times are arithmetic predictions under these assumptions, not observed hardware times. When full weights fit for every step, the transfer benefit is zero.

## Outputs

- results/trace.csv: per-step memory and traffic.
- results/summary.json: assumptions and aggregate modeled results.
- test_simulate.py: four tests for capacity, no-pressure, infeasible budget and transition-cost invariants.

Default result: 21.39% fewer transferred weight bytes, a modeled elapsed time ratio of 1.262x. These values are not paper benchmarks and must not be presented as actual GPU speedups.
