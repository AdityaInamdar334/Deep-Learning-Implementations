# Budget-Aware Agent Planning: A DECAF-Inspired Synthetic Lab

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![Dependencies](https://img.shields.io/badge/Dependencies-None%20(stdlib)-238636.svg)](#run)
[![Tests](https://img.shields.io/badge/Tests-5%2F5%20passing-238636.svg)](#run)
[![Paper](https://img.shields.io/badge/Inspired%20by-arXiv%3A2612.47551-b31b1b.svg)](https://arxiv.org/abs/2612.47551)

A fully offline, pure-Python reproducible simulation inspired by Lee et al. (2026), [*DECAF: Cost-based Dynamic Agentic Planning under Budget Constraints*](https://arxiv.org/abs/2612.47551).

> [!NOTE]
> This is an independent educational simulation — **not** the original DECAF implementation, an LLM benchmark, an API benchmark, or a reproduction of the paper's numbers. It does not use a DAG-merging solver or real tools; each charged synthetic draft produces two complete alternative routes instead of merging trajectories in a graph.

## Recorded Results (`results/summary.csv` — 36,000 Episodes, Seed 42, 0 Cap Violations)

`1,000` tasks per `(cap, noise, policy)` cell across 3 budget caps (`30`, `45`, `65` credits), 2 lognormal forecast-noise levels (`0.0`, `0.35`), and 6 planning policies.

### Clean Forecasts (`noise = 0.0`)

| Cap | Policy | Success % | Mean Spend | Delib / Exec | Drafts / Repairs | Spend / Success |
| ---: | --- | ---: | ---: | --- | --- | ---: |
| **30** | `adaptive_priced_gated` | **46.5%** | **19.147** | `4.905 / 12.242` | `1.635 / 0.868` | **41.18** |
| 30 | `adaptive_priced` | 44.7% | 19.776 | `5.865 / 11.911` | `1.955 / 1.314` | 44.24 |
| 30 | `adaptive_only` | 44.1% | 19.864 | `5.760 / 12.104` | `1.920 / 1.302` | 45.04 |
| 30 | `fixed_2_priced_gated` | 25.6% | 22.248 | `11.067 / 9.181` | `3.689 / 0.908` | 86.91 |
| 30 | `fixed_4_priced_gated` | 12.8% | 25.390 | `17.469 / 5.921` | `5.823 / 0.628` | 198.36 |
| 30 | `fixed_4_repair_all` | 1.6% | 25.451 | `19.224 / 4.227` | `6.408 / 0.740` | 1,590.69 |
| **45** | `adaptive_priced_gated` | **87.9%** | **32.840** | `6.801 / 24.039` | `2.267 / 1.264` | **37.36** |
| 45 | `adaptive_priced` | 86.3% | 34.704 | `8.829 / 23.875` | `2.943 / 1.927` | 40.21 |
| 45 | `adaptive_only` | 85.8% | 37.183 | `8.436 / 26.747` | `2.812 / 1.820` | 43.34 |
| 45 | `fixed_2_priced_gated` | 75.6% | 35.889 | `13.971 / 19.918` | `4.657 / 1.359` | 47.47 |
| 45 | `fixed_4_priced_gated` | 40.9% | 39.754 | `24.546 / 13.208` | `8.182 / 1.226` | 97.20 |
| 45 | `fixed_4_repair_all` | 10.8% | 40.911 | `26.190 / 12.721` | `8.730 / 1.466` | 378.81 |
| **65** | `adaptive_only` | **96.0%** | 40.796 | `8.805 / 29.991` | `2.935 / 1.867` | 42.50 |
| **65** | `adaptive_priced_gated` | 95.3% | **35.104** | `7.056 / 26.048` | `2.352 / 1.300` | **36.84** |
| 65 | `fixed_2_priced_gated` | 94.7% | 39.781 | `14.541 / 23.240` | `4.847 / 1.424` | 42.01 |
| 65 | `adaptive_priced` | 94.5% | 37.020 | `9.120 / 25.900` | `3.040 / 1.969` | 39.18 |
| 65 | `fixed_4_priced_gated` | 77.0% | 50.504 | `29.256 / 19.248` | `9.752 / 1.513` | 65.59 |
| 65 | `fixed_4_repair_all` | 64.1% | 59.801 | `30.861 / 26.940` | `10.287 / 1.644` | 93.29 |

### Noisy Forecasts (`noise = 0.35`)

| Cap | `adaptive_priced_gated` | `adaptive_priced` | `adaptive_only` | `fixed_2_priced_gated` | `fixed_4_priced_gated` | `fixed_4_repair_all` |
| ---: | --- | --- | --- | --- | --- | --- |
| **30** | **34.3%** (`18.75`, `54.66`/succ) | 29.9% (`19.27`) | 28.2% (`19.15`) | 16.2% (`23.96`) | 7.4% (`26.19`) | 0.4% (`26.26`) |
| **45** | **84.2%** (`32.49`, `38.59`/succ) | 82.4% (`34.40`) | 80.0% (`35.90`) | 71.3% (`36.61`) | 34.7% (`40.35`) | 6.5% (`41.50`) |
| **65** | 95.4% (**`35.56`**, **`37.28`** /succ) | 94.5% (`37.48`) | **95.7%** (`40.73`) | 95.1% (`40.45`) | 74.7% (`50.78`) | 55.4% (`60.03`) |

## Run

Python 3.10+; only the standard library is required.

```bash
python3 -m unittest -v
python3 experiment.py --tasks 1000 --seed 42
```

Custom sensitivity analysis:

```bash
python3 experiment.py --tasks 2000 --seed 43 --caps 35 50 80 --noise 0 0.2 0.6 --out results/custom
```

## Model and Assumptions

- Every synthetic task is an `inspect → transform → verify` workflow with a random task difficulty derived from a fixed, keyed seed.
- A planning call costs `3` credits and exposes two candidate routes, estimated costs, predicted progress, and predicted goal feasibility. The controller does not see unpurchased proposals.
- Each stage has a hidden stochastic action outcome. Higher-cost route tiers tend to be more reliable, but outcomes are neither guaranteed nor visible before dispatch.
- The dispatcher reveals an exact synthetic quote before execution, so cap enforcement is strict (`0` cap violations across all `36,000` episodes). Forecast cost noise is lognormal with a mean-one multiplier (`--noise` is log-scale standard deviation).
- `2` credits are protected for a final response. The estimated completion reserve starts at `7` credits per remaining stage if no complete proposal exists, otherwise uses the cheapest complete proposal's forecast.
- The price coefficient is `0.025` per credit, score discount is `0.5` per stage, and the repair gate uses a `0.15` minimum progress shortfall plus a price-weighted 3-credit replanning cost and `0.05` slack. Hard failures and unaffordable suffixes can independently request repair.
- Up to `6` charged draft batches per adaptive construction, and at most `3` repair attempts per episode. Completed stages are preserved; the incumbent is reused only if the prior action succeeded and the remaining forecast fits after an unsuccessful replan.
- All six policies share task difficulty, seed, action-cost distributions, and keyed outcome generation. There is no evaluator leakage; planning and execution spend are charged once. The always-repair `fixed_4_repair_all` baseline intentionally stress-tests excessive deliberation and is not intended as a tuned TAPE implementation.

## Outputs

- `results/summary.csv` — cap, forecast noise, policy, episodes, success %, mean spending and breakdown, mean drafts/repairs, spend per success, and cap violations.
- `results/runs.csv` — per-episode outcomes, spend, and termination reasons (`36,000` rows).
- `results/example_traces.json` — selected decision histories for task zero.
- `results/summary.json` — default aggregate output.

## Exercises

1. Sweep the draft price, fallback cost, and caps. Can a fixed breadth match the adaptive policy on ample budgets?
2. Introduce systematically biased forecasts rather than zero-mean lognormal perturbations. When does the reserve fail?
3. Vary the price penalty and compare spend per success. What happens if premium routes become much more reliable?
4. Replace the exact dispatch quote with bounded preauthorization or an intentionally uncertain charge. What can your system promise about cap enforcement?
5. Extend to a real plan DAG with canonical state merging and action-specific validators. Keep hidden evaluation tests inaccessible until termination.
6. Substitute a real local model for synthetic draft generation and a sandboxed tool executor. Measure both actual inference expense and task success; do not compare synthetic credits directly with API bills.

## Reference

Lee, S., Kim, G., Demiralp, Ç., Majumder, S., Kanellis, K., & Feng, S. (2026). *DECAF: Cost-based Dynamic Agentic Planning under Budget Constraints.* https://arxiv.org/abs/2612.47551
