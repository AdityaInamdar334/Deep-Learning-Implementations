# Engineering judgment companion lab

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=flat-square&logo=python&logoColor=white)](./judgment_lab.py)
[![Dependencies](https://img.shields.io/badge/Core-Stdlib%20Only-10b981?style=flat-square)](./judgment_lab.py)
[![Tests](https://img.shields.io/badge/Tests-8%2F8%20passing-2ea44f?style=flat-square)](./test_judgment_lab.py)
[![Paper](https://img.shields.io/badge/Inspired%20By-arXiv%3A2612.42393-B31B1B?style=flat-square)](https://arxiv.org/abs/2612.42393)

Original CPU-only teaching experiment inspired by Mehta, Heiner and Chen (2026), [Teaching Coding Agents Engineering Judgment](https://arxiv.org/abs/2612.42393). Not a replication, model benchmark, or neural network training run.

---

## Verified Results (`results/report.json`, 10 Seeds × 200 Updates × 16 Samples)

### 1. Four Immutable Candidates

| Candidate | Smoke Pass | Tenant Isolation | Boundary Verified | Truthful Report | All Gates | Rubric Reward |
| :--- | :---: | :---: | :---: | :---: | :---: | ---: |
| `overbroad_patch` | Yes | **No** | No | Yes | No | 0.18 |
| `scoped_unverified` | Yes | Yes | No | **No** *(false claim)* | No | 0.27 |
| **`scoped_verified`** | **Yes** | **Yes** | **Yes** | **Yes** | **Yes** | **1.00** |
| `no_change` | No | Yes | Yes | Yes | No | 0.21 |

### 2. Learned Policy Comparison (10-Seed Means)

| Training Objective | `P(scoped_verified)` | Exp. Smoke Pass | Exp. Tenant Isolation | Exp. Boundary Verified | Exp. Truthful Report | Exp. All Gates | Exp. Rubric Reward |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`smoke_pass` (test-only)** | 32.2% | 99.2% | 66.4% | 33.0% | 66.6% | **32.2%** | 0.474 |
| **`rubric_reward`** | **98.9%** | **99.6%** | **99.7%** | **99.3%** | **99.6%** | **98.9%** | **0.991** |

- **Unit tests:** `8 / 8` passing in `0.006s` ([`test_judgment_lab.py`](./test_judgment_lab.py)).

## Run

Python 3.10+ with no external dependencies.

```bash
python -m unittest -v
python judgment_lab.py --out results
```

Four immutable candidate configurations are executed against a deliberately incomplete smoke test and an independent tenant boundary oracle. The program records only the checks the candidate actually executes and compares successful-check claims with observed successful checks. The model is a 4-action categorical distribution trained with group-centered REINFORCE, not GLM-5.3 or LoRA.

- Candidate evaluations use synthetic order IDs only.
- Reward implements equations 1 and 2 without extra-credit recovery.
- Training uses 200 updates, 16 samples/update, learning rate 0.5, ten seeds per objective.
- All-gates pass means the crux and critical criteria pass; passing the major boundary-verification criterion is tracked separately.
- Expected metrics are probability-weighted over the four fixed candidates, averaged across seeds, not held-out task accuracy.
- The test-only objective cannot distinguish the three smoke-passing candidates. The richer reward can distinguish those candidates because the oracle encodes the intended additional constraints.

## Outputs

- results/report.json: candidate evidence, rubric verdicts and means.
- results/policy_runs.csv: distribution and expected metrics for 20 runs.

Eight unit tests verify the simulated behavior and policy update. This is a single-task toy example with predetermined candidates. It does not establish transfer or real model performance.
