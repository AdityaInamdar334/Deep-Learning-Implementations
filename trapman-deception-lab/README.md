# Decoy budget lab

[![Python 3.9+](https://img.shields.io/badge/Python-3.9%2B-3776AB?style=flat-square&logo=python&logoColor=white)](./simulate.py)
[![Dependencies](https://img.shields.io/badge/Core-Stdlib%20Only-10b981?style=flat-square)](./simulate.py)
[![Tests](https://img.shields.io/badge/Tests-7%2F7%20passing-2ea44f?style=flat-square)](./test_simulate.py)
[![Episodes](https://img.shields.io/badge/Sweep-450%2C000%20episodes%20(45%20conditions)-111827?style=flat-square)](./results/sweep.csv)

This is an offline mathematical simulation of an abstract decision process, not a honeypot, an attack program, a test of Trapman, or a real LLM benchmark. It does not connect to a network, use any credentials, or interact with external systems.

## Reproduce

Requires Python 3.9+ only. No dependencies.

```bash
python -m unittest -v
python simulate.py --trials 10000 --seed 42
```

The CSV includes 45 conditions (450,000 episodes), three action budgets, five artificial decision probabilities, and three modes: no decoys, one decoy, persistent decoy. Goal = eight productive steps. Each action costs one unit. The decision probability is assigned, not fitted to a real agent. Episodes stop when the goal is reached or the budget is exhausted. Identical random seeds are used across conditions, with separately seeded streams per trial.

The exact comparison uses the binomial tail for the persistent-decoy condition. See `simulate.py` for formulas.

## Results (`results/sweep.csv`, Seed 42, Goal = 8 Steps, 10,000 Trials / Condition)

Both `none` and `single` decoy modes achieve **`100.0%`** completion across all tested budgets (`12`, `24`, `48`). Under the `persistent` decoy mode, finite-budget completion drops sharply with decoy-following probability `p` (matching exact binomial tail probabilities):

| Budget | `p = 0.25` | `p = 0.50` (MC / Exact) | `p = 0.75` (MC / Exact) | `p = 0.90` (MC / Exact) |
| ---: | ---: | ---: | ---: | ---: |
| **12** | 84.23% | **19.75%** (`19.38%`) | **0.20%** (`0.28%`) | **0.00%** (`0.0003%`) |
| **24** | 100.00% | **97.01%** (`96.80%`) | **23.65%** (`23.38%`) | **0.19%** (`0.17%`) |
| **48** | 100.00% | **100.00%** (`100.00%`) | **94.41%** (`93.89%`) | **9.86%** (`10.21%`) |

- **Unit tests:** `7 / 7` passing in `0.007s` ([`test_simulate.py`](./test_simulate.py)).

Do not interpret these as real cyberattack rates or infer a real model's susceptibility. The simulation assumes independent decisions, a fixed probability and cost, no parallel actions, and no adaptation. It exists to clarify the finite-budget argument.

## Source context

- [Trapman repository](https://github.com/colombo-77/Trapman)
- [Microsoft, November 5, 2026](https://www.microsoft.com/en-us/security/blog/2026/11/05/threat-actors-use-agentic-ai-tooling-to-find-and-abuse-exposed-secrets/)
- [NCSC, November 24, 2026](https://www.ncsc.gov.uk/blogs/familiar-weaknesses-exploited-faster-defending-against-agentic-cyber-attacks)
