# LoopRL Feedback and Test-Time Scaling — Companion Lab

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=flat-square&logo=python&logoColor=white)](./lab.py)
[![Dependencies](https://img.shields.io/badge/Core-Stdlib%20Only-10b981?style=flat-square)](./lab.py)
[![Tests](https://img.shields.io/badge/Tests-11%2F11%20passing-2ea44f?style=flat-square)](./test_lab.py)
[![Paper](https://img.shields.io/badge/Paper-arXiv%3A2612.32382-B31B1B?style=flat-square)](https://arxiv.org/abs/2612.32382)

A dependency-free Python 3.10+ teaching lab inspired by Lu et al. (2026), [Learning to Scale at Test Time: RL from LLM Feedback Loops](https://arxiv.org/abs/2612.32382). It implements the paper's final context-selection rule, shows a simplified group-relative policy update on a four-action categorical policy, and simulates candidate sampling/correlated errors. It does not train or evaluate Qwen, reproduce the paper's accuracy, or implement GRPO's full clipped policy/reference regularization objective.

---

## Verified Reference Results (`results/report.json`, `results/sampling.csv`)

### 1. Candidate Sampling & Correlated Errors (`20,000` Trials × `k = 8`, Seed `42`, `60%` Base Accuracy)

| Sampling Regime | Candidate Acc | Oracle `pass@8` | Plurality Acc | Mixed-Reward Group Rate |
| :--- | ---: | ---: | ---: | ---: |
| **`independent_one_wrong`** | 59.94% | 99.92% | 71.03% | 98.45% |
| **`independent_diverse`** | 59.87% | **99.94%** | **89.80%** | 98.29% |
| **`correlated_diverse`** *(0.9 / 0.3)* | 60.00% | 97.20% | **68.09%** | **75.73%** |

### 2. Toy Group-Relative Policy Update (`lr = 0.5`, Initial `P(correct) = 0.250`)

| Group Condition | Group Advantages | `P(correct)` Before | `P(correct)` After |
| :--- | :--- | ---: | ---: |
| `one_wrong_mode` / `diverse_wrong` / `all_correct` | All `0.0` (constant reward) | 0.250 | 0.250 |
| **`mixed`** *(2/8 correct)* | `+1.732` / `-0.577` | 0.250 | **0.308 (`+5.8 pp`)** |

- **Context selection (`example_contexts.jsonl`):** `3 / 5` problems selected (`A` loop 3, `B` loop 4, `D` loop 1) under `accuracy <= 0.5` and `1 < distinct canonical answers <= 4`.
- **Unit tests:** `11 / 11` passing in `0.024s` ([`test_lab.py`](./test_lab.py)).

## Run

```bash
python -m unittest -v
python lab.py
python lab.py --trials 100000 --seed 42 --output results_large
```

Default: 20,000 independently generated pools per regime, eight candidates each. The simulation uses seed 42 for each regime. All have expected single-candidate accuracy of 60%. Independent regimes draw each candidate with probability .6 of correct; wrong answers either all share one answer or are distributed uniformly among three distinct alternatives. The correlated regime has an equally probable latent easy/hard condition with correctness .9 or .3; conditional samples are independent and wrong answers are distributed across three alternatives. These are assumed distributions, not measured LLM output. Plurality ties receive expected credit under uniform random tie-breaking. Oracle pass@8 means at least one correct candidate, not deployable accuracy without a verifier. Mixed reward groups contain both a correct and an incorrect answer.

The four-action update normalizes group rewards by population standard deviation plus epsilon and uses the gradient of log-softmax, with an arbitrary learning rate .5 and initial uniform probabilities. No clipping, KL penalty, sequence tokenization, or real models. All reward-constant groups yield zero group-relative advantage. Offline diverse failures may become useful after fresh on-policy sampling changes this distribution; the toy step does not establish that learning effect.

## Use your own offline logs

Create JSONL, one record per problem/context depth 1 through 4:

```json
{"problem_id":"question-1","loop":4,"target":"1/2","answers":["0.5","1","0","1","0","0","1","0"]}
```

Then run `python lab.py --records your_logs.jsonl --output custom_results`. In each record, `answers` refers to eight completed continuations from the context, not to prior feedback alone. The rational-only canonicalizer converts fractions, integer strings and decimal strings (e.g., 0.5 = 1/2). It does not handle symbolic expressions, proof validity, units or approximate comparisons. For actual reasoning benchmarks, substitute a benchmark-appropriate verifier and canonicalizer. Store solutions and feedback in your production logs separately or as additional fields; selected rows retain additional fields verbatim. The target is for scoring only; never expose it to the solver or feedback model.

Output:
- selected_contexts.jsonl: newest eligible record per problem (accuracy <= 0.5; 1 < distinct canonical answers <= 4)
- report.json: context statistics, toy policy steps, Monte Carlo metrics
- sampling.csv: summary rates

Supplied example traces are hand-designed solely to exercise corner cases including fallback, all-correct groups, and diversity collapse. Selection counts do not estimate dataset yield on actual LLM traces.

To reproduce the real research, obtain the exact checkpoints, datasets, feedback generation and grading setup, and inference/reward configuration from the paper, using sufficient accelerators plus a separate test set. This lab motivates that workflow but is not a hardware benchmark.
