# Agent Selective Undo Companion Lab

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![Dependencies](https://img.shields.io/badge/Dependencies-None%20(stdlib)-238636.svg)](#run)
[![Tests](https://img.shields.io/badge/Tests-10%2F10%20passing-238636.svg)](#run)
[![Paper](https://img.shields.io/badge/Inspired%20by-arXiv%3A2612.48887-b31b1b.svg)](https://arxiv.org/abs/2612.48887)

A pure-Python standard-library demonstration of **counterfactual replay and selective undo**, inspired by Huang et al. (2026), [*What Must an Agent Remember to Undo Its Work?*](https://arxiv.org/abs/2612.48887).

> [!NOTE]
> This is an original teaching experiment — **not** the authors' benchmark or a real spreadsheet agent. There is no LLM, NLP, concurrent editing, spreadsheet I/O, or inferred operation discovery.

## Recorded Results (`results/summary.json` — Seed 42, 200 Histories)

Eight hand-designed families × `25` numeric instances = **`200` histories** (3 edits each, withdrawing the first). Of the `200` histories, **`150`** have uniquely defined valid outcomes and **`50`** are genuinely ambiguous or undefined.

| Policy | Exact | Wrong | Deferred | Clarifying Questions |
| --- | ---: | ---: | ---: | ---: |
| `literal writes` | 75 | 125 | 0 | 0 |
| `first compatible` | 75 | 125 | 0 | 0 |
| `final agreement, no reply` | 50 | **0** | 150 | 0 |
| `unique operation + reply` | 100 | **0** | 100 | 200 |
| `each-step agreement + reply` | 125 | **0** | 75 | 200 |
| **`final agreement + reply`** | **150** | **0** | 50 | 200 |
| `final agreement, copy omitted` *(ablation)* | 50 | 50 | 100 | 0 |

Key takeaways:
- Across the three matched-evidence policies (`200` questions each), requiring unique operation recovery (`100`), each-step agreement (`125`), and final counterfactual agreement (`150`) progressively resolves every uniquely defined case with **`0` wrong commits**.
- Omitting copy operations from the candidate menu (`final agreement, copy omitted`) introduces **`50` wrong commits** — illustrating that agreement-based safety is strictly conditional on candidate-menu coverage.

## Run

Python 3.10+ only — no dependencies, API keys, model downloads, or GPU required.

```bash
python3 experiment.py
python3 -m unittest -v
```

To change the numerical draws:

```bash
python3 experiment.py --seed 123 --per-family 10 --out results-new
```

## Design & Caveats

- Eight hand-designed families cover relative updates, absolute assignments, genuinely unresolved choices, later overwrites, operations equivalent after withdrawal, missing required source cells, invisible cap operations, and copy dependencies.
- The simulated user answers one distinguishing hypothetical example per ambiguous edit (selected by how many candidate pairs it separates), computed from reference operations. This simplified policy asks even when ambiguity would not affect withdrawal and is not a replication of the paper's online interruption policy.
- State is an immutable tuple of key/value pairs in canonical sorted key order (integer values; missing required inputs yield `None`, an absorbing failure). State-budget overflow, empty candidate menus, or unresolved outcomes defer rather than partially commit.
- The experiment demonstrates the counterfactual-replay algorithm, not statistical generalization or production agent performance.

## Files

- `undo.py` — operation evaluator, journal, hypothetical probes, counterfactual replay, and decision policies.
- `experiment.py` — paired scenario generator, scoring, and CSV/JSON exporter.
- `test_undo.py` — `10` behavioral unit tests.
- `results/summary.json` & `results/cases.csv` — default 200-history run outputs.
