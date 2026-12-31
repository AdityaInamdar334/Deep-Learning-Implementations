# ProtoGuard-Inspired Release-Gate Companion Lab

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![Dependencies](https://img.shields.io/badge/Dependencies-None%20(stdlib)-238636.svg)](#run)
[![Tests](https://img.shields.io/badge/Tests-6%2F6%20passing-238636.svg)](#run)
[![Paper](https://img.shields.io/badge/Inspired%20by-arXiv%3A2612.48936-b31b1b.svg)](https://arxiv.org/abs/2612.48936)

An independent, pure-Python exhaustive CPU simulation inspired by Chen et al. (2026), [*ProtoGuard*](https://arxiv.org/abs/2612.48936). It models a multi-reviewer release gate (`quality`, `security`, `architecture`, `documentation`) and shows how enforcing protocol invariants at the state-transition boundary eliminates premature and unsafe decisions across every possible verdict assignment and message arrival order.

## What This Lab Demonstrates

The experiment exhaustively evaluates all **16** Boolean verdict assignments ($2^4$) across all **24** reviewer arrival permutations ($4!$) — **384** total scenarios — under the policy:
- `0` objections → `DEPLOY`
- `1` objection → `REVISE`
- `≥ 2` objections → `HOLD`

It compares two paths:
- **`early` baseline (deliberately defective):** decides after observing only the first two arriving votes.
- **`ReleaseGate` (deterministic protocol gate):** validates before mutating committed state, requires all four current-round verdicts, enforces branch consistency (`choice == policy(votes)`), and rejects premature decisions, duplicate reviewers, unrecognized sender roles, non-Boolean payloads, and stale rounds.

## Recorded Results (`results/summary.json`)

| Metric | Value | Notes |
| --- | ---: | --- |
| Total exhaustive scenarios | **384** | `16` verdict assignments × `24` arrival permutations |
| `early` baseline correct decisions | **168 / 384** (`43.75%`) | Deciding after 2 of 4 votes |
| `ReleaseGate` correct decisions | **384 / 384** (`100.0%`) | Exact match across all arrival orders |
| `early` unsafe `DEPLOY` decisions | **72 / 384** (`18.75%`) | Deployed when ground truth was `REVISE` or `HOLD` |
| `ReleaseGate` unsafe `DEPLOY` decisions | **0 / 384** (`0.0%`) | All unsafe deployments prevented |
| Premature decision attempts blocked | **1,536** | `4` deliberately injected premature attempts × `384` cases |

## Run

Python 3.10+ only — no external packages or LLM calls required.

```bash
python3 experiment.py
python3 -m unittest -v
```

## Files

- `experiment.py` — `ReleaseGate` state machine, policy function, and 384-case exhaustive simulator.
- `test_experiment.py` — 6 unit tests covering premature decisions, duplicate/unknown/malformed inputs, sender authorization, stale rounds, contradicting decisions, and the exhaustive sweep.
- `results/cases.csv` — per-scenario outcomes (`384` rows) across all verdict assignments and arrival orders.
- `results/summary.json` — aggregate counts for correctness, unsafe deploys, and blocked premature attempts.

## Scope & Limitations

This lab simulates decisions locally without executing deployments or invoking an LLM. It is **not** the ProtoGuard framework, a session-type verifier, a production authorization system, or an LLM-benchmark replication. Role identifiers are trusted in-memory strings rather than authenticated identities, and the exhaustive proof applies only to this defined finite state space.
