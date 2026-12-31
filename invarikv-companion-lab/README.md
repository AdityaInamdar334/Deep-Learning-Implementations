# InvariKV-Inspired Schedule Invariance Companion Lab

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![Dependencies](https://img.shields.io/badge/Dependencies-None%20(stdlib)-238636.svg)](#run)
[![Tests](https://img.shields.io/badge/Tests-5%2F5%20passing-238636.svg)](#run)
[![Paper](https://img.shields.io/badge/Inspired%20by-arXiv%3A2612.48839-b31b1b.svg)](https://arxiv.org/abs/2612.48839)

An independent, pure-Python didactic CPU companion lab inspired by Chen et al. (2026), [*InvariKV*](https://arxiv.org/abs/2612.48839). It isolates why KV-cache eviction/refresh schedules and speculative decoding drafts can cause output drift when cache transitions are tied to serving-step boundaries rather than committed token positions.

## What This Lab Demonstrates

Across **64 seeds** and **96 generated token IDs** per run (`refresh_interval = 8`, `keep_at_refresh = 6`, `vocab = 97`), the lab compares five serving step schedules (`single [1]`, `three [3]`, `four [4]`, `seven [7]`, and `mixed [2, 7, 1, 5, 3]`) under two policies:

- **`delayed` (deliberately defective):** defers a due cache refresh until the end of the current multi-token step, so tokens generated past a refresh boundary observe an obsolete cache.
- **`invariant` (position-aligned):** caps each step at the next refresh boundary so every committed position sees the exact same cache state regardless of batch/draft chunking.

It also runs a **speculative rollback demo** showing how a vote leaked from a rejected draft contaminates subsequent cache state and changes the next sampled token, whereas a commit-only transaction preserves exact state identity.

## Recorded Results (`results/summary.json`)

### Schedule Invariance (64 seeds × 96 tokens vs `[1]` reference)

| Mode | Schedule | Comparisons | Identical Tokens | Identical All States | Min First Difference |
| --- | --- | ---: | ---: | ---: | ---: |
| `delayed` | `single` (`[1]`) | 64 | 64 / 64 | 64 / 64 | — |
| `delayed` | `three` (`[3]`) | 64 | **0 / 64** | **0 / 64** | pos **9** |
| `delayed` | `four` (`[4]`) | 64 | 64 / 64 | 64 / 64 | — |
| `delayed` | `seven` (`[7]`) | 64 | **0 / 64** | **0 / 64** | pos **9** |
| `delayed` | `mixed` (`[2,7,1,5,3]`) | 64 | **0 / 64** | **0 / 64** | pos **9** |
| `invariant` | `single` (`[1]`) | 64 | **64 / 64** | **64 / 64** | — |
| `invariant` | `three` (`[3]`) | 64 | **64 / 64** | **64 / 64** | — |
| `invariant` | `four` (`[4]`) | 64 | **64 / 64** | **64 / 64** | — |
| `invariant` | `seven` (`[7]`) | 64 | **64 / 64** | **64 / 64** | — |
| `invariant` | `mixed` (`[2,7,1,5,3]`) | 64 | **64 / 64** | **64 / 64** | — |

Notice the control: `four` (`[4]`) evenly divides `refresh_interval = 8`, so even `delayed` matches `64/64`—confirming that divergence is specifically caused by stepping across a refresh boundary (`three`, `seven`, `mixed` all diverge immediately at token position **9**).

### Speculative Rollback Isolation (`seed = 42`, position 16 → 17)

| Path | Matches Clean State? | Next Sampled Token | State Hash Prefix |
| --- | --- | ---: | --- |
| Clean baseline (`committed_token = 2`) | Reference | `54` | `d2dfc312920fc4d7...` |
| Commit-only transaction (`rejected_draft = 3` dropped) | **Yes** (`true`) | `54` | `d2dfc312920fc4d7...` |
| Leaked draft vote (`rejected_draft = 3` voted on live cache) | **No** (`false`) | `83` | `15dc28c61c6a8420...` |

## Run

Python 3.10+ only — no external packages, GPU, or model checkpoints required.

```bash
python3 experiment.py
python3 -m unittest -v
```

## Files

- `experiment.py` — toy deterministic decoder, cache state machine, `delayed` vs `invariant` scheduling policies, rollback demo, and CSV/JSON exporter.
- `test_experiment.py` — 5 unit tests covering position-boundary invariance, delayed-boundary divergence, aligned-schedule control, commit-only rollback, and seed reproducibility.
- `results/comparisons.csv` — per-seed comparison table (`640` rows) with first token/state divergence positions and SHA-256 hashes.
- `results/summary.json` — aggregate counts, rollback demonstration hashes, and run configuration.

## Scope & Limitations

This is a hash-based deterministic toy state machine, **not** a neural network or an implementation of InvariKV, its quantization scheme, or speculative attention kernels. There is no GPU benchmark. SHA-256 state hashing makes the toy intentionally hypersensitive to any cache state discrepancy to illustrate the scheduling invariant cleanly; it is not representative of real-world LLM token divergence rates. The `delayed` policy is deliberately defective.
