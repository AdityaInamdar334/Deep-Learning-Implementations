# Voice agent scheduling lab

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=flat-square&logo=python&logoColor=white)](./voice_lab.py)
[![Dependencies](https://img.shields.io/badge/Core-Stdlib%20Only-10b981?style=flat-square)](./voice_lab.py)
[![Tests](https://img.shields.io/badge/Tests-6%2F6%20passing-2ea44f?style=flat-square)](./test_voice_lab.py)
[![Paper](https://img.shields.io/badge/Inspired%20By-LLaDA3.0--Live%20(arXiv%3A2612.44721)-B31B1B?style=flat-square)](https://arxiv.org/abs/2612.44721)

An original CPU-only deterministic simulator motivated by [LLaDA3.0-Live](https://arxiv.org/abs/2612.44721). This is not the neural model, an audio playback system, or a measured hardware benchmark.

---

## Verified Simulation Results (`results/summary.csv`, 4 Scenarios × 3 Policies = 12 Outcomes)

| Scenario | Policy | Requests | Mean Ack (ms) | Max Ack (ms) | Stale Results Played | Stale Dropped | Obsolete Audio (ms) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `single` | `blocking` / `duplex_*` | 1 | 150 | 150 | 0 | 0 | 0 |
| `change_during_ack` | `blocking` | 2 | 1,450 | 2,750 | 1 | 0 | 500 |
| `change_during_ack` | `duplex_unguarded` | 2 | **150** | **150** | 1 | 0 | 500 |
| `change_during_ack` | **`duplex_guarded`** | 2 | **150** | **150** | **0** | **1** | **0** |
| `change_while_waiting` | `blocking` | 2 | 825 | 1,500 | 1 | 0 | 500 |
| `change_while_waiting` | `duplex_unguarded` | 2 | **150** | **150** | 1 | 0 | 500 |
| `change_while_waiting` | **`duplex_guarded`** | 2 | **150** | **150** | **0** | **1** | **0** |
| `rapid_changes` | `blocking` | 3 | 2,200 | 3,600 | 2 | 0 | 1,000 |
| `rapid_changes` | `duplex_unguarded` | 3 | **150** | **150** | 2 | 0 | 1,000 |
| `rapid_changes` | **`duplex_guarded`** | 3 | **150** | **150** | **0** | **2** | **0** |

- **Key Takeaway:** Duplex scheduling cuts worst-case acknowledgment latency from `3,600 ms` to **`150 ms`** (`24×` faster on `rapid_changes`), but concurrency alone (`duplex_unguarded`) still plays every stale tool completion (`4/4`, `2,000 ms` obsolete audio) until generation-guarded cancellation (`duplex_guarded`) suppresses all `4/4` stale results (`0 ms` obsolete audio).
- **Unit tests:** `6 / 6` passing in `0.001s` ([`test_voice_lab.py`](./test_voice_lab.py)).

## Reproduce

Python 3.10+, standard library only.

```bash
python -m unittest -v
python voice_lab.py --out results
```

Four scenarios and three policies share the same recognized-intent arrival times and synthetic tool durations. The blocking baseline waits for the prior result playback to finish; the concurrent policies accept new intents immediately and model clearing pending audio. Only the guarded policy suppresses obsolete completions.

All accepted requests schedule a 150 ms acknowledgment delay, 450 ms acknowledgment duration and 500 ms result duration; audio is serialized. Every new intent supersedes previous intents. Stale result count refers to the latest externally arrived request at playback start. The audio-cleared metric counts aborted pending or ongoing audio duration, not physical transport timing. No backend cancellation or side effects are simulated.

- results/summary.csv: all 12 outcomes
- results/events.csv: event timelines
- results/report.json: structured result and effective audio intervals

Modify SCENARIOS or timing constants in voice_lab.py. Tests include same-time arrivals and completions (new intent wins) and clearing playback already in progress.

Original simulation results were generated in the execution workspace; no RTX, Apple GPU, speech model or API was used.
