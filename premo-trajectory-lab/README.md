# PreMo-Inspired Toy Trajectory Codec Lab

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![NumPy](https://img.shields.io/badge/Dependency-NumPy-013243.svg)](#run)
[![Tests](https://img.shields.io/badge/Tests-5%2F5%20passing-238636.svg)](#run)
[![Paper](https://img.shields.io/badge/Inspired%20by-arXiv%3A2612.47921-b31b1b.svg)](https://arxiv.org/abs/2612.47921)

An original CPU-only NumPy companion lab illustrating **prefix-complete, coarse-to-fine geometric action representations**, motivated by Wu, Li, and Zhang (2026), [*PreMo*](https://arxiv.org/abs/2612.47921).

> [!NOTE]
> This lab does **not** use a VLM, robot, PreMo weights, or a learned refinement policy. Its greedy refinement loop observes a known synthetic reference trajectory (an oracle encoder, not a robot planner). Never send its curves to a physical robot.

## Experimental Setup (`results/metadata.json`)

- **Coarse stage (`budget = 0`):** clamped cubic B-spline with no interior knots preserving both endpoints exactly (`endpoint_error = 0.0` everywhere).
- **Refinement stages (`budget ∈ {1, 2, 4, 8, 12}`):** greedy selection from `41` compact $C^2$ basis functions with quantized amplitudes (`quantization_step = 0.002`), stopping early once max point error drops below `0.005` (`stop_max_point_error`).
- **Sweep:** `3` seeds (`7, 17, 27`) × `3` trajectory families (`smooth`, `detour`, `fine`) × `100` trials × `6` budgets = **`5,400` rows** (`101` timesteps each).

## Recorded Results (`results/summary.csv`)

### Overall (`all`, `900` trials per budget)

| Refinement Budget | Position RMSE | Max Point Error | Endpoint Error | Step RMSE | Mean Updates Used |
| ---: | ---: | ---: | ---: | ---: | ---: |
| **0** (coarse only) | `0.03273` | `0.07859` | `0.0` | `0.00525` | `0.00` |
| **1** | `0.02341` | `0.05132` | `0.0` | `0.00355` | `0.81` |
| **2** | `0.01658` | `0.03829` | `0.0` | `0.00309` | `1.62` |
| **4** | `0.00865` | `0.02167` | `0.0` | `0.00243` | `3.18` |
| **8** | `0.00505` | `0.01390` | `0.0` | `0.00187` | `5.92` |
| **12** | **`0.00400`** | **`0.01201`** | `0.0` | **`0.00161`** | `8.56` |

### By Trajectory Family (`300` trials per family × budget)

| Family | Budget `0` RMSE | Budget `4` RMSE | Budget `8` RMSE | Budget `12` RMSE | Reduction (`0 → 12`) | Mean Used @ `12` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `smooth` | `0.00285` | `0.00187` | `0.00171` | `0.00171` | `-40.1%` | `1.80` (early stop) |
| `detour` | `0.06334` | `0.01182` | `0.00666` | `0.00534` | **`-91.6%`** | `12.00` |
| `fine` | `0.03199` | `0.01228` | `0.00680` | `0.00494` | **`-84.5%`** | `11.89` |

## Run

Python 3.10+ with NumPy:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python3 lab.py
python3 -m unittest -v
```

## Files

- `lab.py` — clamped cubic B-spline coarse fit, compact $C^2$ basis library, greedy quantized refinement encoder, and 5,400-row benchmark runner.
- `test_lab.py` — 5 unit tests verifying prefix completeness, determinism, exact endpoint preservation, monotone error reduction, and step budgets.
- `results/summary.csv` — aggregate RMSE, max point error, endpoint error, step RMSE, and updates used across `all`, `smooth`, `detour`, and `fine`.
- `results/runs.csv` — all `5,400` individual trial rows.
- `results/metadata.json` — seeds, basis count, quantization step, and early-stop threshold.
- `results/example-{smooth,fine,detour}.npz` — saved example trajectories across refinement prefixes.

## Scope & Limitations

This toy preserves both endpoints exactly, unlike general quantized control-point prediction, and does not implement PreMo's residual FSQ or adaptive knot insertion. It does not establish physical execution success, collision avoidance, inference latency gains, or hidden-state readout.
