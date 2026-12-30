# Angle-Scheduled Muon: a scale-invariant optimization lab

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=flat-square&logo=python&logoColor=white)](./lab.py)
[![Tests](https://img.shields.io/badge/Tests-9%2F9%20passing-2ea44f?style=flat-square)](./test_lab.py)
[![Paper](https://img.shields.io/badge/Paper-arXiv%3A2612.34357-B31B1B?style=flat-square)](https://arxiv.org/abs/2612.34357)
[![Runs](https://img.shields.io/badge/Runs-27%20(3%20scales%20×%203%20rules%20×%203%20seeds)-111827?style=flat-square)](./results/report.json)

A CPU NumPy educational companion to Huang et al. (2026), [Angle-Scheduled Muon](https://arxiv.org/abs/2612.34357). It is not the authors' training code and does not benchmark GPT or CIFAR-100. For the official implementation see [AMAP-ML/ASM](https://github.com/AMAP-ML/ASM).

---

## Verified Reference Results (`results/report.json`, 300 Steps, Seeds `42–44`)

All 27 runs start from the exact same function (`initial test loss = 1.0354 ± 0.0460`) with weight matrices rescaled to initial Frobenius norms `1`, `4`, and `16`:

| Initial Scale | Rule | Final Held-Out Loss (mean ± std) | First Rel. Step | Last Rel. Step | Final Weight Norm |
| ---: | :--- | ---: | ---: | ---: | ---: |
| **1** | `fixed` | `7.79e-5 ± 2.16e-5` | 0.02000 | 0.01186 | 1.69 |
| **1** | `asm` | `1.91e-4 ± 3.93e-5` | 0.02000 | 0.02000 | 2.64 |
| **1** | **`asm_decay`** | **`2.02e-5 ± 4.09e-6`** | 0.02000 | 0.00632 | 1.22 |
| **4** | `fixed` | `0.1115 ± 0.0116` | 0.00500 | 0.00475 | 4.21 |
| **4** | `asm` | `1.91e-4 ± 3.93e-5` | 0.02000 | 0.02000 | 10.57 |
| **4** | **`asm_decay`** | **`2.02e-5 ± 4.09e-6`** | 0.02000 | 0.00632 | 4.90 |
| **16** | `fixed` | `0.7176 ± 0.0466` | 0.00125 | 0.00122 | 16.40 |
| **16** | `asm` | `1.91e-4 ± 3.93e-5` | 0.02000 | 0.02000 | 42.26 |
| **16** | **`asm_decay`** | **`2.02e-5 ± 4.09e-6`** | 0.02000 | 0.00632 | 19.58 |

- **Key Takeaway:** Under exact positive-scale invariance, `fixed` collapses by **9,209×** from scale `1` (`7.79e-5`) to scale `16` (`0.7176`), whereas `asm` (`1.91e-4`) and `asm_decay` (`2.02e-5`) produce **identical loss trajectories across all three initial scales**.
- **Unit tests:** `9 / 9` passing in `0.052s` ([`test_lab.py`](./test_lab.py)).

## Run

Python 3.10+ and NumPy are required.

```bash
python -m pip install -r requirements.txt
python -m unittest -v
python lab.py
python lab.py --steps 600 --scales 1 4 16 --seeds 42 43 44 --output longer
```

## Experiment

Train an 8x12 bias-free linear map followed by per-sample L2 normalization to reproduce normalized outputs from a fixed random teacher. Inputs are 512 independently drawn Gaussian training vectors and 512 held-out vectors per seed. Full-batch gradient and momentum (beta=.9), exact thin SVD polar direction, 300 steps. Three initial matrices have the same orientation and norms 1, 4, and 16. Positive rescaling leaves the modeled function exactly invariant.

- fixed: normalize the polar direction to an absolute Frobenius update norm of .02; because every parameter matrix has the same shape, this corresponds to Muon-style constant absolute update scale in the exact-SVD case (not production Muon).
- asm: normalize the same direction to a relative update norm of .02 times the current weight norm.
- asm_decay: same relative control with target .02 through step 30 and then .02*(t/30)^(-.5). This is a deliberately simplified schedule with flat q(t), not the main paper recipe.

No weight decay, per-matrix norm preservation, auxiliary optimizer, Nesterov momentum, or finite Newton-Schulz iterations are present. The exact SVD direction provides a clean geometric reference rather than a fast implementation. The toy problem deliberately satisfies exact scale invariance and uses identical starting functions. Loss is half the mean squared L2 distance between predicted and target unit vectors (0 to 2), not cross-entropy.

Default seeds 42–44; outcomes are summarized across seeds (population standard deviation). The 27 runs share data and initial orientations per seed and differ in scale and update rule. This isolates scale sensitivity under a common base schedule rather than establishing an optimizer leaderboard under individually tuned hyperparameters. No GPU performance measurements.

Outputs: trace.csv records pre-update train/held-out loss, pre-update weight norm and update norm, relative step and actual Euclidean angle; runs.csv records each run including held-out loss after the final step; report.json aggregates all seeds.

## Tests

The nine unit tests verify the semi-orthogonal polar direction, finite-difference gradient, positive-scale invariance, scale-covariant relative updates, accurate angle calculation, zero direction handling, decay schedule and trajectory matching.
