# Deep Generative Models: Guided CPU Laboratory (Chapter 20)

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-CPU-EE4C2C.svg)](https://pytorch.org/)
[![Notebook](https://img.shields.io/badge/Jupyter-guided__lab.ipynb-F37626.svg)](./guided_lab.ipynb)
[![Tests](https://img.shields.io/badge/Tests-unittest-238636.svg)](#verification)

An 8-lesson, CPU-only research laboratory accompanying Chapter 20 of Goodfellow, Bengio, and Courville (*Deep Learning*, 2016) and [`article.md`](./article.md). Covers **exact-partition RBMs & REINFORCE variance reduction** (`foundations.py`), a 3-seed comparison of **VAE, GAN, RealNVP, Diffusion, and Flow Matching** on an 8-mode 2D target (`lab.py`), and **Euler vs. Heun ODE solvers & one-step endpoint distillation** (`transport.py`) — plus an executed interactive notebook ([`guided_lab.ipynb`](./guided_lab.ipynb)).

> **Scope note:** These are controlled synthetic 2D/binary educational benchmarks, not compute-matched foundation-model comparisons. The distillation demo (`transport.py`) uses 40-step teacher endpoints and does not establish wall-clock speedups or reproduce MeanFlow.

---

## Key Measured Results

### 1. Exact RBM & REINFORCE Variance Reduction (`foundations.py` / `foundations.log`)
- **Exact binary RBM:** test NLL drops from `4.1608` (independent Bernoulli baseline) to **`2.2408`** (exact partition normalization `1.0000001`).
- **REINFORCE Bernoulli logit derivative (`0.21`):** baseline subtraction reduces estimator standard deviation from `0.3203` to **`1.49e-8`**.

![Boltzmann graph topologies](figures/boltzmann_graphs.png)

### 2. Five Generative Models on an 8-Mode 2D Ring (`results.json`, 3 Seeds, 1,000 Steps)

| Model | Mode coverage | Proximity (↑) | Mode TV (↓) | Sliced $W_1$ (↓) |
| --- | ---: | ---: | ---: | ---: |
| **VAE** | `8 / 8` | `0.226` | **`0.0352`** | `0.2638` |
| **GAN** | `8 / 8` | `0.373` | `0.0487` | `0.1489` |
| **RealNVP** | `8 / 8` | **`0.491`** | `0.0719` | **`0.1379`** |
| **Diffusion** | `8 / 8` | `0.257` | `0.0675` | `0.2068` |
| **Flow Matching (40 Euler)** | `8 / 8` | `0.364` | `0.0474` | `0.1506` |

*Key tradeoff:* VAE achieves the most balanced mode occupancy (`0.0352` mode TV) at the cost of lower sample proximity (`0.226`), whereas RealNVP achieves the highest proximity (`0.491`) and lowest sliced $W_1$ (`0.1379`).

![Seed-0 sample comparison across five generators](figures/samples.png)

![3-seed metric comparison](figures/metrics.png)

![Forward diffusion noising and training losses](figures/forward_noise.png)

![Generator training losses](figures/losses.png)

### 3. ODE Solvers & One-Step Endpoint Distillation (`transport_results.json`, 3 Seeds)

| Method | Field evaluations (NFE) | Mean Sliced $W_1$ (↓) |
| --- | ---: | ---: |
| Independent endpoint regression (naive 1-step) | 1 | `1.2647` |
| Teacher — 1 Euler step | 1 | `1.0831` |
| Teacher — 10 Euler steps | 10 | `0.1607` |
| Teacher — 5 Heun steps | 10 | `0.1534` |
| Teacher — 40 Euler steps | 40 | **`0.1506`** |
| **One-pass distilled student** | **1** | **`0.1564`** |

![Flow ODE solver step sweep](figures/solver.png)

![One-step endpoint distillation vs independent regression and solvers](figures/transport.png)

---

## 8-Lesson Guided Learning Path

1. **Exact probability (`foundations.py`):** Exact `logsumexp` RBM objective vs. independent Bernoulli.
2. **Random gradients (`foundations.py`):** Derive the Bernoulli logit score $y - p$ and compare raw vs. baseline-subtracted REINFORCE variance.
3. **Build the target (`lab.py`):** Inspect the 8-mode 2D Gaussian ring and measure the finite-sample metric noise floor.
4. **Learn five generators (`lab.py`):** Read and run `VAE`, `GAN`, `RealNVP`, `Diffusion`, and `Flow`.
5. **Interpret the metrics:** Compare proximity, mode TV, coverage, and sliced $W_1$ across seeds.
6. **Separate training and sampling:** Sweep 1, 4, 10, and 40 Euler steps on paired initial noise (`figures/solver.png`).
7. **Research extensions:** Try unequal mode weights, matched compute budgets, and validation splits.
8. **One-step distillation & Heun solvers (`transport.py`):** Compare independent regression against teacher-coupled endpoint distillation and 5-step Heun vs. 10-step Euler at equal 10 NFE.

---

## Quickstart

### Interactive Jupyter notebook (recommended)

```bash
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
python -m pip install -r requirements.txt
python -m jupyter lab guided_lab.ipynb
```

### Reproduce full 3-seed scripts

```bash
python3 foundations.py
python3 lab.py --steps 1000 --seeds 0 1 2
python3 transport.py
```

*(Preserve recorded results before rerunning, as scripts overwrite their output files.)*

## Verification

```bash
python3 -m unittest -v
```

[`test_lab.py`](./test_lab.py) runs 4 tests checking exact `RealNVP` invertibility and log-determinant cancellation (`atol=1e-5`), zero `sliced_w1` metric identity, `Flow.sample()` output shape, and strict monotonicity of the `Diffusion` $\bar{\alpha}$ schedule.

## Files

| Path | Description |
| --- | --- |
| [`guided_lab.ipynb`](./guided_lab.ipynb) | Executed interactive 8-lesson guided notebook |
| [`foundations.py`](./foundations.py) | Exact-partition binary RBM and REINFORCE variance reduction |
| [`lab.py`](./lab.py) | 3-seed benchmark of VAE, GAN, RealNVP, Diffusion, and Flow Matching |
| [`transport.py`](./transport.py) | Euler vs. Heun solvers and one-step endpoint distillation |
| [`test_lab.py`](./test_lab.py) | Fast CPU unit test suite (4 tests) |
| [`results.json`](./results.json) & [`transport_results.json`](./transport_results.json) | Saved 3-seed metrics |
| [`figures/`](./figures) | All 7 generated plots (`boltzmann_graphs.png`, `forward_noise.png`, `losses.png`, `metrics.png`, `samples.png`, `solver.png`, `transport.png`) |
| [`article.md`](./article.md) | Companion technical write-up, limitations, and bibliography |
