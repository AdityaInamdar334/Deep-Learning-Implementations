# Monte Carlo Methods from Scratch (Chapter 17)

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![NumPy](https://img.shields.io/badge/NumPy-MCMC%20%26%20QMC-013243.svg)](https://numpy.org/)
[![SciPy](https://img.shields.io/badge/SciPy-Sobol%20%26%20Stats-8CAAE6.svg)](https://scipy.org/)
[![Tests](https://img.shields.io/badge/Tests-unittest-238636.svg)](#verification)

A CPU-only companion to Chapter 17 of Goodfellow, Bengio, and Courville (*Deep Learning*, 2016). Isolates six foundational Monte Carlo mechanisms with reproducible synthetic experiments and 9 generated plots: **square-root convergence**, **rare-event importance sampling**, **Markov chain stationarity**, **bimodal MH mode-trapping vs. parallel tempering**, **correlated-Gaussian Gibbs vs. HMC**, and **randomized Sobol quasi-Monte Carlo**.

> **Scope note:** These are educational synthetic benchmarks, not matched-compute/wall-clock production sampler comparisons (parallel tempering uses 5 replicas and HMC evaluates gradients across 20 leapfrog steps per iteration). ESS is a simple autocorrelation estimate rather than rank-normalized split ESS.

---

## Key Measured Results (`results/results.json`)

### 1. Square-Root Convergence ($\pi$) & Randomized Sobol QMC
Estimating $\pi$ (100 replicates) and $\iint_{[0,1]^2} e^{x+y}\,dx\,dy = (e - 1)^2$ (32 replicates across $N = 2^5 \dots 2^{14}$):

| Samples $N$ | $\pi$ RMSE (i.i.d.) | $e^{x+y}$ RMSE (i.i.d.) | $e^{x+y}$ RMSE (Scrambled Sobol) |
| ---: | ---: | ---: | ---: |
| 32 | `0.2842` | `0.1964` | **`0.00884`** |
| 512 | `0.0698` | `0.0550` | **`0.000285`** |
| 4,096 | `0.0267` | `0.0206` | **`6.49e-6`** |
| 16,384 | `0.0126` | `0.0080` | **`4.10e-6`** *(~1,950× lower)* |

![Monte Carlo pi geometry](figures/pi_geometry.png)

![Square-root convergence of pi RMSE](figures/pi_convergence.png)

![i.i.d. uniform vs scrambled Sobol QMC](figures/qmc.png)

### 2. Rare-Event Importance Sampling ($P(\mathcal{N}(0,1) > 4) = 3.167 \times 10^{-5}$)
`10,000` samples per replicate across `200` replicates comparing direct indicator counts against a shifted $\mathcal{N}(4, 1)$ proposal:

| Estimator | Zero-hit replicates | RMSE | Median weight ESS |
| --- | ---: | ---: | ---: |
| Direct Monte Carlo | `76.0%` | `5.82e-5` | — |
| **Importance Sampling ($\mathcal{N}(4,1)$)** | `0.0%` | **`6.77e-7`** *(~86× lower)* | `10.3` |

![Rare-event direct vs importance sampling](figures/rare_event.png)

### 3. Markov Chain Stationarity
Two-state chain with transition matrix `[[0.9, 0.1], [0.3, 0.7]]` converges in 20 steps to `[0.74997, 0.25003]` vs. exact stationary vector `[0.75, 0.25]`:

![Convergence to stationary distribution](figures/stationarity.png)

### 4. Bimodal Mixing: Metropolis–Hastings vs. Parallel Tempering (10 Seeds)
Equal mixture $0.5\,\mathcal{N}(-6, 1) + 0.5\,\mathcal{N}(6, 1)$, `6,000` iterations (`1,000` burn-in) across 10 seeds (`11..110`):

| Sampler | Mean acceptance | Mean $|$mode occupancy error$|$ | Result |
| --- | ---: | ---: | --- |
| Single-chain MH | `70.6%` | **`0.5000`** | Trapped in one mode across all 10 seeds |
| **Parallel Tempering (5 replicas)** | `74.6%` | **`0.0296`** | Visits both modes reliably across all 10 seeds |

![MH failure on separated modes](figures/mixing.png)

![Tempered densities and energy barriers](figures/tempering.png)

![10-seed mode coverage: MH vs parallel tempering](figures/mode_coverage.png)

### 5. Correlated Bivariate Gaussian ($\rho = 0.99$, 10 Seeds): Gibbs vs. HMC
Coordinate Gibbs vs. fixed-trajectory HMC (`20` leapfrog steps, $\epsilon = 0.05$):

| Sampler | Median ESS (10 seeds) | Mean HMC acceptance |
| --- | ---: | ---: |
| Coordinate Gibbs | `52.4` | — |
| **HMC (20 leapfrog steps)** | **`684.5`** *(~13× higher)* | `98.7%` |

![Gibbs vs HMC trace on correlated Gaussian](figures/correlation.png)

---

## Quickstart

```bash
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python3 lab.py
```

## Verification

```bash
python3 -m unittest -v
```

[`test_lab.py`](./test_lab.py) runs 6 tests verifying bimodal target symmetry, rare-event importance sampling accuracy (`< 5%` relative error), MH and parallel-tempering output shapes, Gibbs/HMC bivariate sampling shapes, and zero ESS for constant chains.

## Extensions

Try overdispersed starting points, longer chains, heavier-tailed importance proposals, and matched density/gradient evaluation budgets; use ArviZ for rank-normalized split $\hat{R}$ and bulk/tail ESS, or implement Sequential Monte Carlo (SMC) with resampling and particle rejuvenation.

## Files

| Path | Description |
| --- | --- |
| [`lab.py`](./lab.py) | End-to-end script reproducing all six experiments and 9 plots |
| [`test_lab.py`](./test_lab.py) | Fast CPU unit test suite (6 tests) |
| [`results/`](./results) | Recorded `results.json`, `run.log`, and `tests.log` |
| [`figures/`](./figures) | All 9 generated figures |
| [`FIGURE-GUIDE.md`](./FIGURE-GUIDE.md) | Figure index and notes |
