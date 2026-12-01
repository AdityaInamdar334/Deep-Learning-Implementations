# Confronting the Partition Function: From Scratch (Chapter 18)

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-CPU-EE4C2C.svg)](https://pytorch.org/)
[![NumPy](https://img.shields.io/badge/NumPy%20%26%20SciPy-Exact%20%26%20AIS-013243.svg)](https://numpy.org/)
[![Tests](https://img.shields.io/badge/Tests-unittest-238636.svg)](#verification)

A CPU-only research lab accompanying Chapter 18 of Goodfellow, Bengio, and Courville (*Deep Learning*, 2016) and [`article.md`](./article.md). Compares **exact negative-phase MLE**, **Contrastive Divergence (CD-1)**, **Persistent Contrastive Divergence (PCD-1)**, **pseudolikelihood**, and **ratio matching** on a 12-spin Ising ring (`4,096` states), benchmarks **Direct IS vs. Bridge Sampling vs. Annealed Importance Sampling (AIS)** for $\log Z$ estimation, and demonstrates **Noise-Contrastive Estimation (NCE)**, **score matching**, and **multi-scale Denoising Score Matching (DSM)**.

> **Scope note:** All metrics are educational synthetic measurements, not compute-matched benchmarks (pseudolikelihood/ratio matching use full-batch deterministic optimization; bridge sampling uses privileged exact target draws; AIS uses 64 annealed Gibbs sweeps per particle). The 12-spin ring admits an analytic transfer-matrix partition function so ground truth is exact.

---

## Key Measured Results (`results/results.json` & `results/dsm.json`)

### 1. Coupling Recovery on a 12-Spin Periodic Ising Ring ($\beta_{\text{true}} = 1.2$, $\log Z_{\text{true}} = 15.5488$)

5 seeds (`400` minibatch updates for Exact / CD-1 / PCD-1) vs. full-batch deterministic pseudolikelihood and ratio matching:

| Method | Mean $\hat{\beta}$ | Mean test NLL | Notes |
| --- | ---: | ---: | --- |
| Exact negative phase (5 seeds) | `1.2041` | `3.0402` | Exact gradient over 4,096 states |
| Contrastive Divergence `CD1` (5 seeds) | `1.1918` | `3.0401` | 1 Gibbs sweep from data |
| Persistent CD `PCD1` (5 seeds) | `1.2071` | `3.0414` | Persistent chains (never used for eval) |
| Pseudolikelihood (full batch) | `1.1964` | `3.0399` | Logistic conditional NLL |
| Ratio matching (full batch) | `1.1945` | `3.0399` | Squared wrong-state conditional prob |

![State space scaling](figures/scaling.png)

![Energy landscape and likelihood](figures/energy.png)

![Exact likelihood surface](figures/likelihood.png)

![Training trajectory (final seed)](figures/training.png)

### 2. Partition Function ($\log Z$) Estimation (30 Seeds)

Estimating $\log Z(1.2) = 15.5488$ with `256` particles across `30` seeds:

| Estimator | $\log Z$ RMSE (30 seeds) | Notes |
| --- | ---: | --- |
| Direct Importance Sampling (IS) | `1.1980` | Uniform proposal, single step |
| Bridge Sampling | `0.2943` | Iterative equal-size bridge (privileged exact target samples) |
| **Annealed Importance Sampling (AIS)** | **`0.0490`** | 64 linear coupling increments × 1 Gibbs sweep (~24× lower RMSE than IS) |

![Direct IS vs Bridge vs AIS log-Z estimates](figures/normalizers.png)

### 3. NCE, Score Matching & Multi-Scale Denoising Score Matching (`dsm.py`)

- **NCE** (unnormalized Gaussian, true $\mu = 1.5, \sigma = 0.8, \log Z = 0.6958$): recovers $\hat{\mu} = 1.5020$, $\hat{\sigma} = 0.8046$, $\widehat{\log Z} = 0.7186$.
- **Score matching:** recovers $\hat{\mu} = 1.5018$, $\hat{\sigma} = 0.8034$ (empirical noisy $\sigma = 1.0042$ vs. `1.0`).
- **Multi-scale DSM (`dsm.py`, 75/25 Gaussian mixture):** uniform-grid score RMSE against the analytic smoothed-mixture score: `2.242` ($\sigma = 0.5$), `0.109` ($\sigma = 2.0$), `0.017` ($\sigma = 4.0$).

![Noise-Contrastive Estimation](figures/nce.png)

![Score matching geometry](figures/score.png)

![Multi-scale denoising score matching](figures/dsm.png)

---

## Quickstart

```bash
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python3 lab.py
python3 dsm.py
```

## Verification

```bash
python3 -m unittest -v
```

[`test_lab.py`](./test_lab.py) runs 6 unit tests verifying $\log Z(0) = N \ln 2$, exact transfer-matrix parity at $\beta = 1.2$, Gibbs spin domain `{-1, +1}`, AIS and Bridge exactness at $\beta = 0$, and finite-difference gradient parity of $\partial_\beta \log Z(\beta)$ to 7 decimal places.

## Exercises

- Match total site-update and energy-evaluation budgets when comparing Direct IS against AIS across couplings.
- Increase the learning rate in `fit()` and observe persistent-chain lag in PCD-1.
- Add an external magnetic field $h$ (two-parameter energy) and compare parameter error, held-out likelihood, and mode frequencies.
- Vary the noise distribution in NCE and track $\log Z$ error over repeated trials.
- Evaluate DSM score error weighted by the noisy marginal rather than uniformly over the grid.

## Files

| Path | Description |
| --- | --- |
| [`lab.py`](./lab.py) | 12-spin Ising exact/CD1/PCD1/pseudo/ratio training, IS/AIS/Bridge, NCE, and score matching |
| [`dsm.py`](./dsm.py) | Multi-scale Denoising Score Matching MLP on a 75/25 Gaussian mixture |
| [`test_lab.py`](./test_lab.py) | Fast CPU unit test suite (6 tests) |
| [`results/`](./results) | Recorded `results.json`, `dsm.json`, `dsm_weights.pt`, logs, and environment snapshot |
| [`figures/`](./figures) | All 8 generated figures |
| [`article.md`](./article.md) | Companion technical write-up |
