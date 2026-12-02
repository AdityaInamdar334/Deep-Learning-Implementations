# Approximate Inference from Scratch (Chapter 19)

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![NumPy](https://img.shields.io/badge/NumPy%20%26%20SciPy-VI%20%26%20EM-013243.svg)](https://numpy.org/)
[![Tests](https://img.shields.io/badge/Tests-unittest-238636.svg)](#verification)

A CPU-only educational lab accompanying Chapter 19 of Goodfellow, Bengio, and Courville (*Deep Learning*, 2016). Isolates five core approximate-inference phenomena on analytical and synthetic reference distributions: **Gaussian mean-field variance collapse**, **explaining-away mode locking**, **monotonic Expectation–Maximization (EM)**, **MAP sparse coding via ISTA**, and the **amortization gap** of a restricted inference function.

> **Scope note:** All experiments use analytical or synthetic single-seed (`seed = 42`) distributions. ISTA uses a fixed random dictionary (no dictionary learning), and the amortization demonstration fits a deliberately restricted clipped linear regression to the exact posterior $\sigma(4x)$ as a supervised illustration rather than an ELBO-trained VAE.

---

## Key Measured Results (`results.json`)

### 1. Gaussian Mean-Field Variance Underestimation ($\rho = 0.99$)
Exact bivariate normal covariance $C = \begin{bmatrix} 1 & 0.99 \\ 0.99 & 1 \end{bmatrix}$ approximated by factorized mean-field $Q = \operatorname{diag}(1 / \operatorname{diag}(C^{-1}))$:

| Metric | Value |
| --- | ---: |
| Marginal variance ratio $Q_{00} / C_{00}$ | **`0.0199`** *(1.99% of true variance)* |
| Forward $\operatorname{KL}(q \| p)$ | **`1.9585`** nats |

![Mean-field Gaussian variance collapse](figures/gaussian.png)

### 2. Explaining Away & Mean-Field Mode Locking
Two binary causes with $x = 1, \sigma = 0.2$ (`log_evidence = -0.00264`). The exact posterior places `50.0%` mass on `(1, 0)` and `50.0%` on `(0, 1)`. Coordinate-ascent mean-field locks onto a single mode from asymmetric initializations and stalls at a high-KL saddle point from `[0.5, 0.5]`:

| Initialization $r_0$ | Converged $r$ | $\operatorname{KL}(q \| p)$ | ELBO |
| --- | --- | ---: | ---: |
| `[0.9, 0.1]` | `[1.000, 0.000]` | **`0.6931`** ($\approx \ln 2$) | `-0.6958` |
| `[0.1, 0.9]` | `[0.000, 1.000]` | **`0.6931`** ($\approx \ln 2$) | `-0.6958` |
| `[0.5, 0.5]` | `[0.500, 0.500]` | `5.5569` | `-5.5595` |

![Explaining away: exact vs mean-field approximations](figures/explaining_away.png)

### 3. Expectation–Maximization (2-Component 1D GMM)
`700` draws from $\mathcal{N}(-2, 0.7^2)$ and `300` from $\mathcal{N}(3, 1.1^2)$ (`50` EM steps):
- **Log-likelihood:** monotonically improves from `-2,887.0` to **`-1,784.7`**
- **Recovered parameters:** means `[-2.023, 3.014]`, stds `[0.693, 1.069]`, weights `[0.702, 0.298]`

![EM observed-data log likelihood](figures/em.png)

### 4. MAP Sparse Inference via ISTA
Fixed normalized `16 × 32` random dictionary ($\lambda = 0.12$, `300` iterations):
- **Objective:** monotonically decreases from `1.0218` to **`0.4891`** (`6` nonzero coordinates)

![ISTA sparse-code optimization](figures/ista.png)

### 5. Restricted Inference Function (Amortization Gap)
Clipped linear regression fit to exact nonlinear posterior $\sigma(4x)$ evaluated on a uniform grid over `[-3, 3]`:
- **Mean KL (restricted linear approximation):** **`0.0483`**
- **Exact / refined KL:** `0.0000`

![Restricted linear inference function vs exact posterior](figures/amortization.png)

---

## Illustrated Conceptual Diagrams (`diagrams.py`)

In addition to the 5 measured plots above, [`diagrams.py`](./diagrams.py) generates 16 conceptual diagrams (including the cover illustration) mapped to [`article.md`](./article.md) (see [`FIGURE-GUIDE.md`](./FIGURE-GUIDE.md)):

![Cover: exact posterior vs optimal independent approximation](figures/cover.png)

| Concept | Diagram |
| --- | --- |
| Generative vs. inference & binary state scaling | ![Inference](figures/inference.png) ![Scaling](figures/scaling.png) |
| Explaining-away collider, ELBO gap & KL directions | ![Collider](figures/collider.png) ![ELBO](figures/elbo.png) ![KL](figures/kl.png) |
| EM cycle, sparse coding & soft thresholding | ![EM cycle](figures/em_cycle.png) ![Sparse code](figures/sparse.png) ![Soft threshold](figures/threshold.png) |
| Mean-field vs. structured VI & variance vs. $\rho$ | ![Mean field](figures/meanfield.png) ![Variance](figures/variance.png) |
| Amortized inference & unrolled LISTA | ![Amortized](figures/amortized.png) ![LISTA](figures/lista.png) |
| VAE, normalizing flows & simulation-based inference | ![VAE](figures/vae.png) ![Flow](figures/flow.png) ![SBI](figures/sbi.png) |

---

## Quickstart

```bash
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python3 lab.py
python3 diagrams.py
```

## Verification

```bash
python3 -m unittest -v
```

[`test_lab.py`](./test_lab.py) runs 5 tests checking exact Gaussian mean-field variance (`0.0199`), binary posterior normalization and symmetry, the variational lower bound ($\text{ELBO} \le \log Z$), monotonic EM log-likelihood, and monotonic ISTA objective + exact soft-thresholding.

## Exercises

- Vary $\rho$ in `gaussian_vi(rho)` and plot variance ratio vs. $\operatorname{KL}(q \| p)$.
- Change binary observation noise $\sigma$ and initializations $r_0$ to inspect ELBO gaps.
- Modify EM initialization and verify monotonic log-likelihood improvement.
- Sweep ISTA regularization $\lambda$ to observe sparsity vs. reconstruction tradeoffs.
- Replace linear regression in the amortization demo with a sigmoid model and compare mean KL on the same grid.

## Files

| Path | Description |
| --- | --- |
| [`lab.py`](./lab.py) | End-to-end script reproducing all five experiments and measured plots |
| [`diagrams.py`](./diagrams.py) | Generator for the 16 conceptual inference diagrams |
| [`test_lab.py`](./test_lab.py) | Fast CPU unit test suite (5 tests) |
| [`results.json`](./results.json) | Recorded metrics across all five experiments |
| [`run.log`](./run.log) & [`tests.log`](./tests.log) | Reference execution and test logs |
| [`figures/`](./figures) | All 21 generated figures (5 measured plots + 16 conceptual diagrams) |
| [`FIGURE-GUIDE.md`](./FIGURE-GUIDE.md) | Section-by-section figure placement guide for [`article.md`](./article.md) |
| [`article.md`](./article.md) | Companion technical essay |
