# Representation Learning Laboratory (Chapter 15)

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-CPU-EE4C2C.svg)](https://pytorch.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-Probes%20%26%20PCA-F7931E.svg)](https://scikit-learn.org/)
[![Tests](https://img.shields.io/badge/Tests-unittest-238636.svg)](#verification)

A CPU-only guided laboratory accompanying Chapter 15 of *Deep Learning* and [`article.md`](./article.md). Compares identical 16-dimensional encoders under **reconstruction (AE)**, **plain two-view matching**, **contrastive (InfoNCE)**, and **VICReg** against **raw pixels**, **PCA**, and **random features** via frozen linear probes (1, 5, 20, and 100 labels per class), alongside a synthetic **color-shortcut domain-shift** and **compositional zero-shot** study (`transfer.py`).

> **Scope note:** Figures show mean ± population standard deviation across 3 seeds (`0, 1, 2`), not confidence intervals. Do not interpret these controlled toy benchmarks as large-scale SSL, causal identification, CLIP, or JEPA reproductions.

---

## Key Results

### 1. Frozen Linear Probes & Collapse Diagnostics (`outputs/results.json`, 3 seeds)

Identical 2-layer encoders (`64 → 128 → 16`) trained for 50 epochs on Digits (`seed ∈ {0, 1, 2}`), evaluated with frozen logistic regression on clean and noisy ($\sigma = 0.35$) test digits:

| Method | Effective rank | Mean feature std | 1-shot clean | 5-shot clean | 100-shot clean | 5-shot noisy | 100-shot noisy |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Raw Pixels (64-dim) | `20.53` | `0.2295` | 56.4% | 81.5% | **96.1%** | 38.9% | 34.6% |
| PCA (16-dim) | `11.97` | `0.4621` | 48.7% | 80.3% | 93.9% | 61.6% | 76.6% |
| Random Encoder | `9.95` | `0.0561` | 43.3% | 68.4% | 82.8% | 38.0% | 41.0% |
| Autoencoder (`ae`) | `9.55` | `1.5170` | 60.4% | 82.2% | 93.6% | 61.3% | 67.6% |
| Plain Matching (`match`) | `5.91` | **`6.74e-5`** | 39.3% | 56.7% | 80.4% | 30.8% | 39.9% |
| **Contrastive** | **`15.67`** | `0.1794` | 50.7% | 78.2% | 92.2% | 63.1% | 73.9% |
| **VICReg** | `8.78` | `1.1300` | **71.3%** | **85.3%** | 93.1% | **73.7%** | **79.5%** |

- **Collapse without repulsion/variance regularization:** `match` drives mean feature std down to `6.74e-5`, performing worse than an untrained random encoder (`56.7%` vs `68.4%` at 5-shot clean).
- **Few-shot & noisy robustness:** `vicreg` achieves the highest 1-shot clean (`71.3%`), 5-shot clean (`85.3%`), and noisy probe accuracy (`79.5%` at 100-shot), while `contrastive` maximizes effective rank (`15.67 / 16`).

![Frozen linear probes on clean digits](outputs/clean.png)

![Frozen linear probes on noisy digits](outputs/noise.png)

![Feature standard deviation collapse diagnostic](outputs/collapse.png)

### 2. Domain Shift & Compositional Zero-Shot Transfer (`outputs/transfer.json`)

Training with 98% shape–color correlation and testing with reversed 2% correlation (`transfer.py`):

| Representation | Train accuracy (98% corr.) | Reversed test accuracy (2% corr.) |
| --- | ---: | ---: |
| Raw RGB channels | 99.8% | **33.5%** |
| Color-invariant grayscale | 99.8% | **99.8%** |
| Geometry shape descriptor | 99.3% | **99.5%** |

- **Zero-shot attribute composition:** A linear observation-to-attribute map fit on 3 of 4 `(shape, color)` combinations recovers the held-out `[1, 1]` descriptor to machine precision (`[1.0, 1.0]`).

---

## Guided Learning Path (`guided.ipynb`)

1. **XOR geometry:** Transform the input space before fitting a linear classifier.
2. **Digits & split hygiene:** Inspect held-out splits; labels are used only for stratification and frozen probes.
3. **Raw & PCA baselines:** Inspect shapes, rank, and parameter counts.
4. **Reconstruction (AE):** Train the autoencoder objective and inspect loss curves.
5. **Two-view matching collapse:** Minimize plain MSE between augmented views and observe scale/rank collapse.
6. **Contrastive & VICReg:** Implement InfoNCE positive indexing and variance/covariance regularization.
7. **Frozen few-shot probes:** Evaluate 1/5/20/100-shot accuracy on clean and noisy digits.
8. **Domain shift & zero-shot:** Run color-shortcut reversal and compositional attribute alignment.
9. **Full benchmark:** Reproduce the 3-seed, 50-epoch curves.

---

## Quickstart

```bash
python3 -m venv .venv
source .venv/bin/activate          # Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
jupyter lab guided.ipynb
```

### Reproduce full 3-seed benchmark & transfer study

```bash
python3 lab.py --epochs 50 --seeds 0 1 2
python3 transfer.py
```

*(Re-running overwrites `outputs/`. Preserve recorded outputs before changing settings, and use a separate validation split for any hyperparameter tuning.)*

## Verification

```bash
python3 -m unittest discover -s tests -v
```

`tests/test_representation.py` verifies the collapse/SSL rankings in `outputs/results.json`, domain-shift and zero-shot recovery in `outputs/transfer.json`, live gradients for `contrastive()` and `vicreg()`, `effective_rank()` boundary behavior, and all companion artifacts.

## Exercises

- Predict the loss for constant matching embeddings, then verify it.
- Remove each VICReg term separately and inspect feature variance, rank, and probe accuracy.
- Add a projector head and compare its features against encoder features.
- Reverse the color correlation in `transfer.py`, switch the target from shape to color, and explain why channel summation fails.
- Replace the linear observation transform in the zero-shot exercise with a nonlinear transform and inspect linear-alignment failure.

## Files

| Path | Description |
| --- | --- |
| [`guided.ipynb`](./guided.ipynb) | Interactive 9-step guided notebook using functions from `lab.py` |
| [`lab.py`](./lab.py) | 3-seed SSL benchmark (Pixels, PCA, Random, AE, Match, Contrastive, VICReg) |
| [`transfer.py`](./transfer.py) | Color-shortcut domain-shift and compositional zero-shot experiment |
| [`outputs/`](./outputs) | Saved `results.json`, `transfer.json`, and plots (`clean.png`, `noise.png`, `collapse.png`) |
| [`tests/test_representation.py`](./tests/test_representation.py) | Unit and artifact verification suite |
| [`article.md`](./article.md) | Companion technical write-up, references, and limitations |
