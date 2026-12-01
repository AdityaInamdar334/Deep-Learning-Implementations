# Representation Learning from Scratch (Illustrated Chapter 15 Lab)

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-CPU-EE4C2C.svg)](https://pytorch.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.8-F7931E.svg)](https://scikit-learn.org/)
[![Tests](https://img.shields.io/badge/Tests-unittest-238636.svg)](#verification)

A CPU-only illustrated research companion to Chapter 15 of Goodfellow, Bengio, and Courville (*Deep Learning*, 2016) and [`article.md`](./article.md). Combines five reproducible experiments (**frozen feature probes**, **nuisance salience**, **color-shortcut domain shift**, **compositional generalization**, and **analytic ReLU depth folding**) with 16 original plots and conceptual diagrams. No model weights, external datasets, API keys, or GPU are required.

> **Scope note:** Small educational models and synthetic datasets isolate conceptual mechanisms rather than benchmark foundation models. Contrastive training uses an MLP with mild augmentation and small batches (not a full SimCLR reproduction), and no CLIP, DINO, or JEPA checkpoints are trained.

---

## Key Measured Results (`results/results.json`)

### 1. Frozen Feature Probes on Digits (3 Seeds: `11, 22, 33`)

Fixed stratified 70/30 split (`1,257 / 540`) of `sklearn.datasets.load_digits`, 35 epochs per trained encoder (Adam `0.002`, batch size 128), and frozen logistic regression (`C = 10`) on matched nested class-balanced subsets of 1, 5, 20, and 80 labels per class. Unsupervised encoders see training images only (no labels).

| Representation | 1-shot | 5-shot | 20-shot | 80-shot |
| --- | ---: | ---: | ---: | ---: |
| **Raw Pixels (64-dim)** | 62.0% | 87.7% | **93.2%** | **96.0%** |
| **PCA (train-fitted)** | 62.8% | **87.8%** | 93.1% | 95.6% |
| Random Encoder | 49.1% | 72.5% | 82.8% | 88.3% |
| Autoencoder | 62.5% | 86.0% | 91.4% | 94.6% |
| **Denoising Autoencoder** | **64.0%** | 85.5% | 91.4% | 94.2% |
| Contrastive (SimCLR-style) | 59.3% | 85.1% | 90.7% | 94.1% |

*Key takeaway:* Learned encoders clearly beat an untrained random encoder (`+13–15` points at 1–5 shots), while aligned 8×8 digits keep raw pixels and PCA highly competitive.

![Label efficiency across frozen linear probes](figures/label_efficiency.png)

![Learned embedding geometry](figures/embedding_geometry.png)

### 2. Reconstruction Variance vs. Task Salience (3 Seeds)

`6,000` synthetic vectors (`4,000` train / `2,000` test per seed) with **63 duplicate nuisance coordinates** and **1 low-amplitude predictive marker**. Rank-1 PCA in original coordinates explains `99.8%` of total variance yet fails downstream classification (`50.5%`), whereas task-informed coordinate weighting (`w = 30`) recovers `100.0%` accuracy at the cost of higher global reconstruction MSE:

| Rank-1 PCA variant | Variance explained | Global MSE | Marker MSE | Downstream accuracy |
| --- | ---: | ---: | ---: | ---: |
| Ordinary PCA | **99.81%** | **`0.00016`** | `0.01000` | 50.5% |
| Task-weighted PCA (`w = 30`) | 63.17% | `0.08134` | **`3.88e-6`** | **100.0%** |

![Salience: reconstruction variance versus task relevance](figures/salience.png)

### 3. Domain Shift & Color-Shortcut Reversal (3 Seeds)

Three independent `3,000`-example sets (`train`, `same-environment test`, `shifted test`) where color agrees with the label `98%` of the time in source and `2%` in target, while the shape signal is noisy but invariant:

| Model / Strategy | Test accuracy |
| --- | ---: |
| Shortcut model (in-distribution, 98% color corr.) | 98.2% |
| Shortcut model (shifted target, 2% color corr.) | **9.3%** |
| Shape-only invariant model (shifted target) | **81.7%** |
| Color-flip augmented model (shifted target) | **81.7%** |

![Domain shift and shortcut reversal](figures/shortcut.png)

### 4. Compositional Generalization & Analytic Depth

- **Compositional generalization:** Deterministic additive target over 4 binary attributes, holding out all combinations where the first two attributes are both active:
  - Explicit attribute representation MAE: **`1.78e-15`**
  - One-hot identifier representation MAE: **`4.67`**
- **Analytic ReLU depth folding:** Exact composition of ReLU tent maps illustrating exponential linear-region growth with depth:

![Exponential linear region folding from depth](figures/depth.png)

---

## Illustrated Concept Diagrams (`diagrams.py`)

In addition to the 5 experimental plots above, [`diagrams.py`](./diagrams.py) generates 11 conceptual figures mapped to the sections of [`article.md`](./article.md) (see [`FIGURE-GUIDE.md`](./FIGURE-GUIDE.md)):

| Concept | Diagram |
| --- | --- |
| Encoder & feature geometry | ![Encoder](figures/encoder.png) |
| XOR non-linear separation | ![XOR](figures/xor.png) |
| Greedy layer-wise pretraining | ![Pretraining](figures/pretraining.png) |
| Contrastive NT-Xent geometry | ![Contrastive](figures/contrastive.png) |
| Transfer & domain adaptation | ![Transfer](figures/transfer.png) |
| Multimodal alignment (CLIP) | ![CLIP](figures/clip.png) |
| Latent mixtures & causal factors | ![Mixture](figures/mixture.png) ![Causal](figures/causal.png) |
| Distributed hyperplanes & manifolds | ![Hyperplanes](figures/hyperplanes.png) ![Manifold](figures/manifold.png) |
| Predictive world models (JEPA) | ![JEPA](figures/jepa.png) |

---

## Quickstart

```bash
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python3 lab.py
python3 diagrams.py
```

*(Tested with Python + PyTorch `2.10.0+cpu`, NumPy `2.3.5`, scikit-learn `1.8.0`, and Matplotlib `3.10.8`. Re-running overwrites `results/` and `figures/`.)*

## Verification

```bash
python3 -m unittest -v
```

[`test_lab.py`](./test_lab.py) verifies:
- Positive-pair NT-Xent loss is strictly lower than shifted negative pairs.
- Contrastive loss produces finite gradients for both views.
- `augment()` preserves tensor shapes and `[0, 1]` bounds.
- `probe()` achieves exact separation on linearly separable toy data.

## Code Overview & Files

- `augment`: constructs positive views using brightness gain and Gaussian noise.
- `contrastive`: symmetric NT-Xent loss with diagonal masking.
- `run` / `main`: trains all encoders across seeds `{11, 22, 33}`, fits frozen linear probes, runs salience/shift/composition studies, and saves JSON + figures.

| Path | Description |
| --- | --- |
| [`lab.py`](./lab.py) | End-to-end 3-seed benchmark and experimental plot generator |
| [`diagrams.py`](./diagrams.py) | Generator for the 11 conceptual architecture/theory diagrams |
| [`test_lab.py`](./test_lab.py) | Fast CPU unit test suite (4 tests) |
| [`results/`](./results) | Recorded `results.json`, `run.log`, and `tests.log` |
| [`figures/`](./figures) | All 16 measured plots and conceptual diagrams |
| [`FIGURE-GUIDE.md`](./FIGURE-GUIDE.md) | Section-by-section figure placement guide for `article.md` |
| [`article.md`](./article.md) | Companion technical essay |
