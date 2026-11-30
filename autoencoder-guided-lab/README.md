# Autoencoders: A Guided Research Laboratory (Chapter 14)

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-CPU-EE4C2C.svg)](https://pytorch.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-PCA%20%26%20Probes-F7931E.svg)](https://scikit-learn.org/)
[![Tests](https://img.shields.io/badge/Tests-unittest-238636.svg)](#verification)

An interactive, CPU-only research lab accompanying Chapter 14 of *Deep Learning* and [`article.md`](./article.md). Start with the 7-lesson guided notebook ([`guided_lab.ipynb`](./guided_lab.ipynb)), then inspect or reproduce the full multi-seed benchmarks ([`lab.py`](./lab.py) and [`probe.py`](./probe.py)). No GPU, external dataset download, or API key is required.

> **Methodological note:** Experiment A (`lab.py`) compares reconstruction objectives including a 96-dimensional overcomplete sparse model, while Experiment B (`probe.py`) compares matched 8-dimensional bottlenecks on a stratified split. Do not pool measurements across the two experiments. The guided notebook (`guided_lab.ipynb` / `guided_lab.py`) uses one seed (`seed = 0`) for speed and adds an educational 2D VAE lesson.

---

## Key Results

### Experiment A — Reconstruction Objectives (`results.json`, 3 seeds)

Comparison of clean and noisy ($\sigma = 0.3$) test MSE on $8 \times 8$ Digits. The identity map achieves zero clean error by definition but degrades sharply under noise; denoising beats the standard bottleneck AE on noisy inputs, while the 96-dimensional sparse AE achieves the lowest non-identity clean MSE.

| Model | Clean MSE | Noisy MSE | Mean zero fraction |
| --- | ---: | ---: | ---: |
| Identity baseline | `0.0000` | `0.0522` | — |
| PCA (8 components) | `0.0240` | `0.0327` | — |
| Bottleneck AE (8-dim) | `0.0247` | `0.0425` | `34.4%` |
| **Denoising AE (8-dim)** | `0.0275` | **`0.0325`** | `37.1%` |
| **Sparse AE (96-dim)** | **`0.0049`** | `0.0376` | `46.9%` |
| Contractive AE (8-dim) | `0.0331` | `0.0387` | `41.9%` |

![Reconstruction error comparison](figures/errors.png)

![Held-out reconstructions across autoencoder objectives](figures/reconstructions.png)

### Experiment B — Frozen Linear Probes Under Noise (`probe_results.json`, 3 seeds)

All learned models share a matched 8-dimensional bottleneck. A frozen linear probe (`StandardScaler` + logistic regression) is trained on clean codes only, then evaluated across a shared Gaussian noise sweep $\sigma \in \{0, 0.15, 0.30, 0.50\}$. Raw pixels win when clean (`97.8%`) but collapse to `20.9%` at $\sigma = 0.50$, whereas PCA (`66.4%`) and the Denoising AE (`59.0%`) preserve far stronger accuracy under heavy corruption.

| Representation | $\sigma = 0.00$ | $\sigma = 0.15$ | $\sigma = 0.30$ | $\sigma = 0.50$ |
| --- | ---: | ---: | ---: | ---: |
| Raw Pixels (64-dim) | **97.8%** | 70.2% | 40.2% | 20.9% |
| **PCA (8-dim)** | 89.8% | **90.0%** | **83.1%** | **66.4%** |
| Clean AE (8-dim) | 88.3% | 86.6% | 71.3% | 47.9% |
| **Denoising AE (8-dim)** | 81.2% | 79.5% | 74.4% | **59.0%** |
| Sparse AE (8-dim) | 59.4% | 58.0% | 46.5% | 32.3% |
| Masked AE (8-dim) | 84.4% | 77.3% | 57.4% | 35.9% |

*(Note: one of the three `Sparse AE (8)` seeds collapsed to dead units in the tight 8-dim bottleneck, pulling down its 3-seed mean; see [`probe_results.json`](./probe_results.json) for per-seed traces.)*

![Linear probe accuracy across noise levels](figures/probe_accuracy.png)

![Reconstruction MSE across noise levels](figures/probe_mse.png)

### Lesson 7 — 2D Variational Autoencoder (`guided_outputs/vae_samples.png`)

The guided lab concludes with a small 2D VAE trained with a fixed-variance Gaussian decoder and summed KL divergence, allowing direct sampling from the 2D latent prior:

![2D VAE prior samples](guided_outputs/vae_samples.png)

---

## Guided Learning Path (`guided_lab.ipynb`)

Start with the notebook rather than the full benchmark. Each lesson introduces one mechanism, shows its PyTorch/NumPy implementation, and ends with a targeted exercise:

| Lesson | Topic | Core exercise |
| :---: | --- | --- |
| **01** | Data inspection & identity baseline | Predict identity MSE at $\sigma = 0$ and verify with `corrupt(..., sigma=0)`. |
| **02** | Linear compression with PCA | Fit PCA with 2, 8, and 16 components on training data; select width on a validation split (never test). |
| **03** | Autoencoder from scratch in PyTorch | Compute every layer's parameter count (including biases) by hand and verify against PyTorch. |
| **04** | Change the task, not the architecture | Train clean, denoising, sparse, and masked variants; explain why the denoising target is clean $x$ rather than noisy $u$. |
| **05** | Visual reconstruction inspection | Find a reconstruction that morphs into a different digit and explain why conditional-mean prediction blurs ambiguous inputs. |
| **06** | Frozen linear probes | Compare clean vs. noisy rankings; explain how a deterministic encoder can help a linear classifier without adding mutual information. |
| **07** | Small 2D Variational Autoencoder | Sweep $\beta \in \{0.1, 1, 4\}$ on validation, tracking reconstruction and KL separately. |

---

## Quickstart

### Interactive notebook (recommended)

```bash
python3 -m venv .venv
source .venv/bin/activate          # Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m pip install jupyterlab
jupyter lab guided_lab.ipynb
```

### Headless scripts & full multi-seed benchmarks

```bash
# Run the 7-lesson guided script without Jupyter (writes to guided_outputs/)
python3 guided_lab.py

# Run the full multi-seed benchmarks (writes to results.json, probe_results.json, figures/)
python3 lab.py
python3 probe.py
```

## Verification

```bash
python3 -m unittest discover -s tests -v
```

`tests/test_autoencoders.py` verifies Experiment A reconstruction rankings, Experiment B linear-probe noise robustness, the guided output schema, and presence of all companion scripts, notebook, and figures.

---

## Reading Order & Files

Read [`article.md`](./article.md) sections 1–7 alongside lessons 1–5, section 16 alongside lesson 6, and section 8 alongside lesson 7.

| Path | Description |
| --- | --- |
| [`guided_lab.ipynb`](./guided_lab.ipynb) / [`guided_lab.py`](./guided_lab.py) | 7-lesson interactive notebook and headless Python equivalent |
| [`lab.py`](./lab.py) & [`results.json`](./results.json) | Experiment A: 3-seed reconstruction objectives (Clean, Denoising, Sparse 96-dim, Contractive, PCA, Identity) |
| [`probe.py`](./probe.py) & [`probe_results.json`](./probe_results.json) | Experiment B: 3-seed matched 8-dim bottleneck linear probes across $\sigma \in \{0, 0.15, 0.3, 0.5\}$ |
| [`guided_outputs/`](./guided_outputs) | Saved single-seed guided run metrics and plots (including `vae_samples.png`) |
| [`figures/`](./figures) | Multi-seed benchmark plots (`errors.png`, `reconstructions.png`, `probe_accuracy.png`, `probe_mse.png`) |
| [`tests/test_autoencoders.py`](./tests/test_autoencoders.py) | Unit and artifact verification suite |
| [`article.md`](./article.md) & [`PUBLISHING.md`](./PUBLISHING.md) | Companion technical write-up and publishing notes |
