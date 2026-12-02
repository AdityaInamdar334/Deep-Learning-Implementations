# Plato's Key: A Controlled Coordinate-Alignment Lab

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![NumPy](https://img.shields.io/badge/NumPy-Procrustes%20SVD-013243.svg)](https://numpy.org/)
[![Tests](https://img.shields.io/badge/Tests-unittest-238636.svg)](#verification)

A controlled synthetic linear-algebra laboratory inspired by Stanford Hazy Research's [Plato's Key](https://hazyresearch.stanford.edu/blog/2026-11-25-platos-key). Generates three 16-dimensional representation spaces from shared Gaussian latents via fixed orthogonal rotations, isotropic scales (`[1.0, 1.7, 0.7]`), and offsets, then evaluates Procrustes alignment (`800` calibration / `400` held-out test, `5` seeds) alongside shuffled-pairing and missing-feature negative controls.

> **Scope note:** This is an original synthetic linear-algebra demonstration, **not** a replication of Stanford's LLM results. Perfect transfer is built into the positive-control data-generating assumptions and is not evidence for real LLM universality; the missing-feature control illustrates that no donor can recover an independent absent variable.

---

## Key Measured Results (`results.json`, 5 Seeds: `11, 22, 33, 42, 55`)

| Condition | Description | Mean held-out accuracy |
| --- | --- | ---: |
| `native` | Target-space analytical readout on native coordinates | `100.0%` |
| `raw` | Unaligned donor coordinates fed directly into target readout | `13.7%` |
| `shuffled` | Procrustes map fit on shuffled donor–target pairs | `10.0%` |
| **`aligned`** | Procrustes + scale/offset alignment ($A \to B$, RMSE `3.01e-15`) | **`100.0%`** |
| **`direct`** | Direct alignment ($A \to C$) | **`100.0%`** |
| **`chained`** | Composed alignment ($A \to B \to C$) | **`100.0%`** |
| `missing_feature_transfer` | Independent binary feature absent from donor (vs. `100.0%` native) | `50.6%` |

![Synthetic coordinate-alignment experiment across 5 seeds](figures/transfer.png)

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

[`test_lab.py`](./test_lab.py) runs 3 unit tests verifying exact recovery of a known orthogonal + scale + shift transform (`atol=1e-10`), orthogonality of the SVD Procrustes rotation ($R^\top R = I$), and held-out transfer (`aligned == 1.0`, `chained == 1.0`, `raw < 0.5`).

## Extensions

Vary latent dimension $d$, additive observation noise, calibration sample count, or introduce a nonlinear distortion between spaces to explore where linear coordinate alignment breaks down.

## Files

| Path | Description |
| --- | --- |
| [`lab.py`](./lab.py) | Procrustes alignment, chained transfer, and negative-control script |
| [`test_lab.py`](./test_lab.py) | Fast CPU unit test suite (3 tests) |
| [`results.json`](./results.json) | Per-seed and mean accuracy / RMSE results across 5 seeds |
| [`tests.log`](./tests.log) | Reference test output |
| [`figures/transfer.png`](./figures/transfer.png) | 5-seed bar chart of held-out accuracy across all conditions |
