# DreamDraw Vector Representation Companion Lab

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![Dependencies](https://img.shields.io/badge/Deps-NumPy%20%7C%20SciPy%20%7C%20Pillow-013243.svg)](#reproduce-the-reported-experiments)
[![Tests](https://img.shields.io/badge/Tests-5%2F5%20passing-238636.svg)](#reproduce-the-reported-experiments)
[![Paper](https://img.shields.io/badge/Inspired%20by-arXiv%3A2612.48847-b31b1b.svg)](https://arxiv.org/abs/2612.48847)

An original, CPU-only educational companion lab illustrating the core vector-representation mechanics of **DreamDraw v40** (Liao, 2026, [arXiv:2612.48847](https://arxiv.org/abs/2612.48847)): low-dimensional contour compression (PCA codec), permutation-invariant set matching (Hungarian bipartite assignment), and depth-sorted editable SVG serialization.

> [!NOTE]
> This lab is **not** a reproduction of DreamDraw's training pipeline and does not train or run the official checkpoint by default. All geometry and prompts are synthetic or original.

## Recorded Results (`results/summary.json`)

### 1. PCA Contour Codec (`1,600` train / `400` test contours, `96×96` raster IoU)

| PCA Components | Coordinate RMSE | Mean Raster IoU |
| ---: | ---: | ---: |
| **2** | `0.07102` | `0.8487` |
| **4** | `0.04735` | `0.9093` |
| **8** | `0.02296` | `0.9582` |
| **16** | `0.00318` | `0.9928` |
| **32** | `0.00102` | `0.9981` |
| **64** | `0.00024` | **`0.9995`** |

### 2. Permutation-Invariant Path Token Matching (`400` paired sets, 15D synthetic tokens)

| Paths per Set | Random-Order MSE | Optimal Bipartite MSE | Reduction |
| ---: | ---: | ---: | ---: |
| **8** | `2.0862` | `1.4660` | `-29.7%` |
| **16** | `2.0536` | `1.2772` | `-37.8%` |
| **32** | `2.0622` | `1.1267` | `-45.4%` |
| **64** | `2.0558` | `0.9989` | **`-51.4%`** |

### 3. Depth-Sorted SVG Serialization & Editability

- **Shuffled input order produces byte-identical SVG:** `true` (`shuffled_svg_identical: true`)
- **Size:** `674` bytes raw / `265` bytes gzipped (`results/original.svg`, single-path recolor in `results/edited.svg`).

> Optimizing squared distance via bipartite matching reduces that same cost by definition; no conclusions on neural model quality or convergence follow from these synthetic numbers.

## Reproduce the Reported Experiments

Requires Python 3.10+, NumPy, SciPy, and Pillow.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python3 lab.py --out results
python3 -m unittest -v
```

Generated artifacts in `results/`:
- `codec.csv` — PCA reconstruction metrics by shape family and component count.
- `assignment.csv` — all `400` pairs of synthetic token sets with paired random and optimal costs.
- `summary.json` — aggregate codec, matching, and SVG byte metrics.
- `original.svg` / `edited.svg` — depth-sorted path records and a single-path recolor demonstration.

## Optional Official-Model Benchmark

Clone and install the official repository ([LBK888/DreamDraw](https://github.com/LBK888/DreamDraw)) and run `official_benchmark.py` using that environment's Python interpreter with `--repo` pointing to the clone. Pin `--revision` to a verified commit when comparing runs:

```bash
python3 official_benchmark.py --repo /path/to/DreamDraw --device cpu --seeds 1 --steps 30 --candidates 1
```

Use `--device cuda` with a compatible CUDA build and expand seeds, steps, and candidates as resources permit. The default grid is 48 independent CLI launches (measuring process-level latency including initialization; warm the checkpoint cache manually first). Every generated SVG, JSON metadata, subprocess log, and CSV row is retained. XML parsing verifies well-formedness, not safety or visual quality.

The official runner has not been tested with real DreamDraw weights in this environment (local unit tests verify its SVG metric function). The published model and inference code are licensed CC BY 4.0 by Bo-Kai Liao and are not redistributed here.
