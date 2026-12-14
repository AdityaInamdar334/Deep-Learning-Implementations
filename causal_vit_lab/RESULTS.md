# Causal Vision Transformer Companion Lab — RTX 3060 Benchmark Results

Controlled CIFAR-10 experiment comparing three identical-size Vision Transformers (`809,354` parameters each: 4 layers, width 128, 4 heads, 4×4 patches, 64 raster-order patches + final `[CLS]` token, no data augmentation, AdamW `lr=1e-3`, `weight_decay=0.05`, 20 epochs, fixed 45k/5k train/val split, official 10k test split evaluated only on the best full-image validation checkpoint).

All aggregated metrics below are reported as **mean ± sample standard deviation** across 3 seeds (`42`, `43`, `44`).

---

## 1. Environment & Verification

| Field | Value |
| :--- | :--- |
| **GPU** | NVIDIA GeForce RTX 3060 Laptop GPU (6144 MiB VRAM, 80 W cap) |
| **NVIDIA Driver / CUDA** | `595.112.07` / CUDA `13.2` |
| **Python** | CPython `3.12.16` |
| **PyTorch / TorchVision** | `torch==2.15.0+cu132`, `torchvision==0.29.2`, `triton==3.9.0` |
| **Matplotlib / NumPy** | `matplotlib==3.11.2`, `numpy==2.5.5` |
| **Run Configuration** | `--epochs 20 --batch 128 --workers 2 --device cuda --out results` |
| **Seeds** | `42`, `43`, `44` (3 full runs, 9 trained models total) |
| **Causal Mask Unit Test** | `test_mask.py` passed (`causal=True` max delta `0.0`; `causal=False` max delta `0.094154`) |
| **Smoke Test** | Passed (`--epochs 1 --limit 256 --batch 32 --workers 0 --out smoke`, kept separate from `results/`) |

Full environment and GPU snapshots are saved in [`results/environment.txt`](results/environment.txt) and [`results/gpu.txt`](results/gpu.txt).

---

## 2. Prefix Accuracy & Loss Summary (Mean ± Sample SD, n = 3)

![Prefix Test Accuracy](results/prefix_accuracy.png)

### Test Accuracy (%) by Visible Raster-Order Patches

| Mode | 16 patches (25%) | 32 patches (50%) | 48 patches (75%) | 64 patches (100%) | Best Val Acc (64) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`bidirectional`** | 24.19 ± 1.13% | 44.47 ± 2.61% | 60.94 ± 2.02% | 67.99 ± 1.27% | 69.05 ± 1.14% |
| **`causal`** | 25.26 ± 0.86% | 46.56 ± 0.43% | 64.25 ± 0.43% | **70.23 ± 0.18%** | **71.40 ± 0.41%** |
| **`causal_prefix`** | **41.68 ± 0.69%** | **57.13 ± 0.46%** | **64.31 ± 0.89%** | 65.33 ± 1.18% | 65.76 ± 0.38% |

### Test Cross-Entropy Loss by Visible Raster-Order Patches

| Mode | 16 patches | 32 patches | 48 patches | 64 patches |
| :--- | :---: | :---: | :---: | :---: |
| **`bidirectional`** | 3.1832 ± 0.1342 | 1.9688 ± 0.1335 | 1.2150 ± 0.0716 | 0.9524 ± 0.0441 |
| **`causal`** | 2.9543 ± 0.0095 | 1.8129 ± 0.0650 | 1.1055 ± 0.0207 | **0.8863 ± 0.0230** |
| **`causal_prefix`** | **1.6391 ± 0.0153** | **1.2224 ± 0.0137** | **1.0151 ± 0.0163** | 0.9782 ± 0.0214 |

---

## 3. RTX 3060 Runtime & Memory Benchmarks (Mean ± Sample SD, n = 3)

### Training Speed & Peak Allocated CUDA Memory

| Mode | Total Train Time (20 ep) | Mean Epoch Time | Training Tokens (20 ep) | Peak CUDA Allocated |
| :--- | :---: | :---: | :---: | :---: |
| **`bidirectional`** | 198.62 ± 3.05 s | 9.93 ± 0.15 s | 58.50 ± 0.00 M | 350.03 ± 0.00 MiB (`367,033,856` B) |
| **`causal`** | 202.71 ± 1.44 s | 10.14 ± 0.07 s | 58.50 ± 0.00 M | 350.10 ± 0.00 MiB (`367,109,632` B) |
| **`causal_prefix`** | 128.77 ± 0.94 s | 6.44 ± 0.05 s | 36.94 ± 0.41 M | 350.10 ± 0.00 MiB (`367,109,632` B) |

### Test Evaluation Latency (10,000 Test Examples, Batch Size 128)

| Mode | n = 16 patches | n = 32 patches | n = 48 patches | n = 64 patches |
| :--- | :---: | :---: | :---: | :---: |
| **`bidirectional`** | 0.742 ± 0.013 s | 0.774 ± 0.017 s | 0.765 ± 0.011 s | 0.793 ± 0.036 s |
| **`causal`** | 0.756 ± 0.032 s | 0.772 ± 0.019 s | 0.797 ± 0.013 s | 0.794 ± 0.034 s |
| **`causal_prefix`** | 0.772 ± 0.026 s | 0.777 ± 0.010 s | 0.794 ± 0.017 s | 0.806 ± 0.029 s |

---

## 4. Key Findings & Methodological Caveats

1. **Controlled mask-only comparison (`causal` vs. `bidirectional`):**
   - Both modes train on the exact same `58.50M` tokens (`45,000 × 65 × 20`) with identical architecture and hyperparameters.
   - `causal` outperformed `bidirectional` at every prefix length, achieving **70.23 ± 0.18%** vs. **67.99 ± 1.27%** full-image test accuracy (**+2.24 pp**) with noticeably lower cross-seed variance, at only **+2.06%** wall-clock training overhead (`202.71 s` vs. `198.62 s`) and nearly identical peak allocated CUDA memory (`350.10 MiB` vs. `350.03 MiB`).
2. **Random prefix training (`causal_prefix`):**
   - Strongly boosts early-prefix accuracy: **+16.42 pp** over `causal` at 16 patches (`41.68%` vs. `25.26%`) and **+10.57 pp** at 32 patches (`57.13%` vs. `46.56%`), matching `causal` at 48 patches (`64.31%` vs. `64.25%`).
   - Trades off full-image (64-patch) accuracy (**-4.90 pp** vs. `causal`: `65.33%` vs. `70.23%`) under the same 20-epoch budget, while consuming ~36.9% fewer training tokens (`36.94M` vs. `58.50M`) and ~36.5% less training time (`128.77 s` vs. `202.71 s`).
3. **Important caveats (per [`README.md`](README.md)):**
   - This is not an equal-FLOP or equal-token comparison for `causal_prefix`, which samples fewer tokens per step and alters the training objective.
   - Peak memory reflects PyTorch's `torch.cuda.max_memory_allocated()`, not total reserved or driver VRAM.
   - Training timings include training DataLoader overhead (excluding validation and setup); test timings include DataLoader overhead.
   - No KV caching is implemented; prefix test accuracy and timings should not be interpreted as streaming inference latency.
   - Evaluation prefixes use top raster-order patches rather than arbitrary spatial crops.

---

## 5. Per-Seed Results Breakdown

| Mode | Seed | Best Val Acc (Epoch) | Test @ 16 | Test @ 32 | Test @ 48 | Test @ 64 | Test Loss @ 64 | Train Time (20 ep) | Training Tokens | Eval Time @ 64 | Peak Allocated |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `bidirectional` | 42 | 67.74% (20) | 23.42% | 41.54% | 58.62% | 66.53% | 0.9973 | 195.10 s | 58,500,000 | 0.754 s | 350.03 MiB |
| `bidirectional` | 43 | 69.82% (20) | 25.49% | 45.29% | 61.86% | 68.83% | 0.9506 | 200.34 s | 58,500,000 | 0.826 s | 350.03 MiB |
| `bidirectional` | 44 | 69.60% (20) | 23.65% | 46.57% | 62.34% | 68.62% | 0.9092 | 200.43 s | 58,500,000 | 0.799 s | 350.03 MiB |
| `causal` | 42 | 71.42% (17) | 26.06% | 46.26% | 64.39% | 70.42% | 0.8790 | 201.04 s | 58,500,000 | 0.770 s | 350.10 MiB |
| `causal` | 43 | 71.80% (20) | 24.35% | 46.38% | 64.60% | 70.06% | 0.9120 | 203.55 s | 58,500,000 | 0.833 s | 350.10 MiB |
| `causal` | 44 | 70.98% (17) | 25.37% | 47.05% | 63.77% | 70.21% | 0.8678 | 203.52 s | 58,500,000 | 0.780 s | 350.10 MiB |
| `causal_prefix` | 42 | 65.80% (20) | 42.40% | 57.31% | 64.78% | 65.80% | 0.9627 | 129.08 s | 37,205,792 | 0.782 s | 350.10 MiB |
| `causal_prefix` | 43 | 65.36% (19) | 41.03% | 56.61% | 63.28% | 63.99% | 1.0027 | 129.51 s | 37,139,360 | 0.838 s | 350.10 MiB |
| `causal_prefix` | 44 | 66.12% (20) | 41.60% | 57.47% | 64.87% | 66.21% | 0.9693 | 127.71 s | 36,461,216 | 0.797 s | 350.10 MiB |

---

## 6. Saved Artifacts

- **Plot:** [`results/prefix_accuracy.png`](results/prefix_accuracy.png)
- **Environment & GPU Info:** [`results/environment.txt`](results/environment.txt), [`results/gpu.txt`](results/gpu.txt)
- **Raw JSON Logs:** `results/{bidirectional,causal,causal_prefix}_{42,43,44}.json`
- **Best Validation Checkpoints:** `results/{bidirectional,causal,causal_prefix}_{42,43,44}.pt`
