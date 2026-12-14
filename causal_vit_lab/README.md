# Causal Vision Transformer Companion Lab

[![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB?style=flat-square&logo=python&logoColor=white)](./lab.py)
[![PyTorch](https://img.shields.io/badge/Framework-PyTorch%20CUDA-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)](./lab.py)
[![Tests](https://img.shields.io/badge/Mask%20Test-Passing%20(0.0%20leak)-2ea44f?style=flat-square)](./test_mask.py)
[![Measured](https://img.shields.io/badge/Measured-RTX%203060%206GB-111827?style=flat-square)](./RESULTS.md)

**What happens when you replace a Vision Transformer's bidirectional self-attention with a strict causal mask—and what changes when you train on random raster-order patch prefixes?**

A controlled CIFAR-10 experiment (independent educational study, not a reproduction of any published architecture) comparing three identical-size Vision Transformers (**`809,354` parameters** each: 4 layers, width 128, 4 heads, 4×4 patches, 64 raster-order patches + a **final `[CLS]` token** so causal classification can attend to all available patches, no data augmentation, AdamW `lr=1e-3`, `weight_decay=0.05`, 20 epochs, fixed 45k/5k train/val split, official 10k test split evaluated only on the best full-image validation checkpoint).

Full per-seed tables and raw run breakdown: [`RESULTS.md`](./RESULTS.md)

---

## Measured Results — NVIDIA RTX 3060 Laptop 6 GB (3 Seeds, 9 Trained Models)

All aggregated metrics are **mean ± sample standard deviation** across seeds `42`, `43`, and `44` on an NVIDIA GeForce RTX 3060 Laptop GPU (`6,144 MiB` VRAM, Driver `595.112.07`, CUDA `13.2`, `torch==2.15.0+cu132`).

![Prefix Test Accuracy across 16, 32, 48, and 64 raster-order patches](results/prefix_accuracy.png)

### 1. Test Accuracy (%) by Visible Raster-Order Patches

| Mode | 16 patches (25%) | 32 patches (50%) | 48 patches (75%) | 64 patches (100%) | Best Val Acc (64) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`bidirectional`** | `24.19 ± 1.13%` | `44.47 ± 2.61%` | `60.94 ± 2.02%` | `67.99 ± 1.27%` | `69.05 ± 1.14%` |
| **`causal`** | `25.26 ± 0.86%` | `46.56 ± 0.43%` | `64.25 ± 0.43%` | **`70.23 ± 0.18%`** | **`71.40 ± 0.41%`** |
| **`causal_prefix`** | **`41.68 ± 0.69%`** | **`57.13 ± 0.46%`** | **`64.31 ± 0.89%`** | `65.33 ± 1.18%` | `65.76 ± 0.38%` |

### 2. Test Cross-Entropy Loss by Visible Raster-Order Patches

| Mode | 16 patches | 32 patches | 48 patches | 64 patches |
| :--- | :---: | :---: | :---: | :---: |
| **`bidirectional`** | `3.1832 ± 0.1342` | `1.9688 ± 0.1335` | `1.2150 ± 0.0716` | `0.9524 ± 0.0441` |
| **`causal`** | `2.9543 ± 0.0095` | `1.8129 ± 0.0650` | `1.1055 ± 0.0207` | **`0.8863 ± 0.0230`** |
| **`causal_prefix`** | **`1.6391 ± 0.0153`** | **`1.2224 ± 0.0137`** | **`1.0151 ± 0.0163`** | `0.9782 ± 0.0214` |

### 3. Training Speed, Token Count & Peak Allocated CUDA Memory

| Mode | Total Train Time (20 ep) | Mean Epoch Time | Training Tokens (20 ep) | Peak CUDA Allocated | Test Eval @ 64 (10k imgs) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`bidirectional`** | `198.62 ± 3.05 s` | `9.93 ± 0.15 s` | `58.50 ± 0.00 M` | `350.03 MiB` | `0.793 ± 0.036 s` |
| **`causal`** | `202.71 ± 1.44 s` | `10.14 ± 0.07 s` | `58.50 ± 0.00 M` | `350.10 MiB` | `0.794 ± 0.034 s` |
| **`causal_prefix`** | **`128.77 ± 0.94 s`** | **`6.44 ± 0.05 s`** | `36.94 ± 0.41 M` | `350.10 MiB` | `0.806 ± 0.029 s` |

---

## Key Findings & Methodological Caveats

1. **Controlled mask-only comparison (`causal` vs. `bidirectional`):**
   - Both modes train on the exact same `58.50M` tokens (`45,000 × 65 × 20`) with identical architecture and hyperparameters.
   - `causal` outperformed `bidirectional` at every prefix length, reaching **`70.23 ± 0.18%`** vs. **`67.99 ± 1.27%`** full-image test accuracy (**`+2.24 pp`**) with markedly lower cross-seed variance, at only **`+2.06%`** training wall-time overhead (`202.71 s` vs. `198.62 s`) and virtually identical peak allocated VRAM (`350.10` vs. `350.03 MiB`).
2. **Random prefix training (`causal_prefix`):**
   - Delivers huge early-prefix gains: **`+16.42 pp`** over `causal` at 16 patches (`41.68%` vs. `25.26%`) and **`+10.57 pp`** at 32 patches (`57.13%` vs. `46.56%`), tying `causal` at 48 patches (`64.31%` vs. `64.25%`).
   - Trades off full-image (64-patch) accuracy (**`-4.90 pp`** vs. `causal`: `65.33%` vs. `70.23%`) under the same 20-epoch cap while consuming `~36.9%` fewer tokens (`36.94M` vs. `58.50M`) and `~36.5%` less training time (`128.77 s` vs. `202.71 s`).
3. **Causal mask verification (`test_mask.py`):**
   - Verified zero future-token leakage (`causal=True` max delta `0.0`; `causal=False` max delta `0.094154`).
4. **Honest caveats:**
   - `causal_prefix` is **not** an equal-FLOP or equal-token comparison (it samples shorter prefixes per step and alters the training objective); use `causal` vs. `bidirectional` for the controlled mask-only contrast.
   - Peak memory is PyTorch's `torch.cuda.max_memory_allocated()`, not total reserved or driver VRAM.
   - Timings include DataLoader overhead (training timings exclude validation and setup).
   - No KV caching is implemented; prefix accuracies and eval timings should not be interpreted as streaming inference latency.
   - Evaluation prefixes use top raster-order patches rather than arbitrary spatial crops.

---

## Step-by-Step Reproduction (Linux / CUDA)

Install matching CUDA-enabled `torch` and `torchvision` wheels from [pytorch.org/get-started/locally](https://pytorch.org/get-started/locally/) for your driver, then run:

```bash
cd causal_vit_lab
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# Verify CUDA & causal mask invariance
python -c "import torch; print('cuda:', torch.cuda.is_available())"
python test_mask.py

# Quick smoke test (kept separate from results/)
python lab.py --epochs 1 --limit 256 --batch 32 --workers 0 --out smoke

# Full 3-seed experiment (9 models) & plotting
python lab.py --seed 42
python lab.py --seed 43
python lab.py --seed 44
python plot.py

# Record environment
pip freeze > results/environment.txt
nvidia-smi > results/gpu.txt
```

If you hit VRAM limits on smaller GPUs, pass `--batch 64` consistently across all runs. CIFAR-10 downloads automatically on first run into `data/` (excluded from Git).

---

## Folder Structure

```text
causal_vit_lab/
├── README.md          # This guide & RTX 3060 benchmark summary
├── RESULTS.md         # Full per-seed breakdown & telemetry report
├── lab.py             # Bidirectional, causal, and causal_prefix ViT training/eval harness
├── plot.py            # Multi-seed aggregation & prefix_accuracy.png generator
├── test_mask.py       # Causal future-token leakage unit test
├── requirements.txt   # torch, torchvision, matplotlib
├── .gitignore         # Excludes .venv/, data/, smoke/, *.pt checkpoints
└── results/           # Per-seed JSON logs (9 runs), environment.txt, gpu.txt & plot
```
