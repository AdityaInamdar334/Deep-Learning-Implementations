# Arrow-of-Time Video Encoding Shortcut Lab

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=flat-square&logo=python&logoColor=white)](./experiment.py)
[![Tests](https://img.shields.io/badge/Tests-3%2F3%20passing-2ea44f?style=flat-square)](./test_lab.py)
[![Profile](https://img.shields.io/badge/Measured-Standard%20(120%20train%20%2F%2060%20test)-111827?style=flat-square)](./results/metrics.json)
[![Codec](https://img.shields.io/badge/Codec-H.264%20(libx264%20%2F%20ffmpeg)-FF9900?style=flat-square)](./experiment.py)

Demonstrates how a classifier trained to detect the **arrow of time** (forward vs. reversed video) on time-symmetric synthetic motion can achieve **91.67% accuracy** purely by exploiting **H.264 compression decay artifacts** (`I-frame → P-frame` sharpness, 8×8/16×16 blockiness, and high-frequency energy slopes) — and collapses to **50.00% chance** (or flips to **8.33%**) the moment the encoding pipeline is intervened on.

---

## Verified Results (`--profile standard`: 120 Train / 60 Test Videos, 32 Frames @ 128×128)

### 1. Encoding Pipeline Intervention (`CRF = 35`)

| Evaluation Condition | Accuracy | Interpretation |
| :--- | ---: | :--- |
| **`encode_then_reverse`** | **91.67%** | Standard flawed benchmark: forward videos encoded forward, reversed videos reversed *after* encoding. Classifier exploits temporal compression drift. |
| **`reverse_then_encode`** | **50.00%** | Reversed videos encoded in their own playback direction — temporal artifact shortcut vanishes to exact random chance. |
| **`lossless`** | **51.67%** | Raw uncompressed frames — no H.264 artifacts to exploit; near-chance accuracy. |
| **`opposite_encoding`** | **8.33%** | Encoding direction flipped (`backward_encoded[::-1]` vs `backward_encoded`) — predictions invert completely (`91.67% + 8.33% = 100.0%`). |

### 2. Compression Strength Sensitivity (`encode_then_reverse`, trained at `CRF = 35`)

| H.264 CRF | Test Accuracy |
| ---: | ---: |
| **18** (near-lossless) | 56.67% |
| **23** (default H.264) | 60.00% |
| **28** (moderate) | 65.00% |
| **35** (strong) | **91.67%** |
| **40** (heavy) | **91.67%** |

---

## Figures

![Arrow-of-time accuracy across encoding pipelines](results/encoding_intervention.png)

![Sensitivity to H.264 compression strength](results/compression_sensitivity.png)

---

## Run Locally

Requires Python 3.10+, `ffmpeg` (with `libx264`), and `requirements.txt`.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# Quick smoke run (~15s: 30 train / 15 test)
python3 experiment.py --profile quick

# Standard run (120 train / 60 test + CRF sweep 18..40)
python3 experiment.py --profile standard

# Verify saved metrics & figures
python3 -m unittest discover -s . -v
```
