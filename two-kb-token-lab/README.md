# The 2 KB Token: CPU Companion Lab

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=flat-square&logo=python&logoColor=white)](./kv_lab.py)
[![Tests](https://img.shields.io/badge/Tests-5%2F5%20passing-2ea44f?style=flat-square)](./test_kv_lab.py)
[![Paper](https://img.shields.io/badge/Paper-arXiv%3A2612.40502-B31B1B?style=flat-square)](https://arxiv.org/abs/2612.40502)

CPU-only NumPy companion lab for Lucian Bicsi, *The 2KB Token: Attending Directly to a Shared Cross-Layer KV Cache* ([arXiv:2612.40502](https://arxiv.org/abs/2612.40502)). Illustrates the mathematical mechanism of attending directly to shared packed int4 codes and why cross-layer redundancy is essential. No model, network, GPU, or checkpoints required.

---

## Verified Reference Results (`results/summary.json`)

### 1. Algebraic Folding Identity (`4,096` Tokens, `8` Layers, Seeds `42–44`)

Compares explicit materialize-then-attend against algebraically folded attention over identical shared int4 coordinates (`262,144 B` nibble-packed vs. `524,288 B` uint8):

| Seed | Max Logit Abs Error | Max Output Abs Error | Output Relative L2 Error |
| ---: | ---: | ---: | ---: |
| **42** | `2.22e-15` | `8.88e-16` | `1.34e-15` |
| **43** | `2.22e-15` | `1.67e-15` | `1.35e-15` |
| **44** | `1.78e-15` | `9.99e-16` | `1.07e-15` |

### 2. Cross-Layer Redundancy Control (Held-Out PCA & PCA + int4, Seeds `42–44`)

| Data Structure | PCA Relative Error | PCA + int4 Relative Error |
| :--- | ---: | ---: |
| **Correlated across layers** | **2.92% – 2.96%** | **14.21% – 14.27%** |
| **Independent control** | 96.81% – 96.90% | 96.95% – 97.02% |

### 3. Nominal 32K-Token KV Cache Payload (`2,048 B` per Compressed Token)

| Model Config | BF16 / Token | Full BF16 (32K) | Hybrid Packed (32K) | Hybrid Compression | Raw Compression |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **Qwen3-0.6B** | 112 KiB | 3.42 GiB | **76.68 MiB** | **45.6×** | 56.0× |
| **Llama-3.1-8B-Instruct** | 128 KiB | 3.91 GiB | **78.74 MiB** | **50.8×** | 64.0× |
| **Qwen3-4B** | 144 KiB | 4.39 GiB | **80.80 MiB** | **55.7×** | 72.0× |

- **Per-layer read:** `4,096 B` (BF16) → **`1,536 B`** (two-pass sector read).
- **Unit tests:** `5 / 5` passing in `0.180s` ([`test_kv_lab.py`](./test_kv_lab.py)).

---

## Run Locally

```bash
python3 -m pip install numpy
python3 kv_lab.py --tokens 4096
python3 -m unittest discover -s . -v
```

---

## Scope & Limitations

This lab does **not** implement the KVBits trained encoder, RoPE corrections, fused Triton kernel, or LLM inference. Numbers from this toy experiment are not model accuracy or serving performance. The code unpacks selected coordinates into `float64` (not fused GPU code), uses simple per-coordinate 4-bit quantization rather than the paper's learned encoder, and the capacity calculator computes nominal cache payload only (excluding model weights, metadata, codec matrices, allocator overhead, scratch buffers, and block-flush extras).
