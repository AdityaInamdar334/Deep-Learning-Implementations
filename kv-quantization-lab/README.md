# KV quantization: same bits, different grouping

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=flat-square&logo=python&logoColor=white)](./lab.py)
[![Tests](https://img.shields.io/badge/Tests-7%2F7%20passing-2ea44f?style=flat-square)](./test_lab.py)
[![Article](https://img.shields.io/badge/Article-Full%20Walkthrough-111827?style=flat-square)](./article.md)
[![Optional](https://img.shields.io/badge/Optional-Qwen2.5%20CUDA%20Cache-FF9900?style=flat-square)](./benchmark_qwen_cache.py)

Companion to *"Same 4 Bits. Same Memory. Almost 4× Less Attention Error."* ([`article.md`](./article.md) / [`medium-ready.html`](./medium-ready.html)).

![KV Quantization Same Four Bits Hero](figures/KV-Quantization-Same-Four-Bits-Hero.gif)

## Overview

This experiment implements groupwise min-max quantization, actual 2/4/8-bit code packing, and dequantization in NumPy. It compares whether K and V groups span token positions within a channel or channels within a token. It also counts packed code and float32 scale/minimum buffers.

The synthetic outlier workload has K columns with large variance and V rows with large variance. The control has independent standard-normal arrays. Neither is activation data from a trained model.

## Reproduce

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python lab.py
python -m unittest -v
```

Windows PowerShell: activate via `.venv\Scripts\Activate.ps1`.

Reference environment: Python 3.12.16, NumPy 2.3.5, Linux. 10 seeds, 512 cache positions, 64 dimensions, 32 queries per seed, 32-element groups. Seven tests passed.

```bash
python lab.py --group 16 --seeds 42 43 44 --out results-group16
```

The group size must divide both grouping axes exactly; the group size must be divisible by four for two-bit packing. The model budget uses a fixed 32-element group as a separate reference.

## Reference results (structured outliers, 4 bits, 10 seeds)

Every 4-bit configuration uses identical storage (**48 KiB** = `32 KiB` packed codes + `16 KiB` metadata, **`2.67×`** smaller than the `128 KiB` FP16 payload):

| Layout (`K` / `V`) | Output Rel. L2 Error (Outliers) | Attention KL | Top-1 Agreement | `iid` Control L2 Error | Total Storage |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `K token` / `V token` | 52.60% | 0.0928 | 57.8% | 11.30% | 48 KiB |
| `K token` / `V channel` | 54.40% | 0.0928 | 57.8% | 11.24% | 48 KiB |
| **`K channel` / `V token`** | **13.48% (3.90× lower)** | **0.0084** | **86.9%** | 11.02% | **48 KiB** |
| `K channel` / `V channel` | 17.79% | 0.0084 | 86.9% | 10.84% | 48 KiB |

- **Unit tests:** `7 / 7` passing (`test_lab.py`, `0.027s`).

The float32 mathematical attention reference and FP16 storage baseline are deliberately different. Relative output L2 is a numerical tensor norm ratio, not language-model accuracy, a percentage of incorrect tokens, or a GPU performance metric. The homogeneous control substantially reduces the layout advantage. The reference experiment does not evaluate trained model output or inference speed.

Files under `results/` include per-seed data, aggregate means and sample standard deviations, and theoretical Qwen2.5-7B cache budgets. The budget assumes all model layers store the same full-context uncompressed KV dimensions and the lab's explicit packing/metadata format, not a production backend.

## Optional real-model experiment

For a compatible CUDA environment, install the appropriate PyTorch build, Transformers and Optimum Quanto from their documented installation steps. Run each mode separately:

```bash
python benchmark_qwen_cache.py --mode dynamic --tokens 1024 --steps 32 --out results/qwen-dynamic.json
python benchmark_qwen_cache.py --mode quantized --bits 4 --tokens 1024 --steps 32 --out results/qwen-quant4.json
```

This experiment loads Qwen/Qwen2.5-0.5B in FP16, uses Transformers' configured cache modes, and records wall latency, peak allocated CUDA memory and generated token IDs. It uses the backend's documented axis settings rather than our educational asymmetric grouping. The script was syntax-checked only; no actual CUDA run, weight download or trained-model benchmark was performed. Use compatible package versions; begin with shorter contexts on limited memory. Peak allocated memory includes weights and temporaries. Generated-token agreement on synthetic input is not an accuracy evaluation.

## Further reading

- KIVI: https://arxiv.org/abs/2402.02750
- KVQuant: https://arxiv.org/abs/2401.18079
- Qwen2.5-7B: https://huggingface.co/Qwen/Qwen2.5-7B
- Transformers cache: https://huggingface.co/docs/transformers/kv_cache

Publication materials and the animated hero are included under the root and `figures/`. `generate_hero.py` optionally regenerates the visual using Pillow, NumPy and DejaVu fonts.
