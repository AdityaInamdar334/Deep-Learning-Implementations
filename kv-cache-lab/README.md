# KV cache: reading memory

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=flat-square&logo=python&logoColor=white)](./lab.py)
[![Tests](https://img.shields.io/badge/Tests-4%2F4%20passing-2ea44f?style=flat-square)](./test_lab.py)
[![Article](https://img.shields.io/badge/Article-Full%20Walkthrough-111827?style=flat-square)](./article.md)
[![Optional](https://img.shields.io/badge/Optional-Qwen2.5--0.5B%20Timing-FF9900?style=flat-square)](./benchmark_qwen.py)

An educational companion to *"Your LLM Remembers the Conversation. So Why Does It Keep Getting Slower?"* ([`article.md`](./article.md) / [`medium-ready.html`](./medium-ready.html)).

![KV Cache Reading Memory Hero](figures/KV-Cache-Reading-Memory-Hero.gif)

## What is being investigated?

1. Does incremental attention using cached projections reproduce the final row of dense causal attention?
2. How does a synthetic single-query, single-head NumPy operation change as the stored context grows?
3. How much uncompressed KV tensor payload does Qwen2.5-0.5B require, given its public configuration?

This is not a reproduction of a published GPU benchmark. No trained model is needed for the main experiment.

## Install and run

Python 3.12 was used for the reference experiment.

```bash
python -m venv .venv
source .venv/bin/activate # Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -r requirements.txt
python lab.py
python -m unittest -v
```

The run writes `results/results.json` and `results/decode.csv`. The JSON contains the Python/NumPy version, hardware description, per-group observations, correctness results and Qwen analytical calculation. `run.log` and `tests.log` are captured reference outputs.

Change parameters:

```bash
python lab.py --lengths 128 512 2048 8192 --head-dim 64 --repeats 9 --inner 20 --out my-results
```

## Reference run

- **Correctness:** seed `42`, `64` prefixes, dimension `32`, `float64`, maximum absolute error **`8.88e-16`**.
- **Dot products:** dense reference **`89,440`** vs. cached **`2,080`** (**43.0×** fewer dot products).
- **Qwen2.5-0.5B analytical payload:** `12 KiB` of logical uncompressed 16-bit KV payload per additional token, **`384 MiB`** at `32,768` tokens (batch 1).
- **Unit tests:** `4 / 4` passing (`test_lab.py`, `0.086s`).

### Synthetic Single-Query Attention Scaling (`results/decode.csv`)

| Context Tokens | KV Payload | Median (µs) | p25 (µs) | p75 (µs) |
| ---: | ---: | ---: | ---: | ---: |
| **256** | 128 KiB | **17.02** | 13.10 | 21.48 |
| **1,024** | 512 KiB | **23.06** | 18.87 | 27.76 |
| **4,096** | 2.0 MiB | **65.72** | 55.57 | 88.37 |
| **16,384** | 8.0 MiB | **203.56** | 188.96 | 247.45 |
| **32,768** | 16.0 MiB | **711.65** | 559.62 | 803.48 |
| **65,536** | 32.0 MiB | **2,403.29** | 2,229.10 | 2,535.58 |

These are CPU component timings on one AMD EPYC 9V74 environment, not pretrained model or GPU inference measurements. Real runtime depends on the execution environment. The 65,536-token synthetic array test is not a model-context claim.

## Optional real-model timing

Install PyTorch for your device from [the official installation guide](https://pytorch.org/get-started/locally/), followed by:

```bash
pip install -r requirements-model.txt
python benchmark_qwen.py --device cuda --contexts 256 1024 4096
# or
python benchmark_qwen.py --device mps --contexts 256 1024 4096
```

Use `--device cpu` for a CPU. First launch downloads model weights from Hugging Face; network and sufficient free disk space and device memory are required. Defaults are intentionally modest; larger contexts can exceed available temporary memory even when the logical KV payload fits. Use the model's context limit minus the warm-up and decode steps.

The script separately times one prefill and a series of single-token decoder forward passes (backbone and final-token logits plus greedy selection), using synthetic prompt IDs and synchronization on accelerators. The actual timed cache lengths and per-step latency samples are included in `results/qwen-local.json`. This optional experiment was syntax-checked but not executed in the reference environment, which did not have torch or the model weights. It is not an end-to-end serving benchmark.

## Files

- `lab.py`: from-scratch attention correctness and synthetic microbenchmark, with model memory estimates.
- `test_lab.py`: unit tests.
- `benchmark_qwen.py`: optional actual pretrained-model inference timing.
- `requirements.txt`, `requirements-model.txt`: dependencies.
- `results/`, `run.log`, `tests.log`: reference run and test data.
- `article.md`, `medium-ready.html`, `figures/`: publication material.

## Exercise ideas

- Repeat with different head dimensions. Compare the measured latency trend and theoretical byte counts.
- Use more timing groups on a busy machine; compare IQR rather than only the median.
- Compare cache payload for MHA, GQA and MQA without pretending the models have the same quality.
- On actual hardware, try different prompt lengths and record prompt-processing and decode-time measurements separately.

## References

- [Qwen2.5-0.5B model card](https://huggingface.co/Qwen/Qwen2.5-0.5B)
- [Qwen2.5-0.5B config](https://huggingface.co/Qwen/Qwen2.5-0.5B/blob/main/config.json)
- [Transformers cache explanation](https://huggingface.co/docs/transformers/cache_explanation)
- [Multi-query attention](https://arxiv.org/abs/1911.02150)
- [Grouped-query attention](https://arxiv.org/abs/2305.13245)
- [PagedAttention](https://arxiv.org/abs/2309.06180)
- [Flash-Decoding](https://pytorch.org/blog/flash-decoding/)
- [KIVI](https://arxiv.org/abs/2402.02750)
