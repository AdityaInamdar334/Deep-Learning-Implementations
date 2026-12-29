# Prefix caching: one token can break the cache

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=flat-square&logo=python&logoColor=white)](./lab.py)
[![Tests](https://img.shields.io/badge/Tests-7%2F7%20passing-2ea44f?style=flat-square)](./test_lab.py)
[![Article](https://img.shields.io/badge/Article-Full%20Walkthrough-111827?style=flat-square)](./article.md)
[![Optional](https://img.shields.io/badge/Optional-vLLM%20GPU%20Benchmark-FF9900?style=flat-square)](./benchmark_vllm.py)

A companion to *"One Token Can Break Your LLM's Prompt Cache"* ([`article.md`](./article.md) / [`medium-ready.html`](./medium-ready.html)).

![Prefix Cache One Token Hero](figures/Prefix-Cache-One-Token-Hero.gif)

## Research questions

- How does inserting the same personalized token earlier versus later in a shared prompt affect exact-prefix reuse?
- How does a finite LRU cache alter the result?
- Can identical document token IDs have different key/value tensors after different causal histories?

The workload simulation is deterministic. It does not execute a language model, measure GPU throughput, or reproduce the scheduler or allocator of vLLM. A separate tiny numerical two-layer causal-attention demonstration explains why the history matters.

## Run on CPU

The reference environment used Python 3.12.16 and NumPy 2.3.5.

```bash
python -m venv .venv
source .venv/bin/activate
# Windows: .venv\Scripts\Activate.ps1
pip install -r requirements.txt
python lab.py
python -m unittest -v
```

Change the workload:

```bash
python lab.py --requests 40 --block-size 16 --capacity 520 --out my-results
```

The simulation writes `results/results.json` with per-request observations, evictions, the sweeps and the toy model results, plus two CSV files. The offset and capacity sweeps use the fixed lists in the script. Capacity is measured in logical complete blocks.

## Reference results

With `100` requests, `8,192` shared tokens, `128` unique tokens, `16`-token blocks, and capacity `2,048` blocks (`832,000` total prompt positions):

- **Early personalized token (offset 64):** `6,336` reusable positions (**0.76%**), `825,664` fresh prefill positions.
- **Late personalized token (offset 8,192):** `811,008` reusable positions (**97.48%**), `20,992` fresh prefill positions.
- **Fresh-position ratio (early / late):** **`39.33×`**.
- **Two-layer causal attention check:** identical document tokens after different causal histories have `0.0` KV difference at Layer 1 and **`1.193478`** max difference at Layer 2; identical prefixes with differing suffixes have **`0.0`** difference in both layers.
- **Unit tests:** `7 / 7` passing (`test_lab.py`, `0.120s`).

### Variable-Token Offset Sweep (`results/offset_sweep.csv`, capacity `2,048` blocks)

| Variable Offset (tokens) | Reused Tokens | Fresh Prefill Positions | Reuse Rate | Evictions |
| ---: | ---: | ---: | ---: | ---: |
| **0** | 0 | 832,000 | 0.00% | 49,952 |
| **16** | 1,584 | 830,416 | 0.19% | 49,853 |
| **64** | 6,336 | 825,664 | 0.76% | 49,556 |
| **512** | 50,688 | 781,312 | 6.09% | 46,784 |
| **2,048** | 202,752 | 629,248 | 24.37% | 37,280 |
| **4,096** | 405,504 | 426,496 | 48.74% | 24,608 |
| **8,192** | **811,008** | **20,992** | **97.48%** | **0** |

### Finite LRU Capacity Cliff (`results/capacity_sweep.csv`, late offset `8,192`)

| Cache Capacity (blocks) | Reused Tokens | Fresh Prefill Positions | Reuse Rate | Evictions |
| ---: | ---: | ---: | ---: | ---: |
| **0 – 512** | 0 | 832,000 | 0.00% | 51,488 – 52,000 |
| **520** *(+8 blocks)* | **811,008** | **20,992** | **97.48%** | 792 |
| **600** | 811,008 | 20,992 | 97.48% | 712 |
| **1,024** | 811,008 | 20,992 | 97.48% | 288 |
| **2,048** | **811,008** | **20,992** | **97.48%** | **0** |

These are simulated counts plus synthetic numerical measurements, not actual model latency or a GPU speedup. The cache has no active-request pinning, prefix compression, variable request concurrency, logits computation, or token generation.

## Optional actual model run

The optional `benchmark_vllm.py` script uses Qwen/Qwen2.5-0.5B on a compatible CUDA system. Follow the official vLLM installation guide for your environment: https://docs.vllm.ai/en/stable/getting_started/installation/gpu/.

The model weights will be downloaded. Run the two layouts in separate processes, so the first measured request starts with an unrelated warm-up rather than a warmed prefix from the other test.

```bash
python benchmark_vllm.py --layout early --requests 20 --output results/vllm-early.json
python benchmark_vllm.py --layout late --requests 20 --output results/vllm-late.json
```

If VRAM is constrained, start with `--shared-tokens 1024` and check free GPU memory. Use the same options for both conditions. Record your vLLM version and any installation or compatibility changes.

Every request generates one token. The script records observed offline wall time and `num_cached_tokens` when the installed engine exposes that field. This is not a separate isolated prefill latency or network serving TTFT measurement. The optional script was syntax-checked and its synthetic prompt construction validated, but not executed with a model or GPU in the reference environment.

For a real chat or RAG application, compare output quality and safety after reordering any prompt fields.

## Project files

- `lab.py`: exact-prefix cache simulator and numerical causal-attention demonstration.
- `test_lab.py`: 7 tests.
- `benchmark_vllm.py`: optional GPU model experiment.
- `requirements.txt`: minimal CPU dependencies.
- `results/`, `run.log`, `tests.log`: reference outputs.
- `article.md`, `medium-ready.html`, `publishing-guide.md`: publication material.
- `figures/`: the only article visual, a schematic hero GIF.
- `generate_hero.py`: optional animation source, requires Pillow, NumPy and DejaVu fonts.

## Further reading

- vLLM automatic prefix caching: https://docs.vllm.ai/en/v0.20.1/design/prefix_caching/
- PagedAttention: https://arxiv.org/abs/2309.06180
- SGLang: https://arxiv.org/abs/2312.07104
- CacheBlend: https://arxiv.org/abs/2405.16444
