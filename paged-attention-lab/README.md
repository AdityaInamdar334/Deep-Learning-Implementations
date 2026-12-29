# PagedAttention and KV-cache fragmentation

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=flat-square&logo=python&logoColor=white)](./lab.py)
[![Dependencies](https://img.shields.io/badge/Core-Stdlib%20Only-10b981?style=flat-square)](./lab.py)
[![Tests](https://img.shields.io/badge/Tests-8%2F8%20passing-2ea44f?style=flat-square)](./test_lab.py)
[![Article](https://img.shields.io/badge/Article-Full%20Walkthrough-111827?style=flat-square)](./article.md)
[![Optional](https://img.shields.io/badge/Optional-vLLM%20Server%20Observer-FF9900?style=flat-square)](./observe_vllm.py)

Companion lab for *"Your LLM Server Has Free Memory. So Why Can't It Fit Another Request?"* ([`article.md`](./article.md) / [`medium-ready.html`](./medium-ready.html)).

![PagedAttention Fragmentation Hero](figures/PagedAttention-Fragmentation-Hero.gif)

## What it demonstrates

- A 1,536-position allocation fails in two contiguous allocators even though 2,048 positions are free; paging succeeds.
- A tiny single-query attention calculation yields the same result after logical-to-physical block translation as contiguous storage.
- First-fit, best-fit and paged policies respond differently to heterogeneous synthetic arrivals under the same fixed-capacity pool.

This uses Python's standard library. It is a fixed-footprint allocation simulation, not actual LLM inference, a GPU memory allocator, or vLLM.

## Run

```bash
python lab.py
python -m unittest -v
```

The reference environment used Python 3.12.16 on Linux. Eight tests passed.

```bash
python lab.py --requests 4000 --seeds 42 43 44 --capacity 8192 --block-size 16 --out my-results
```

Pool capacity must be a positive multiple of block size. The workload holds requests for synthetic lifetimes and rejects failed admissions immediately. All policies use the same block rounding, and no policy relocates live state. There is no queue, growth after admission, generation, preemption, prefix sharing, or kernel simulation.

## Reference results

10 seeds (42–51), 2,000 offered requests per seed, 4,096 token slots, 16-slot blocks.

| Policy | Admitted / 20,000 | Long admitted / 4,003 | Fragmentation rejections |
|---|---:|---:|---:|
| First-fit | 15,287 | 1,047 | 3,192 |
| Best-fit | 15,428 | 1,044 | 2,920 |
| **Paged** | **15,544** | **1,694 (+61.8%)** | **0** |

### Capacity Sweep (`results/capacity_sweep.csv`, seed `42`, `2,000` requests, `388` long)

| Pool Capacity | Policy | Admitted | Long Admitted | Admitted Tokens | Frag. Rejections |
| ---: | :--- | ---: | ---: | ---: | ---: |
| **2,048** | First-fit | 1,103 | 18 | 209,074 | 365 |
| **2,048** | Best-fit | 1,131 | 17 | 213,495 | 342 |
| **2,048** | **Paged** | 1,104 | **42** | **249,921** | **0** |
| **4,096** | First-fit | 1,511 | 85 | 406,665 | 331 |
| **4,096** | Best-fit | 1,542 | 94 | 421,782 | 286 |
| **4,096** | **Paged** | 1,527 | **155** | **477,980** | **0** |
| **8,192** | First-fit | 1,888 | 292 | 713,362 | 106 |
| **8,192** | Best-fit | 1,895 | 299 | 722,230 | 95 |
| **8,192** | **Paged** | **1,947** | **360** | **793,720** | **0** |

The total accepted payload rose from 4,156,192 to 4,862,097 token positions (first-fit versus paged); that is not measured throughput. The paging policy can admit a different set of requests, causing later capacity rejections. It does not maximize future admission count. The toy numerical attention difference was 0.0 under identical arithmetic.

Outputs:
- `results/results.json`: crafted layout, toy attention calculation, all summary and per-seed results.
- `results/trace-first-seed.csv`: exact first-seed request trace.
- `results/summary.csv`, `results/runs.csv`, `results/capacity_sweep.csv`: tabular results.
- `run.log`, `tests.log`: reference execution.

## Optional real-server observation

Install vLLM for your supported CUDA environment, then start a local Qwen2.5-0.5B server, following the installed version's documentation. Example:

```bash
vllm serve Qwen/Qwen2.5-0.5B --dtype float16 \
  --max-model-len 4096 --gpu-memory-utilization 0.75
```

In another terminal:

```bash
python observe_vllm.py --requests 24 --concurrency 4 \
  --long-prompt 2048 --out results/vllm-observation.json
```

The optional client uses synthetic valid-vocabulary prompt IDs, sends a mixture of lengths, and samples selected Prometheus metrics. The installed engine must be reachable on localhost; use `--base-url` if needed. It does not toggle PagedAttention or imply a contiguous baseline. Adjust contexts and concurrency according to hardware limits.

The script was syntax-checked only. No model was downloaded or GPU server executed in the reference environment; no physical latency or device memory benchmarks are claimed.

## Other files

- `article.md`, `medium-ready.html`, `publishing-guide.md`: publishing material.
- `figures/`: single animated hero.
- `generate_hero.py`: optional GIF source; requires Pillow, NumPy, and DejaVu fonts.

## References

- PagedAttention: https://arxiv.org/abs/2309.06180
- vLLM kernel design: https://docs.vllm.ai/en/stable/design/paged_attention/
- vLLM metrics: https://docs.vllm.ai/en/stable/usage/metrics/
- Qwen2.5-0.5B config: https://huggingface.co/Qwen/Qwen2.5-0.5B/blob/main/config.json
