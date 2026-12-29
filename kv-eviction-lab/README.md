# KV cache eviction: a controlled attention experiment

[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB?style=flat-square&logo=python&logoColor=white)](./lab.py)
[![Tests](https://img.shields.io/badge/Tests-7%2F7%20passing-2ea44f?style=flat-square)](./test_lab.py)
[![Article](https://img.shields.io/badge/Article-Full%20Walkthrough-111827?style=flat-square)](./article.md)
[![Optional](https://img.shields.io/badge/Optional-Qwen2.5%20Attention%20Inspector-FF9900?style=flat-square)](./inspect_qwen_attention.py)

A self-contained CPU NumPy lab, inspired by the questions studied in StreamingLLM, H₂O, and SnapKV ([`article.md`](./article.md) / [`medium-ready.html`](./medium-ready.html)). Not a reproduction of any pretrained-model paper.

![KV Eviction Which Tokens Hero](figures/KV-Eviction-Which-Tokens-Hero.gif)

## Quickstart

Use Python 3.11+ and NumPy. Tested with the Python and NumPy versions recorded in results/results.json.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python lab.py
python -m unittest discover -v
```

Windows PowerShell: use `.venv\Scripts\Activate.ps1` instead of source.

## Experiment design

- 2,048 positions, 128-position cache budget, head dimension 64, seeds 42–51.
- Experiment 1 deliberately assigns high logits and zero values to four initial positions. The 32 queries per seed compare full attention, recent-only and sink-plus-recent storage.
- Experiment 2 constructs normalized random keys and independent noisy target queries. The observation phase probes each of 48 old targets twice, selects the 64 highest cumulative-attention historical positions plus the last 64, and freezes this policy before evaluation.
- 96 queries per category per seed; recurrent queries share target identities with observation probes but use fresh noise. Unseen old targets are disjoint. Recent targets are drawn from the last 64.
- All reported values are means across 10 seeds. Per-seed data and sample standard deviations are included.

## Executed default results

| Sink policy | Retained positions | Mean relative L2 | Full attention mass retained |
|---|---:|---:|---:|
| Full | 2048 | 0% | 100% |
| Recent | 128 | 541.26% | 15.34% |
| Sink + recent | 128 | 0.091% | 99.92% |

| Lookup policy | Recurrent old top-1 | Unseen old top-1 | Recent top-1 |
|---|---:|---:|---:|
| Full | 100% | 100% | 100% |
| Recent | 0% | 0% | 100% |
| Sink + recent | 0% | 0% | 100% |
| Uniform + recent | 2.71% | 3.13% | 100% |
| Observed + recent | 100% | 0.21% | 100% |

Seven tests passed. Relative L2 is a ratio of vector norms, not an accuracy percentage. The synthetic distribution is deliberately constructed to isolate mechanisms; no real-language quality or hardware speed measurements.

```bash
python lab.py --budget 64 --out results_budget64
python lab.py --budget 256 --out results_budget256
```

Budget changes also adjust the generated workload (recent region and recurrent pool), so don't interpret these as a fixed-workload budget-only ablation.

## Optional actual-model observation (not executed)

Install PyTorch for your platform following https://pytorch.org/get-started/locally/ and install Transformers:

```bash
python -m pip install "transformers>=4.48,<5" accelerate
python inspect_qwen_attention.py --device cpu --tokens 256
# CUDA or Apple Silicon, if supported:
python inspect_qwen_attention.py --device cuda --tokens 256
python inspect_qwen_attention.py --device mps --tokens 256
```

Downloads Qwen/Qwen2.5-0.5B from Hugging Face. The script measures final-query attention over the first four and last 64 positions by layer, using eager attention. It is syntax-checked only; runtime compatibility and model results have not been validated. No cache eviction occurs. Observed attention mass is neither a semantic-importance score nor an accuracy measure. Keep inputs short to avoid materializing large attention tensors.

## Files

- lab.py: both experiments; CLI options, CSV and JSON outputs.
- test_lab.py: seven unit tests.
- results/: raw rows and aggregate results from executed default run.
- tests.log and run.log: execution records.
- inspect_qwen_attention.py: optional attention observation diagnostic.
- generate_hero.py: original GIF generator; optional Pillow and DejaVu font dependency.
- article.md, medium-ready.html, publishing-guide.md and figures/: publishing assets.

## Limitations

Single synthetic head, fixed queries and original positions, no trained-model inference or RoPE handling, no physical cache compression, no generation, no performance benchmark. The selection stage uses full synthetic keys. Attention-based selection is static rather than H₂O's online algorithm or SnapKV's head-wise observation-window clustering. The Qwen2.5-7B memory arithmetic in the article is logical payload only. Actual serving runtimes require model-aware positional handling, batching, allocator and kernel work.

References: https://arxiv.org/abs/2309.17453, https://arxiv.org/abs/2306.14048, https://arxiv.org/abs/2404.14469.
