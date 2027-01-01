# llama.cpp v1.3.0 Prompt-Cache Benchmark Harness

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![Dependencies](https://img.shields.io/badge/Dependencies-None%20(stdlib)-238636.svg)](#requirements)
[![Tests](https://img.shields.io/badge/Mock%20Tests-3%2F3%20passing-238636.svg)](#run)
[![Target](https://img.shields.io/badge/Target-llama.cpp%20v1.3.0-orange.svg)](https://github.com/ggml-org/llama.cpp/releases/tag/v1.3.0)

A zero-dependency Python benchmark harness for measuring **persistent disk prompt caching** in `llama.cpp` v1.3.0 (`llama-server`) across cold, warm-RAM, and post-restart warm-disk requests.

> [!NOTE]
> This is a **runnable benchmark harness**, not a measured hardware result. The client protocol, SSE parsing, and Prometheus metric extraction are verified by `3/3` unit tests against a local mock HTTP server (`test_benchmark.py`); no `llama.cpp` v1.3.0 binary or GGUF checkpoint is bundled here.

## Requirements

- **Python 3.10+** (standard library only).
- A [`llama.cpp` v1.3.0](https://github.com/ggml-org/llama.cpp/releases/tag/v1.3.0) `llama-server` executable.
- A local GGUF text model — e.g. [Qwen3-0.6B Q8_0](https://huggingface.co/Qwen/Qwen3-0.6B-GGUF) or [Qwen3-4B Q4_K_M](https://huggingface.co/Qwen/Qwen3-4B-GGUF).
- **macOS or Linux** (WSL2 with CUDA works on Windows). The harness sends `SIGINT` so `llama-server` flushes its prompt cache gracefully; native Windows is not supported.
- **Free disk space** for model + cache directories (default `4 GiB` limit per disk-on trial, up to 3 directories). Inspect and delete benchmark outputs when finished. Never run with private/nonlocal prompts.

## Run

```bash
python3 -m unittest -v

python3 benchmark.py \
  --server /absolute/path/to/llama-server \
  --model /absolute/path/to/model.gguf \
  --gpu-layers auto \
  --prompt-tokens 2048 \
  --ctx 4096 \
  --predict 32 \
  --repeats 3 \
  --out run-130
```

Use a fresh `--out` directory for each run. On an **RTX 3060 6 GB**, start with `0.6B` or `4B Q4_K_M` at `4096` context (lower model size or context if memory-constrained); an **Apple M5 Pro 64 GB** can test larger models. Keep backend, quantization, KV type, and flags identical across comparisons, and record the exact commit, file hash, hardware/power limit, driver, available memory, SSD, and startup placement logs.

## Experimental Protocol

| Phase | Behavior |
| --- | --- |
| **Ordering** | Alternates `disk-off` and `disk-on` order on each repeat to control for thermal/OS drift. |
| **Isolation** | Launches a fresh loopback `llama-server` per condition; `disk-on` uses a unique cache directory while RAM cache stays enabled in both conditions. |
| **Sequence** | Tokenizes a synthetic prompt → submits identical **cold** and **warm-RAM** requests → shuts down gracefully (`SIGINT`) → relaunches with identical flags → submits **post-restart** request. |
| **Metrics (`CSV` & `JSON`)** | First visible text (`first_text_ms` from native streaming `/completion`), end-to-end request time, `cache_n`, `prompt_n`, `prompt_ms`, generation `tok/s`, `llamacpp:prompt_cache_disk_loads_total` delta, and output hash (medians per condition in JSON). |

### Verification Rules

- A disk cache hit must be confirmed by positive `disk_load_delta`, reused tokens (`cache_n`), and server logs; zero or missing values are **inconclusive**, not success.
- Model loading is measured separately; no OS page-cache eviction is attempted.
- Cache saves on graceful shutdown depend on version and eligible prompt size; cache files can contain prompt tokens and are unencrypted.
- Ensure no other clients access the server during a run. Output hashes are diagnostic (some backends vary slightly in logits across batches), not proof of bit-exactness.
- For cross-release throughput comparisons, run identical checkpoint/quantization/backend/context flags with `llama-bench` separately, since older builds do not accept v1.3.0's disk-cache flags.

## Files

- `benchmark.py` — process lifecycle manager, synthetic prompt tokenizer, streaming `/completion` client, Prometheus metric scraper, and CSV/JSON writer.
- `test_benchmark.py` — `3` local mock-server unit tests covering Prometheus metric parsing, missing-metric handling, and full `/tokenize` + streaming `/completion` protocol flow.
