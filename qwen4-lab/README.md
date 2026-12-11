# Qwen4 Local Prompt-Length Benchmark Lab

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=flat-square&logo=python&logoColor=white)](./bench.py)
[![Dependencies](https://img.shields.io/badge/Client-Stdlib%20Only-10b981?style=flat-square)](./bench.py)
[![Tests](https://img.shields.io/badge/Tests-3%2F3%20passing-2ea44f?style=flat-square)](./test_bench.py)
[![Hardware](https://img.shields.io/badge/Measured-Apple%20M5%20Pro%2064%20GB-111827?style=flat-square)](./m5-pro-qwen4-run/summary.md)
[![Runtime](https://img.shields.io/badge/Runtime-llama.cpp%201.1.1%20Metal-FF9900?style=flat-square)](./qwen4-server.log)

**What happens when you give a local LLM 4× as much input context?**

This lab measures **Qwen4-35B-A3B (`Q4_K_M`)** running locally on a single `llama.cpp` server (`llama-server`) across exact prompt lengths (**1,024** vs **4,096** input tokens, 128 output tokens, 3 alternating trials each). It answers two simple, practical questions:

1. **How much longer do you wait before the first word appears?** *(Time to first text / prefill)*
2. **Once the model starts writing, does generation itself slow down?** *(Decode tok/s)*

---

## Verified Results — Apple M5 Pro (64 GB, Metal)

![Qwen4-35B-A3B benchmark on Apple M5 Pro 64 GB](./figures/m5_pro_qwen4_benchmark.png)

### Key Takeaway
Quadrupling the prompt from **1,024 → 4,096 tokens**:
- **Increased wait time by 4.43×** — from **`855.2 ms`** to **`3,790.9 ms`** (`+2.94 s` before the first token appears; prefill throughput dipped `9.8%` from `1,198.7` to `1,080.9 tok/s`).
- **Left generation speed virtually unchanged** — **`49.1 tok/s`** at 1,024 tokens vs **`47.8 tok/s`** at 4,096 tokens (`-2.6%`, with Trial 3 at 4,096 hitting `49.5 tok/s`). Almost the entire `+3.02 s` total latency increase came from prefill, not slower token generation.
- **Fit comfortably in unified memory with zero swap** — during the 4,096-token trial, `llama-server` used **`~20.45 GiB` RSS** (`31.9%` of 64 GB), macOS reported **`48%` system-wide memory free**, and **`0.00 MB` swap used**.

### Median Summary ([`m5-pro-qwen4-run/summary.md`](./m5-pro-qwen4-run/summary.md))

| Prompt tokens | First text ms | Prefill tok/s | Decode tok/s | Total ms |
| ---: | ---: | ---: | ---: | ---: |
| **1,024** | **855.2** | **1,198.7** | **49.1** | **3,461.7** |
| **4,096** | **3,790.9** | **1,080.9** | **47.8** | **6,481.2** |

### All 6 Measured Trials ([`m5-pro-qwen4-run/runs.csv`](./m5-pro-qwen4-run/runs.csv))

| Trial | Prompt tokens | Output tokens | First text ms | Prefill ms | Decode ms | Prefill tok/s | Decode tok/s | Wall ms |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 1,024 | 128 | 855.2 | 854.3 | 2,606.4 | 1,198.7 | 49.1 | 3,461.7 |
| 1 | 4,096 | 128 | 3,858.9 | 3,857.7 | 2,677.3 | 1,061.8 | 47.8 | 6,536.3 |
| 2 | 4,096 | 128 | 3,790.9 | 3,789.5 | 2,690.3 | 1,080.9 | 47.6 | 6,481.2 |
| 2 | 1,024 | 128 | 840.0 | 839.4 | 2,629.2 | 1,219.9 | 48.7 | 3,469.3 |
| 3 | 1,024 | 128 | 858.0 | 857.3 | 2,590.3 | 1,194.4 | 49.4 | 3,448.3 |
| 3 | 4,096 | 128 | 3,757.0 | 3,755.9 | 2,587.0 | 1,090.5 | 49.5 | 6,344.1 |

### Recorded Environment
- **Hardware:** `Apple M5 Pro`, `64 GB` unified memory, `macOS-27.2.1-arm64`
- **Runtime:** `llama-server 1.1.1 (build 12977, commit 1579b0254)`, AppleClang `21.0.0.21000401`, Metal
- **Model:** [`ggml-org/Qwen4-35B-A3B-GGUF`](https://huggingface.co/ggml-org/Qwen4-35B-A3B-GGUF) (`Q4_K_M`, rev `a13293c9b6e09d4a3d767b3f5cad8e0b8491eb11`, 3 shards totaling ~31 GiB)
- **Context & Flags:** `-c 8192 -np 1 -ngl auto -b 512 -ub 512 --lazy-mode auto --cache-ram 0 --no-context-shift --spec-type none`

---

## How the Benchmark Stays Fair

Most ad-hoc LLM benchmarks are skewed by hidden prompt caching, early EOS stops, or mismatched token counts. [`bench.py`](./bench.py) avoids those traps:

- **Exact token lengths:** Calls `/tokenize` on the live server to slice deterministic Python-style filler + a shared instruction suffix to *exactly* `1,024` and `4,096` tokens (SHA-256 hashes saved in `setup.json`).
- **No prompt caching or speculation:** Sends `cache_prompt: false`, `ignore_eos: true`, `temperature: 0.0`, `seed: 42`, with `--cache-ram 0 --no-context-shift --spec-type none` on the server.
- **Warm-up excluded + alternating order:** Runs one short warm-up request before timing, then alternates length order across trials (`1024 → 4096`, `4096 → 1024`, `1024 → 4096`) to reduce thermal bias.
- **Strict validation:** Fails fast if the server silently truncates the prompt, reuses cached tokens (`prompt_n != len(prompt)`), or stops short of `output_tokens`.

---

## Follow Along on Your Own Machine

### Prerequisites
- **macOS (Apple Silicon)** with at least **36–48 GB+ unified memory** for Qwen4-35B-A3B `Q4_K_M` (or any 12 GB+ Mac/GPU using the smaller `Qwen3.5-4B` option below).
- **40 GB free disk space** for the three GGUF shards.
- **Python 3.10+** (`bench.py` uses only the Python standard library).
- **Homebrew** (macOS) or a `llama.cpp` CUDA/Metal release binary.

### Step 1 — Check your hardware & install `llama.cpp`

```bash
cd qwen4-lab
system_profiler SPHardwareDataType | grep -E 'Chip:|Memory:'
brew install llama.cpp
llama-server --version
```

### Step 2 — Download the Qwen4-35B-A3B `Q4_K_M` weights (~31 GiB)

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -U huggingface_hub
.venv/bin/hf download ggml-org/Qwen4-35B-A3B-GGUF \
  --revision a13293c9b6e09d4a3d767b3f5cad8e0b8491eb11 \
  --include "Qwen4-35B-A3B-Q4_K_M-*.gguf" \
  --local-dir models/qwen4
```

*(Note: `models/` and `.venv/` are listed in `.gitignore` so the 31 GiB weights are never committed to Git.)*

### Step 3 — Start `llama-server` (Terminal 1)

Leave this terminal running while the benchmark executes:

```bash
llama-server \
  -m models/qwen4/Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf \
  --host 127.0.0.1 --port 8080 \
  -c 8192 -np 1 -ngl auto -b 512 -ub 512 \
  --lazy-mode auto --cache-ram 0 --no-context-shift \
  --spec-type none 2>&1 | tee qwen4-server.log
```

> **Smaller machine / 12 GB GPU option:** Swap Step 2 & 3 for `Qwen3.5-4B`:
> ```bash
> llama-server -hf ggml-org/Qwen3.5-4B-GGUF:Q4_K_M --no-mmproj --host 127.0.0.1 --port 8080 -c 4096 -np 1 -ngl auto -b 512 -ub 512 --cache-ram 0 --no-context-shift --spec-type none
> ```

### Step 4 — Run the benchmark (Terminal 2)

Verify the server is ready, then run the 1,024 / 4,096 sweep (replace `YOUR_MEMORY` with your Mac's RAM, e.g. `48 GB` or `64 GB`, and use a fresh `--out` directory on each run):

```bash
cd qwen4-lab
curl http://127.0.0.1:8080/health
# Expect: {"status":"ok"}

python3 bench.py \
  --lengths 1024 4096 \
  --output-tokens 128 \
  --repeats 3 \
  --setup "MacBook Pro, YOUR_MEMORY, Qwen4 Q4_K_M, Metal, context 8192" \
  --out my-qwen4-run
```

For the full 4-point sweep (`512`, `2,048`, `8,192`, `16,384` tokens), restart `llama-server` with `-c 18432` and run `python3 bench.py --setup "..." --out full-run`.

### Step 5 — Plot your results (optional)

```bash
python3 plot_results.py \
  --csv my-qwen4-run/runs.csv \
  --out figures/my_qwen4_benchmark.png \
  --title "Qwen4-35B-A3B (Q4_K_M) on My Mac"
```

### Verify the client without downloading weights

```bash
python3 -m unittest discover -s . -v
```

`test_bench.py` spins up a local mock HTTP server to verify exact prompt-length slicing, report generation, and failure handling for cached, truncated, or short streams (`3/3` passing in ~1.6s).

---

## Folder Structure

```text
qwen4-lab/
├── README.md                          # This guide and M5 Pro benchmark report
├── bench.py                           # Zero-dependency localhost llama-server benchmark client
├── test_bench.py                      # Loopback mock-server unit tests (3/3 passing)
├── plot_results.py                    # Generates side-by-side summary charts from runs.csv
├── qwen4-server.log                   # Full llama-server startup & inference log from M5 Pro run
├── figures/
│   └── m5_pro_qwen4_benchmark.png     # 3-panel M5 Pro chart (first-text wait, decode, prefill)
└── m5-pro-qwen4-run/
    ├── summary.md                     # Median results table
    ├── runs.csv                       # Raw per-trial metrics (6 measured requests)
    ├── setup.json                     # Hardware metadata, slot context, prompt SHA-256 hashes
    └── server-timings.jsonl           # Full raw llama.cpp timing JSON per trial
```
