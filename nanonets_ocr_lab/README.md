# Nanonets-OCR2-3B (4-Bit NF4) Benchmark Lab — RTX 3060 6 GB

[![Python 3.11](https://img.shields.io/badge/Python-3.11-3776AB?style=flat-square&logo=python&logoColor=white)](./bench.py)
[![License: Apache 2.0](https://img.shields.io/badge/Model%20License-Apache%202.0-2563eb?style=flat-square)](https://huggingface.co/nanonets/Nanonets-OCR2-3B)
[![Measured](https://img.shields.io/badge/Measured-RTX%203060%206GB%20%7C%20Ryzen%207%205800H-111827?style=flat-square)](./results/summary.md)
[![Completed Runs](https://img.shields.io/badge/Completed%20Runs-192%2F192%20(100%25%20Exact)-2ea44f?style=flat-square)](./results/summary.md)

**Can a 4-bit NF4 quantized `3B` specialist (`nanonets/Nanonets-OCR2-3B`) beat 4-bit `DeepSeek-OCR-2` and every 0.5B–2B BF16 model inside `6 GB` VRAM—achieving `0.0000` CER and `100%` recall across all 7 document categories?**

Wave-2 companion benchmark (and home of the complete **9-Lab / 13-Model / 2,204-Run RTX 3060 6 GB Master Leaderboard**) evaluating **`nanonets/Nanonets-OCR2-3B`** (`7.53 GB` BF16 → `3.18 GiB` device VRAM via `bitsandbytes` 4-bit NF4 double quantization, Apache-2.0) on the exact same 30-PDF parity suite and 24-PDF hard failure-mode suite.

---

## Measured Results — RTX 3060 Laptop 6 GB (192 / 192 Exact Runs)

Full auto-generated summary: [`results/summary.md`](./results/summary.md) · **Complete 9-Lab / 13-Model RTX 3060 Master Leaderboard & qualitative audit:** [`results/RESULTS.md`](./results/RESULTS.md).

### 1. Hard Suite — 24 Challenging Scanned PDFs Across 4 Failure Modes

| Failure Mode | OK | Med Sec | Pages/Min | Clean CER | Clean Recall | Raw CER* | Tok/s | Peak VRAM (MiB) | Peak RSS (MB) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`two_column`** *(reading order)* | 18/18 | `8.438` | `7.1` | **`0.0000`** | **`1.0000`** | `0.0058` | `20.5` | `3,256` | `8,193` |
| **`dense_table`** *(6-col borderless)* | 18/18 | `23.746` | `2.5` | **`0.0000`** | **`1.0000`** | `1.5792` | `24.4` | `3,256` | `8,193` |
| **`noisy_receipt`** *(110 DPI skewed/noisy)* | 18/18 | `13.875` | `4.3` | **`0.0000`** | **`1.0000`** | `0.8033` | `24.1` | `3,256` | `8,193` |
| **`mixed_fineprint`** *(math/code/7.5pt)* | 18/18 | `9.937` | `6.0` | **`0.0000`** | **`1.0000`** | `0.0058` | `21.4` | `3,256` | `8,193` |

### 2. Parity Suite — 30 Synthetic Invoices (`digital`, `scan`, `degraded`)

| Mode | Variant | OK | Med Sec | Pages/Min | Clean CER | Clean Recall | Raw CER* | Tok/s | Peak VRAM (MiB) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **warm** | `digital` | 30/30 | `8.861` | `6.8` | **`0.0000`** | **`1.0000`** | `1.7118` | `20.5` | `3,202` |
| **warm** | `scan` | 30/30 | `9.561` | `6.3` | **`0.0000`** | **`1.0000`** | `1.9565` | `20.8` | `3,202` |
| **warm** | `degraded` | 30/30 | `9.562` | `6.3` | **`0.0000`** | **`1.0000`** | `1.9565` | `20.8` | `3,202` |
| **cold** | `digital` / `scan` / `degraded` | 30/30 | `22.58–22.93` | `2.6–2.7` | **`0.0000`** | **`1.0000`** | `1.71–1.96` | `19.0–19.3` | `3,202` |

\* *`Raw CER` reflects pretty-printed multi-line HTML `<table><thead>...<tbody>` indentation requested by the official Nanonets-OCR2 prompt; `Clean CER` confirms `0.0000` error across all `192/192` runs.*

---

## Key Findings (RTX 3060 6 GB)

1. **Undisputed Accuracy Champion Across All 9 OCR Labs (`192/192` Runs at `0.0000` Clean CER / `100%` Recall):**
   - The **only model out of 13 tested** to achieve `0.0000` clean CER and `100%` recall on every single document across all 7 categories—solving both sans-serif `lr = ...` and `||W||_2^2` plus the 7.5pt legal notice on `mixed_fineprint` in `9.94 s/page` (**7× faster** than `LightOnOCR-3-0.8B`).
2. **Compact 4-Bit NF4 Footprint (`3.18 GiB` Device VRAM):**
   - Uses **`1.5 GiB` less VRAM** than 4-bit `DeepSeek-OCR-2` (`4,768 MiB`) and native BF16 `Qwen3-VL-2B-Instruct` (`4,700 MiB`), with `2,749.3 MiB` peak PyTorch allocation and zero OOMs across all 192 runs.
3. **Token-Budget Latency Tax of Pretty-Printed HTML:**
   - Despite decoding at a respectable `20.5–24.4 tok/s`, multi-line indented HTML tables consume `579` tokens on `dense_table` (`23.75 s`) and `180–200` tokens on parity invoices (`8.86–9.56 s`), trading speed for maximum accuracy and rich HTML semantics.
4. **Zero-Root Triton Build Fix (`ziglang`):**
   - On Linux hosts without system `gcc`, `nanonets_worker.py` automatically falls back to `.venv/bin/zig-cc` (`ziglang==0.17.1`) so `bitsandbytes` + Triton compiles cleanly.

---

## Quick Start & Reproduction

Requires the sibling datasets in [`../ocr_benchmark_lab/dataset`](../ocr_benchmark_lab/dataset) and [`../lighton_ocr_lab/hard_dataset`](../lighton_ocr_lab/hard_dataset):

```bash
cd nanonets_ocr_lab
uv venv --python 3.11 --seed .venv
uv pip install --python .venv/bin/python -r requirements.txt

# Optional (only needed on Linux hosts without system gcc):
printf '#!/bin/sh\nexec "$(dirname "$0")/python" -m ziglang cc "$@"\n' > .venv/bin/zig-cc
chmod +x .venv/bin/zig-cc

# Run full 192-run benchmark suite
.venv/bin/python bench.py --suite parity --mode warm --repeats 3
.venv/bin/python bench.py --suite parity --mode cold --repeats 1
.venv/bin/python bench.py --suite hard   --mode warm --repeats 3

# Summarize
.venv/bin/python summarize.py --root results | tee results/summary.md
```

---

## Folder Structure

```text
nanonets_ocr_lab/
├── README.md            # This guide & 192-run RTX 3060 benchmark overview
├── nanonets_worker.py   # Nanonets-OCR2-3B 4-bit NF4 worker + zig-cc Triton fallback
├── bench.py             # Unified warm/cold benchmark harness reusing parity & hard manifests
├── summarize.py         # Aggregates metrics.jsonl with token throughput & VRAM telemetry
├── requirements.txt     # Python dependencies (torch, transformers>=5.0.0, bitsandbytes, ziglang)
└── results/
    ├── RESULTS.md       # Qualitative audit + Complete 9-Lab / 13-Model RTX 3060 Leaderboard
    ├── summary.md       # Auto-generated 192-run summary table
    ├── gpu.txt          # Captured nvidia-smi snapshot
    ├── cpu.txt          # Captured lscpu snapshot
    └── packages.txt     # Exact pip list of the measured .venv
```
