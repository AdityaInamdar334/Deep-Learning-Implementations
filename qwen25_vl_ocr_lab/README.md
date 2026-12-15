# Qwen2.5-VL-3B-Instruct (4-Bit NF4) Benchmark Lab — RTX 3060 6 GB

[![Python 3.11](https://img.shields.io/badge/Python-3.11-3776AB?style=flat-square&logo=python&logoColor=white)](./bench.py)
[![License: Apache 2.0](https://img.shields.io/badge/Model%20License-Apache%202.0-2563eb?style=flat-square)](https://huggingface.co/Qwen/Qwen2.5-VL-3B-Instruct)
[![Measured](https://img.shields.io/badge/Measured-RTX%203060%206GB%20%7C%20Ryzen%207%205800H-111827?style=flat-square)](./results/summary.md)
[![Completed Runs](https://img.shields.io/badge/Completed%20Runs-192%2F192%20(100%25%20Exact)-2ea44f?style=flat-square)](./results/summary.md)

**Can un-finetuned, general-purpose `Qwen/Qwen2.5-VL-3B-Instruct` (4-bit NF4, `3.18 GiB` VRAM) match its OCR-finetuned descendant `Nanonets-OCR2-3B` at `192/192` exact `0.0000` CER—while running `1.6–2.0×` faster?**

Wave-3 controlled generalist-vs-specialist ablation (and home of the complete **14-Lab / 18-Model / 3,164-Run RTX 3060 6 GB Master Leaderboard**) evaluating **`Qwen/Qwen2.5-VL-3B-Instruct`** (`7.52 GB` BF16 → `3.18 GiB` device VRAM via `bitsandbytes` 4-bit NF4 double quantization, Apache-2.0) on the exact same 30-PDF parity suite and 24-PDF hard failure-mode suite as [`../nanonets_ocr_lab`](../nanonets_ocr_lab).

---

## Measured Results — RTX 3060 Laptop 6 GB (192 / 192 Exact Runs)

Full auto-generated summary: [`results/summary.md`](./results/summary.md) · **Controlled ablation vs. `Nanonets-OCR2-3B` & Complete 14-Lab / 18-Model Master Leaderboard:** [`results/RESULTS.md`](./results/RESULTS.md).

### 1. Hard Suite — 24 Challenging Scanned PDFs Across 4 Failure Modes

| Failure Mode | OK | Med Sec | Pages/Min | Clean CER | Clean Recall | Raw CER | Tok/s | Peak VRAM (MiB) | Peak RSS (MB) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`two_column`** *(reading order)* | 18/18 | `7.551` | `7.9` | **`0.0000`** | **`1.0000`** | **`0.0000`** | `20.1` | `3,252` | `7,686` |
| **`dense_table`** *(6-col borderless)* | 18/18 | `12.255` | `4.9` | **`0.0000`** | **`1.0000`** | `0.0104` | `22.7` | `3,252` | `7,686` |
| **`noisy_receipt`** *(110 DPI skewed/noisy)* | 18/18 | `8.598` | `7.0` | **`0.0000`** | **`1.0000`** | `0.0133` | `22.9` | `3,252` | `7,686` |
| **`mixed_fineprint`** *(math/code/7.5pt)* | 18/18 | `9.741` | `6.2` | **`0.0000`** | **`1.0000`** | `0.0101` | `21.5` | `3,252` | `7,686` |

### 2. Parity Suite — 30 Synthetic Invoices (`digital`, `scan`, `degraded`)

| Mode | Variant | OK | Med Sec | Pages/Min | Clean CER | Clean Recall | Raw CER | Tok/s | Peak VRAM (MiB) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **warm** | `digital` / `scan` / `degraded` | 90/90 | `4.77–4.88` | `12.3–12.6` | **`0.0000`** | **`1.0000`** | `0.16–0.17` | `15.5–15.7` | `3,202` |
| **cold** | `digital` / `scan` / `degraded` | 30/30 | `17.25–17.35` | `3.5` | **`0.0000`** | **`1.0000`** | `0.16–0.17` | `13.6–13.9` | `3,202` |

---

## Key Findings (Controlled Ablation vs. `Nanonets-OCR2-3B`)

1. **`192/192` Exact (`0.0000` Clean CER & `100%` Recall Across All 7 Categories) Without OCR Fine-Tuning:**
   - Base `Qwen2.5-VL-3B-Instruct` (4-bit NF4, `3,202–3,252 MiB` device VRAM) matches `Nanonets-OCR2-3B` with zero errors across every single invoice, two-column brief, 6-column table, skewed receipt, and 7.5pt technical/legal fineprint page.
2. **`1.6–2.0×` Faster Than `Nanonets-OCR2-3B` at Identical VRAM:**
   - Because compact GFM Markdown pipe tables require less than half the tokens of pretty-printed multi-line HTML (`77` vs. `200` tokens on parity; `278` vs. `579` on `dense_table`), base `Qwen2.5-VL-3B` cuts warm parity latency from `8.86–9.56 s` → **`4.77–4.88 s`** and `dense_table` from `23.75 s` → **`12.26 s`**.
3. **Where Specialist Fine-Tuning Still Adds Value:**
   - Base `Qwen2.5-VL-3B` occasionally folds document titles into Markdown table headers (and wraps receipts in a single-column table), whereas `Nanonets-OCR2-3B` emits clean semantic `#` headings, multi-column HTML `<table><thead>...<tbody>`, and `<img>`/`<watermark>`/`<page_number>` tags.

---

## Quick Start & Reproduction

Requires the sibling datasets in [`../ocr_benchmark_lab/dataset`](../ocr_benchmark_lab/dataset) and [`../lighton_ocr_lab/hard_dataset`](../lighton_ocr_lab/hard_dataset):

```bash
cd qwen25_vl_ocr_lab
uv venv --python 3.11 --seed .venv
uv pip install --python .venv/bin/python -r requirements.txt

# Optional (only needed on Linux hosts without system gcc):
printf '#!/bin/sh\nexec "$(dirname "$0")/python" -m ziglang cc "$@"\n' > .venv/bin/zig-cc
chmod +x .venv/bin/zig-cc

.venv/bin/python bench.py --suite parity --mode warm --repeats 3
.venv/bin/python bench.py --suite parity --mode cold --repeats 1
.venv/bin/python bench.py --suite hard   --mode warm --repeats 3
.venv/bin/python summarize.py --root results | tee results/summary.md
```

---

## Folder Structure

```text
qwen25_vl_ocr_lab/
├── README.md            # This guide & 192-run RTX 3060 benchmark overview
├── qwen25_vl_worker.py  # Qwen2.5-VL-3B-Instruct 4-bit NF4 worker + zig-cc Triton fallback
├── bench.py             # Unified warm/cold benchmark harness reusing parity & hard manifests
├── summarize.py         # Aggregates metrics.jsonl with token throughput & VRAM telemetry
├── requirements.txt     # Python dependencies (torch, transformers>=5.0.0, bitsandbytes, ziglang)
└── results/
    ├── RESULTS.md       # Controlled ablation vs Nanonets-OCR2-3B + 14-Lab / 18-Model Leaderboard
    ├── summary.md       # Auto-generated 192-run summary table
    ├── gpu.txt          # Captured nvidia-smi snapshot
    ├── cpu.txt          # Captured lscpu snapshot
    └── packages.txt     # Exact pip list of the measured .venv
```
