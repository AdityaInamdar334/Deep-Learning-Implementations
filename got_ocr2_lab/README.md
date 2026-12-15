# GOT-OCR-2.0 (0.56B) Benchmark Lab — RTX 3060 6 GB

[![Python 3.11](https://img.shields.io/badge/Python-3.11-3776AB?style=flat-square&logo=python&logoColor=white)](./bench.py)
[![License: Apache 2.0](https://img.shields.io/badge/Model%20License-Apache%202.0-2563eb?style=flat-square)](https://huggingface.co/stepfun-ai/GOT-OCR-2.0-hf)
[![Measured](https://img.shields.io/badge/Measured-RTX%203060%206GB%20%7C%20Ryzen%207%205800H-111827?style=flat-square)](./results/summary.md)
[![Completed Runs](https://img.shields.io/badge/Completed%20Runs-168%2F168%20(100%25)-2ea44f?style=flat-square)](./results/summary.md)

**How does the landmark 2024 unified OCR-2.0 model (`stepfun-ai/GOT-OCR-2.0-hf`, `0.56B`) hold up against 2025/2026 sub-650M rivals (`Granite-Docling-V2-500M`, `Nemotron-3.5-Parse`, `Dolphin`) on an RTX 3060 6 GB?**

Wave-3 historical-baseline benchmark evaluating **`stepfun-ai/GOT-OCR-2.0-hf`** (`1.14 GB` safetensors, Apache-2.0, BF16) in both `plain` and `format=True` (LaTeX/Markdown) modes on the exact same 30-PDF parity suite and 24-PDF hard failure-mode suite.

---

## Measured Results — RTX 3060 Laptop 6 GB (168 / 168 Runs)

Full auto-generated summary: [`results/summary.md`](./results/summary.md) · Detailed qualitative audit & 2024→2026 sub-600M evolution analysis: [`results/RESULTS.md`](./results/RESULTS.md).

### 1. Hard Suite — 24 Challenging Scanned PDFs (`plain` vs. `format=True`)

| Failure Mode | Mode | OK | Med Sec | Pages/Min | Clean CER | Clean Recall | Tok/s | Peak VRAM (MiB) | Peak RSS (MB) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`two_column`** *(reading order)* | `got-ocr2-plain` | 6/6 | **`3.164`** | **`19.0`** | **`0.0000`** | **`1.0000`** | `52.5` | `4,282` | `1,968` |
| **`two_column`** | `got-ocr2-format` | 6/6 | `3.483` | `17.2` | `0.1345`* | `0.2857`* | `53.3` | `4,284` | `1,779` |
| **`dense_table`** *(6-col borderless)* | `got-ocr2-plain` | 6/6 | `4.256` | `14.1` | `0.2539` | **`1.0000`** | `54.8` | `4,282` | `1,968` |
| **`dense_table`** | `got-ocr2-format` | 6/6 | `6.201` | `9.7` | `0.7176`* | `0.3000`* | `56.9` | `4,284` | `1,779` |
| **`noisy_receipt`** *(110 DPI skewed/noisy)* | `got-ocr2-plain` | 6/6 | `3.570` | `16.8` | `0.0800` | `0.1429` | `52.7` | `4,282` | `1,968` |
| **`noisy_receipt`** | `got-ocr2-format` | 6/6 | **`3.385`** | **`17.7`** | **`0.0334`** | **`1.0000`** | `54.3` | `4,284` | `1,779` |
| **`mixed_fineprint`** *(math/code/7.5pt)* | `got-ocr2-plain` | 6/6 | `17.431` | `3.4` | `2.4370`† | `0.7778` | `57.1` | `4,282` | `1,968` |
| **`mixed_fineprint`** | `got-ocr2-format` | 6/6 | `4.975` | `12.1` | `0.2945`* | `0.4444`* | `55.7` | `4,284` | `1,779` |

### 2. Parity Suite (`got-ocr2-plain`: 30 Synthetic Invoices)

| Mode | Variant | OK | Med Sec | Pages/Min | Clean CER | Clean Recall | Tok/s | Peak VRAM (MiB) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **warm** | `digital` / `scan` / `degraded` | 90/90 | **`1.39–1.49`** | **`40.4–43.3`** | `0.21–0.50`‡ | `0.3333`‡ | `39.4–40.9` | `4,278` |
| **cold** | `digital` / `scan` / `degraded` | 30/30 | **`8.91–9.03`** | **`6.6–6.7`** | `0.21–0.50`‡ | `0.3333`‡ | `25.7–27.0` | `4,264–4,278` |

\* *`format=True` outputs LaTeX (`\begin{tabular}`, `\$`, `\footnotetext{}`), inflating plain-text CER while eliminating repetition loops (`0/24`) and fixing `noisy_receipt` (`100%` recall).*  
† *`5/6` `mixed_fineprint` runs in `plain` mode hit a `Fig\nFig\nFig...` repetition loop up to the `1,024`-token cap.*  
‡ *`plain` mode reads parity invoice tables column-by-column rather than row-by-row.*

---

## Key Findings (RTX 3060 6 GB)

1. **Hidden Activation VRAM of 1024×1024 SAM ViT-B (`4,282 MiB` for a `0.56B` Model):**
   - Despite only `1.14 GB` of weights, GOT-OCR-2.0 consumes **2.56× more VRAM** than `Granite-Docling-V2-500M` (`1,672 MiB`) and **2.11× more VRAM** than `Nemotron-3.5-Parse` (`2,032 MiB`)—a striking demonstration that vision-encoder resolution/architecture dominates consumer GPU memory far more than raw parameter count.
2. **Fastest Cold GPU Start (`8.91–9.03 s`) & Strong Two-Column Prose (`0.0000` CER, `3.16 s`):**
   - Decodes at `40–57 tok/s` on AC power, matching `Nemotron-3.5-Parse` on clean two-column prose.
3. **Why 2025/2026 Sub-650M Models Replaced It:**
   - Column-major invoice reading, stray token-splitting on noisy receipts in `plain` mode, and `Fig\nFig\nFig...` repetition loops on 7.5pt fine print show why modern sub-650M models (`Granite-Docling-V2`, `Nemotron-3.5-Parse`) deliver dramatically higher reliability at half the VRAM.

---

## Quick Start & Reproduction

Requires the sibling datasets in [`../ocr_benchmark_lab/dataset`](../ocr_benchmark_lab/dataset) and [`../lighton_ocr_lab/hard_dataset`](../lighton_ocr_lab/hard_dataset):

```bash
cd got_ocr2_lab
uv venv --python 3.11 --seed .venv
uv pip install --python .venv/bin/python -r requirements.txt

.venv/bin/python bench.py --suite parity --mode warm --ocr-mode plain  --repeats 3 --max-new-tokens 1024
.venv/bin/python bench.py --suite parity --mode cold --ocr-mode plain  --repeats 1 --max-new-tokens 1024
.venv/bin/python bench.py --suite hard   --mode warm --ocr-mode plain  --repeats 1 --max-new-tokens 1024
.venv/bin/python bench.py --suite hard   --mode warm --ocr-mode format --repeats 1 --max-new-tokens 1024
.venv/bin/python summarize.py --root results | tee results/summary.md
```

---

## Folder Structure

```text
got_ocr2_lab/
├── README.md          # This guide & 168-run RTX 3060 benchmark overview
├── got_worker.py      # GOT-OCR-2.0 BF16 worker supporting plain & format=True modes
├── bench.py           # Unified warm/cold benchmark harness reusing parity & hard manifests
├── summarize.py       # Aggregates metrics.jsonl with token throughput & VRAM telemetry
├── requirements.txt   # Python dependencies (torch, transformers>=5.0.0, verovio)
└── results/
    ├── RESULTS.md     # Detailed qualitative audit & 2024->2026 sub-600M evolution analysis
    ├── summary.md     # Auto-generated 168-run summary table
    ├── gpu.txt        # Captured nvidia-smi snapshot
    ├── cpu.txt        # Captured lscpu snapshot
    └── packages.txt   # Exact pip list of the measured .venv
```
