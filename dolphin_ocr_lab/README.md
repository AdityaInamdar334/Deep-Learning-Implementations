# ByteDance Dolphin (0.39B Swin+mBART) Benchmark Lab — RTX 3060 6 GB

[![Python 3.11](https://img.shields.io/badge/Python-3.11-3776AB?style=flat-square&logo=python&logoColor=white)](./bench.py)
[![License: MIT](https://img.shields.io/badge/Model%20License-MIT-2563eb?style=flat-square)](https://huggingface.co/ByteDance/Dolphin)
[![Measured](https://img.shields.io/badge/Measured-RTX%203060%206GB%20%7C%20Ryzen%207%205800H-111827?style=flat-square)](./results/summary.md)
[![Completed Runs](https://img.shields.io/badge/Completed%20Runs-192%2F192%20(100%25)-2ea44f?style=flat-square)](./results/summary.md)

**How fast—and how brittle—is ByteDance's ultra-compact `0.39B` Swin+mBART two-stage anchor-prompting parser (`ByteDance/Dolphin`, ACL 2025) compared to single-pass VLMs and sequential two-stage `MinerU2.5-Pro` on an RTX 3060 6 GB?**

Wave-3 companion benchmark evaluating **`ByteDance/Dolphin`** (`804 MB` safetensors, MIT License, `VisionEncoderDecoderModel`, FP16, parallel-batched Stage-2 element decoding) on the exact same 30-PDF parity suite and 24-PDF hard failure-mode suite.

---

## Measured Results — RTX 3060 Laptop 6 GB (192 / 192 Runs)

Full auto-generated summary: [`results/summary.md`](./results/summary.md) · Detailed qualitative audit & Stage-1 failure analysis: [`results/RESULTS.md`](./results/RESULTS.md).

### 1. Hard Suite — 24 Challenging Scanned PDFs Across 4 Failure Modes

| Failure Mode | OK | Med Blocks | Med S1 (s) | Med S2 (s) | Med Sec | Pages/Min | Clean CER | Clean Recall | Peak VRAM (MiB) | Peak RSS (MB) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`two_column`** *(reading order)* | 18/18 | `9.5` | `1.429` | `1.467` | **`2.980`** | **`20.1`** | **`0.0029`** | **`1.0000`** | `3,106` | `1,929` |
| **`dense_table`** *(6-col borderless)* | 18/18 | `3.0` | `0.484` | `2.214` | **`2.795`** | **`21.5`** | **`0.0026`** | **`1.0000`** | `3,106` | `1,929` |
| **`noisy_receipt`** *(110 DPI skewed/noisy)* | 18/18 | `1.0` | `0.206` | `0.697` | `0.920` | `65.2` | `0.5316`* | `0.5000`* | `3,106` | `1,929` |
| **`mixed_fineprint`** *(math/code/7.5pt)* | 18/18 | `6.0` | `0.901` | `1.648` | **`2.638`** | **`22.7`** | **`0.0058`** | `0.8889` | `3,106` | `1,929` |

### 2. Parity Suite — 30 Synthetic Invoices (`digital`, `scan`, `degraded`)

| Mode | Variant | OK | Med Blocks | Med Sec | Pages/Min | Clean CER | Clean Recall | Peak VRAM (MiB) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **warm** | `digital` | 30/30 | `2.5` | **`1.352`** | **`44.4`** | `0.0609`† | `0.9167`† | **`1,594`** |
| **warm** | `scan` | 30/30 | `2.0` | **`1.227`** | **`48.9`** | `0.4174`† | `0.6667`† | **`1,594`** |
| **warm** | `degraded` | 30/30 | `2.5` | **`1.428`** | **`42.0`** | `0.1870`† | `0.8333`† | **`1,594`** |
| **cold** | `digital` / `scan` / `degraded` | 30/30 | `2.0–2.5` | **`9.88–9.99`** | **`6.0–6.1`** | `0.06–0.42`† | `0.67–0.92`† | **`1,216–1,405`** |

\* *Bimodal Stage-1 failure on `noisy_receipt`: `3/6` hit `100%` recall, while `3/6` collapsed to a 4-character box (`0%` recall).*  
† *Every invoice segmented into 3 blocks (`['para', 'tab', 'para']`) achieved `0.0000` CER / `100%` recall; invoices mis-segmented as 2 blocks (`['tab', 'cap']`) dropped the trailing `Total` row.*

---

## Key Findings (RTX 3060 6 GB)

1. **Fastest Warm Parity (`42–49 ppm`) & Cold GPU (`9.88–9.99 s`) Parser Tested:**
   - At just `804 MB` (`1,216–1,594 MiB` device VRAM on invoices), `Dolphin` outpaces every other GPU model on cold-start and warm parity latency.
2. **Strong Structured-Report Accuracy (`0.0026–0.0058` CER):**
   - On `two_column`, `dense_table`, and `mixed_fineprint`, Dolphin beat both `Granite-Docling-V2-500M` and `Nemotron-3.5-Parse` in `mixed_fineprint` CER (`0.0058`), nailing `lr = 3e-4`, `||W||_2^2`, Python code, and the 7.5pt legal notice (`100%` recall on `01_mixed_fineprint`; single space inside `\$ 36,000` on 5/6).
3. **Textbook Stage-1 Cascading-Failure Lesson:**
   - Whenever Stage 1 missed a bounding box (`parity` `Total` row) or misclassified a thermal receipt as a collapsed `['code']` crop (`3/6` receipts → `0%` recall), Stage 2 could not recover—illustrating why full-suite testing (not 4-doc smoke tests) is essential for two-stage parsers.

---

## Quick Start & Reproduction

Requires the sibling datasets in [`../ocr_benchmark_lab/dataset`](../ocr_benchmark_lab/dataset) and [`../lighton_ocr_lab/hard_dataset`](../lighton_ocr_lab/hard_dataset):

```bash
cd dolphin_ocr_lab
uv venv --python 3.11 --seed .venv
uv pip install --python .venv/bin/python -r requirements.txt

.venv/bin/python bench.py --suite parity --mode warm --repeats 3
.venv/bin/python bench.py --suite parity --mode cold --repeats 1
.venv/bin/python bench.py --suite hard   --mode warm --repeats 3
.venv/bin/python summarize.py --root results | tee results/summary.md
```

---

## Folder Structure

```text
dolphin_ocr_lab/
├── README.md          # This guide & 192-run RTX 3060 benchmark overview
├── dolphin_worker.py  # ByteDance Dolphin 0.39B two-stage parallel-batched FP16 worker
├── bench.py           # Unified warm/cold benchmark harness reusing parity & hard manifests
├── summarize.py       # Aggregates metrics.jsonl with Stage-1 / Stage-2 & block telemetry
├── requirements.txt   # Python dependencies (torch, transformers>=5.0.0, pypdfium2)
└── results/
    ├── RESULTS.md     # Detailed qualitative audit & Stage-1 cascading failure breakdown
    ├── summary.md     # Auto-generated 192-run summary table
    ├── gpu.txt        # Captured nvidia-smi snapshot
    ├── cpu.txt        # Captured lscpu snapshot
    └── packages.txt   # Exact pip list of the measured .venv
```
