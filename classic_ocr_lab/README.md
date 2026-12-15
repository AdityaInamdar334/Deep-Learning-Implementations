# Classic Industrial Non-VLM OCR Lab (`RapidOCR` CPU & `EasyOCR` GPU)

[![Python 3.11](https://img.shields.io/badge/Python-3.11-3776AB?style=flat-square&logo=python&logoColor=white)](./bench.py)
[![License: Apache 2.0](https://img.shields.io/badge/Engines-RapidOCR%20%2B%20EasyOCR-2563eb?style=flat-square)](https://github.com/RapidAI/RapidOCR)
[![Measured](https://img.shields.io/badge/Measured-Ryzen%207%205800H%20%7C%20RTX%203060%206GB-111827?style=flat-square)](./results/summary.md)
[![Completed Runs](https://img.shields.io/badge/Completed%20Runs-384%2F384%20(100%25)-2ea44f?style=flat-square)](./results/summary.md)

**When is classic non-VLM detector+recognizer OCR (`RapidOCR` PP-OCRv4 ONNX on CPU, `EasyOCR` CRAFT/CRNN on GPU) faster and good enough—and where does it fail catastrophically compared to modern VLMs?**

Wave-4 non-VLM baseline benchmark evaluating **`rapidocr-cpu`** (`0 MiB` VRAM, PP-OCRv4 ONNX) and **`easyocr-gpu`** (`2,778 MiB` VRAM, CRAFT+CRNN) on the exact same 30-PDF parity suite and 24-PDF hard failure-mode suite used across our VLM labs.

---

## Measured Results — Ryzen 7 5800H & RTX 3060 6 GB (384 / 384 Runs)

Full auto-generated summary: [`results/summary.md`](./results/summary.md) · Detailed qualitative audit & CPU-only `RapidOCR` vs. `ocria-nano` showdown: [`results/RESULTS.md`](./results/RESULTS.md).

### 1. Hard Suite — 24 Challenging Scanned PDFs Across 4 Failure Modes

| Failure Mode | Engine | OK | Med Boxes | Med Sec | Pages/Min | Clean CER | Clean Recall | Peak VRAM (MiB) | Peak RSS (MB) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`two_column`** *(reading order)* | `rapidocr-cpu` | 18/18 | `17.0` | `1.483` | `40.5` | `0.6284`* | `1.0000` | **`0`** | `809` |
| **`two_column`** | `easyocr-gpu` | 18/18 | `19.0` | `0.922` | `65.1` | `0.6272`* | `1.0000` | `2,778` | `1,477` |
| **`dense_table`** *(6-col borderless)* | **`rapidocr-cpu`** | 18/18 | `44.0` | **`1.448`** | **`41.4`** | **`0.0000`** | **`1.0000`** | **`0`** | `809` |
| **`dense_table`** | `easyocr-gpu` | 18/18 | `44.0` | `0.909` | `66.0` | `0.0169` | `1.0000` | `2,778` | `1,477` |
| **`noisy_receipt`** *(110 DPI skewed/noisy)* | **`rapidocr-cpu`** | 18/18 | `13.0` | **`0.870`** | **`68.9`** | **`0.0000`** | **`1.0000`** | **`0`** | `809` |
| **`noisy_receipt`** | `easyocr-gpu` | 18/18 | `30.5` | `0.475` | `126.4` | `0.0501`† | `0.6429`† | `2,778` | `1,477` |
| **`mixed_fineprint`** *(math/code/7.5pt)* | **`rapidocr-cpu`** | 18/18 | `10.0` | **`1.486`** | **`40.4`** | **`0.0051`** | `0.8889` | **`0`** | `809` |
| **`mixed_fineprint`** | `easyocr-gpu` | 18/18 | `22.0` | `0.935` | `64.2` | `0.0405`† | `0.5556`† | `2,778` | `1,477` |

### 2. Parity Suite — 30 Synthetic Invoices (`digital`, `scan`, `degraded`)

| Mode | Engine | Variant | OK | Med Sec | Pages/Min | Clean CER | Clean Recall | Peak VRAM (MiB) |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **warm** | `rapidocr-cpu` | `digital` / `scan` / `degraded` | 90/90 | **`1.09–1.11`** | **`54.1–54.8`** | `0.0000` / `0.0087` | `1.00` / `0.833` | **`0`** |
| **cold** | `rapidocr-cpu` | `digital` / `scan` / `degraded` | 30/30 | **`2.42–2.56`** | **`23.5–24.8`** | `0.0000` / `0.0087` | `1.00` / `0.833` | **`0`** |
| **warm** | `easyocr-gpu` | `digital` / `scan` / `degraded` | 90/90 | **`0.59–0.61`** | **`97.8–101.0`** | `0.0000` / `0.0087` | `1.00` / `0.833` | `2,778` |
| **cold** | `easyocr-gpu` | `digital` / `scan` / `degraded` | 30/30 | `6.03–6.05` | `9.9` | `0.0000` / `0.0087` | `1.00` / `0.833` | `2,778` |

\* *Both classic engines scramble `two_column` pages (`0.627–0.628` CER) by interleaving left- and right-column lines.*  
† *`easyocr-gpu` turns `\$` into `5`/`8`/`S` on receipts (`\$49.95` → `549.95`) and corrupts `=`/`||W||_2^2` on `mixed_fineprint`.*

---

## Key Findings

1. **`RapidOCR` (CPU, `0 MiB` VRAM) Destroys VLMs on Speed for Single-Column Receipts & Flat Tables:**
   - Hits **`0.0000` raw & clean CER / `100%` recall** on `noisy_receipt` (`0.87 s`, `68.9 ppm` — crushing `ocria-nano`'s `57.1%` recall!) and `dense_table` (`1.45 s`, `41.4 ppm`), plus `0.0051` CER on `mixed_fineprint` (`1.49 s`, `40.4 ppm`).
2. **The Exact Failure Mode That Justifies VLMs (`0.628` CER Two-Column Interleaving):**
   - Pure detector+recognizer pipelines have no global 2D reading-order model, so multi-column prose collapses into interleaved left+right fragments (`0.628` CER) and emits flat text with zero Markdown/HTML table structure.
3. **`EasyOCR` on GPU Is Obsoleted by Sub-1B VLMs:**
   - Consumes **`2,778 MiB` VRAM**—more than `Granite-Docling-V2-500M` (`1,672 MiB`), `Nemotron-3.5-Parse` (`2,032 MiB`), and `HunyuanOCR-1.5` (`2,464 MiB`)—while corrupting currency symbols (`\$` → `5`/`8`/`S`) and technical notation.

---

## Quick Start & Reproduction

Requires the sibling datasets in [`../ocr_benchmark_lab/dataset`](../ocr_benchmark_lab/dataset) and [`../lighton_ocr_lab/hard_dataset`](../lighton_ocr_lab/hard_dataset):

```bash
cd classic_ocr_lab
uv venv --python 3.11 --seed .venv
uv pip install --python .venv/bin/python -r requirements.txt

.venv/bin/python bench.py --backend rapidocr-cpu --suite parity --mode warm --repeats 3
.venv/bin/python bench.py --backend rapidocr-cpu --suite parity --mode cold --repeats 1
.venv/bin/python bench.py --backend rapidocr-cpu --suite hard   --mode warm --repeats 3
.venv/bin/python bench.py --backend easyocr-gpu  --suite parity --mode warm --repeats 3
.venv/bin/python bench.py --backend easyocr-gpu  --suite parity --mode cold --repeats 1
.venv/bin/python bench.py --backend easyocr-gpu  --suite hard   --mode warm --repeats 3
.venv/bin/python summarize.py --root results | tee results/summary.md
```

---

## Folder Structure

```text
classic_ocr_lab/
├── README.md          # This guide & 384-run classic OCR benchmark overview
├── classic_worker.py  # RapidOCR (CPU ONNX) & EasyOCR (GPU/CPU) worker + reading-order sort
├── bench.py           # Unified warm/cold benchmark harness reusing parity & hard manifests
├── summarize.py       # Aggregates metrics.jsonl with box counts, VRAM & RSS telemetry
├── requirements.txt   # Python dependencies (rapidocr, onnxruntime, easyocr, pypdfium2)
└── results/
    ├── RESULTS.md     # Detailed qualitative audit & RapidOCR vs ocria-nano CPU showdown
    ├── summary.md     # Auto-generated 384-run summary table
    ├── gpu.txt        # Captured nvidia-smi snapshot
    ├── cpu.txt        # Captured lscpu snapshot
    └── packages.txt   # Exact pip list of the measured .venv
```
