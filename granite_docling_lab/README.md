# IBM Granite-Docling V2-500M vs. 258M Benchmark Lab — RTX 3060 6 GB

[![Python 3.11](https://img.shields.io/badge/Python-3.11-3776AB?style=flat-square&logo=python&logoColor=white)](./bench.py)
[![License: Apache 2.0](https://img.shields.io/badge/Model%20License-Apache%202.0-2563eb?style=flat-square)](https://huggingface.co/ibm-granite/granite-docling-v2-500m)
[![Measured](https://img.shields.io/badge/Measured-RTX%203060%206GB%20%7C%20Ryzen%207%205800H-111827?style=flat-square)](./results/summary.md)
[![Completed Runs](https://img.shields.io/badge/Completed%20Runs-246%2F246%20(100%25)-2ea44f?style=flat-square)](./results/summary.md)

**Can IBM's 500M-parameter `Granite-Docling-V2-500M` (DocLang + OTSL + adaptive vision density routing) outperform ~1B GPU OCR VLMs while using just `1.67 GiB` VRAM—and how big is the generational jump from `Granite-Docling-258M` (v1)?**

Companion benchmark to [`../ocr_benchmark_lab`](../ocr_benchmark_lab), [`../lighton_ocr_lab`](../lighton_ocr_lab), and [`../glm_ocr_lab`](../glm_ocr_lab) evaluating **`ibm-granite/granite-docling-v2-500m`** (`1.15 GB`, Apache-2.0) and **`ibm-granite/granite-docling-258M`** (`0.52 GB`, Apache-2.0) with lossless `docling-core` DocLang/DocTags → Markdown conversion on the exact same 30-PDF parity suite and 24-PDF hard failure-mode suite.

---

## Measured Results — RTX 3060 Laptop 6 GB (246 / 246 Runs)

Full auto-generated summary: [`results/summary.md`](./results/summary.md) · Complete 4-lab RTX 3060 leaderboard & analysis: [`results/RESULTS.md`](./results/RESULTS.md).

### 1. Hard Suite — 24 Challenging Scanned PDFs Across 4 Failure Modes

| Failure Mode | Model | OK | ParseOK | Med Sec | Pages/Min | Clean CER | Clean Recall | Tok/s | Peak VRAM (MiB) | Peak RSS (MB) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`two_column`** *(reading order)* | **`granite-v2-500m`** | 18/18 | 18/18 | **`3.973`** | **`15.1`** | **`0.0000`** | **`1.0000`** | `42.5` | `1,672` | `2,126` |
| **`two_column`** | `granite-258m` (v1) | 6/6 | 6/6 | `8.350` | `7.2` | **`0.0000`** | **`1.0000`** | `28.6` | **`1,234`** | `2,017` |
| **`dense_table`** *(6-col borderless)* | **`granite-v2-500m`** | 18/18 | 18/18 | **`5.280`** | **`11.4`** | **`0.0000`** | **`1.0000`** | `44.3` | `1,672` | `2,126` |
| **`dense_table`** | `granite-258m` (v1) | 6/6 | 6/6 | `9.685` | `6.2` | **`0.0000`** | **`1.0000`** | `28.3` | **`1,234`** | `2,017` |
| **`noisy_receipt`** *(110 DPI skewed/noisy)* | **`granite-v2-500m`** | 18/18 | 18/18 | **`4.560`** | **`13.2`** | **`0.0000`** | **`1.0000`** | `46.2` | `1,672` | `2,126` |
| **`noisy_receipt`** | `granite-258m` (v1) | 6/6 | 6/6 | `11.651` | `5.1` | `0.1200` | **`1.0000`** | `33.8` | **`1,234`** | `2,017` |
| **`mixed_fineprint`** *(math/code/7.5pt)* | **`granite-v2-500m`** | 18/18 | 18/18 | **`5.703`** | **`10.5`** | **`0.0072`** | **`0.8889`** | `44.6` | `1,672` | `2,126` |
| **`mixed_fineprint`** | `granite-258m` (v1) | 6/6 | 6/6 | `9.103` | `6.6` | `0.3936` | `0.5556` | `28.6` | **`1,234`** | `2,017` |

### 2. Parity Suite — 30 Synthetic Invoices (`digital`, `scan`, `degraded`)

| Mode | Model | Variant | OK | ParseOK | Med Sec | Pages/Min | Clean CER | Clean Recall | Tok/s | Peak VRAM (MiB) |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **warm** | **`granite-v2-500m`** | `digital` / `scan` | 60/60 | 60/60 | **`1.87–1.88`** | **`31.9–32.0`** | **`0.0000`** | **`1.0000`** | `35.3–35.6` | `1,668` |
| **warm** | **`granite-v2-500m`** | `degraded` | 30/30 | 30/30 | **`2.065`** | **`29.1`** | `0.1217`* | **`1.0000`** | `36.3` | `1,668` |
| **cold** | **`granite-v2-500m`** | `digital` / `scan` / `degraded` | 30/30 | 30/30 | `11.10–11.23` | `5.3–5.4` | `0.0000` / `0.1217`* | **`1.0000`** | `28.0–29.8` | `1,668` |
| **warm** | `granite-258m` (v1) | `digital` | 10/10 | 10/10 | `3.791` | `15.8` | **`0.0000`** | **`1.0000`** | `28.5` | **`1,230`** |
| **warm** | `granite-258m` (v1) | `scan` | 10/10 | 10/10 | `2.981` | `20.1` | `0.2348` | `0.8333` | `27.6` | **`1,230`** |
| **warm** | `granite-258m` (v1) | `degraded` | 10/10 | 10/10 | `9.584` | `6.3` | `0.5000`† | `0.3333`† | `28.5` | **`1,230`** |

\* *On `degraded` invoices, `granite-v2-500m` recognized every field accurately (`1.0000` recall) but emitted `Total <amount>` both as the final table row and below the table.*  
† *`granite-258m` (v1) hit a repetition loop (`Total / Total / 143.00 / 143.00...`) up to the 1,024-token ceiling on `3/10` degraded invoices; `granite-v2-500m` had `0/192` loops.*

---

## Key Findings (RTX 3060 6 GB)

1. **Overall RTX 3060 6 GB GPU Winner Across All 4 OCR Labs:**
   - **`granite-v2-500m`** runs in just **`1,668–1,672 MiB` device VRAM** (`1.34 GiB` PyTorch), hits **`29–32 pages/min`** on warm parity invoices (**~2× faster** than warm `PaddleOCR-VL` and `GLM-OCR`, **3.5× faster** than `LightOnOCR-3-1B`), and leads every GPU VLM in latency on `two_column` (`3.97 s`), `dense_table` (`5.28 s`), and `mixed_fineprint` (`5.70 s`, `0.0072` CER).
2. **Generational Leap (`258M` v1 → `V2-500M`):**
   - Twice as fast despite having 2× the parameters, **54× lower CER** on `mixed_fineprint` (`0.3936` → `0.0072`), **0/192 repetition loops** (vs 30% on degraded scans for `258M`), and **100% valid DocLang XML** (`192/192`).
3. **Why DocLang + OTSL Beats Raw HTML Generation:**
   - Every XML tag, 512×512 bbox coordinate, and OTSL table cell (`<ched/>`, `<fcel/>`, `<nl/>`) is a single token—encoding our 6-column `dense_table` in just **234 tokens** (vs `580` HTML tokens for `LightOnOCR-3-1B`), then exporting cleanly to pipe-table Markdown via `DocLangDocDeserializer`.

---

## Quick Start & Reproduction

Requires the sibling datasets in [`../ocr_benchmark_lab/dataset`](../ocr_benchmark_lab/dataset) and [`../lighton_ocr_lab/hard_dataset`](../lighton_ocr_lab/hard_dataset):

```bash
cd granite_docling_lab
uv venv --python 3.11 --seed .venv
uv pip install --python .venv/bin/python -r requirements.txt

# Granite-Docling V2-500M (Parity warm + cold, Hard warm)
.venv/bin/python bench.py --suite parity --mode warm --backend granite-v2-500m --repeats 3
.venv/bin/python bench.py --suite parity --mode cold --backend granite-v2-500m --repeats 1
.venv/bin/python bench.py --suite hard   --mode warm --backend granite-v2-500m --repeats 3

# Granite-Docling 258M v1 baseline (capped at 1,024 tokens due to degraded-scan repetition loops)
.venv/bin/python bench.py --suite parity --mode warm --backend granite-258m --repeats 1 --max-new-tokens 1024
.venv/bin/python bench.py --suite hard   --mode warm --backend granite-258m --repeats 1 --max-new-tokens 1024

# Summarize
.venv/bin/python summarize.py | tee results/summary.md
```

---

## Folder Structure

```text
granite_docling_lab/
├── README.md          # This guide & 246-run RTX 3060 benchmark analysis
├── granite_worker.py  # Granite-Docling V2-500M (DocLang + router) & 258M (DocTags) worker
├── bench.py           # Unified warm/cold benchmark harness reusing parity & hard manifests
├── summarize.py       # Aggregates metrics.jsonl with ParseOK & FineRoute telemetry
├── requirements.txt   # Python dependencies (torch, transformers>=5.23.0, docling-core)
├── .gitignore         # Excludes .venv/, smoke_results/, model binaries
└── results/           # summary.md, RESULTS.md, gpu/cpu/packages logs & 246 run outputs (.md + .xml)
```
