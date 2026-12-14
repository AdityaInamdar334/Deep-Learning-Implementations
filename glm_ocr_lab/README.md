# GLM-OCR (0.9B) Benchmark Lab — RTX 3060 6 GB

[![Python 3.11](https://img.shields.io/badge/Python-3.11-3776AB?style=flat-square&logo=python&logoColor=white)](./bench.py)
[![License: MIT Model](https://img.shields.io/badge/Model%20License-MIT-10b981?style=flat-square)](https://huggingface.co/zai-org/GLM-OCR)
[![Measured](https://img.shields.io/badge/Measured-RTX%203060%206GB%20%7C%20Ryzen%207%205800H-111827?style=flat-square)](./results/summary.md)
[![Completed Runs](https://img.shields.io/badge/Completed%20Runs-240%2F240%20(100%25)-2ea44f?style=flat-square)](./results/summary.md)

**How fast and accurate is Z.ai's MIT-licensed `GLM-OCR` (0.9B) natively on a 6 GB RTX 3060 Laptop GPU—across raw text recognition, HTML table extraction, and strict zero-shot JSON invoice parsing—compared against `LightOnOCR-3-1B`, `PaddleOCR-VL v1.8`, and CPU `ocria-nano`?**

Companion benchmark to [`../ocr_benchmark_lab`](../ocr_benchmark_lab) and [`../lighton_ocr_lab`](../lighton_ocr_lab) evaluating **`zai-org/GLM-OCR`** (`0.4B` CogViT + `0.5B` GLM decoder, `2.65 GB` safetensors, `transformers 5.27.1` native BF16) on the exact same 30-PDF invoice parity suite and 24-PDF hard failure-mode suite.

---

## Measured Results — RTX 3060 Laptop 6 GB (240 / 240 Runs)

Full auto-generated table: [`results/summary.md`](./results/summary.md) · Deep-dive report: [`results/RESULTS.md`](./results/RESULTS.md).

### 1. Parity Suite — 30 Synthetic Invoices (`digital`, `scan`, `degraded`)

| Mode | Prompt / Backend | Variant | OK | Med Sec | Pages/Min | Clean CER | Clean Recall | Tok/s | Peak VRAM (MiB) | Peak RSS (MB) |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **warm** | `glm-ocr-text` (`Text Recognition:`) | `digital` / `scan` / `degraded` | 90/90 | **`3.57–3.60`** | **`16.7–16.8`** | **`0.0000`** | **`1.0000`** | `16.9–17.0` | `3,490` | `2,553` |
| **cold** | `glm-ocr-text` (`Text Recognition:`) | `digital` / `scan` / `degraded` | 30/30 | **`11.06–11.07`** | **`5.4`** | **`0.0000`** | **`1.0000`** | `14.8–15.1` | `3,490` | `2,361–2,672` |
| **warm** | `glm-ocr-json-invoice` *(strict JSON)* | `digital` / `scan` / `degraded` | 30/30 | **`4.24–4.26`** | **`14.1–14.2`** | **30/30 valid** | **30/30 exact** | `25.8–25.9` | `3,490` | `2,695` |

### 2. Hard Suite — 24 Challenging Scanned PDFs Across 4 Failure Modes

| Failure Mode | Backend (`prompt`) | OK | Med Sec | Pages/Min | Clean CER | Clean Recall | Tok/s | Peak VRAM (MiB) | Peak RSS (MB) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`two_column`** *(reading order)* | `glm-ocr-text` | 18/18 | **`4.796`** | **`12.5`** | `0.0789`* | `0.8571`* | `29.9` | `3,490` | `2,505` |
| **`dense_table`** *(6-col borderless)* | `glm-ocr-text` | 18/18 | **`6.186`** | **`9.7`** | **`0.0000`** | **`1.0000`** | `37.9` | `3,490` | `2,505` |
| **`dense_table`** *(HTML table only)* | `glm-ocr-table` | 18/18 | `8.616` | `7.0` | `0.2935`† | `0.8000`† | `48.5` | `3,490` | `2,285` |
| **`noisy_receipt`** *(110 DPI skewed/noisy)* | `glm-ocr-text` | 18/18 | **`3.988`** | **`15.0`** | **`0.0000`** | **`1.0000`** | `50.7` | `3,490` | `2,505` |
| **`mixed_fineprint`** *(math/code/7.5pt)* | `glm-ocr-text` | 18/18 | **`5.991`** | **`10.0`** | `0.1172`* | `0.7778`* | `37.6` | `3,490` | `2,505` |

\* *In standalone full-page `Text Recognition:` mode (without Z.ai's `PP-DocLayoutV3` layout cropper), `GLM-OCR` skipped the top bold page title banner (`OPS-2000`, `SPEC-5000`) while preserving both columns in exact reading order, indented ```` ```python ```` code blocks, and the entire 7.5pt legal notice (`Section 14.2(b)`, `$36,000`, `REF-5500`).*  
† *`Table Recognition:` intentionally emits only the HTML `<table>...</table>` (100% accurate cells) and omits the surrounding title and footnote.*

---

## Key Findings (RTX 3060 6 GB)

1. **Fastest cold GPU VLM and fastest warm receipt/table GPU VLM:**
   - Fits natively on 6 GB VRAM (**`2.82 GiB` PyTorch / `3.49 GiB` device**, `~2.5 GB` host RAM, **`2.6 s` load**) with zero OOM patches or custom C++/Triton compilers.
   - **Cold parity (`11.06 s`)** beats `LightOnOCR-3-1B` (`14.18 s`) and `PaddleOCR-VL v1.8` (`28.02 s`).
   - **Warm `noisy_receipt` (`3.99 s`, `15.0 ppm`, `0.0000` CER)** is **2.9× faster** than `LightOnOCR-3-1B` (`11.61 s`) and **2.4× faster** than `PaddleOCR-VL` (`9.58 s`).
   - **Warm `dense_table` (`6.19 s`, `9.7 ppm`, `0.0000` CER)** is **2.6× faster** than `LightOnOCR-3-1B` (`16.27 s`) and **1.8× faster** than `PaddleOCR-VL` (`11.09 s`).
2. **100% Zero-Shot Structured JSON Extraction (`30/30` exact):**
   - Given a JSON schema prompt, `GLM-OCR` extracted valid JSON matching every invoice reference, all 4 `(service, amount)` rows, and exact totals across **30/30** digital, scanned, and degraded 85 DPI PDFs in **`4.25 s/page`**.
3. **Standalone vs. Two-Stage Layout Tradeoff:**
   - Unlike `PaddleOCR-VL v1.8` (which dropped the 7.5pt legal notice on `mixed_fineprint`), standalone `GLM-OCR` preserved the legal footer and Python code indentation—but consistently skipped top bold document title banners (`OPS-2000`, `SPEC-5000`) when fed full uncropped pages without `PP-DocLayoutV3`.

---

## Quick Start & Reproduction

Requires the sibling datasets in [`../ocr_benchmark_lab/dataset`](../ocr_benchmark_lab/dataset) and [`../lighton_ocr_lab/hard_dataset`](../lighton_ocr_lab/hard_dataset):

```bash
cd glm_ocr_lab
uv venv --python 3.11 --seed .venv
uv pip install --python .venv/bin/python -r requirements.txt

# Parity suite (warm text, cold text, and strict JSON extraction)
.venv/bin/python bench.py --suite parity --mode warm --backend glm-ocr-text --repeats 3
.venv/bin/python bench.py --suite parity --mode cold --backend glm-ocr-text --repeats 1
.venv/bin/python bench.py --suite parity --mode warm --backend glm-ocr-json-invoice --repeats 1

# Hard suite (warm text across all 4 categories + HTML table mode on dense_table)
.venv/bin/python bench.py --suite hard --mode warm --backend glm-ocr-text --repeats 3
.venv/bin/python bench.py --suite hard --mode warm --backend glm-ocr-table --kind dense_table --repeats 3

# Summarize
.venv/bin/python summarize.py | tee results/summary.md
```

---

## Folder Structure

```text
glm_ocr_lab/
├── README.md          # This guide & 240-run RTX 3060 benchmark analysis
├── glm_worker.py      # GLM-OCR (0.9B) persistent/cold worker (text, table, JSON modes)
├── bench.py           # Unified warm/cold benchmark harness reusing parity & hard manifests
├── summarize.py       # Aggregates metrics.jsonl into markdown summary tables
├── requirements.txt   # Python dependencies (torch, transformers>=5.17.0, pypdfium2)
├── .gitignore         # Excludes .venv/, smoke_results/, model binaries
└── results/           # summary.md, RESULTS.md, gpu/cpu/packages logs & 240 run outputs
```
