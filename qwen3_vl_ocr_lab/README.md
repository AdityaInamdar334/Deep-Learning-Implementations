# Qwen3-VL-2B-Instruct OCR Benchmark Lab — RTX 3060 6 GB

[![Python 3.11](https://img.shields.io/badge/Python-3.11-3776AB?style=flat-square&logo=python&logoColor=white)](./bench.py)
[![License: Apache 2.0](https://img.shields.io/badge/Model%20License-Apache%202.0-2563eb?style=flat-square)](https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct)
[![Measured](https://img.shields.io/badge/Measured-RTX%203060%206GB%20%7C%20Ryzen%207%205800H-111827?style=flat-square)](./results/summary.md)
[![Completed Runs](https://img.shields.io/badge/Completed%20Runs-192%2F192%20(100%25)-2ea44f?style=flat-square)](./results/summary.md)

**Can a general-purpose `2B` vision-language model (`Qwen/Qwen3-VL-2B-Instruct`) running in native BF16 inside `6 GB` VRAM match or beat specialist OCR models with a 3-sentence prompt?**

Wave-2 control-baseline benchmark evaluating **`Qwen/Qwen3-VL-2B-Instruct`** (`4.27 GB` safetensors, Apache-2.0, unquantized BF16) on the exact same 30-PDF parity suite and 24-PDF hard failure-mode suite used across our specialist OCR labs ([`ocr_benchmark_lab`](../ocr_benchmark_lab), [`lighton_ocr_lab`](../lighton_ocr_lab), [`glm_ocr_lab`](../glm_ocr_lab), [`granite_docling_lab`](../granite_docling_lab), [`deepseek_ocr_lab`](../deepseek_ocr_lab), [`nemotron_parse_lab`](../nemotron_parse_lab), [`mineru_ocr_lab`](../mineru_ocr_lab), and [`nanonets_ocr_lab`](../nanonets_ocr_lab)).

---

## Measured Results — RTX 3060 Laptop 6 GB (192 / 192 Runs)

Full auto-generated summary: [`results/summary.md`](./results/summary.md) · Detailed qualitative audit & specialist-vs-generalist trade-offs: [`results/RESULTS.md`](./results/RESULTS.md).

### 1. Hard Suite — 24 Challenging Scanned PDFs Across 4 Failure Modes

| Failure Mode | OK | Med Sec | Pages/Min | Clean CER | Clean Recall | Raw CER | Tok/s | Peak VRAM (MiB) | Peak RSS (MB) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`two_column`** *(reading order)* | 18/18 | `5.355` | `11.2` | **`0.0000`** | **`1.0000`** | `0.0132` | `29.9` | `4,700` | `4,568` |
| **`dense_table`** *(6-col borderless)* | 18/18 | `9.059` | `6.6` | **`0.0000`** | **`1.0000`** | `0.0857` | `32.3` | `4,700` | `4,568` |
| **`noisy_receipt`** *(110 DPI skewed/noisy)* | 18/18 | `5.613` | `10.7` | **`0.0000`** | **`1.0000`** | `0.0300` | `33.1` | `4,700` | `4,568` |
| **`mixed_fineprint`** *(math/code/7.5pt)* | 18/18 | `6.843` | `8.8` | **`0.0014`** | `0.8889` | `0.0246` | `31.4` | `4,700` | `4,568` |

### 2. Parity Suite — 30 Synthetic Invoices (`digital`, `scan`, `degraded`)

| Mode | Variant | OK | Med Sec | Pages/Min | Clean CER | Clean Recall | Raw CER | Tok/s | Peak VRAM (MiB) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **warm** | `digital` | 30/30 | `3.096` | `19.4` | **`0.0000`** | **`1.0000`** | `0.1565` | `24.5` | `4,700` |
| **warm** | `scan` | 30/30 | `3.112` | `19.3` | **`0.0000`** | **`1.0000`** | `0.1565` | `24.4` | `4,700` |
| **warm** | `degraded` | 30/30 | `3.106` | `19.3` | **`0.0000`** | **`1.0000`** | `0.1565` | `24.4` | `4,700` |
| **cold** | `digital` / `scan` / `degraded` | 30/30 | `11.53–11.58` | `5.2` | **`0.0000`** | **`1.0000`** | `0.1565` | `20.7–20.9` | `4,700` |

---

## Key Findings (RTX 3060 6 GB)

1. **Fits Cleanly in Native BF16 Without Quantization (`4,700 MiB` Device VRAM):**
   - `Qwen3-VL-2B-Instruct` (`4.27 GB` weights) ran all 192 pages (`180 DPI`, `1600px` max edge) with zero OOMs and `~1.1 GiB` of remaining headroom on the `5.81 GiB` usable RTX 3060 GPU (`4,484.4 MiB` peak PyTorch allocation).
2. **Shockingly Strong OCR Accuracy vs. Specialist Models:**
   - Achieved **`0.0000` clean CER across 6 of 7 categories** (`digital`, `scan`, `degraded`, `two_column`, `dense_table`, `noisy_receipt`) and **`0.0014` clean CER on `mixed_fineprint`**—literally one single sans-serif `lr` → `Ir` glyph confusion across all 192 measured runs, while nailing `||W||_2^2`, fenced Python code indentation, and the 7.5pt legal notice.
3. **Clear Systems Trade-Off vs. Dedicated Parsers:**
   - Faster on warm parity invoices (`3.10 s/page`) than specialist `PaddleOCR-VL`, `GLM-OCR`, `MinerU2.5-Pro`, `DeepSeek-OCR-2`, and `LightOnOCR-3-1B`, while also retaining general VQA/JSON capabilities—but `Nemotron-3.5-Parse` (`2.0 GiB`) and `Granite-Docling-V2-500M` (`1.63 GiB`) remain **2.3–2.8× lighter in VRAM** and **1.5–2.7× faster on hard pages** with native layout bounding boxes.

---

## Quick Start & Reproduction

Requires the sibling datasets in [`../ocr_benchmark_lab/dataset`](../ocr_benchmark_lab/dataset) and [`../lighton_ocr_lab/hard_dataset`](../lighton_ocr_lab/hard_dataset):

```bash
cd qwen3_vl_ocr_lab
uv venv --python 3.11 --seed .venv
uv pip install --python .venv/bin/python -r requirements.txt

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
qwen3_vl_ocr_lab/
├── README.md            # This guide & 192-run RTX 3060 benchmark overview
├── qwen3_vl_worker.py   # Qwen3-VL-2B-Instruct native BF16 transcription worker
├── bench.py             # Unified warm/cold benchmark harness reusing parity & hard manifests
├── summarize.py         # Aggregates metrics.jsonl with token throughput & VRAM telemetry
├── requirements.txt     # Python dependencies (torch, transformers>=5.0.0, accelerate)
└── results/
    ├── RESULTS.md       # Detailed qualitative audit & generalist-vs-specialist analysis
    ├── summary.md       # Auto-generated 192-run summary table
    ├── gpu.txt          # Captured nvidia-smi snapshot
    ├── cpu.txt          # Captured lscpu snapshot
    └── packages.txt     # Exact pip list of the measured .venv
```
