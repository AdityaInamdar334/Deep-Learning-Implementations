# MinerU2.5-Pro-2605-1.2B Benchmark Lab — RTX 3060 6 GB

[![Python 3.11](https://img.shields.io/badge/Python-3.11-3776AB?style=flat-square&logo=python&logoColor=white)](./bench.py)
[![License: Apache 2.0](https://img.shields.io/badge/Model%20License-Apache%202.0-2563eb?style=flat-square)](https://huggingface.co/opendatalab/MinerU2.5-Pro-2605-1.2B)
[![Measured](https://img.shields.io/badge/Measured-RTX%203060%206GB%20%7C%20Ryzen%207%205800H-111827?style=flat-square)](./results/summary.md)
[![Completed Runs](https://img.shields.io/badge/Completed%20Runs-192%2F192%20(100%25)-2ea44f?style=flat-square)](./results/summary.md)

**How does OpenDataLab's decoupled two-stage layout-then-crop parser (`MinerU2.5-Pro-2605-1.2B`) compare against single-pass end-to-end OCR VLMs on an RTX 3060 6 GB?**

Wave-2 companion benchmark evaluating **`opendatalab/MinerU2.5-Pro-2605-1.2B`** (`2.33 GB` safetensors, Apache-2.0, `Qwen2VLForConditionalGeneration` + `mineru-vl-utils` `two_step_extract()`) on the exact same 30-PDF parity suite and 24-PDF hard failure-mode suite as [`../ocr_benchmark_lab`](../ocr_benchmark_lab), [`../lighton_ocr_lab`](../lighton_ocr_lab), [`../glm_ocr_lab`](../glm_ocr_lab), [`../granite_docling_lab`](../granite_docling_lab), [`../deepseek_ocr_lab`](../deepseek_ocr_lab), and [`../nemotron_parse_lab`](../nemotron_parse_lab).

---

## Measured Results — RTX 3060 Laptop 6 GB (192 / 192 Runs)

Full auto-generated summary: [`results/summary.md`](./results/summary.md) · Detailed qualitative audit & two-stage scaling analysis: [`results/RESULTS.md`](./results/RESULTS.md).

### 1. Hard Suite — 24 Challenging Scanned PDFs Across 4 Failure Modes

| Failure Mode | OK | Med Blocks | Med Sec | Pages/Min | Clean CER | Clean Recall | Raw CER* | Peak VRAM (MiB) | Peak RSS (MB) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`two_column`** *(reading order)* | 18/18 | `5.0` | `6.260` | `9.6` | `0.0044`† | **`1.0000`** | `0.0044` | `2,992` | `3,093` |
| **`dense_table`** *(6-col borderless)* | 18/18 | `3.0` | `7.629` | `7.9` | **`0.0000`** | **`1.0000`** | `1.1844` | `2,992` | `3,093` |
| **`noisy_receipt`** *(110 DPI skewed/noisy)* | 18/18 | `13.0` | `10.272` | `5.8` | `0.0233`† | **`1.0000`** | `0.0233` | `2,992` | `3,093` |
| **`mixed_fineprint`** *(math/code/7.5pt)* | 18/18 | `7.0` | `8.061` | `7.4` | **`0.0029`** | `0.8889` | `0.0029` | `2,992` | `3,093` |

### 2. Parity Suite — 30 Synthetic Invoices (`digital`, `scan`, `degraded`)

| Mode | Variant | OK | Med Blocks | Med Sec | Pages/Min | Clean CER | Clean Recall | Raw CER* | Peak VRAM (MiB) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **warm** | `digital` | 30/30 | `3.0` | `3.894` | `15.4` | **`0.0000`** | **`1.0000`** | `1.3043` | `2,988` |
| **warm** | `scan` | 30/30 | `3.0` | `3.891` | `15.4` | **`0.0000`** | **`1.0000`** | `1.3043` | `2,988` |
| **warm** | `degraded` | 30/30 | `3.0` | `3.877` | `15.5` | **`0.0000`** | **`1.0000`** | `1.3043` | `2,988` |
| **cold** | `digital` / `scan` / `degraded` | 30/30 | `3.0` | `12.22–12.34` | `4.9` | **`0.0000`** | **`1.0000`** | `1.3043` | `2,988` |

\* *`Raw CER` is inflated on tabular documents because `table` blocks emit HTML `<table><tr><td>...</table>` tags; `Clean CER` strips markup before scoring.*  
† *Every character and digit on `two_column` and `noisy_receipt` was read accurately; the `0.0044`/`0.0233` CER comes solely from MinerU escaping dollar signs as `\$` for KaTeX/Markdown safety.*

---

## Key Findings (RTX 3060 6 GB)

1. **Ultra-Clean Complex Layout & Code Parsing (`0.0029` CER on `mixed_fineprint`, `0.0000` on `dense_table`):**
   - Fits comfortably in `2,988–2,992 MiB` device VRAM (`2.40 GiB` PyTorch), hits `0.0000` clean CER across all 120 parity invoice runs and all 18 `dense_table` runs, preserves 4-space Python indentation inside detected `code` blocks, and captures `||W||_2^2` plus the full 7.5pt legal notice. Its only OCR error across all 24 hard PDFs was sans-serif `lr` → `Ir` in body text on `mixed_fineprint`.
2. **Textbook Two-Stage Latency Scaling (`Med Blocks` Drives Page Time):**
   - Because `two_step_extract()` crops and re-invokes the VLM per detected block, latency scales sharply with block count: 3-block invoices run in `3.88 s` and 3-block dense tables in `7.63 s`, whereas `noisy_receipt` splits into **13 single-line blocks** and slows to **`10.27 s`** (`4.9×` slower than single-pass `Nemotron-3.5-Parse` at `2.08 s`).
3. **Rich Semantic Metadata Out of the Box:**
   - Every extracted block carries bounding boxes and semantic classes (`header`, `title`, `text`, `list`, `code`, `table_caption`, `table`, `table_footnote`), making MinerU ideal for downstream RAG chunking pipelines that want explicit document structure.

---

## Quick Start & Reproduction

Requires the sibling datasets in [`../ocr_benchmark_lab/dataset`](../ocr_benchmark_lab/dataset) and [`../lighton_ocr_lab/hard_dataset`](../lighton_ocr_lab/hard_dataset):

```bash
cd mineru_ocr_lab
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
mineru_ocr_lab/
├── README.md          # This guide & 192-run RTX 3060 benchmark overview
├── mineru_worker.py   # MinerU2.5-Pro BF16 worker wrapping MinerUClient.two_step_extract()
├── bench.py           # Unified warm/cold benchmark harness reusing parity & hard manifests
├── summarize.py       # Aggregates metrics.jsonl with block-count & VRAM telemetry
├── requirements.txt   # Python dependencies (torch, transformers>=5.0.0, mineru-vl-utils)
└── results/
    ├── RESULTS.md     # Detailed qualitative audit & two-stage vs single-pass scaling analysis
    ├── summary.md     # Auto-generated 192-run summary table
    ├── gpu.txt        # Captured nvidia-smi snapshot
    ├── cpu.txt        # Captured lscpu snapshot
    └── packages.txt   # Exact pip list of the measured .venv
```
