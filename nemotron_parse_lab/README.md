# NVIDIA Nemotron-3.5-Parse (0.63B) Benchmark Lab — RTX 3060 6 GB

[![Python 3.11](https://img.shields.io/badge/Python-3.11-3776AB?style=flat-square&logo=python&logoColor=white)](./bench.py)
[![License: OpenMDW-1.1](https://img.shields.io/badge/Model%20License-OpenMDW--1.1-76b900?style=flat-square)](https://huggingface.co/nvidia/Nemotron-3.5-Parse)
[![Measured](https://img.shields.io/badge/Measured-RTX%203060%206GB%20%7C%20Ryzen%207%205800H-111827?style=flat-square)](./results/summary.md)
[![Completed Runs](https://img.shields.io/badge/Completed%20Runs-192%2F192%20(100%25)-2ea44f?style=flat-square)](./results/summary.md)

**Can NVIDIA's `0.63B` C-RADIOv4-SO400M + causal mBART encoder-decoder (`Nemotron-3.5-Parse`) beat `Granite-Docling-V2-500M` and 1B–3B VLMs on hard multi-column, table, receipt, and fineprint documents inside `2.0 GiB` VRAM?**

Wave-2 companion benchmark to [`../ocr_benchmark_lab`](../ocr_benchmark_lab), [`../lighton_ocr_lab`](../lighton_ocr_lab), [`../glm_ocr_lab`](../glm_ocr_lab), [`../granite_docling_lab`](../granite_docling_lab), and [`../deepseek_ocr_lab`](../deepseek_ocr_lab) evaluating **`nvidia/Nemotron-3.5-Parse`** (`2.73 GB` safetensors, BF16) with its official `nemotron_parse.postprocess_document()` pipeline on the exact same 30-PDF parity suite and 24-PDF hard failure-mode suite.

---

## Measured Results — RTX 3060 Laptop 6 GB (192 / 192 Runs)

Full auto-generated summary: [`results/summary.md`](./results/summary.md) · Detailed qualitative audit & cross-lab comparison: [`results/RESULTS.md`](./results/RESULTS.md).

### 1. Hard Suite — 24 Challenging Scanned PDFs Across 4 Failure Modes

| Failure Mode | OK | ParseOK | Med Sec | Pages/Min | Clean CER | Clean Recall | Raw CER* | Tok/s | Peak VRAM (MiB) | Peak RSS (MB) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`two_column`** *(reading order)* | 18/18 | 18/18 | **`3.025`** | **`19.8`** | **`0.0000`** | **`1.0000`** | `0.0000` | `67.2` | `2,032` | `4,432` |
| **`dense_table`** *(6-col borderless)* | 18/18 | 18/18 | **`3.950`** | **`15.2`** | **`0.0052`** | **`1.0000`** | `1.2987` | `91.3` | `2,032` | `4,432` |
| **`noisy_receipt`** *(110 DPI skewed/noisy)* | 18/18 | 18/18 | **`2.081`** | **`28.8`** | **`0.0067`** | **`1.0000`** | `0.0067` | `132.6` | `2,032` | `4,432` |
| **`mixed_fineprint`** *(math/code/7.5pt)* | 18/18 | 18/18 | **`3.508`** | **`17.1`** | **`0.0159`** | **`0.8889`** | `0.0159` | `81.1` | `2,032` | `4,432` |

### 2. Parity Suite — 30 Synthetic Invoices (`digital`, `scan`, `degraded`)

| Mode | Variant | OK | ParseOK | Med Sec | Pages/Min | Clean CER | Clean Recall | Raw CER* | Tok/s | Peak VRAM (MiB) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **warm** | `digital` | 30/30 | 30/30 | **`2.465`** | **`24.3`** | **`0.0000`** | **`1.0000`** | `1.3043` | `43.9` | `2,030` |
| **warm** | `scan` | 30/30 | 30/30 | **`2.485`** | **`24.1`** | **`0.0000`** | **`1.0000`** | `1.3043` | `43.0` | `2,030` |
| **warm** | `degraded` | 30/30 | 30/30 | **`2.513`** | **`23.9`** | **`0.0000`** | **`1.0000`** | `1.5391` | `44.7` | `2,030` |
| **cold** | `digital` / `scan` / `degraded` | 30/30 | 30/30 | `11.14–11.15` | `5.4` | **`0.0000`** | **`1.0000`** | `1.30–1.54` | `37.3–39.2` | `2,030` |

\* *`Raw CER` is inflated on tabular documents because `postprocess_document()` exports compact HTML `<table><tr><td>...</table>` markup; `Clean CER` strips markup before scoring.*

---

## Key Findings (RTX 3060 6 GB)

1. **New Hard-Suite Speed Champion (`2.08–3.95 s/page` inside `2.0 GiB` VRAM):**
   - Outpaces `Granite-Docling-V2-500M` across all four hard failure modes (**2.19× faster** on `noisy_receipt`, **38% faster** on `mixed_fineprint`, **25% faster** on `dense_table`, **24% faster** on `two_column`) with `192/192` valid structured parses and `0.0000` clean CER across all 120 parity invoice runs.
2. **Critical Dependency Trap — Pin `transformers<5.20`:**
   - Under `transformers>=5.20` (tested on `5.27.1`), `GenerationMixin` passes the KV cache via `cache=...` instead of `past_key_values=...`. Because the checkpoint's custom `prepare_inputs_for_generation` executes `del kwargs`, it silently drops the cache and **re-runs the 400M vision encoder on every decode token** (>50× slowdown). Pinning `transformers==5.19.0` (matching the checkpoint's `pyproject.toml`) restores full `67–133 tok/s` decoding.
3. **Only Remaining Hard-Suite Error (`||W||_2^2`):**
   - Captures 100% of fields on `two_column`, `dense_table`, and `noisy_receipt`, plus the full 7.5pt legal notice on `mixed_fineprint`. The only missed field across all 24 hard PDFs is the double-pipe norm `||W||_2^2`, rendered as `\[|W\]_2^2`.

---

## Quick Start & Reproduction

Requires the sibling datasets in [`../ocr_benchmark_lab/dataset`](../ocr_benchmark_lab/dataset) and [`../lighton_ocr_lab/hard_dataset`](../lighton_ocr_lab/hard_dataset):

```bash
cd nemotron_parse_lab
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
nemotron_parse_lab/
├── README.md            # This guide & 192-run RTX 3060 benchmark overview
├── nemotron_worker.py   # Nemotron-3.5-Parse BF16 worker + official postprocess_document()
├── bench.py             # Unified warm/cold benchmark harness reusing parity & hard manifests
├── summarize.py         # Aggregates metrics.jsonl with ParseOK & token throughput telemetry
├── requirements.txt     # Pinned dependencies (transformers>=5.14.1,<5.20, timm, beautifulsoup4)
└── results/
    ├── RESULTS.md       # Detailed qualitative error audit, KV-cache root cause & comparison
    ├── summary.md       # Auto-generated 192-run summary table
    ├── gpu.txt          # Captured nvidia-smi snapshot
    ├── cpu.txt          # Captured lscpu snapshot
    └── packages.txt     # Exact pip list of the measured .venv
```
