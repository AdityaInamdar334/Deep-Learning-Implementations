# LiquidAI LFM2.5-VL-3B (4-Bit NF4) Benchmark Lab — RTX 3060 6 GB

[![Python 3.11](https://img.shields.io/badge/Python-3.11-3776AB?style=flat-square&logo=python&logoColor=white)](./bench.py)
[![License: LFM Open](https://img.shields.io/badge/Model%20License-LFM%20Open-2563eb?style=flat-square)](https://huggingface.co/LiquidAI/LFM2.5-VL-3B)
[![Measured](https://img.shields.io/badge/Measured-RTX%203060%206GB%20%7C%20Ryzen%207%205800H-111827?style=flat-square)](./results/summary.md)
[![Completed Runs](https://img.shields.io/badge/Completed%20Runs-192%2F192%20(100%25)-2ea44f?style=flat-square)](./results/summary.md)

**Can Liquid AI's hybrid non-Transformer `LFM2.5-VL-3B` (gated short-convolution + selective attention, 4-bit NF4, `3.02 GiB` VRAM) outpace 4-bit Transformer VLMs on an RTX 3060 6 GB without hitting Qwen3.5's `3 tok/s` decode cliff?**

Wave-4 non-Transformer architecture benchmark evaluating **`LiquidAI/LFM2.5-VL-3B`** (`6.26 GB` BF16 → `3.02 GiB` device VRAM via `bitsandbytes` 4-bit NF4 with BF16 `SigLIP2` vision tower) on the exact same 30-PDF parity suite and 24-PDF hard failure-mode suite.

---

## Measured Results — RTX 3060 Laptop 6 GB (192 / 192 Runs)

Full auto-generated summary: [`results/summary.md`](./results/summary.md) · Root-cause analysis of the `bitsandbytes` + `SigLIP2` `uint8` blinding bug & qualitative audit: [`results/RESULTS.md`](./results/RESULTS.md).

### 1. Hard Suite — 24 Challenging Scanned PDFs Across 4 Failure Modes

| Failure Mode | OK | Med Sec | Pages/Min | Clean CER | Clean Recall | Raw CER | Tok/s | Peak VRAM (MiB) | Peak RSS (MB) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`two_column`** *(reading order)* | 18/18 | **`5.035`** | **`11.9`** | **`0.0000`** | **`1.0000`** | **`0.0000`** | `29.8` | `3,022` | `6,412` |
| **`dense_table`** *(6-col borderless)* | 18/18 | **`7.948`** | **`7.5`** | `0.0779`* | **`1.0000`** | `0.0779`* | `32.3` | `3,022` | `6,412` |
| **`noisy_receipt`** *(110 DPI skewed/noisy)* | 18/18 | **`5.095`** | **`11.8`** | **`0.0000`** | **`1.0000`** | **`0.0000`** | `30.0` | `3,022` | `6,412` |
| **`mixed_fineprint`** *(math/code/7.5pt)* | 18/18 | **`6.761`** | **`8.9`** | **`0.0043`** | `0.7778` | **`0.0043`** | `31.4` | `3,022` | `6,412` |

### 2. Parity Suite — 30 Synthetic Invoices (`digital`, `scan`, `degraded`)

| Mode | Variant | OK | Med Sec | Pages/Min | Clean CER | Clean Recall | Raw CER† | Tok/s | Peak VRAM (MiB) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **warm** | `digital` / `scan` / `degraded` | 90/90 | **`2.53–3.69`** | **`16.3–23.7`** | **`0.0000`** | **`1.0000`** | `0.07–0.83` | `22.5–26.9` | `3,022` |
| **cold** | `digital` / `scan` / `degraded` | 30/30 | `19.62–20.81` | `2.9–3.1` | **`0.0000`** | **`1.0000`** | `0.07–0.83` | `17.6–22.5` | `3,022` |

\* *Zero text errors on `dense_table`; the `0.0779` CER comes strictly from `:---` left-aligned Markdown table separators.*  
† *Spontaneously emitted Docling OTSL tags (`<fcel>...<nl>`) on clean/scanned parity invoices and GFM Markdown tables on degraded invoices.*

---

## Key Findings (RTX 3060 6 GB)

1. **Critical Bug Fix — Skip `SigLIP2` `patch_embedding` When Using `bitsandbytes` 4-Bit:**
   - Because `Siglip2VisionEmbeddings.patch_embedding` is an `nn.Linear` (not `nn.Conv2d`), default 4-bit `bitsandbytes` quantizes its weight to `torch.uint8`, causing `modeling_siglip2.py:187` to silently cast normalized `[-1, +1]` pixels to `uint8` and blind the model (`0%` recall). Passing `llm_int8_skip_modules=["vision_tower", "model.vision_tower", "patch_embedding", "multi_modal_projector", "model.multi_modal_projector", "lm_head"]` keeps VRAM at `3,022 MiB` and restores exact transcription.
2. **Fastest 4-Bit 3B Decoder Tested (`29.8–32.3 tok/s`, 10× Faster Than Qwen3.5 DeltaNet):**
   - Outpaces 4-bit Transformer 3B models (`Qwen2.5-VL-3B`, `Nanonets-OCR2-3B`, `DeepSeek-OCR-2`) by **~1.5× in decode throughput** and even beats native BF16 `Qwen3-VL-2B-Instruct` on all 4 hard categories while using **`1.68 GiB` less VRAM**.
3. **Only Remaining Error (`REF-550x` → `BEE-550x` on 7.5pt Fine Print):**
   - Achieves `0.0000` true text CER on `parity`, `two_column`, `dense_table`, and `noisy_receipt`; on 7.5pt `mixed_fineprint`, misreads `REF-550x` as `BEE-550x` (`6/6`) and `lr` as `Ir` (`4/6`).

---

## Quick Start & Reproduction

Requires the sibling datasets in [`../ocr_benchmark_lab/dataset`](../ocr_benchmark_lab/dataset) and [`../lighton_ocr_lab/hard_dataset`](../lighton_ocr_lab/hard_dataset):

```bash
cd lfm25_vl_ocr_lab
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
lfm25_vl_ocr_lab/
├── README.md          # This guide & 192-run RTX 3060 benchmark overview
├── lfm25_worker.py    # LFM2.5-VL-3B 4-bit NF4 worker + SigLIP2 BF16 skip fix + zig-cc fallback
├── bench.py           # Unified warm/cold benchmark harness reusing parity & hard manifests
├── summarize.py       # Aggregates metrics.jsonl with token throughput & VRAM telemetry
├── requirements.txt   # Python dependencies (torch, transformers>=5.0.0, bitsandbytes, ziglang)
└── results/
    ├── RESULTS.md     # SigLIP2 uint8 blinding bug root cause & qualitative audit
    ├── summary.md     # Auto-generated 192-run summary table
    ├── gpu.txt        # Captured nvidia-smi snapshot
    ├── cpu.txt        # Captured lscpu snapshot
    └── packages.txt   # Exact pip list of the measured .venv
```
