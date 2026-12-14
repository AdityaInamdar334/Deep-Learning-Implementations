# LightOnOCR-3 vs. OCRia-nano vs. PaddleOCR-VL v1.8 on a 6 GB RTX 3060 Laptop

**Date:** 2026-12-14  
**Hardware:** NVIDIA GeForce RTX 3060 Laptop GPU (6144 MiB VRAM, 5806 MiB usable in CUDA, Driver `595.112.07`, CUDA `13.2`) + AMD Ryzen 7 5800H (16 logical CPUs).  
**Total Runs Completed:** **464 measured runs** across two suites (`parity`: 30 synthetic invoices from `../ocr_benchmark_lab`; `hard`: 24 challenging scanned documents across 4 real-world failure modes), covering both **cold CLI single-document latency** and **warm persistent-model throughput**.

---

## 1. Models & Software Stack

| Backend | Model ID / Package | Architecture | Weights | License | Runtime Stack |
|---|---|---|---|---|---|
| **`lighton-3-1b`** | `lightonai/LightOnOCR-3-1B` | Single-pass VLM (Mistral3/LightOnOCR-2 arch, SDPA) | 2.01 GB | Apache-2.0 | `torch 2.15.0+cu132`, `transformers 5.27.1` (BF16) |
| **`lighton-3-1b-grounding`** | `lightonai/LightOnOCR-3-1B` (`prompt="grounding"`) | Same + normalized `0–1000` bbox tags per block | 2.01 GB | Apache-2.0 | Same |
| **`lighton-3-0.8b`** | `lightonai/LightOnOCR-3-0.8B` | Single-pass VLM (Qwen3.5 Gated DeltaNet hybrid linear attn) | 1.71 GB | Apache-2.0 | Same + `flash-linear-attention 0.6.1` (`ziglang` Triton CC) |
| **`paddle`** | `PaddleOCR-VL v1.8` (`PP-DocLayoutV4` + `0.9B VLM`) | Two-stage layout detector + VLM | 1.93 GB | Apache-2.0 | `paddlepaddle-gpu 3.2.1` (cu126), `paddleocr 3.8.0` (CPU-staged load) |
| **`ocria`** | `liteparse 2.23.4` + `ocria-nano@1.5.0` | CPU ONNX det + rec + TableNet | 89.6 MB | OpenRAIL-M (non-OSI) | `onnxruntime 1.31.1` (CPU only, `CUDA_VISIBLE_DEVICES=""`) |

---

## 2. Parity Suite Results (Same 30 Synthetic Invoices as `ocr_benchmark_lab`)

Direct apples-to-apples comparison on the 30 1-page invoices (`10 templates × {digital, scan, degraded}`), showing **Cold CLI** vs. **Warm Persistent GPU** modes:

| Mode | Backend | Variant | Runs | Med Sec | Pages/Min | Clean CER | Clean Recall | Tok/s | Peak Device VRAM (MiB) | Peak RSS (MB) |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Cold CLI** | `native` (PyMuPDF)* | `digital` | 30/30 | 0.001 | 50,000 | 0.0000 | 1.0000 | N/A | N/A | N/A |
| **Cold CLI** | `native` (PyMuPDF)* | `scan` / `degraded` | 60/60 | 0.0004 | — | 1.0000 | 0.0000 | N/A | N/A | N/A |
| **Cold CLI** | `ocria` (CPU)* | `digital` | 30/30 | **1.108** | **54.2** | 0.0000 | 1.0000 | N/A | N/A | **342** |
| **Cold CLI** | `ocria` (CPU)* | `scan` | 30/30 | **1.193** | **50.3** | 0.0000 | 1.0000 | N/A | N/A | **346** |
| **Cold CLI** | `ocria` (CPU)* | `degraded` | 30/30 | **1.271** | **47.2** | 0.0000 | 1.0000 | N/A | N/A | **363** |
| **Cold CLI** | `lighton-3-1b` (GPU) | `digital` | 10/10 | 14.127 | 4.2 | 0.0000 | 1.0000 | 28.5 | **2720** | 2523 |
| **Cold CLI** | `lighton-3-1b` (GPU) | `scan` | 10/10 | 14.193 | 4.2 | 0.0000 | 1.0000 | 28.5 | **2720** | 2614 |
| **Cold CLI** | `lighton-3-1b` (GPU) | `degraded` | 10/10 | 14.182 | 4.2 | 0.0000 | 1.0000 | 28.4 | **2730** | 2520 |
| **Cold CLI** | `paddle` (GPU)* | `digital` / `scan` / `degraded` | 90/90 | 28.02–28.22 | 2.1 | 0.0000 | 1.0000 | N/A | 3824–3840 | 7767–7884 |
| **Warm GPU** | `paddle` (GPU) | `digital` | 30/30 | **3.345** | **17.9** | 0.0000 | 1.0000 | N/A | 4112 | 7891 |
| **Warm GPU** | `paddle` (GPU) | `scan` | 30/30 | **3.351** | **17.9** | 0.0000 | 1.0000 | N/A | 4112 | 7891 |
| **Warm GPU** | `paddle` (GPU) | `degraded` | 30/30 | **3.373** | **17.8** | 0.0000 | 1.0000 | N/A | 4112 | 7891 |
| **Warm GPU** | `lighton-3-1b` (GPU) | `digital` | 30/30 | 6.577 | 9.1 | 0.0000 | 1.0000 | 30.4 | 3064 | 2504 |
| **Warm GPU** | `lighton-3-1b` (GPU) | `scan` | 30/30 | 6.614 | 9.1 | 0.0000 | 1.0000 | 30.2 | 3064 | 2504 |
| **Warm GPU** | `lighton-3-1b` (GPU) | `degraded` | 30/30 | 6.627 | 9.1 | 0.0000 | 1.0000 | 30.2 | 3064 | 2504 |
| **Warm GPU** | `lighton-3-0.8b` (GPU) | `digital` | 2/2 | 71.834 | 0.8 | 0.0000 | 1.0000 | 3.2 | **2451** | **2213** |
| **Warm GPU** | `lighton-3-0.8b` (GPU) | `scan` | 2/2 | 71.731 | 0.8 | 0.0000 | 1.0000 | 3.2 | **2451** | **2213** |
| **Warm GPU** | `lighton-3-0.8b` (GPU) | `degraded` | 2/2 | 73.038 | 0.8 | 0.0000 | 1.0000 | 3.1 | **2526** | **2213** |

\* *Baseline cold CLI figures for `native`, `ocria`, and `paddle` from `../ocr_benchmark_lab/results/RESULTS.md` on the exact same 30 PDFs.*

### Takeaway on Cold vs. Warm
- **For one-off CLI invocations:** `ocria-nano` (CPU, **1.1–1.3s**) crushes every GPU VLM. Between GPU VLMs, **`LightOnOCR-3-1B` (14.1s, 2.7 GB VRAM) is 2× faster cold than `PaddleOCR-VL` (28.0s, 3.8 GB VRAM)** and runs out of the box on 6 GB VRAM without OOM patches.
- **For persistent warm services on simple tables:** `PaddleOCR-VL` jumps **8.4× faster** (**3.35s/page, 17.9 ppm**) and beats `LightOnOCR-3-1B` (**6.60s/page, 9.1 ppm**) because Paddle internally decodes terse OTSL table tokens (~65 tokens/page) before formatting HTML in Python, whereas `LightOnOCR-3-1B` autoregressively generates ~200 full HTML `<table>` tokens per page.

---

## 3. Hard Stress-Test Suite Results (24 Scanned PDFs Across 4 Failure Modes)

All 24 documents are rasterized scans (`hard_dataset/`), testing where real-world accuracy separates CPU ONNX, two-stage layout+VLM, and single-pass VLMs:

| Category | Backend | Mode | Runs | Med Sec | Pages/Min | Clean CER | Clean Recall | Tok/s | Peak VRAM (MiB) | Peak RSS (MB) |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`two_column`** (180 DPI) | `ocria` (CPU) | cold | 18/18 | **1.272** | **47.2** | 0.0015 | 0.8571 | N/A | N/A | 326 |
| **`two_column`** (180 DPI) | `lighton-3-1b` | warm | 18/18 | **5.510** | **10.9** | **0.0000** | **1.0000** | 28.3 | 2722 | 2613 |
| **`two_column`** (180 DPI) | `lighton-3-1b-grounding` | warm | 6/6 | 11.016 | 5.4 | 0.0044 | **1.0000** | 32.1 | 2720 | 2677 |
| **`two_column`** (180 DPI) | `paddle` | warm | 18/18 | 7.310 | 8.2 | **0.0000** | **1.0000** | N/A | 4004 | 7774 |
| **`two_column`** (180 DPI) | `lighton-3-0.8b` | warm | 2/2 | 48.745 | 1.2 | **0.0000** | **1.0000** | 3.2 | **2376** | 2435 |
| **`dense_table`** (6-col borderless) | `ocria` (CPU) | cold | 18/18 | **1.912** | **31.4** | **0.0000** | **1.0000** | N/A | N/A | 527 |
| **`dense_table`** (6-col borderless) | `paddle` | warm | 18/18 | **11.093** | **5.4** | **0.0000** | **1.0000** | N/A | 4004 | 7774 |
| **`dense_table`** (6-col borderless) | `lighton-3-1b` | warm | 18/18 | 16.273 | 3.7 | **0.0000** | **1.0000** | 35.7 | 2722 | 2613 |
| **`dense_table`** (6-col borderless) | `lighton-3-1b-grounding` | warm | 6/6 | 17.636 | 3.4 | 0.0831 | **1.0000** | 35.1 | 2720 | 2677 |
| **`dense_table`** (6-col borderless) | `lighton-3-0.8b` | warm | 2/2 | 211.833 | 0.3 | **0.0000** | **1.0000** | 3.0 | **2376** | 2435 |
| **`noisy_receipt`** (110 DPI skewed/shadowed) | `ocria` (CPU) | cold | 18/18 | **1.116** | **53.7** | 0.0167 | **0.5714** | N/A | N/A | 288 |
| **`noisy_receipt`** (110 DPI skewed/shadowed) | `paddle` | warm | 18/18 | **9.582** | **6.3** | **0.0000** | **1.0000** | N/A | 4004 | 7774 |
| **`noisy_receipt`** (110 DPI skewed/shadowed) | `lighton-3-1b` | warm | 18/18 | 11.612 | 5.2 | **0.0000** | **1.0000** | 35.2 | 2722 | 2613 |
| **`noisy_receipt`** (110 DPI skewed/shadowed) | `lighton-3-1b-grounding` | warm | 6/6 | 12.031 | 5.0 | 0.0233 | **1.0000** | 34.7 | 2720 | 2677 |
| **`noisy_receipt`** (110 DPI skewed/shadowed) | `lighton-3-0.8b` | warm | 2/2 | 76.366 | 0.8 | **0.0000** | **1.0000** | 3.6 | **2376** | 2435 |
| **`mixed_fineprint`** (math + code + 7.5pt legal) | `lighton-3-0.8b` | warm | 2/2 | 69.759 | 0.9 | **0.0058** | **1.0000** | 3.2 | **2376** | 2435 |
| **`mixed_fineprint`** (math + code + 7.5pt legal) | `lighton-3-1b-grounding` | warm | 6/6 | 10.000 | 6.0 | 0.0420 | **0.8889** | 32.7 | 2720 | 2677 |
| **`mixed_fineprint`** (math + code + 7.5pt legal) | `lighton-3-1b` | warm | 18/18 | **7.529** | **8.0** | 0.0601† | 0.7778† | 31.4 | 2722 | 2613 |
| **`mixed_fineprint`** (math + code + 7.5pt legal) | `ocria` (CPU) | cold | 18/18 | **1.273** | **47.1** | 0.0101 | 0.7778 | N/A | N/A | 335 |
| **`mixed_fineprint`** (math + code + 7.5pt legal) | `paddle` | warm | 18/18 | 9.547 | 6.3 | **0.3792** | **0.6667** | N/A | 4004 | 7774 |

† *`LightOnOCR-3-1B` made zero real OCR errors on `mixed_fineprint`: its clean CER (`0.0601`) and `0.7778` literal substring recall come purely from converting formulas into LaTeX (`$O(n \log n)$`, `$\epsilon = 1e-8$`, `$\sum_k$`) and Markdown-escaping `\$36,000`. All legal clause text, numbers, and code were preserved verbatim.*

---

## 4. Five Article-Worthy Engineering Discoveries

### 1. Two-Stage Layout Pipelines Can Silently Drop Legal Fine Print (`PaddleOCR-VL` Failure)
On **18/18 runs** of `mixed_fineprint`, `PaddleOCR-VL v1.8` completely **dropped the entire 7.5pt legal notice** (`Section 14.2(b)`, `$36,000` liquidated damages, `Agreement REF-5500`), resulting in **0.3792 CER** and **66.7% field recall**.  
- **Why:** `PP-DocLayoutV4` classified the small-print block below a horizontal rule as a `footer` / `footnote`, and Paddle's default `PaddleOCR-VL-1.8.yaml` filters those out via `markdown_ignore_labels`.  
- **Contrast:** Both `LightOnOCR-3-1B` and `LightOnOCR-3-0.8B` (single-pass end-to-end VLMs) transcribed every word of the legal clause intact, preserved Python indentation inside ```` ```python ```` fences, and in `grounding` mode explicitly labeled `![footer](88,309,636,353)` **without deleting the text** — letting downstream applications decide what to drop.

### 2. Why `LightOnOCR-3-0.8B` Was 9–15× Slower Than the Larger `LightOnOCR-3-1B` in Transformers
Despite being smaller (0.8B vs 1B) and achieving the **highest raw accuracy in the entire study (`1.0000` recall across all 7 categories, `0.0058` CER on `mixed_fineprint`, and only `2.05 GB` PyTorch / `2.38 GB` device VRAM)**, `LightOnOCR-3-0.8B` suffered a dramatic runtime surprise in plain Hugging Face `transformers`:
- `LightOnOCR-3-0.8B` uses the **Qwen3.5 Gated DeltaNet** hybrid linear-attention architecture, which relies on fused `flash-linear-attention` (`fla`) and `causal-conv1d` CUDA/Triton kernels.
- **Out of the box (no `fla` / no `causal-conv1d`):** `transformers` silently falls back to reference PyTorch loops → **83.5s/page (`1.9 tok/s`)** on `00_two_column.pdf`.
- **With `flash-linear-attention` installed** (required `ziglang` as a userspace C compiler for Triton since this host has no `gcc`): prefill dropped to **1.74s** (for 3,150 vision tokens), cutting total page time to **48.0s (`3.3 tok/s`)** — but autoregressive decode remained bottlenecked at ~293 ms/token due to the missing `causal-conv1d` CUDA kernel (`211.8s` on 642-token dense tables!).
- **By contrast, `LightOnOCR-3-1B`** uses standard Mistral3 SDPA attention: **zero custom kernels, zero C compiler needed**, **2.41 GB PyTorch VRAM (2.72 GB device)**, and **28–36 tok/s** out of the box (`5.5s` on `two_column`, `7.5s` on `mixed_fineprint`).  
- *Practical rule:* On a 6 GB consumer GPU using `transformers`, pick **`LightOnOCR-3-1B`** unless you are serving `LightOnOCR-3-0.8B` through **vLLM** with fused DeltaNet/conv1d kernels.

### 3. Where CPU-Only `ocria-nano` Shines — and Where It Breaks
`ocria-nano@1.5.0` ran in **1.1–1.9s on CPU** with **288–527 MB RAM** and **0 MB VRAM**, even nailing `dense_table` (`0.0000` clean CER, `1.0000` recall — **8.5× faster than warm `LightOnOCR-3-1B`** and **5.8× faster than warm `PaddleOCR-VL`**!).  
However, on harder scans it exposed classic lightweight-OCR errors:
- **`noisy_receipt` (110 DPI skewed/shadowed):** Dropped the `$` currency symbol on 5 of 7 monetary values (`SUBTOTAL 131.54`, `TOTAL DUE 142.39`) → **57.1% field recall** (vs **100%** for all GPU VLMs).
- **`two_column`:** Dropped `$` on `$149M` → `149M` (**85.7% field recall**).
- **`mixed_fineprint`:** Classic glyph confusions (`lr = 3e-4` → `Ir = 3e-4`, `eps=1e-8` → `eps=le-8`) and lost Python code indentation (**77.8% field recall**).

### 4. Grounding Mode Overhead Is Workload-Dependent (`+4%` to `+100%`)
Measured across all 24 hard PDFs on `LightOnOCR-3-1B`:

| Category | Transcription Tokens | Grounding Tokens | Token Delta | Transcription Sec | Grounding Sec | Latency Delta |
|---|---:|---:|---:|---:|---:|---:|
| `noisy_receipt` | 412 | 418 | **+1.5%** | 11.62s | 12.03s | **+3.6%** |
| `dense_table` | 580 | 620 | **+6.9%** | 16.28s | 17.64s | **+8.3%** |
| `mixed_fineprint` | 237 | 326 | **+37.6%** | 7.50s | 10.00s | **+33.3%** |
| `two_column` | 156 | 354 | **+126.9%** | 5.51s | 11.02s | **+99.9%** |

On single-block tables and receipts, bounding boxes cost almost nothing (`<9%`). On multi-paragraph prose (`two_column`), per-block `![text](x1,y1,x2,y2)` tags roughly double output tokens and latency — with zero extra VRAM (`2720 MiB`).

### 5. VRAM Footprint on a 6 GB Laptop GPU (RTX 3060)
- **`LightOnOCR-3-0.8B`**: **2.05 GB PyTorch / 2.38–2.53 GB device** (fits even on 4 GB GPUs!)
- **`LightOnOCR-3-1B`**: **2.41 GB PyTorch / 2.72–3.06 GB device** (fits effortlessly on 6 GB with >2.7 GB headroom)
- **`PaddleOCR-VL v1.8`**: **OOMs unpatched (>5.7 GB during load)**; **3.82–4.11 GB device** after CPU-staged loading workaround, plus **~7.8 GB host RAM** and `CUDA_LAUNCH_BLOCKING=1` needed to prevent intermittent CUDA hangs on Driver `595.112.07`.

---

## 5. Practical Recommendation Matrix

| Use Case on a 6 GB GPU / Laptop | Recommended Model | Why |
|---|---|---|
| **Born-digital PDFs** | `PyMuPDF` (`native`) | `1.2 ms/page`, exact text |
| **Clean scans & crisp tables, CPU-only or CLI** | `LiteParse / ocria-nano` | `1.1–1.9s/page`, `<530 MB` RAM, zero GPU needed (check OpenRAIL-M weights license) |
| **Best all-around local GPU OCR (Transformers, 6 GB VRAM)** | **`LightOnOCR-3-1B`** | Apache-2.0, `2.7 GB` VRAM, zero OOM/kernel headaches, 100% receipt/table/column recall, preserves fine print, supports optional grounding |
| **High-throughput warm table server (if you patch 6 GB load)** | **`PaddleOCR-VL v1.8`** | Fastest warm table throughput (`17.9 ppm` invoices, `5.4 ppm` dense 6-col tables), **but** disable `footer`/`footnote` dropping in `markdown_ignore_labels` for legal/financial docs |
| **Maximum literal fidelity on mixed code/math/fine print (with vLLM)** | **`LightOnOCR-3-0.8B`** | `2.4 GB` VRAM, `1.0000` recall on every category — deploy via **vLLM** rather than plain `transformers` to avoid the `causal_conv1d` decode bottleneck |

---

## 6. Artifact Index
- Raw summary table: `results/summary.md`
- Hardware & packages: `results/gpu.txt`, `results/cpu.txt`, `results/lighton_packages.txt`
- Per-run metrics & raw Markdown outputs: `results/{parity,hard}/{cold,warm}/<backend>/{metrics.jsonl,*.md}`
- Smoke test archive: `smoke_results/`
- Benchmark scripts: `generate_datasets.py`, `lighton_worker.py`, `paddle_warm_worker.py`, `bench.py`, `summarize.py`
