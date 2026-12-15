# MinerU2.5-Pro-2605-1.2B Benchmark Results — RTX 3060 6 GB

**Hardware:** NVIDIA GeForce RTX 3060 Laptop GPU (`6,144 MiB` total VRAM, `5,806 MiB` usable in CUDA, Compute Capability 8.6, Driver `595.112.07`, CUDA `13.2`) · AMD Ryzen 7 5800H (16 logical CPUs) · Linux  
**Model:** `opendatalab/MinerU2.5-Pro-2605-1.2B` (`1.2B` parameters, `2.33 GB` safetensors, Apache-2.0, `Qwen2VLForConditionalGeneration` + `mineru-vl-utils==2.1.0` two-step layout-then-crop extraction, BF16)  
**Runtime Stack:** Python `3.11.18`, `torch==2.15.0+cu132`, `transformers==5.27.1`, `mineru-vl-utils==2.1.0`  
**Total Completed Runs:** **192 / 192 (100% OK)**

---

## 1. Architectural Overview: Two-Step Layout-Then-Crop vs. Single-Pass Parsing

Unlike single-pass VLMs (`Nemotron-3.5-Parse`, `Granite-Docling-V2`, `GLM-OCR`, `LightOnOCR-3`), `MinerU2.5-Pro` runs a **decoupled two-stage pipeline** (`MinerUClient.two_step_extract(pil_img)`) using the same 1.2B Qwen2-VL backbone:

1. **Stage 1 (Global Layout Pass):** Downscales the page to predict semantic bounding boxes and block classes (`header`, `title`, `text`, `list`, `code`, `table_caption`, `table`, `table_footnote`, `equation`).
2. **Stage 2 (Per-Block Crop Recognition):** Crops each detected block at native resolution and runs targeted recognition per block (emitting HTML `<table>` for tables, indentation-preserving text for `code`, and math-safe Markdown for prose).

This benchmark exposes both the **strength** (exceptional `0.0029` clean CER on `mixed_fineprint`, `0.0000` CER on `dense_table` and all 120 parity runs, rich block-type metadata) and the **latency cost** (per-block overhead scales linearly with block count: 3 blocks on `parity` take `3.88 s`, while 13 single-line blocks on `noisy_receipt` take `10.27 s`).

---

## 2. Measured Results (192 / 192 Runs)

Auto-generated summary table: [`summary.md`](./summary.md).

### A. Hard Failure-Mode Suite (24 Scanned PDFs × 3 Repeats = 72 Warm Runs)

| Failure Mode | OK | Med Blocks | Med Sec | Pages/Min | Clean CER | Clean Recall | Raw CER* | Peak Torch VRAM (MiB) | Peak Device VRAM (MiB) | Peak RSS (MB) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`two_column`** *(reading order)* | 18/18 | `5.0` | `6.260` | `9.6` | `0.0044`† | **`1.0000`** | `0.0044` | `2,457.4` | `2,992` | `3,093` |
| **`dense_table`** *(6-col borderless)* | 18/18 | `3.0` | `7.629` | `7.9` | **`0.0000`** | **`1.0000`** | `1.1844` | `2,457.4` | `2,992` | `3,093` |
| **`noisy_receipt`** *(110 DPI skewed/noisy)* | 18/18 | `13.0` | `10.272` | `5.8` | `0.0233`† | **`1.0000`** | `0.0233` | `2,457.4` | `2,992` | `3,093` |
| **`mixed_fineprint`** *(math/code/7.5pt)* | 18/18 | `7.0` | `8.061` | `7.4` | **`0.0029`** | `0.8889` | `0.0029` | `2,457.4` | `2,992` | `3,093` |

### B. Parity Suite (30 Synthetic Invoices: 90 Warm + 30 Cold = 120 Runs)

| Mode | Variant | OK | Med Blocks | Med Sec | Pages/Min | Med Load (s) | Clean CER | Clean Recall | Raw CER* | Peak Device VRAM (MiB) | Peak RSS (MB) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **warm** | `digital` | 30/30 | `3.0` | `3.894` | `15.4` | `3.13` | **`0.0000`** | **`1.0000`** | `1.3043` | `2,988` | `2,987` |
| **warm** | `scan` | 30/30 | `3.0` | `3.891` | `15.4` | `3.13` | **`0.0000`** | **`1.0000`** | `1.3043` | `2,988` | `2,987` |
| **warm** | `degraded` | 30/30 | `3.0` | `3.877` | `15.5` | `3.13` | **`0.0000`** | **`1.0000`** | `1.3043` | `2,988` | `2,987` |
| **cold** | `digital` | 10/10 | `3.0` | `12.337` | `4.9` | `3.08` | **`0.0000`** | **`1.0000`** | `1.3043` | `2,988` | `2,566` |
| **cold** | `scan` | 10/10 | `3.0` | `12.285` | `4.9` | `3.08` | **`0.0000`** | **`1.0000`** | `1.3043` | `2,988` | `2,827` |
| **cold** | `degraded` | 10/10 | `3.0` | `12.222` | `4.9` | `3.08` | **`0.0000`** | **`1.0000`** | `1.3043` | `2,988` | `3,033` |

\* *`Raw CER` is inflated (`1.18–1.30`) on tabular documents because MinerU emits compact HTML `<table><tr><td>...</td></tr></table>` markup for `table` blocks; stripping markup (`Clean CER`) confirms `0.0000` error across all 120 parity runs and all 18 `dense_table` runs.*  
† *On `two_column` (`0.0044`) and `noisy_receipt` (`0.0233`), every visible character and number was recognized accurately; the non-zero CER comes solely from MinerU intentionally escaping currency dollar signs as `\$` (e.g., `\$194.4M`, `\$142.39`) to prevent accidental LaTeX math parsing in Markdown renderers.*

---

## 3. Qualitative Error Audit

Audited directly on generated outputs in `results/{parity,hard}/warm/mineru2.5-pro-1.2b/`:

1. **`parity` (`digital`, `scan`, `degraded` — 120/120 exact):** Every single run produced 3 clean blocks (`table_caption`, `table`, `table_footnote`/`text`) with **`0.0000` clean CER** and **`100%` recall**, completely immune to the 85 DPI degradation.
2. **`two_column` (`0.0044` CER, `100%` recall):** Detected 5 semantic blocks (`['header', 'title', 'text', 'title', 'text']`) in perfect reading order. Only difference vs. plain ground truth is `\$` escaping on the 3 dollar amounts (`\$194.4M`, `\$60.0M`, `\$149M`).
3. **`dense_table` (`0.0000` CER, `100%` recall):** Detected 3 blocks (`['table_caption', 'table', 'table_footnote']`) and reproduced every cell, parenthesized negative `(16.7)`, signed YoY percentage, total row, and `Audit Ref AUD-3100` with zero character errors.
4. **`noisy_receipt` (`0.0233` CER, `100%` recall):** Captured 100% of SKUs, quantities, prices, tax, total due, receipt ID, and auth code—with proper spacing (`DATE 2026-11-10`, `SUBTOTAL \$131.54`, `AUTH CODE 731000`). Its `0.0233` CER is purely the 7 `\$` escapes across the receipt. However, decomposing the receipt into **13 separate blocks** caused latency to jump to **`10.27 s`** (`5.8 pages/min`).
5. **`mixed_fineprint` (`0.0029` CER, `88.9%` recall):** Detected 7 semantic blocks (`['title', 'list', 'text', 'text', 'text', 'code', 'text']`), **nailed the norm formula `||W||_2^2`**, preserved 4-space Python indentation inside the `code` block, and retained the complete 7.5pt `LEGAL NOTICE` (`Section 14.2(b)`, `\$36,000`, `REF-5500`). Across all 6 PDFs, the **only OCR error** was mistaking sans-serif lowercase `l` for capital `I` in body text (`lr = 3e-4` → `Ir = 3e-4`), while recognizing monospace `lr=3e-4` correctly inside the code block.

---

## 4. Two-Stage vs. Single-Pass Scaling on RTX 3060 6 GB

| Failure Mode | `MinerU2.5-Pro-1.2B` (2-stage, `2.92 GiB`) | `Nemotron-3.5-Parse` (1-stage, `1.98 GiB`) | `Granite-Docling-V2-500M` (1-stage, `1.63 GiB`) |
| :--- | :--- | :--- | :--- |
| `parity` warm (`3` blocks) | `3.88–3.89 s` (`0.0000` CER) | `2.47–2.51 s` (`0.0000` CER) | **`1.87–2.07 s`** (`0.0000` / `0.1217`) |
| `two_column` (`5` blocks) | `6.26 s` (`0.0044` CER, `100%`) | **`3.03 s`** (`0.0000` CER, `100%`) | `3.97 s` (`0.0000` CER, `100%`) |
| `dense_table` (`3` blocks) | `7.63 s` (**`0.0000`** CER, `100%`) | **`3.95 s`** (`0.0052` CER, `100%`) | `5.28 s` (**`0.0000`** CER, `100%`) |
| `noisy_receipt` (`13` blocks) | `10.27 s` (`0.0233` CER, `100%`) | **`2.08 s`** (`0.0067` CER, `100%`) | `4.56 s` (**`0.0000`** CER, `100%`) |
| `mixed_fineprint` (`7` blocks) | `8.06 s` (**`0.0029`** CER, `88.9%`) | **`3.51 s`** (`0.0159` CER, `88.9%`) | `5.70 s` (`0.0072` CER, `88.9%`) |

**Takeaway:** Choose `MinerU2.5-Pro-1.2B` when you need **Apache-2.0 structured semantic block types (`code`, `table_caption`, `table_footnote`, `list`, bounding boxes)** and ultra-clean complex-page accuracy (`0.0000` on `dense_table`, `0.0029` on `mixed_fineprint`) inside `3.0 GiB` VRAM—especially on pages with a modest number of large blocks rather than dozens of short fragmented lines.
