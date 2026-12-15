# ByteDance Dolphin-v2 (3.75B `Qwen2.5-VL` 4-Bit NF4) Benchmark Results — RTX 3060 6 GB

**Hardware:** NVIDIA GeForce RTX 3060 Laptop GPU (`6,144 MiB` total VRAM, `5,806 MiB` usable in CUDA, Compute Capability 8.6, Driver `595.112.07`, CUDA `13.2`) · AMD Ryzen 7 5800H (16 logical CPUs) · Linux  
**Model:** `ByteDance/Dolphin-v2` (`3.75B` parameters, `Qwen2_5_VLForConditionalGeneration` backbone quantized to 4-bit NF4 double-quantization via `bitsandbytes`, `bnb_4bit_compute_dtype=bfloat16`, two-stage heterogeneous anchor-then-parse pipeline with `max_batch_size=4`)  
**Runtime Stack:** Python `3.11.18`, `torch==2.15.0`, `transformers==5.27.1`, `bitsandbytes==0.51.0`, `accelerate==1.16.0`, `ziglang==0.17.1` (`zig-cc` wrapper for Triton on gcc-less Linux)  
**Total Completed Runs:** **192 / 192 (100% OK)**

---

## 1. Two Controlled Experiments in One Lab

Because `ByteDance/Dolphin-v2` swaps Dolphin v1's `0.39B` Swin+mBART backbone for a **`3.75B` `Qwen2.5-VL`** backbone while preserving the two-stage analyze-then-parse architecture, this lab resolves **two** independent engineering questions simultaneously on the RTX 3060 6 GB:

### Experiment A — Generational Architecture Leap (`Dolphin v1 0.39B` vs. `Dolphin-v2 3.75B NF4`)

| Category | [`Dolphin v1`](../dolphin_ocr_lab) *(0.39B Swin+mBART FP16)* | **`Dolphin-v2`** *(3.75B Qwen2.5-VL 4-bit NF4)* | Generational Delta |
| :--- | :--- | :--- | :--- |
| **Peak Device VRAM** | `1,594–3,106 MiB` | `3,202–3,254 MiB` | `+0.15 GiB` peak (`2.5 GiB` headroom left) |
| **`two_column`** *(18 runs)* | `2.98 s` / `0.0029` / `100%` | `11.42 s` / **`0.0000`** / **`100%`** (`0.0000` raw) | **Eliminated edge-crop char clipping** (`3.8×` slower) |
| **`dense_table`** *(18 runs)* | `2.80 s` / `0.0026` / `100%` | `20.07 s` / **`0.0000`** / **`100%`** | **Exact `0.0000` clean CER** (`7.2×` slower) |
| **`noisy_receipt`** *(18 runs)* | `0.92 s` / `0.5316`* / `50.0%`* | `14.18 s` / **`0.0233`** / **`100%`** | **Cured 50% receipt collapse completely** (`+50%` recall!) |
| **`mixed_fineprint`** *(18 runs)* | `2.64 s` / `0.0058` / `88.9%` | `12.77 s` / **`0.0000`** / **`100%`** (`0.0000` raw) | **Perfect `0.0000` raw+clean CER** (`+11.1%` recall) |
| **`parity` warm** *(90 runs)* | `1.23–1.43 s` / `0.06–0.42` CER (`67–92%` rec) | `8.79–8.88 s` / **`0.0000`** med (`0.026–0.052` mean, `93–97%` mean rec) | **Median `0.0000` CER**, but `5/30` borderless invoices still suffer Stage-1 table-crop truncation |

\* *Dolphin v1 collapsed to a 4-character stub (`0%` recall) on `3/6` noisy receipts; Dolphin-v2 recovered `100%` field recall on `6/6` receipts (`18/18` runs).*

### Experiment B — The 3-Way `Qwen2.5-VL-3B` 4-Bit Showdown (Same Backbone, Same GPU, Same 4-Bit NF4)

All three models share the exact same **`Qwen2_5_VLForConditionalGeneration` (`3.75B`)** architecture and consume an identical **`3,202–3,256 MiB` peak device VRAM** (`2,749.3 MiB` PyTorch peak) under 4-bit NF4 quantization:

| Category | Base [`Qwen2.5-VL-3B`](../qwen25_vl_ocr_lab) *(1-stage generalist)* | [`Nanonets-OCR2-3B`](../nanonets_ocr_lab) *(1-stage OCR SFT)* | **`Dolphin-v2`** *(2-stage anchor+parse SFT)* |
| :--- | :--- | :--- | :--- |
| **`parity` warm** *(90 runs)* | **`4.77–4.88 s`** / **`0.0000`** / **`100%`** (`0/90` err) | `8.86–9.56 s` / **`0.0000`** / **`100%`** (`0/90` err) | `8.79–8.88 s` / `0.0000` med (`0.026–0.052` mean, `15/90` cropped) |
| **`parity` cold** *(30 runs)* | **`17.25–17.35 s`** / **`0.0000`** / **`100%`** | `22.58–22.93 s` / **`0.0000`** / **`100%`** | `21.53–21.57 s` / `0.0000` med (`5/30` cropped) |
| **`two_column`** *(18 runs)* | **`7.55 s`** / **`0.0000`** / **`100%`** | `8.44 s` / **`0.0000`** / **`100%`** | `11.42 s` / **`0.0000`** / **`100%`** (+ 5 bbox anchors) |
| **`dense_table`** *(18 runs)* | **`12.26 s`** / **`0.0000`** / **`100%`** | `23.75 s` / **`0.0000`** / **`100%`** | `20.07 s` / **`0.0000`** / **`100%`** (+ 3 bbox anchors) |
| **`noisy_receipt`** *(18 runs)* | **`8.60 s`** / **`0.0000`** / **`100%`** | `13.88 s` / **`0.0000`** / **`100%`** | `14.18 s` / `0.0233`† / **`100%`** (+ 6–13 bbox anchors) |
| **`mixed_fineprint`** *(18 runs)* | **`9.74 s`** / **`0.0000`** / **`100%`** | `9.94 s` / **`0.0000`** / **`100%`** | `12.77 s` / **`0.0000`** / **`100%`** (+ 6 bbox anchors) |
| **Grounded BBoxes?** | No | No (semantic HTML tags only) | **Yes** (`[x1,y1,x2,y2][label]` per block) |

† *`Dolphin-v2`'s `0.0233` clean CER on `noisy_receipt` reflects missing spaces before `\$` inside single-column HTML `<td>` cells (`5\$49.95`, `SUBTOTAL\$131.54`) with `100%` key-field recall.*

**Key Architectural Takeaway:** When running `Qwen2.5-VL-3B` in 4-bit NF4 on a 6 GB GPU, **single-stage base `Qwen2.5-VL-3B-Instruct` strictly dominates two-stage `Dolphin-v2` on pure text/table OCR**—it is **1.3–1.8× faster** and immune to Stage-1 crop truncation (`192/192` exact vs. `15/90` warm parity truncations). You should choose **`Dolphin-v2`** over single-stage `Qwen2.5-VL-3B` specifically when downstream RAG, PDF redaction, or citation-highlighting pipelines require **explicit 2D bounding-box coordinates and semantic block labels (`para`, `tab`, `equ`, `code`, `fig`)** alongside exact hard-suite transcription.

---

## 2. Measured Results (192 / 192 Runs)

Auto-generated summary table: [`summary.md`](./summary.md).

### A. Hard Failure-Mode Suite (24 Scanned PDFs × 3 Repeats = 72 Warm Runs)

| Failure Mode | OK | Med Blocks | Med S1 (s) | Med S2 (s) | Med Sec | P95 Sec | Pages/Min | Clean CER *(Med / Mean)* | Clean Recall | Raw CER | Peak Torch VRAM (MiB) | Peak Device VRAM (MiB) | Peak RSS (MB) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- | ---: | ---: | ---: | ---: | ---: |
| **`two_column`** *(reading order)* | 18/18 | `5.0` | `5.801` | `5.570` | `11.415` | `11.609` | `5.3` | **`0.0000`** / `0.0000` | **`1.0000`** | **`0.0000`** | `2,749.3` | `3,254` | `7,831` |
| **`dense_table`** *(6-col borderless)* | 18/18 | `3.0` | `4.127` | `15.864` | `20.074` | `20.445` | `3.0` | **`0.0000`** / `0.0000` | **`1.0000`** | `1.1844` | `2,749.3` | `3,254` | `7,831` |
| **`noisy_receipt`** *(110 DPI skewed/noisy)* | 18/18 | `6.0` | `5.664` | `8.510` | `14.181` | `14.334` | `4.2` | `0.0233` / `0.0206` | **`1.0000`** | `0.5533` | `2,605.7` | `3,254` | `7,831` |
| **`mixed_fineprint`** *(math/code/7.5pt)* | 18/18 | `6.0` | `6.408` | `6.298` | `12.771` | `12.887` | `4.7` | **`0.0000`** / `0.0000` | **`1.0000`** | **`0.0000`** | `2,749.3` | `3,254` | `7,831` |

### B. Parity Suite (30 Synthetic Invoices: 90 Warm + 30 Cold = 120 Runs)

| Mode | Variant | OK | Med Blocks | Med Load (s) | Med S1 (s) | Med S2 (s) | Med Sec | P95 Sec | Pages/Min | Clean CER *(Med / Mean)* | Nonzero Runs | Clean Recall *(Med / Mean)* | Peak Device VRAM (MiB) | Peak RSS (MB) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- | ---: | :--- | ---: | ---: |
| **warm** | `digital` | 30/30 | `3.0` | `10.13` | `4.089` | `4.701` | `8.787` | `9.095` | `6.8` | **`0.0000`** / `0.0522` | `6/30` | **`1.0000`** / `0.9333` | `3,206` | `8,212` |
| **warm** | `scan` | 30/30 | `3.0` | `10.13` | `4.091` | `4.799` | `8.878` | `9.061` | `6.8` | **`0.0000`** / `0.0261` | `3/30` | **`1.0000`** / `0.9667` | `3,206` | `8,212` |
| **warm** | `degraded` | 30/30 | `3.0` | `10.13` | `4.080` | `4.699` | `8.861` | `9.097` | `6.8` | **`0.0000`** / `0.0383` | `6/30` | **`1.0000`** / `0.9500` | `3,206` | `8,212` |
| **cold** | `digital` | 10/10 | `3.0` | `7.59` | `4.854` | `4.642` | `21.555` | `21.868` | `2.8` | **`0.0000`** / `0.0522` | `2/10` | **`1.0000`** / `0.9333` | `3,202` | `8,212` |
| **cold** | `scan` | 10/10 | `3.0` | `7.45` | `4.851` | `4.671` | `21.532` | `21.793` | `2.8` | **`0.0000`** / `0.0261` | `1/10` | **`1.0000`** / `0.9667` | `3,204` | `8,202` |
| **cold** | `degraded` | 10/10 | `3.0` | `7.59` | `4.833` | `4.634` | `21.571` | `21.638` | `2.8` | **`0.0000`** / `0.0383` | `2/10` | **`1.0000`** / `0.9500` | `3,204` | `8,127` |

---

## 3. Qualitative Error Audit (Inspecting Raw `.md` Outputs)

Direct inspection of outputs in `results/{parity,hard}/warm/dolphin-v2-3b-nf4/` explains every single nonzero CER in the tables above:

1. **Zero True Transcription Errors Across `two_column`, `dense_table`, and `mixed_fineprint` (`54/54` Exact Runs):**
   - `two_column` (`0.0000` raw & clean CER): Stage 1 emitted 5 ordered blocks (`title`, section headers + left/right column paragraphs) with zero column interleaving and zero edge-character clipping.
   - `dense_table` (`0.0000` clean CER): Stage 1 segmented `['para', 'tab', 'para']` cleanly; Stage 2 produced exact HTML `<table><tr><td>...` covering all 6 columns, negative parentheses `(16.7)`, percentage signs, and the `Audit Ref` footnote.
   - `mixed_fineprint` (`0.0000` raw & clean CER): Nailed `O(n log n)`, `lr = 3e-4` (no `lr → Ir` error!), `eps = 1e-8`, `|W|_2^2`, the 4-space indented Python function `configure_kernel`, and the 7.5pt `LEGAL NOTICE` (`\$36,000`, `REF-5500`) across all `18/18` runs.
2. **Why `noisy_receipt` Scored `0.0233` Clean CER with `100%` Recall:**
   - On `5/6` receipts (`00`, `02`, `03`, `04`, `05`), Stage 1 grouped the itemized body into a single `tab` anchor (`['para', 'para', 'para', 'para', 'tab', 'para']`), and Stage 2 emitted single-column HTML rows that omitted only the whitespace before `\$`: `SKU-101 HEX BOLT PACK 5\$49.95`, `SUBTOTAL\$131.54`, `TAX 8.25%\$10.85`, `TOTAL DUE\$142.39`. Every SKU, quantity, dollar figure, tax rate, and auth code was transcribed accurately (`100%` field recall).
   - On `01_noisy_receipt`, Stage 1 segmented the receipt into `13` `para` blocks (preserving all spaces), with a single noisy-glyph substitution (`EPOXY` → `EPOCHY`, `0.0067` CER, `100%` recall).
3. **Why Medians Hide Stage-1 Crop Truncation on `5/30` Parity Invoices (`15/90` Warm Runs):**
   - Although **25 / 30** parity invoices scored a spotless `0.0000` CER (`100%` recall), **5 sparse borderless invoices** (`00_digital`, `08_digital`, `00_scan`, `04_degraded`, `09_degraded`) suffered deterministic Stage-1 tight-crop truncation:
     - On `00_digital`, `08_digital`, and `00_scan`, the Stage-1 `tab` bounding box stopped after row 2 (`Storage`, `Compute`), cropping out `Support` and `Network` (`0.2609` CER, `66.7%` recall) while preserving `Total`.
     - On `09_degraded`, the `tab` box dropped only the final row `Network` (`0.1304` CER, `83.3%` recall).
     - On `04_degraded`, Stage 1 emitted only 2 blocks `['para', 'tab']`, dropping both `Network` and the trailing `Total` line (`0.2522` CER, `66.7%` recall).
   - **Takeaway:** Even with a `3.75B` `Qwen2.5-VL` backbone, two-stage crop-then-read pipelines remain structurally vulnerable to tight Stage-1 bounding boxes on sparse, borderless tables—a failure mode that **never occurs** in single-stage `Qwen2.5-VL-3B` or `Nanonets-OCR2-3B` (`0/120` parity errors each).
