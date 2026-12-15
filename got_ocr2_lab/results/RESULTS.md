# GOT-OCR-2.0 (0.56B) Benchmark Results — RTX 3060 6 GB

**Hardware:** NVIDIA GeForce RTX 3060 Laptop GPU (`6,144 MiB` total VRAM, `5,806 MiB` usable in CUDA, Compute Capability 8.6, Driver `595.112.07`, CUDA `13.2`) · AMD Ryzen 7 5800H (16 logical CPUs) · Linux  
**Model:** `stepfun-ai/GOT-OCR-2.0-hf` (`0.56B` parameters, `1.14 GB` safetensors, Apache-2.0, `GotOcr2ForConditionalGeneration` — SAM ViT-B 1024×1024 vision encoder + Qwen2-0.5B decoder, BF16)  
**Runtime Stack:** Python `3.11.18`, `torch==2.15.0+cu132`, `transformers==5.27.1`, `verovio==6.4.1`, `--max-new-tokens 1024`  
**Total Completed Runs:** **168 / 168 (100% OK: 144 `plain` + 24 `format=True`)**

---

## 1. Historical Baseline: Two Years of Sub-600M OCR Evolution (2024 → 2026)

`GOT-OCR-2.0` (`0.56B`, September 2024) pioneered unified end-to-end "OCR-2.0" modeling. Benchmarking it head-to-head against 2025/2026 sub-650M models (`Granite-Docling-V2-500M` at `0.50B` and `Nemotron-3.5-Parse` at `0.63B`) on the exact same RTX 3060 6 GB reveals how dramatically vision encoders, token efficiency, and decoding stability evolved in just two years:

- **Vision-Encoder Activation Cost:** Despite only `1.14 GB` of weights, GOT-OCR-2.0's fixed `1024×1024` SAM ViT-B encoder spikes peak VRAM to **`4,282–4,284 MiB` device VRAM** (`3,436.0 MiB` PyTorch)—**2.56× more VRAM** than `Granite-Docling-V2-500M` (`1,672 MiB`) and **2.11× more VRAM** than `Nemotron-3.5-Parse` (`2,032 MiB`).
- **Decoding Speed vs. Stability:** On AC power, GOT-OCR-2.0 decodes rapidly (`40–57 tok/s`, **`1.39–1.49 s`** on warm parity invoices and **`8.91–9.03 s`** cold—the fastest cold GPU latency in our entire series!), yet `plain` mode suffers from column-wise table reading, intra-word spacing splits on receipts, and `Fig\nFig\nFig...` repetition loops on 7.5pt fine print (`5/6` `mixed_fineprint` runs hit the `1,024`-token cap).

---

## 2. Measured Results (168 / 168 Runs, Full AC Power)

Auto-generated summary table: [`summary.md`](./summary.md).

### A. Hard Failure-Mode Suite (24 Scanned PDFs × 2 Modes = 48 Warm Runs)

| Failure Mode | Mode | OK | Capped (1024) | Med Sec | Pages/Min | Clean CER | Clean Recall | Tok/s | Peak Torch VRAM (MiB) | Peak Device VRAM (MiB) | Peak RSS (MB) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`two_column`** *(reading order)* | `got-ocr2-plain` | 6/6 | `0/6` | **`3.164`** | **`19.0`** | **`0.0000`** | **`1.0000`** | `52.5` | `3,436.0` | `4,282` | `1,968` |
| **`two_column`** | `got-ocr2-format` | 6/6 | `0/6` | `3.483` | `17.2` | `0.1345`* | `0.2857`* | `53.3` | `3,436.0` | `4,284` | `1,779` |
| **`dense_table`** *(6-col borderless)* | `got-ocr2-plain` | 6/6 | `0/6` | `4.256` | `14.1` | `0.2539` | **`1.0000`** | `54.8` | `3,436.0` | `4,282` | `1,968` |
| **`dense_table`** | `got-ocr2-format` | 6/6 | `0/6` | `6.201` | `9.7` | `0.7176`* | `0.3000`* | `56.9` | `3,436.0` | `4,284` | `1,779` |
| **`noisy_receipt`** *(110 DPI skewed/noisy)* | `got-ocr2-plain` | 6/6 | `0/6` | `3.570` | `16.8` | `0.0800` | `0.1429` | `52.7` | `3,436.0` | `4,282` | `1,968` |
| **`noisy_receipt`** | `got-ocr2-format` | 6/6 | `0/6` | **`3.385`** | **`17.7`** | **`0.0334`** | **`1.0000`** | `54.3` | `3,436.0` | `4,284` | `1,779` |
| **`mixed_fineprint`** *(math/code/7.5pt)* | `got-ocr2-plain` | 6/6 | **`5/6`** | `17.431` | `3.4` | `2.4370`† | `0.7778` | `57.1` | `3,436.0` | `4,282` | `1,968` |
| **`mixed_fineprint`** | `got-ocr2-format` | 6/6 | `0/6` | `4.975` | `12.1` | `0.2945`* | `0.4444`* | `55.7` | `3,436.0` | `4,284` | `1,779` |

### B. Parity Suite (`got-ocr2-plain`: 90 Warm + 30 Cold = 120 Runs)

| Mode | Variant | OK | Capped (1024) | Med Sec | Pages/Min | Clean CER | Clean Recall | Tok/s | Peak Device VRAM (MiB) | Peak RSS (MB) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **warm** | `digital` | 30/30 | `3/30` | **`1.469`** | **`40.8`** | `0.5000`‡ | `0.3333`‡ | `40.9` | `4,278` | `1,812` |
| **warm** | `scan` | 30/30 | `0/30` | **`1.485`** | **`40.4`** | `0.5043`‡ | `0.3333`‡ | `40.3` | `4,278` | `1,812` |
| **warm** | `degraded` | 30/30 | `0/30` | **`1.385`** | **`43.3`** | `0.2087`‡ | `0.3333`‡ | `39.4` | `4,278` | `1,812` |
| **cold** | `digital` / `scan` / `degraded` | 30/30 | `1/30` | **`8.91–9.03`** | **`6.6–6.7`** | `0.21–0.50`‡ | `0.3333`‡ | `25.7–27.0` | `4,264–4,278` | `1,708–1,720` |

\* *`got-ocr2-format` emits full LaTeX (`\title{}`, `\begin{tabular}{llllll}`, `\&`, `\$`, `\( ... \)`, `\footnotetext{}`), inflating plain-text CER and breaking literal substring matching on formatted formulas/tables; it had `0/24` repetition loops.*  
† *`5/6` `mixed_fineprint` runs in `plain` mode entered a `Fig\nFig\nFig...` repetition loop at the 7.5pt legal notice until hitting the `1,024`-token ceiling.*  
‡ *On `parity` invoices, `plain` mode serialized the 2-column table column-by-column (`Service / Storage / ... / Amount / 874.00 / ...`) instead of row-by-row, preserving all numbers while breaking row-level `Service Amount` field matching.*

---

## 3. Qualitative Error Audit

Audited directly on generated outputs in `results/{parity,hard}/warm/{got-ocr2-plain,got-ocr2-format}/`:

1. **Column-Major Table Reading on `parity` (`plain` mode):** `00_digital` emitted all 4 service names followed by `Total 2985.00` followed by all 4 amounts (`0.5000` CER, `33.3%` recall). On `00_degraded`, it additionally dropped `reference INV-1000`.
2. **Flawless Two-Column Prose (`plain` mode):** `two_column` hit **`0.0000` CER and `100%` recall at `3.164 s` (`19.0 ppm`)**, matching `Nemotron-3.5-Parse` (`3.025 s`).
3. **`plain` vs. `format=True` Split on `noisy_receipt`:** `plain` mode fragmented alphanumeric tokens with stray spaces (`TXN- 8800- K 9`, `S KU- 101`, `AU TH CODE 731000`, `14.3%` recall), whereas `format=True` produced clean, properly spaced receipt text (`100%` recall, `0.0334` CER solely from LaTeX `\$`/`\#`/`\%` escapes) in `3.385 s`.
4. **7.5pt Fine-Print Failure Modes:** `plain` mode read `lr = 3e-4`, `||W||_2^2`, and the Python snippet accurately, then collapsed into an infinite `Fig\nFig\nFig...` loop mid-sentence on the 7.5pt legal notice (`5/6` docs). `format=True` avoided loops completely (`0/24`), converted the math into LaTeX, and wrapped the legal notice in `\footnotetext{...}`, but dropped the un-fenced Python code block.
