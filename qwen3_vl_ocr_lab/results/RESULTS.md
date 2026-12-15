# Qwen3-VL-2B-Instruct (General-Purpose VLM Baseline) Benchmark Results — RTX 3060 6 GB

**Hardware:** NVIDIA GeForce RTX 3060 Laptop GPU (`6,144 MiB` total VRAM, `5,806 MiB` usable in CUDA, Compute Capability 8.6, Driver `595.112.07`, CUDA `13.2`) · AMD Ryzen 7 5800H (16 logical CPUs) · Linux  
**Model:** `Qwen/Qwen3-VL-2B-Instruct` (`2B` parameters, `4.27 GB` safetensors, Apache-2.0, `Qwen3VLForConditionalGeneration`, native BF16 — zero quantization)  
**Runtime Stack:** Python `3.11.18`, `torch==2.15.0+cu132`, `transformers==5.27.1`  
**Total Completed Runs:** **192 / 192 (100% OK, 0 OOMs)**

---

## 1. Why Benchmark a General-Purpose 2B VLM Against Specialist OCR Models?

Every other lab in this RTX 3060 6 GB series evaluates a **specialist OCR or document-parsing model** (`PaddleOCR-VL`, `LightOnOCR-3`, `GLM-OCR`, `Granite-Docling-V2`, `DeepSeek-OCR-2`, `Nemotron-3.5-Parse`, `MinerU2.5-Pro`, `Nanonets-OCR2-3B`). This lab asks the control question every ML engineer faces in production:

> **Do you actually need a specialized OCR model on a 6 GB GPU—or can a general-purpose `Qwen3-VL-2B-Instruct` in native BF16 match or beat specialist OCR models with a 3-sentence prompt?**

The measured answer is striking: **`Qwen3-VL-2B-Instruct` fits cleanly in native BF16 (`4,700 MiB` device VRAM / `4,484.4 MiB` PyTorch)** with over `1.1 GiB` of headroom left on a 6 GB RTX 3060, hits **`0.0000` clean CER across 6 of 7 categories**, achieves **`0.0014` clean CER (1 single character out of 691)** on `mixed_fineprint`, and runs **faster on parity invoices (`3.10 s/page`) than specialist `PaddleOCR-VL`, `GLM-OCR`, `MinerU2.5-Pro`, `DeepSeek-OCR-2`, and `LightOnOCR-3-1B`**.

---

## 2. Measured Results (192 / 192 Runs)

Auto-generated summary table: [`summary.md`](./summary.md).

### A. Hard Failure-Mode Suite (24 Scanned PDFs × 3 Repeats = 72 Warm Runs)

| Failure Mode | OK | Med Sec | Pages/Min | Clean CER | Clean Recall | Raw CER* | Tok/s | Peak Torch VRAM (MiB) | Peak Device VRAM (MiB) | Peak RSS (MB) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`two_column`** *(reading order)* | 18/18 | `5.355` | `11.2` | **`0.0000`** | **`1.0000`** | `0.0132` | `29.9` | `4,484.4` | `4,700` | `4,568` |
| **`dense_table`** *(6-col borderless)* | 18/18 | `9.059` | `6.6` | **`0.0000`** | **`1.0000`** | `0.0857` | `32.3` | `4,484.4` | `4,700` | `4,568` |
| **`noisy_receipt`** *(110 DPI skewed/noisy)* | 18/18 | `5.613` | `10.7` | **`0.0000`** | **`1.0000`** | `0.0300` | `33.1` | `4,349.8` | `4,700` | `4,568` |
| **`mixed_fineprint`** *(math/code/7.5pt)* | 18/18 | `6.843` | `8.8` | **`0.0014`** | `0.8889` | `0.0246` | `31.4` | `4,484.4` | `4,700` | `4,568` |

### B. Parity Suite (30 Synthetic Invoices: 90 Warm + 30 Cold = 120 Runs)

| Mode | Variant | OK | Med Sec | Pages/Min | Med Load (s) | Clean CER | Clean Recall | Raw CER* | Tok/s | Peak Device VRAM (MiB) | Peak RSS (MB) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **warm** | `digital` | 30/30 | `3.096` | `19.4` | `3.40` | **`0.0000`** | **`1.0000`** | `0.1565` | `24.5` | `4,700` | `4,573` |
| **warm** | `scan` | 30/30 | `3.112` | `19.3` | `3.40` | **`0.0000`** | **`1.0000`** | `0.1565` | `24.4` | `4,700` | `4,573` |
| **warm** | `degraded` | 30/30 | `3.106` | `19.3` | `3.40` | **`0.0000`** | **`1.0000`** | `0.1565` | `24.4` | `4,700` | `4,573` |
| **cold** | `digital` | 10/10 | `11.582` | `5.2` | `3.32` | **`0.0000`** | **`1.0000`** | `0.1565` | `20.7` | `4,700` | `4,401` |
| **cold** | `scan` | 10/10 | `11.538` | `5.2` | `3.32` | **`0.0000`** | **`1.0000`** | `0.1565` | `20.7` | `4,700` | `4,202` |
| **cold** | `degraded` | 10/10 | `11.528` | `5.2` | `3.32` | **`0.0000`** | **`1.0000`** | `0.1565` | `20.9` | `4,700` | `4,500` |

\* *`Raw CER` is extraordinarily low (`0.013–0.157`) because `Qwen3-VL-2B-Instruct` outputs compact GFM pipe tables (`| Region | ... |`) rather than verbose HTML `<table>` tags; the tiny raw delta on hard documents comes mostly from wrapping responses in a ```` ```markdown ```` code fence.*

---

## 3. Qualitative Error Audit

Audited directly on generated outputs in `results/{parity,hard}/warm/qwen3-vl-2b-instruct/`:

1. **`parity` (`digital`, `scan`, `degraded` — 120/120 exact):** Produced identical, compact 76-token GFM Markdown tables across clean, scanned, and 85 DPI degraded PDFs (`0.0000` clean CER, `100%` recall).
2. **`two_column` (`0.0000` CER, `100%` recall):** Perfect reading order, clean `#` / `##` headings, and every financial figure preserved verbatim (`\$194.4M`, `25.9%`, `588`, `\$60.0M`, `2.6%`, `\$149M`).
3. **`dense_table` (`0.0000` CER, `100%` recall):** Clean GFM Markdown pipe table with all 6 columns, `(16.7)` parenthesized negative, signed YoY percentages, bold totals, and `Audit Ref AUD-3100`.
4. **`noisy_receipt` (`0.0000` CER, `100%` recall):** Zero character errors across all 18 runs—exact spacing, exact dollar amounts, SKUs, tax, total due, receipt ID, and auth code.
5. **`mixed_fineprint` (`0.0014` CER, `88.9%` recall):** Preserved `||W||_2^2`, wrapped the Python snippet in a properly indented ```` ```python ```` block, and retained the complete 7.5pt `LEGAL NOTICE` (`Section 14.2(b)`, `\$36,000`, `REF-5500`). Across all **192 runs in the entire benchmark**, the **only character error** was sans-serif `lr = ...` → `Ir = ...` in body text on `mixed_fineprint` (`6/6` PDFs), while monospace `lr=3e-4` inside the code snippet was read accurately.
6. **Formatting Quirk:** Because it is an instruction-tuned chat VLM, it wrapped hard-suite responses inside a ```` ```markdown ... ``` ```` fence despite the prompt asking for raw Markdown only—trivial to strip programmatically before downstream use.

---

## 4. General-Purpose VLM vs. Specialist OCR Trade-Off (RTX 3060 6 GB)

- **Where `Qwen3-VL-2B-Instruct` wins:** Zero-shot versatility (same model can also answer questions, classify pages, or extract custom JSON schemas), clean GFM pipe-table Markdown, near-flawless text fidelity (`0.0000` CER on 6/7 categories, `0.0014` on `mixed_fineprint`), and native BF16 execution with no quantization dependencies.
- **Where specialists still win:**
  - **VRAM & Speed:** `Nemotron-3.5-Parse` (`2.0 GiB`, `2.08–3.95 s` hard) and `Granite-Docling-V2-500M` (`1.63 GiB`, `1.87–2.07 s` parity, `3.97–5.70 s` hard) use **2.3–2.8× less VRAM** and run **1.5–2.7× faster** on hard pages.
  - **Structured Bounding Boxes / Layout Metadata:** Specialist parsers (`Nemotron-3.5-Parse`, `Granite-Docling-V2`, `MinerU2.5-Pro`) emit native bounding boxes and block types, whereas `Qwen3-VL-2B-Instruct` in plain transcription mode emits Markdown text only.
