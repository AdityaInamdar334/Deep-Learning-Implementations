# GLM-OCR (0.9B) Benchmark Results on RTX 3060 6 GB

**Date:** 2026-12-14  
**Model:** `zai-org/GLM-OCR` (`0.9B`: 0.4B CogViT visual encoder + 0.5B GLM decoder, `2.65 GB` safetensors, **MIT License**)  
**Runtime:** `torch 2.15.0+cu132`, `transformers 5.27.1` (`GlmOcrForConditionalGeneration`, native BF16, greedy `do_sample=False`)  
**Hardware:** NVIDIA GeForce RTX 3060 Laptop GPU (`6,144 MiB` VRAM, Driver `595.112.07`, CUDA `13.2`) + AMD Ryzen 7 5800H (16 logical CPUs)  
**Completed Runs:** **240 / 240 (100%)** across Parity (30 invoices) and Hard (24 scanned failure-mode PDFs) suites.

---

## 1. Full Measured Summary (`results/summary.md`)

| Suite | Mode | Backend | Kind | OK | Med Sec | Pages/Min | Clean CER | Clean Recall | Raw CER | Tok/s | Peak VRAM (MiB) | Peak RSS (MB) |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `parity` | warm | `glm-ocr-text` | `digital` | 30/30 | **3.573** | **16.8** | **0.0000** | **1.0000** | **0.0000** | 17.0 | 3490 | 2553 |
| `parity` | warm | `glm-ocr-text` | `scan` | 30/30 | **3.595** | **16.7** | **0.0000** | **1.0000** | **0.0000** | 16.9 | 3490 | 2553 |
| `parity` | warm | `glm-ocr-text` | `degraded` | 30/30 | **3.594** | **16.7** | **0.0000** | **1.0000** | **0.0000** | 16.9 | 3490 | 2553 |
| `parity` | cold | `glm-ocr-text` | `digital` | 10/10 | **11.056** | **5.4** | **0.0000** | **1.0000** | **0.0000** | 15.0 | 3490 | 2672 |
| `parity` | cold | `glm-ocr-text` | `scan` | 10/10 | **11.069** | **5.4** | **0.0000** | **1.0000** | **0.0000** | 14.8 | 3490 | 2462 |
| `parity` | cold | `glm-ocr-text` | `degraded` | 10/10 | **11.074** | **5.4** | **0.0000** | **1.0000** | **0.0000** | 15.1 | 3490 | 2361 |
| `parity` | warm | `glm-ocr-json-invoice` | `digital` / `scan` / `degraded` | 30/30 | **4.24–4.26** | **14.1–14.2** | *30/30 valid JSON* | *30/30 exact values* | — | 25.8–25.9 | 3490 | 2695 |
| `hard` | warm | `glm-ocr-text` | `two_column` | 18/18 | **4.796** | **12.5** | 0.0789 | 0.8571 | 0.0789 | 29.9 | 3490 | 2505 |
| `hard` | warm | `glm-ocr-text` | `dense_table` | 18/18 | **6.186** | **9.7** | **0.0000** | **1.0000** | **0.0000** | 37.9 | 3490 | 2505 |
| `hard` | warm | `glm-ocr-text` | `noisy_receipt` | 18/18 | **3.988** | **15.0** | **0.0000** | **1.0000** | **0.0000** | 50.7 | 3490 | 2505 |
| `hard` | warm | `glm-ocr-text` | `mixed_fineprint` | 18/18 | **5.991** | **10.0** | 0.1172 | 0.7778 | 0.1274 | 37.6 | 3490 | 2505 |
| `hard` | warm | `glm-ocr-table` | `dense_table` | 18/18 | **8.616** | **7.0** | 0.2935* | 0.8000* | 1.3701 | 48.5 | 3490 | 2285 |

\* *In `Table Recognition:` mode (`glm-ocr-table`), GLM-OCR outputs a clean `<table><thead>...<tbody>...</table>` containing 100% accurate table cells, intentionally omitting the non-table title (`FIN-3000`) and footnote (`AUD-3100`), which accounts for the `0.2935` full-page CER and `8/10` field recall.*

---

## 2. Structured JSON Extraction Evaluation (`glm-ocr-json-invoice`)

Prompted with a strict invoice JSON schema across all 30 parity invoices (`10 digital + 10 scan + 10 degraded 85 DPI blurred/rotated`):
- **Valid JSON parse rate:** **30 / 30 (100%)**
- **Exact match on `invoice_reference`, all 4 `(service, amount)` line items, and `total`:** **30 / 30 (100%)**
- **Median latency:** **4.24–4.26 s/page** (`14.1–14.2 pages/min`) at `2,823 MiB` PyTorch / `3,490 MiB` device VRAM.

---

## 3. Cross-Lab Comparison on the RTX 3060 6 GB

| Model | VRAM (MiB) | Parity Cold (s) | Parity Warm (s) | `two_column` Warm (s / Recall) | `dense_table` Warm (s / Recall) | `noisy_receipt` Warm (s / Recall) | `mixed_fineprint` Warm (s / Recall) |
|---|---:|---:|---:|---|---|---|---|
| **`GLM-OCR` (0.9B, MIT)** | 3,490 | **11.07** | 3.59 | **4.80 s** / 85.7%* | **6.19 s** / **100%** | **3.99 s** / **100%** | **5.99 s** / 77.8%* |
| **`LightOnOCR-3-1B` (Apache-2.0)** | **2,722–3,064** | 14.18 | 6.61 | 5.51 s / **100%** | 16.27 s / **100%** | 11.61 s / **100%** | 7.53 s / 77.8%† |
| **`PaddleOCR-VL v1.8` (Apache-2.0)** | 3,824–4,112 | 28.02 | **3.35** | 7.31 s / **100%** | 11.09 s / **100%** | 9.58 s / **100%** | 9.55 s / 66.7% (dropped legal) |
| **`ocria-nano` (CPU ONNX)** | 0 (CPU) | **1.19** | — | **1.27 s** / 85.7% | **1.91 s** / **100%** | **1.12 s** / 57.1% | **1.27 s** / 77.8% |

\* *Standalone `GLM-OCR` (`Text Recognition:` without `PP-DocLayoutV3`) skipped the top bold page title banner (`OPS-2000`, `SPEC-5000`) on `two_column` and `mixed_fineprint`, while reading both columns in order, preserving indented ```` ```python ```` code blocks, and retaining the full 7.5pt legal notice (`Section 14.2(b)`, `$36,000`, `REF-5500`).*  
† *`LightOnOCR-3-1B` converted math formulas to LaTeX and escaped `\$36,000`, with zero actual OCR errors.*

---

## 4. Key Takeaways
1. **Fastest cold GPU VLM and fastest warm receipt/table GPU VLM:** `GLM-OCR` loads in **2.6 s**, runs cold parity invoices in **11.06 s** (vs `14.18 s` for `LightOnOCR-3-1B` and `28.02 s` for `PaddleOCR-VL`), and processes `noisy_receipt` in **3.99 s** (**2.9× faster than `LightOnOCR-3-1B`**, **2.4× faster than `PaddleOCR-VL`**) with `0.0000` CER.
2. **Zero-shot strict JSON extraction works reliably out of the box:** **30/30 exact matches** on digital, scanned, and degraded invoices with no regex post-processing.
3. **Standalone full-page caveat:** Because `GLM-OCR` is designed to pair with `PP-DocLayoutV3` in Z.ai's SDK, feeding an uncropped full page with `"Text Recognition:"` can occasionally drop a top bold page title banner (`OPS-2000`, `SPEC-5000`) while keeping body paragraphs, tables, code, and 7.5pt legal footers intact.
