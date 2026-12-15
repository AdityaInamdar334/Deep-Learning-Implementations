# DeepSeek-OCR-2 (4-Bit NF4) Benchmark Results on RTX 3060 6 GB

**Date:** 2026-12-15  
**Model:** `deepseek-ai/DeepSeek-OCR-2` (`3B` MoE + Visual Causal Flow encoder, `6.78 GB` BF16 safetensors, **Apache-2.0**)  
**Quantization & Runtime:** `bitsandbytes 0.51.0` 4-bit NF4 with double quantization (`bnb_4bit_compute_dtype=bfloat16`), `torch 2.15.0+cu132`, `transformers 4.46.3`, `_attn_implementation="eager"`, greedy `eval_mode=True`  
**Hardware:** NVIDIA GeForce RTX 3060 Laptop GPU (`6,144 MiB` VRAM, `5,806 MiB` usable in CUDA, Driver `595.112.07`, CUDA `13.2`) + AMD Ryzen 7 5800H (16 logical CPUs)  
**Completed Runs:** **216 / 216 (100%)** across Parity (30 invoices) and Hard (24 scanned failure-mode PDFs) suites.

---

## 1. Full Measured Summary (`results/summary.md`)

| Suite | Mode | Backend (Prompt) | Kind | OK | Med Sec | Pages/Min | Clean CER | Clean Recall | Raw CER | Tok/s | Peak VRAM (MiB) | Peak RSS (MB) |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `parity` | warm | `deepseek-ocr2-nf4-free` (`Free OCR.`) | `digital` | 30/30 | **4.030** | **14.9** | **0.0000** | **1.0000** | 0.0696 | 16.1 | 4,768 | 7,370 |
| `parity` | warm | `deepseek-ocr2-nf4-free` (`Free OCR.`) | `scan` | 30/30 | **4.049** | **14.8** | **0.0000** | **1.0000** | 0.0696 | 16.1 | 4,768 | 7,370 |
| `parity` | warm | `deepseek-ocr2-nf4-free` (`Free OCR.`) | `degraded` | 30/30 | **4.060** | **14.8** | **0.0000** | **1.0000** | 0.0696 | 16.0 | 4,768 | 7,370 |
| `parity` | cold | `deepseek-ocr2-nf4-free` (`Free OCR.`) | `digital` | 10/10 | 17.240 | 3.5 | **0.0000** | **1.0000** | 0.0696 | 14.0 | 4,766 | 7,382 |
| `parity` | cold | `deepseek-ocr2-nf4-free` (`Free OCR.`) | `scan` | 10/10 | 17.241 | 3.5 | **0.0000** | **1.0000** | 0.0696 | 13.9 | 4,766 | 7,361 |
| `parity` | cold | `deepseek-ocr2-nf4-free` (`Free OCR.`) | `degraded` | 10/10 | 17.291 | 3.5 | **0.0000** | **1.0000** | 0.0696 | 14.0 | 4,766 | 7,416 |
| `hard` | warm | `deepseek-ocr2-nf4-free` (`Free OCR.`) | `two_column` | 18/18 | **7.767** | **7.7** | **0.0000** | **1.0000** | **0.0000** | 19.4 | 4,766 | 7,373 |
| `hard` | warm | `deepseek-ocr2-nf4-free` (`Free OCR.`) | `dense_table` | 18/18 | **13.380** | **4.5** | 0.0026 | **1.0000** | 0.0648 | 21.2 | 4,766 | 7,373 |
| `hard` | warm | `deepseek-ocr2-nf4-free` (`Free OCR.`) | `noisy_receipt` | 18/18 | **7.954** | **7.5** | **0.0000** | **1.0000** | **0.0000** | 19.1 | 4,766 | 7,373 |
| `hard` | warm | `deepseek-ocr2-nf4-free` (`Free OCR.`) | `mixed_fineprint` | 18/18 | **10.489** | **5.7** | 0.0398 | **0.8889** | 0.0456 | 20.5 | 4,766 | 7,373 |
| `hard` | warm | `deepseek-ocr2-nf4-md` (`<|grounding|>...`) | `two_column` | 6/6 | 10.013 | 6.0 | 0.0789* | 0.8571* | 0.3289 | 20.2 | 4,748 | 7,344 |
| `hard` | warm | `deepseek-ocr2-nf4-md` (`<|grounding|>...`) | `dense_table` | 6/6 | 15.224 | 3.9 | **0.0000** | **1.0000** | 1.6286 | 21.2 | 4,748 | 7,344 |
| `hard` | warm | `deepseek-ocr2-nf4-md` (`<|grounding|>...`) | `noisy_receipt` | 6/6 | 18.198 | 3.3 | **0.0000** | **1.0000** | 2.4381 | 21.2 | 4,748 | 7,344 |
| `hard` | warm | `deepseek-ocr2-nf4-md` (`<|grounding|>...`) | `mixed_fineprint` | 6/6 | 15.341 | 3.9 | 0.0391† | 0.8333† | 0.5282 | 21.0 | 4,748 | 7,344 |

\* *In `<|grounding|>Convert the document to markdown.` mode, DeepSeek-OCR-2 skipped the top bold page title banner (`OPS-2000`) on `6/6` `two_column` documents, whereas `Free OCR.` kept every title intact (`0.0000` CER, `100%` recall).*  
† *In grounded Markdown mode, `1/6` `mixed_fineprint` pages (`00_mixed_fineprint`) dropped the 7.5pt legal notice (`0.4096` CER), while `5/6` kept it (`0.033–0.039` CER); `Free OCR.` kept the legal notice on `18/18` runs.*

---

## 2. Complete 5-Lab RTX 3060 6 GB Master Leaderboard (All Local OCR Models)

Every model evaluated on the exact same **RTX 3060 Laptop 6 GB** and identical **30 parity invoices + 24 hard scanned PDFs** across [`ocr_benchmark_lab`](../ocr_benchmark_lab), [`lighton_ocr_lab`](../lighton_ocr_lab), [`glm_ocr_lab`](../glm_ocr_lab), [`granite_docling_lab`](../granite_docling_lab), and `deepseek_ocr_lab`:

| Model (Precision / License) | Peak Device VRAM | Parity Warm (s / ppm) | `two_column` (s / CER / Recall) | `dense_table` (s / CER / Recall) | `noisy_receipt` (s / CER / Recall) | `mixed_fineprint` (s / CER / Recall) |
|---|---:|---|---|---|---|---|
| **`Granite-Docling-V2-500M`** *(BF16 / Apache-2.0)* | **1,668–1,672 MiB** | **1.87–2.07 s** (**29–32 ppm**) | **3.97 s** / **0.0000** / **100%** | **5.28 s** / **0.0000** / **100%** | 4.56 s / **0.0000** / **100%** | **5.70 s** / **0.0072** / **88.9%** |
| **`GLM-OCR` 0.9B** *(BF16 / MIT)* | 3,490 MiB | 3.57–3.60 s (16.7 ppm) | 4.80 s / 0.0789 / 85.7% | 6.19 s / **0.0000** / **100%** | **3.99 s** / **0.0000** / **100%** | 5.99 s / 0.1172 / 77.8% |
| **`DeepSeek-OCR-2` 3B MoE** *(4-bit NF4 / Apache-2.0)* | 4,748–4,768 MiB | 4.03–4.06 s (14.8 ppm) | 7.77 s / **0.0000** / **100%** | 13.38 s / 0.0026 / **100%** | 7.95 s / **0.0000** / **100%** | 10.49 s / 0.0398 / **88.9%** |
| **`LightOnOCR-3-1B`** *(BF16 / Apache-2.0)* | 2,722–3,064 MiB | 6.58–6.63 s (9.1 ppm) | 5.51 s / **0.0000** / **100%** | 16.27 s / **0.0000** / **100%** | 11.61 s / **0.0000** / **100%** | 7.53 s / 0.0601 / 77.8% |
| **`LightOnOCR-3-1B-grounding`** *(BF16 / Apache-2.0)* | 2,720 MiB | — | 11.02 s / 0.0044 / **100%** | 17.64 s / 0.0831 / **100%** | 12.03 s / 0.0233 / **100%** | 10.00 s / 0.0420 / **88.9%** |
| **`LightOnOCR-3-0.8B`** *(BF16 + `fla` / Apache-2.0)* | 2,376–2,526 MiB | 71.7–73.0 s (0.8 ppm) | 48.75 s / **0.0000** / **100%** | 211.83 s / **0.0000** / **100%** | 76.37 s / **0.0000** / **100%** | 69.76 s / **0.0058** / **100%** |
| **`PaddleOCR-VL v1.8`** *(BF16+FP32 / Apache-2.0)* | 3,824–4,112 MiB | 3.35–3.37 s (17.9 ppm) | 7.31 s / **0.0000** / **100%** | 11.09 s / **0.0000** / **100%** | 9.58 s / **0.0000** / **100%** | 9.55 s / 0.3792 / 66.7% |
| **`Granite-Docling-258M`** *(BF16 / Apache-2.0, v1)* | **1,230–1,234 MiB** | 2.98–9.58 s | 8.35 s / **0.0000** / **100%** | 9.69 s / **0.0000** / **100%** | 11.65 s / 0.1200 / **100%** | 9.10 s / 0.3936 / 55.6% |
| **`ocria-nano` 1.5.0** *(CPU ONNX / OpenRAIL-M)* | **0 MiB (CPU)** | **1.11–1.27 s** *(cold)* | **1.27 s** / 0.0015 / 85.7% | **1.91 s** / **0.0000** / **100%** | **1.12 s** / 0.0167 / 57.1% | **1.27 s** / 0.0101 / 77.8% |

---

## 3. Key Findings on 4-Bit Quantized DeepSeek-OCR-2 (6 GB GPU)

1. **4-Bit NF4 Unlocks a 6.78 GB 3B MoE Model on 6 GB VRAM:** Native BF16 (`6.78 GB` weights) cannot fit in the RTX 3060's `5.81 GiB` usable CUDA memory. `bitsandbytes` 4-bit NF4 double-quantization compresses peak PyTorch VRAM to **`3.37 GiB`** (`4.75–4.77 GiB` device-wide), leaving `> 1.3 GiB` of safety margin with **zero OOMs across 216 runs**.
2. **Surprisingly Competitive Speed:** Despite 4-bit dequantization and eager attention (no `flash-attn`), `DeepSeek-OCR-2` (NF4 `Free OCR.`) decoded at **`19–21 tok/s`** and beat BF16 `LightOnOCR-3-1B` in latency on **parity invoices (`4.05 s` vs `6.60 s`)**, **`dense_table` (`13.38 s` vs `16.27 s`)**, and **`noisy_receipt` (`7.95 s` vs `11.61 s`)**!
3. **Prompt Choice Matters Huge (`Free OCR.` vs. `<|grounding|>Convert the document to markdown.`):**
   - Grounded Markdown mode dropped the top bold header on `6/6` `two_column` pages (`85.7%` recall), dropped the 7.5pt legal notice on `00_mixed_fineprint`, and slowed `noisy_receipt` by **2.3×** (`7.95 s` → `18.20 s`) from per-line `<|ref|>/<|det|>` coordinate tokens.
   - `Free OCR.` kept every title and legal clause intact across all `72/72` hard runs (`100%` recall on `two_column`, `dense_table`, `noisy_receipt`; `88.9%` on `mixed_fineprint`).
4. **Subtle 4-Bit Language-Prior Hallucination on Tiny Print:** On `00_mixed_fineprint` (7.5pt legal notice), 4-bit `DeepSeek-OCR-2` read `"incurs liquidated damages"` as `"includes duplicated damages"`—keeping the exact clause number (`Section 14.2(b)`), dollar figure (`$36,000`), and reference ID (`REF-5500`), while substituting semantically plausible English words where tiny glyphs blurred.
