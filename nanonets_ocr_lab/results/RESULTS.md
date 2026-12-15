# Nanonets-OCR2-3B (4-Bit NF4) Benchmark Results — RTX 3060 6 GB

**Hardware:** NVIDIA GeForce RTX 3060 Laptop GPU (`6,144 MiB` total VRAM, `5,806 MiB` usable in CUDA, Compute Capability 8.6, Driver `595.112.07`, CUDA `13.2`) · AMD Ryzen 7 5800H (16 logical CPUs) · Linux  
**Model:** `nanonets/Nanonets-OCR2-3B` (`3B` parameters, `7.53 GB` BF16 safetensors, Apache-2.0, `Qwen2_5_VLForConditionalGeneration` quantized to 4-bit NF4 double-quantization via `bitsandbytes`, `bnb_4bit_compute_dtype=bfloat16`)  
**Runtime Stack:** Python `3.11.18`, `torch==2.15.0+cu132`, `transformers==5.27.1`, `bitsandbytes==0.51.0`, `ziglang==0.17.1` (`zig-cc` wrapper for Triton on gcc-less Linux)  
**Total Completed Runs:** **192 / 192 (100% OK, 192 / 192 at `0.0000` Clean CER and `100.0%` Field Recall)**

---

## 1. Headline Result: First Perfect Score Across All 192 Runs & All 7 Categories

Across **9 benchmark labs, 13 distinct models, and 2,204 measured runs** on our RTX 3060 Laptop 6 GB, **`Nanonets-OCR2-3B` (4-bit NF4)** is the **only model to achieve `0.0000` clean CER and `100.0%` field recall on every single one of its 192 runs** (`nonzero_cer_count = 0` across `digital`, `scan`, `degraded`, `two_column`, `dense_table`, `noisy_receipt`, and `mixed_fineprint`)—while using just **`3,202–3,256 MiB` device VRAM** (`2,749.3 MiB` peak PyTorch allocation, `1.5 GiB` less VRAM than 4-bit `DeepSeek-OCR-2` and native BF16 `Qwen3-VL-2B-Instruct`).

---

## 2. Measured Results (192 / 192 Runs)

Auto-generated summary table: [`summary.md`](./summary.md).

### A. Hard Failure-Mode Suite (24 Scanned PDFs × 3 Repeats = 72 Warm Runs)

| Failure Mode | OK | Med Sec | Pages/Min | Clean CER | Clean Recall | Raw CER* | Tok/s | Peak Torch VRAM (MiB) | Peak Device VRAM (MiB) | Peak RSS (MB) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`two_column`** *(reading order)* | 18/18 | `8.438` | `7.1` | **`0.0000`** | **`1.0000`** | `0.0058` | `20.5` | `2,749.3` | `3,256` | `8,193` |
| **`dense_table`** *(6-col borderless)* | 18/18 | `23.746` | `2.5` | **`0.0000`** | **`1.0000`** | `1.5792` | `24.4` | `2,749.3` | `3,256` | `8,193` |
| **`noisy_receipt`** *(110 DPI skewed/noisy)* | 18/18 | `13.875` | `4.3` | **`0.0000`** | **`1.0000`** | `0.8033` | `24.1` | `2,605.7` | `3,256` | `8,193` |
| **`mixed_fineprint`** *(math/code/7.5pt)* | 18/18 | `9.937` | `6.0` | **`0.0000`** | **`1.0000`** | `0.0058` | `21.4` | `2,749.3` | `3,256` | `8,193` |

### B. Parity Suite (30 Synthetic Invoices: 90 Warm + 30 Cold = 120 Runs)

| Mode | Variant | OK | Med Sec | Pages/Min | Med Load (s) | Clean CER | Clean Recall | Raw CER* | Tok/s | Peak Device VRAM (MiB) | Peak RSS (MB) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **warm** | `digital` | 30/30 | `8.861` | `6.8` | `7.85` | **`0.0000`** | **`1.0000`** | `1.7118` | `20.5` | `3,202` | `7,854` |
| **warm** | `scan` | 30/30 | `9.561` | `6.3` | `7.85` | **`0.0000`** | **`1.0000`** | `1.9565` | `20.8` | `3,202` | `7,854` |
| **warm** | `degraded` | 30/30 | `9.562` | `6.3` | `7.85` | **`0.0000`** | **`1.0000`** | `1.9565` | `20.8` | `3,202` | `7,854` |
| **cold** | `digital` | 10/10 | `22.575` | `2.7` | `8.00` | **`0.0000`** | **`1.0000`** | `1.7118` | `19.0` | `3,202` | `7,838` |
| **cold** | `scan` | 10/10 | `22.927` | `2.6` | `8.00` | **`0.0000`** | **`1.0000`** | `1.9565` | `19.3` | `3,202` | `7,689` |
| **cold** | `degraded` | 10/10 | `22.829` | `2.6` | `8.00` | **`0.0000`** | **`1.0000`** | `1.9565` | `19.3` | `3,202` | `7,831` |

\* *`Raw CER` is inflated on `parity` (`1.71–1.96`), `dense_table` (`1.58`), and `noisy_receipt` (`0.80`) purely because the official Nanonets-OCR2 prompt outputs verbose, pretty-printed multi-line HTML tables (`<table>\n  <thead>\n    <tr>...`). Stripping markup confirms `0.0000` clean CER on `192/192` runs.*

---

## 3. Qualitative Audit & Engineering Notes

1. **Zero Errors Across All 192 Runs (`nonzero_cer_count = 0`):**
   - On `mixed_fineprint`, `Nanonets-OCR2-3B` avoided BOTH pitfalls that tripped every other practical-speed model: it read sans-serif `lr = 3e-4` accurately (no `lr` → `Ir` confusion like `MinerU2.5-Pro`, `Qwen3-VL-2B`, and `ocria-nano`), preserved `||W||_2^2` accurately (no norm misparse like `Nemotron-3.5-Parse`), emitted a properly indented fenced Python snippet, and transcribed the entire 7.5pt `LEGAL NOTICE` (`Section 14.2(b)`, `\$36,000`, `REF-5500`) without hallucinations.
   - On `noisy_receipt`, it even upgraded the line-item block into a clean semantic `<table><thead>...<tbody>` structure while retaining every SKU, quantity, dollar figure, tax, total, receipt ID, and auth code.
2. **Why `dense_table` Took `23.75 s` (Token-Efficiency Trade-Off):**
   - Decoding speed (`20.5–24.4 tok/s`) matches 4-bit `DeepSeek-OCR-2` (`19–21 tok/s`), yet `dense_table` took `23.75 s` because pretty-printed HTML tables consumed **`579` tokens** (vs. `234` OTSL tokens for `Granite-Docling-V2`, `292` GFM pipe-table tokens for `Qwen3-VL-2B`, and `360` compact HTML tokens for `Nemotron-3.5-Parse`). Even on simple parity invoices, pretty-printed HTML emitted `180–200` tokens (`8.86–9.56 s`).
3. **Host Compatibility Fix (`ziglang` C Compiler for Triton):**
   - Under `torch 2.15 + triton 3.9 + bitsandbytes`, Triton JIT-compiles `cuda_utils.so` and fails on Linux hosts without system `gcc`. Installing `ziglang==0.17.1` into `.venv` and auto-detecting `.venv/bin/zig-cc` in `nanonets_worker.py` resolved the build cleanly with zero root privileges.

---

## 4. Complete 9-Lab RTX 3060 6 GB Master Leaderboard (13 Models, 2,204 Measured Runs)

Every model evaluated on the exact same **RTX 3060 Laptop 6 GB** (`5,806 MiB` usable VRAM) and identical **30 parity invoices + 24 hard scanned PDFs** across [`ocr_benchmark_lab`](../ocr_benchmark_lab), [`lighton_ocr_lab`](../lighton_ocr_lab), [`glm_ocr_lab`](../glm_ocr_lab), [`granite_docling_lab`](../granite_docling_lab), [`deepseek_ocr_lab`](../deepseek_ocr_lab), [`nemotron_parse_lab`](../nemotron_parse_lab), [`mineru_ocr_lab`](../mineru_ocr_lab), [`qwen3_vl_ocr_lab`](../qwen3_vl_ocr_lab), and `nanonets_ocr_lab`:

| Model *(Precision / License)* | Peak Device VRAM | Parity Warm *(s / ppm)* | `two_column` *(s / CER / Rec)* | `dense_table` *(s / CER / Rec)* | `noisy_receipt` *(s / CER / Rec)* | `mixed_fineprint` *(s / CER / Rec)* |
| :--- | ---: | :--- | :--- | :--- | :--- | :--- |
| **`Nanonets-OCR2-3B`** *(4-bit NF4 / Apache-2.0)* | `3,202–3,256 MiB` | `8.86–9.56 s` (`6.3–6.8 ppm`) | `8.44 s` / **`0.0000`** / **`100%`** | `23.75 s` / **`0.0000`** / **`100%`** | `13.88 s` / **`0.0000`** / **`100%`** | `9.94 s` / **`0.0000`** / **`100%`** |
| **`Nemotron-3.5-Parse`** *(0.63B BF16 / OpenMDW-1.1)* | `2,030–2,032 MiB` | `2.47–2.51 s` (`23.9–24.3 ppm`) | **`3.03 s`** / **`0.0000`** / **`100%`** | **`3.95 s`** / `0.0052` / **`100%`** | **`2.08 s`** / `0.0067` / **`100%`** | **`3.51 s`** / `0.0159` / `88.9%` |
| **`Granite-Docling-V2-500M`** *(BF16 / Apache-2.0)* | **`1,668–1,672 MiB`** | **`1.87–2.07 s`** (**`29–32 ppm`**) | `3.97 s` / **`0.0000`** / **`100%`** | `5.28 s` / **`0.0000`** / **`100%`** | `4.56 s` / **`0.0000`** / **`100%`** | `5.70 s` / `0.0072` / `88.9%` |
| **`Qwen3-VL-2B-Instruct`** *(BF16 generalist / Apache-2.0)* | `4,700 MiB` | `3.10–3.11 s` (`19.3–19.4 ppm`) | `5.36 s` / **`0.0000`** / **`100%`** | `9.06 s` / **`0.0000`** / **`100%`** | `5.61 s` / **`0.0000`** / **`100%`** | `6.84 s` / **`0.0014`** / `88.9%` |
| **`MinerU2.5-Pro-1.2B`** *(BF16 2-stage / Apache-2.0)* | `2,988–2,992 MiB` | `3.88–3.89 s` (`15.4–15.5 ppm`) | `6.26 s` / `0.0044` / **`100%`** | `7.63 s` / **`0.0000`** / **`100%`** | `10.27 s` / `0.0233` / **`100%`** | `8.06 s` / `0.0029` / `88.9%` |
| **`GLM-OCR` 0.9B** *(BF16 / MIT)* | `3,490 MiB` | `3.57–3.60 s` (`16.7 ppm`) | `4.80 s` / `0.0789` / `85.7%` | `6.19 s` / **`0.0000`** / **`100%`** | `3.99 s` / **`0.0000`** / **`100%`** | `5.99 s` / `0.1172` / `77.8%` |
| **`DeepSeek-OCR-2` 3B MoE** *(4-bit NF4 / Apache-2.0)* | `4,748–4,768 MiB` | `4.03–4.06 s` (`14.8 ppm`) | `7.77 s` / **`0.0000`** / **`100%`** | `13.38 s` / `0.0026` / **`100%`** | `7.95 s` / **`0.0000`** / **`100%`** | `10.49 s` / `0.0398` / `88.9%` |
| **`LightOnOCR-3-1B`** *(BF16 / Apache-2.0)* | `2,722–3,064 MiB` | `6.58–6.63 s` (`9.1 ppm`) | `5.51 s` / **`0.0000`** / **`100%`** | `16.27 s` / **`0.0000`** / **`100%`** | `11.61 s` / **`0.0000`** / **`100%`** | `7.53 s` / `0.0601` / `77.8%` |
| **`LightOnOCR-3-1B-grounding`** *(BF16 / Apache-2.0)* | `2,720 MiB` | — | `11.02 s` / `0.0044` / **`100%`** | `17.64 s` / `0.0831` / **`100%`** | `12.03 s` / `0.0233` / **`100%`** | `10.00 s` / `0.0420` / `88.9%` |
| **`LightOnOCR-3-0.8B`** *(BF16 + `fla` / Apache-2.0)* | `2,376–2,526 MiB` | `71.7–73.0 s` (`0.8 ppm`) | `48.75 s` / **`0.0000`** / **`100%`** | `211.83 s` / **`0.0000`** / **`100%`** | `76.37 s` / **`0.0000`** / **`100%`** | `69.76 s` / `0.0058` / **`100%`** |
| **`PaddleOCR-VL v1.8`** *(BF16+FP32 / Apache-2.0)* | `3,824–4,112 MiB` | `3.35–3.37 s` (`17.9 ppm`) | `7.31 s` / **`0.0000`** / **`100%`** | `11.09 s` / **`0.0000`** / **`100%`** | `9.58 s` / **`0.0000`** / **`100%`** | `9.55 s` / `0.3792` / `66.7%` |
| **`Granite-Docling-258M`** *(BF16 v1 / Apache-2.0)* | **`1,230–1,234 MiB`** | `2.98–9.58 s` | `8.35 s` / **`0.0000`** / **`100%`** | `9.69 s` / **`0.0000`** / **`100%`** | `11.65 s` / `0.1200` / **`100%`** | `9.10 s` / `0.3936` / `55.6%` |
| **`ocria-nano` 1.5.0** *(CPU ONNX / OpenRAIL-M)* | **`0 MiB` (CPU)** | **`1.11–1.27 s`** *(cold)* | **`1.27 s`** / `0.0015` / `85.7%` | **`1.91 s`** / **`0.0000`** / **`100%`** | **`1.12 s`** / `0.0167` / `57.1%` | **`1.27 s`** / `0.0101` / `77.8%` |

### Decision Guide: Which Model Wins on RTX 3060 6 GB?

- **Highest Possible Accuracy (`0.0000` CER / `100%` Recall on Every Category):** `Nanonets-OCR2-3B` (4-bit NF4, `3.18 GiB` VRAM, `8.4–23.7 s` hard).
- **Fastest Hard-Document GPU Parser (`<2.0 GiB` VRAM):** `Nemotron-3.5-Parse` (`2.08–3.95 s` hard, `2.47–2.51 s` parity, `192/192` ParseOK — remember to pin `transformers<5.20`).
- **Lowest VRAM & Fastest Parity Throughput (Apache-2.0):** `Granite-Docling-V2-500M` (`1.63 GiB` VRAM, `1.87–2.07 s` warm parity / `29–32 ppm`, lossless DocLang/OTSL).
- **Best General-Purpose / Multi-Task VLM (No Specialist Required):** `Qwen3-VL-2B-Instruct` (native BF16, `4.59 GiB` VRAM, `0.0000` CER on 6/7 categories + `0.0014` on `mixed_fineprint`).
- **Best Structured JSON Schema / Semantic Block Metadata:** `GLM-OCR` (`30/30` exact invoice JSON at `4.25 s`) or `MinerU2.5-Pro-1.2B` (`2.92 GiB`, semantic block classes + bounding boxes).
- **CPU-Only / Zero-GPU Deployments:** `ocria-nano` 1.5.0 (`0 MiB` VRAM, `1.1–1.9 s` cold).
