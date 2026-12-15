# Qwen2.5-VL-3B-Instruct (4-Bit NF4) Benchmark Results & Complete 14-Lab RTX 3060 6 GB Leaderboard

**Hardware:** NVIDIA GeForce RTX 3060 Laptop GPU (`6,144 MiB` total VRAM, `5,806 MiB` usable in CUDA, Compute Capability 8.6, Driver `595.112.07`, CUDA `13.2`) · AMD Ryzen 7 5800H (16 logical CPUs) · Linux  
**Model:** `Qwen/Qwen2.5-VL-3B-Instruct` (`3.75B` parameters, `7.52 GB` BF16 safetensors, Apache-2.0, `Qwen2_5_VLForConditionalGeneration` quantized to 4-bit NF4 double-quantization via `bitsandbytes`, `bnb_4bit_compute_dtype=bfloat16`)  
**Runtime Stack:** Python `3.11.18`, `torch==2.15.0+cu132`, `transformers==5.27.1`, `bitsandbytes==0.51.0`, `ziglang==0.17.1` (`zig-cc` wrapper for Triton on gcc-less Linux)  
**Total Completed Runs:** **192 / 192 (100% OK, 192 / 192 at `0.0000` Clean CER and `100.0%` Field Recall)**

---

## 1. Headline Result: Base `Qwen2.5-VL-3B` (4-Bit NF4) Ties `Nanonets-OCR2-3B` at `192/192` Exact — and Runs `1.6–2.0×` Faster!

Because our Wave-2 accuracy champion [`nanonets/Nanonets-OCR2-3B`](../nanonets_ocr_lab) is fine-tuned directly on **`Qwen/Qwen2.5-VL-3B-Instruct`**, benchmarking the base model under the **exact same 4-bit NF4 quantization, `180 DPI` / `1600px` rendering, and RTX 3060 6 GB GPU** delivers a **100% controlled specialist-vs-generalist ablation**:

| Category | Base `Qwen2.5-VL-3B-Instruct` *(4-bit NF4, `3,202–3,252 MiB`)* | Specialist `Nanonets-OCR2-3B` *(4-bit NF4, `3,202–3,256 MiB`)* | Controlled Delta |
| :--- | :--- | :--- | :--- |
| `parity` warm (`90` runs) | **`4.77–4.88 s`** (`0.0000` CER, `100%`, `77` tok GFM) | `8.86–9.56 s` (`0.0000` CER, `100%`, `200` tok HTML) | **Base 1.94× faster** (tied `0.0000` CER) |
| `parity` cold (`30` runs) | **`17.25–17.35 s`** (`0.0000` CER, `100%`) | `22.58–22.93 s` (`0.0000` CER, `100%`) | **Base 5.5 s faster** (tied `0.0000` CER) |
| `two_column` (`18` runs) | **`7.55 s`** / **`0.0000`** / **`100%`** (`0.000` raw) | `8.44 s` / **`0.0000`** / **`100%`** (`0.006` raw) | **Base 11% faster** (tied `0.0000` CER) |
| `dense_table` (`18` runs) | **`12.26 s`** / **`0.0000`** / **`100%`** (`278` tok GFM) | `23.75 s` / **`0.0000`** / **`100%`** (`579` tok HTML) | **Base 1.94× faster** (half the output tokens!) |
| `noisy_receipt` (`18` runs) | **`8.60 s`** / **`0.0000`** / **`100%`** (`196` tok) | `13.88 s` / **`0.0000`** / **`100%`** (`334` tok HTML) | **Base 1.61× faster** (tied `0.0000` CER) |
| `mixed_fineprint` (`18` runs) | **`9.74 s`** / **`0.0000`** / **`100%`** (`209` tok) | `9.94 s` / **`0.0000`** / **`100%`** (`212` tok) | **Base 2% faster** (tied `0.0000` CER) |

**What Specialist Fine-Tuning Actually Buys Here (Qualitative Audit):**
- On **verbatim text transcription and key-field extraction**, base `Qwen2.5-VL-3B-Instruct` (4-bit NF4) matched `Nanonets-OCR2-3B` with **`nonzero_cer = 0` across all 192 runs** while running **1.6–2.0× faster** on tables and receipts because compact Markdown uses half the tokens of pretty-printed HTML.
- Where `Nanonets-OCR2-3B` earns its fine-tuning is **semantic layout formatting**: base `Qwen2.5-VL-3B` folded the title line into the first pipe-table row on `dense_table` and wrapped `noisy_receipt` in a single-column Markdown table, whereas `Nanonets-OCR2-3B` emitted proper `#` headings, clean multi-column `<table><thead>...<tbody>` HTML, and supports semantic `<img>`/`<watermark>`/`<page_number>` tags.

---

## 2. Measured Results (192 / 192 Exact Runs)

Auto-generated summary table: [`summary.md`](./summary.md).

### A. Hard Failure-Mode Suite (24 Scanned PDFs × 3 Repeats = 72 Warm Runs)

| Failure Mode | OK | Med Sec | Pages/Min | Clean CER | Clean Recall | Raw CER | Tok/s | Peak Torch VRAM (MiB) | Peak Device VRAM (MiB) | Peak RSS (MB) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`two_column`** *(reading order)* | 18/18 | `7.551` | `7.9` | **`0.0000`** | **`1.0000`** | **`0.0000`** | `20.1` | `2,749.3` | `3,252` | `7,686` |
| **`dense_table`** *(6-col borderless)* | 18/18 | `12.255` | `4.9` | **`0.0000`** | **`1.0000`** | `0.0104` | `22.7` | `2,749.3` | `3,252` | `7,686` |
| **`noisy_receipt`** *(110 DPI skewed/noisy)* | 18/18 | `8.598` | `7.0` | **`0.0000`** | **`1.0000`** | `0.0133` | `22.9` | `2,605.7` | `3,252` | `7,686` |
| **`mixed_fineprint`** *(math/code/7.5pt)* | 18/18 | `9.741` | `6.2` | **`0.0000`** | **`1.0000`** | `0.0101` | `21.5` | `2,749.3` | `3,252` | `7,686` |

### B. Parity Suite (30 Synthetic Invoices: 90 Warm + 30 Cold = 120 Runs)

| Mode | Variant | OK | Med Sec | Pages/Min | Med Load (s) | Clean CER | Clean Recall | Raw CER | Tok/s | Peak Device VRAM (MiB) | Peak RSS (MB) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **warm** | `digital` | 30/30 | `4.831` | `12.4` | `7.42` | **`0.0000`** | **`1.0000`** | `0.1652` | `15.7` | `3,202` | `7,875` |
| **warm** | `scan` | 30/30 | `4.876` | `12.3` | `7.42` | **`0.0000`** | **`1.0000`** | `0.1652` | `15.5` | `3,202` | `7,875` |
| **warm** | `degraded` | 30/30 | `4.767` | `12.6` | `7.42` | **`0.0000`** | **`1.0000`** | `0.1565` | `15.5` | `3,202` | `7,875` |
| **cold** | `digital` | 10/10 | `17.321` | `3.5` | `7.38` | **`0.0000`** | **`1.0000`** | `0.1652` | `13.9` | `3,202` | `7,956` |
| **cold** | `scan` | 10/10 | `17.352` | `3.5` | `7.38` | **`0.0000`** | **`1.0000`** | `0.1652` | `13.8` | `3,202` | `7,975` |
| **cold** | `degraded` | 10/10 | `17.246` | `3.5` | `7.38` | **`0.0000`** | **`1.0000`** | `0.1565` | `13.6` | `3,202` | `7,956` |

---

## 3. Complete 14-Lab RTX 3060 6 GB Master Leaderboard (18 Models, 3,164 Measured Runs)

Every model evaluated on the exact same **RTX 3060 Laptop 6 GB** (`5,806 MiB` usable VRAM, full AC power) and identical **30 parity invoices + 24 hard scanned PDFs** across all 14 labs (`ocr_benchmark_lab`, `lighton_ocr_lab`, `glm_ocr_lab`, `granite_docling_lab`, `deepseek_ocr_lab`, `nemotron_parse_lab`, `mineru_ocr_lab`, `qwen3_vl_ocr_lab`, `nanonets_ocr_lab`, `dolphin_ocr_lab`, `got_ocr2_lab`, `hunyuan_ocr_lab`, `firered_ocr_lab`, and `qwen25_vl_ocr_lab`):

| Model *(Precision / Architecture / License)* | Peak Device VRAM | Parity Warm *(s / ppm)* | `two_column` *(s / CER / Rec)* | `dense_table` *(s / CER / Rec)* | `noisy_receipt` *(s / CER / Rec)* | `mixed_fineprint` *(s / CER / Rec)* |
| :--- | ---: | :--- | :--- | :--- | :--- | :--- |
| **`Qwen2.5-VL-3B-Instruct`** *(4-bit NF4 generalist / Apache-2.0)* | `3,202–3,252 MiB` | `4.77–4.88 s` (`12.3–12.6 ppm`) | `7.55 s` / **`0.0000`** / **`100%`** | `12.26 s` / **`0.0000`** / **`100%`** | `8.60 s` / **`0.0000`** / **`100%`** | `9.74 s` / **`0.0000`** / **`100%`** |
| **`Nanonets-OCR2-3B`** *(4-bit NF4 specialist / Apache-2.0)* | `3,202–3,256 MiB` | `8.86–9.56 s` (`6.3–6.8 ppm`) | `8.44 s` / **`0.0000`** / **`100%`** | `23.75 s` / **`0.0000`** / **`100%`** | `13.88 s` / **`0.0000`** / **`100%`** | `9.94 s` / **`0.0000`** / **`100%`** |
| **`Nemotron-3.5-Parse`** *(0.63B BF16 / OpenMDW-1.1)* | `2,030–2,032 MiB` | `2.47–2.51 s` (`23.9–24.3 ppm`) | `3.03 s` / **`0.0000`** / **`100%`** | `3.95 s` / `0.0052` / **`100%`** | **`2.08 s`** / `0.0067` / **`100%`** | `3.51 s` / `0.0159` / `88.9%` |
| **`Granite-Docling-V2-500M`** *(0.50B BF16 / Apache-2.0)* | **`1,668–1,672 MiB`** | `1.87–2.07 s` (`29–32 ppm`) | `3.97 s` / **`0.0000`** / **`100%`** | `5.28 s` / **`0.0000`** / **`100%`** | `4.56 s` / **`0.0000`** / **`100%`** | `5.70 s` / `0.0072` / `88.9%` |
| **`HunyuanOCR-1.5` (`plain`)** *(1.12B BF16 / Community)* | `2,464 MiB` | `2.36–2.38 s` (`25.2–25.5 ppm`) | `4.36 s` / **`0.0000`** / **`100%`** | `6.51 s` / **`0.0000`** / **`100%`** | `3.99 s` / **`0.0000`** / **`100%`** | `5.73 s` / `0.0304`* / `88.9%`* |
| **`Qwen3-VL-2B-Instruct`** *(2B BF16 generalist / Apache-2.0)* | `4,700 MiB` | `3.10–3.11 s` (`19.3–19.4 ppm`) | `5.36 s` / **`0.0000`** / **`100%`** | `9.06 s` / **`0.0000`** / **`100%`** | `5.61 s` / **`0.0000`** / **`100%`** | `6.84 s` / `0.0014` / `88.9%` |
| **`FireRed-OCR-2B`** *(2.13B BF16 Qwen3-VL SFT / Apache-2.0)* | `4,796 MiB` | `4.31–4.71 s` (`12.7–13.9 ppm`) | `4.67 s` / `0.0789` / `85.7%` | `12.33 s` / **`0.0000`** / **`100%`** | `5.51 s` / **`0.0000`** / **`100%`** | **`6.63 s`** / **`0.0000`** / **`100%`** |
| **`MinerU2.5-Pro-1.2B`** *(1.2B BF16 2-stage / Apache-2.0)* | `2,988–2,992 MiB` | `3.88–3.89 s` (`15.4–15.5 ppm`) | `6.26 s` / `0.0044` / **`100%`** | `7.63 s` / **`0.0000`** / **`100%`** | `10.27 s` / `0.0233` / **`100%`** | `8.06 s` / `0.0029` / `88.9%` |
| **`GLM-OCR` 0.9B** *(0.9B BF16 / MIT)* | `3,490 MiB` | `3.57–3.60 s` (`16.7 ppm`) | `4.80 s` / `0.0789` / `85.7%` | `6.19 s` / **`0.0000`** / **`100%`** | `3.99 s` / **`0.0000`** / **`100%`** | `5.99 s` / `0.1172` / `77.8%` |
| **`DeepSeek-OCR-2` 3B MoE** *(4-bit NF4 `Free OCR.` / Apache-2.0)* | `4,748–4,768 MiB` | `4.03–4.06 s` (`14.8 ppm`) | `7.77 s` / **`0.0000`** / **`100%`** | `13.38 s` / `0.0026` / **`100%`** | `7.95 s` / **`0.0000`** / **`100%`** | `10.49 s` / `0.0398` / `88.9%` |
| **`LightOnOCR-3-1B`** *(1B BF16 / Apache-2.0)* | `2,722–3,064 MiB` | `6.58–6.63 s` (`9.1 ppm`) | `5.51 s` / **`0.0000`** / **`100%`** | `16.27 s` / **`0.0000`** / **`100%`** | `11.61 s` / **`0.0000`** / **`100%`** | `7.53 s` / `0.0601` / `77.8%` |
| **`LightOnOCR-3-1B-grounding`** *(1B BF16 / Apache-2.0)* | `2,720 MiB` | — | `11.02 s` / `0.0044` / **`100%`** | `17.64 s` / `0.0831` / **`100%`** | `12.03 s` / `0.0233` / **`100%`** | `10.00 s` / `0.0420` / `88.9%` |
| **`LightOnOCR-3-0.8B`** *(0.8B BF16 + `fla` / Apache-2.0)* | `2,376–2,526 MiB` | `71.7–73.0 s` (`0.8 ppm`) | `48.75 s` / **`0.0000`** / **`100%`** | `211.83 s` / **`0.0000`** / **`100%`** | `76.37 s` / **`0.0000`** / **`100%`** | `69.76 s` / `0.0058` / **`100%`** |
| **`ByteDance Dolphin`** *(0.39B FP16 2-stage / MIT)* | `1,594–3,106 MiB` | **`1.23–1.43 s`** (**`42–49 ppm`**)† | **`2.98 s`** / `0.0029` / **`100%`** | **`2.80 s`** / `0.0026` / **`100%`** | `0.92 s` / `0.5316` / `50.0%` | **`2.64 s`** / `0.0058` / `88.9%` |
| **`PaddleOCR-VL v1.8`** *(0.96B BF16+FP32 / Apache-2.0)* | `3,824–4,112 MiB` | `3.35–3.37 s` (`17.9 ppm`) | `7.31 s` / **`0.0000`** / **`100%`** | `11.09 s` / **`0.0000`** / **`100%`** | `9.58 s` / **`0.0000`** / **`100%`** | `9.55 s` / `0.3792` / `66.7%` |
| **`GOT-OCR-2.0` (`plain`)** *(0.56B BF16 / Apache-2.0)* | `4,264–4,282 MiB` | `1.39–1.49 s` (`40–43 ppm`)† | `3.16 s` / **`0.0000`** / **`100%`** | `4.26 s` / `0.2539` / **`100%`** | `3.57 s` / `0.0800` / `14.3%`‡ | `17.43 s` / `2.4370` / `77.8%` |
| **`Granite-Docling-258M`** *(0.26B BF16 v1 / Apache-2.0)* | **`1,230–1,234 MiB`** | `2.98–9.58 s` | `8.35 s` / **`0.0000`** / **`100%`** | `9.69 s` / **`0.0000`** / **`100%`** | `11.65 s` / `0.1200` / **`100%`** | `9.10 s` / `0.3936` / `55.6%` |
| **`ocria-nano` 1.5.0** *(CPU ONNX / OpenRAIL-M)* | **`0 MiB` (CPU)** | **`1.11–1.27 s`** *(cold)* | **`1.27 s`** / `0.0015` / `85.7%` | **`1.91 s`** / **`0.0000`** / **`100%`** | **`1.12 s`** / `0.0167` / `57.1%` | **`1.27 s`** / `0.0101` / `77.8%` |

\* *`HunyuanOCR-1.5` (`plain`) made zero true transcription errors on `mixed_fineprint`; its `0.0304` CER reflects valid LaTeX `$ O(n \log n) $` math wrapping.*  
† *`Dolphin` (`0.06–0.42` parity CER) and `GOT-OCR-2.0` (`0.21–0.50` parity CER) achieved `40–49 ppm` on parity invoices with significant layout/table errors; fastest `0.0000`-CER parity GPU models are `Granite-Docling-V2-500M` (`1.87 s`), `HunyuanOCR-1.5` (`2.36 s`), and `Nemotron-3.5-Parse` (`2.47 s`).*  
‡ *`GOT-OCR-2.0` in `format=True` mode jumped to `100%` recall (`0.0334` CER, `3.39 s`) on `noisy_receipt`.*

---

## 4. Pareto Frontier: Picking the Right Model on a 6 GB Consumer GPU

1. **Best Overall Accuracy + Speed at `0.0000` CER (`192/192` Exact across ALL 7 Categories):** **`Qwen2.5-VL-3B-Instruct` (4-bit NF4)** (`3.18 GiB` VRAM, `4.8 s` parity, `7.6–12.3 s` hard) — or **`Nanonets-OCR2-3B` (4-bit NF4)** (`192/192` exact, `3.18 GiB`) if you need clean semantic HTML `<table>` / `<img>` / `<watermark>` tags.
2. **Fastest Reliable GPU Hard-Suite Parser (`<2.0 GiB` VRAM):** **`Nemotron-3.5-Parse`** (`2.03 GiB` VRAM, `2.08–3.95 s` hard, `2.47–2.51 s` parity, `192/192` ParseOK — pin `transformers<5.20`).
3. **Lowest-VRAM & Fastest Accurate Parity Throughput (Apache-2.0):** **`Granite-Docling-V2-500M`** (`1.63 GiB` VRAM, `1.87–2.07 s` warm parity / `29–32 ppm`, lossless DocLang/OTSL XML).
4. **Best ~1B All-Rounder & Fastest Exact Cold-Start GPU VLM:** **`HunyuanOCR-1.5` (`plain`)** (`2.41 GiB` VRAM, `9.65 s` cold parity, `2.36 s` warm parity, zero true transcription errors across 192 runs).
5. **Fastest 100%-Exact Fine-Print / Technical Parser:** **`FireRed-OCR-2B`** (`4.68 GiB` native BF16, `6.63 s` at `0.0000` raw & clean CER on `mixed_fineprint`).
6. **Best Structured JSON Schema / Semantic Block Metadata:** **`GLM-OCR`** (`30/30` exact invoice JSON at `4.25 s`) & **`MinerU2.5-Pro-1.2B`** (`2.92 GiB`, semantic block classes + bounding boxes).
7. **CPU-Only / Zero-GPU Deployments:** **`ocria-nano` 1.5.0** (`0 MiB` VRAM, `1.1–1.9 s` cold).
