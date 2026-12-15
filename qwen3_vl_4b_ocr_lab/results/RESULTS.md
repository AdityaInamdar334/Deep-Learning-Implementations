# Qwen3-VL-4B-Instruct (4-Bit NF4) Benchmark Results & Complete 18-Lab RTX 3060 6 GB Leaderboard

**Hardware:** NVIDIA GeForce RTX 3060 Laptop GPU (`6,144 MiB` total VRAM, `5,806 MiB` usable in CUDA, Compute Capability 8.6, Driver `595.112.07`, CUDA `13.2`) · AMD Ryzen 7 5800H (16 logical CPUs) · Linux  
**Model:** `Qwen/Qwen3-VL-4B-Instruct` (`4.44B` parameters, Apache-2.0, `Qwen3VLForConditionalGeneration` quantized to 4-bit NF4 double-quantization via `bitsandbytes`, `bnb_4bit_compute_dtype=bfloat16`)  
**Runtime Stack:** Python `3.11.18`, `torch==2.15.0`, `transformers==5.27.1`, `bitsandbytes==0.51.0`, `accelerate==1.16.0`, `ziglang==0.17.1` (`zig-cc` wrapper for Triton on gcc-less Linux)  
**Total Completed Runs:** **192 / 192 (100% OK, `192 / 192` at `0.0000` Clean CER and `100.0%` Field Recall — `0` errors across the entire benchmark)**

---

## 1. Controlled Scale-vs-Precision Ablation: 4-Bit `Qwen3-VL-4B` vs. Native BF16 `Qwen3-VL-2B`

Every local ML engineer on a 6 GB GPU faces a fundamental deployment question:

> **Should you run a smaller VLM at full native precision (BF16 `2B`), or a 2× larger model from the exact same architecture family quantized to 4-bit NF4 (`4B` NF4)?**

Comparing **`Qwen3-VL-4B-Instruct` (4-bit NF4)** directly against [`Qwen3-VL-2B-Instruct` (native BF16)](../qwen3_vl_ocr_lab) under the **exact same prompt, `180 DPI` / `1600px` renderer, hardware, and 192-run benchmark** produces a decisive answer:

| Metric / Category | [`Qwen3-VL-2B-Instruct`](../qwen3_vl_ocr_lab) *(Native BF16)* | **`Qwen3-VL-4B-Instruct`** *(4-Bit NF4)* | Controlled Delta (`4B NF4` vs. `2B BF16`) |
| :--- | :--- | :--- | :--- |
| **Peak Device VRAM** | `4,700 MiB` (`4.59 GiB`) | **`3,672 MiB` (`3.59 GiB`)** | **`-1,028 MiB` (`-1.00 GiB` LESS VRAM!)** |
| **Peak PyTorch VRAM** | `4,484.4 MiB` | **`3,352.6 MiB`** | **`-1,131.8 MiB`** (`2.1 GiB` headroom left) |
| **Model Load Time** | **`3.32–3.40 s`** | `8.46–8.86 s` | `+5.2 s` (`bitsandbytes` 4-bit quantize-on-load) |
| **`parity` warm** *(90 runs)* | **`3.10–3.11 s`** (`0.0000` / `100%`, `24.4 tok/s`) | `4.86–4.95 s` (**`0.0000`** / **`100%`**, `15.4 tok/s`) | `1.58×` slower warm decode (tied `0.0000` CER) |
| **`parity` cold** *(30 runs)* | **`11.53–11.58 s`** (`0.0000` / `100%`) | `18.60–18.75 s` (**`0.0000`** / **`100%`**) | `+7.1 s` cold start (tied `0.0000` CER) |
| **`two_column`** *(18 runs)* | **`5.36 s`** / `0.0000` / `100%` (`0.0132` raw) | `8.68 s` / **`0.0000`** / **`100%`** (**`0.0000` raw!**) | **Eliminated ```` ```markdown ```` fence** (`1.62×` slower) |
| **`dense_table`** *(18 runs)* | **`9.06 s`** / `0.0000` / `100%` (`0.0857` raw) | `15.79 s` / **`0.0000`** / **`100%`** (`0.1608` raw) | Clean standalone title + aligned GFM table (`1.74×` slower) |
| **`noisy_receipt`** *(18 runs)* | **`5.61 s`** / `0.0000` / `100%` (`0.0300` raw) | `8.98 s` / **`0.0000`** / **`100%`** (**`0.0000` raw!**) | **Exact raw & clean `0.0000` CER** (`1.60×` slower) |
| **`mixed_fineprint`** *(18 runs)* | **`6.84 s`** / `0.0014` / `88.9%` (`lr → Ir`) | `10.77 s` / **`0.0000`** / **`100%`** (`0.0101` raw) | **Fixed `lr → Ir` error (`192/192` exact!)** (`1.57×` slower) |

**Engineering Verdict — Scale Beats Precision on Both VRAM and Accuracy:**
1. **Lower VRAM:** Quantizing `4B` to 4-bit NF4 uses **`1.00 GiB` less GPU memory** than unquantized `2B` BF16 (`3,672 MiB` vs. `4,700 MiB`), leaving over `2.1 GiB` of free headroom on a 6 GB RTX 3060.
2. **Higher Accuracy & Cleaner Instruction Following:** `4B` NF4 eliminates `2B` BF16's sans-serif `lr → Ir` fine-print error (`0.0014` → `0.0000` CER, `88.9%` → `100%` recall) AND stops wrapping plain documents in unwanted ```` ```markdown ```` code fences (`0.0000` **raw** CER on both `two_column` and `noisy_receipt`).
3. **Predictable Latency Tax:** The sole trade-off is a consistent **`1.57–1.74×` warm latency cost** (`15.3–20.3 tok/s` NF4 vs. `24.4–33.1 tok/s` BF16) plus `+5.2 s` on cold model load. If your latency budget allows `5–16 s/page`, **4-bit `4B` strictly beats BF16 `2B`**.

---

## 2. Measured Results (192 / 192 Exact Runs)

Auto-generated summary table: [`summary.md`](./summary.md).

### A. Hard Failure-Mode Suite (24 Scanned PDFs × 3 Repeats = 72 Warm Runs)

| Failure Mode | OK | Med Sec | P95 Sec | Pages/Min | Clean CER *(Med / Max)* | Clean Recall | Raw CER | Med Tokens | Tok/s | Peak Torch VRAM (MiB) | Peak Device VRAM (MiB) | Peak RSS (MB) |
| :--- | ---: | ---: | ---: | ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`two_column`** *(reading order)* | 18/18 | `8.680` | `8.911` | `6.9` | **`0.0000`** / `0.0000` | **`1.0000`** | **`0.0000`** | `162` | `18.6` | `3,352.6` | `3,672` | `9,028` |
| **`dense_table`** *(6-col borderless)* | 18/18 | `15.786` | `15.979` | `3.8` | **`0.0000`** / `0.0000` | **`1.0000`** | `0.1608` | `320` | `20.2` | `3,352.6` | `3,672` | `9,028` |
| **`noisy_receipt`** *(110 DPI skewed/noisy)* | 18/18 | `8.980` | `9.127` | `6.7` | **`0.0000`** / `0.0000` | **`1.0000`** | **`0.0000`** | `182` | `20.3` | `3,189.0` | `3,672` | `9,028` |
| **`mixed_fineprint`** *(math/code/7.5pt)* | 18/18 | `10.770` | `11.022` | `5.6` | **`0.0000`** / `0.0000` | **`1.0000`** | `0.0101` | `210` | `19.5` | `3,352.6` | `3,672` | `9,028` |

### B. Parity Suite (30 Synthetic Invoices: 90 Warm + 30 Cold = 120 Runs)

| Mode | Variant | OK | Med Load (s) | Med Sec | P95 Sec | Pages/Min | Clean CER *(Med / Max)* | Clean Recall | Raw CER | Med Tokens | Tok/s | Peak Device VRAM (MiB) | Peak RSS (MB) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **warm** | `digital` | 30/30 | `8.65` | `4.863` | `4.991` | `12.3` | **`0.0000`** / `0.0000` | **`1.0000`** | `0.1652` | `75` | `15.4` | `3,672` | `9,194` |
| **warm** | `scan` | 30/30 | `8.65` | `4.903` | `5.020` | `12.2` | **`0.0000`** / `0.0000` | **`1.0000`** | `0.1652` | `75` | `15.3` | `3,672` | `9,194` |
| **warm** | `degraded` | 30/30 | `8.65` | `4.945` | `5.059` | `12.1` | **`0.0000`** / `0.0000` | **`1.0000`** | `0.1652` | `77` | `15.5` | `3,672` | `9,194` |
| **cold** | `digital` | 10/10 | `8.55` | `18.680` | `19.022` | `3.2` | **`0.0000`** / `0.0000` | **`1.0000`** | `0.1652` | `75` | `13.3` | `3,672` | `9,407` |
| **cold** | `scan` | 10/10 | `8.46` | `18.603` | `18.782` | `3.2` | **`0.0000`** / `0.0000` | **`1.0000`** | `0.1652` | `75` | `13.3` | `3,672` | `9,495` |
| **cold** | `degraded` | 10/10 | `8.55` | `18.753` | `19.475` | `3.2` | **`0.0000`** / `0.0000` | **`1.0000`** | `0.1652` | `77` | `13.4` | `3,672` | `9,218` |

---

## 3. Qualitative Audit: Cleanest Markdown Formatting in the 192/192 Perfect-Zero Club

Direct inspection of `results/{parity,hard}/warm/qwen3-vl-4b-nf4/*.md` shows `Qwen3-VL-4B-Instruct` not only joins the exclusive **`192 / 192` exact `0.0000` CER club** (alongside `Qwen2.5-VL-3B-Instruct` and `Nanonets-OCR2-3B`), it produces the **cleanest raw Markdown formatting** of the three:

1. **`two_column` & `noisy_receipt` (`0.0000` RAW and Clean CER):** Unlike `Qwen3-VL-2B` (which wrapped responses in ```` ```markdown ```` fences) and `Qwen2.5-VL-3B` (which wrapped receipts in a single-column pipe table), `Qwen3-VL-4B-Instruct` emitted verbatim plain lines with exact column reading order, spacing, SKUs, dollar signs, and auth codes.
2. **`dense_table` (`0.0000` clean CER):** Unlike `Qwen2.5-VL-3B` (which folded the document title into the first pipe-table row), `Qwen3-VL-4B` kept `FY2024 Regional Revenue Breakdown Table FIN-3000` as a standalone title, rendered a padded 6-column GFM pipe table with bold `**Total**` row and `(16.7)` negative parentheses, and kept `Note: Parentheses indicate net adjustments. Audit Ref AUD-3100.` cleanly below.
3. **`mixed_fineprint` (`0.0000` clean CER, `0.0101` raw CER):** Preserved `O(n log n)`, `lr = 3e-4`, `eps = 1e-8`, `||W||_2^2`, the 4-space indented ```` ```python ```` block for `configure_kernel`, and the complete 7.5pt `LEGAL NOTICE` (`Section 14.2(b)`, `\$36,000`, `REF-5500`) across all `18/18` runs—the tiny `0.0101` raw delta is literally only the `# ` heading marker and ```` ```python ```` fence.
4. **Vision Encoder Safety Under 4-Bit Quantization:** Unlike `LFM2.5-VL-3B`'s `SigLIP2` vision tower (where `patch_embedding` is an `nn.Linear` that `bitsandbytes` silently quantizes to `uint8`, blinding the model unless explicitly skipped), `Qwen3-VL-4B`'s `patch_embed` uses `nn.Conv3d`, so default `bitsandbytes` 4-bit NF4 leaves patch projection intact in BF16 with zero vision degradation.

---

## 4. Complete 18-Lab RTX 3060 6 GB Master Leaderboard (23 Models, 4,124 Measured Runs)

Every model below was measured on the exact same **RTX 3060 Laptop 6 GB** (`5,806 MiB` usable VRAM, full AC power) and identical **30 parity invoices + 24 hard scanned PDFs** across all 18 labs (`ocr_benchmark_lab`, `lighton_ocr_lab`, `glm_ocr_lab`, `granite_docling_lab`, `deepseek_ocr_lab`, `nemotron_parse_lab`, `mineru_ocr_lab`, `qwen3_vl_ocr_lab`, `nanonets_ocr_lab`, `dolphin_ocr_lab`, `got_ocr2_lab`, `hunyuan_ocr_lab`, `firered_ocr_lab`, `qwen25_vl_ocr_lab`, `classic_ocr_lab`, `lfm25_vl_ocr_lab`, `dolphin_v2_ocr_lab`, and `qwen3_vl_4b_ocr_lab`):

| Model *(Precision / Architecture / License)* | Peak Device VRAM | Parity Warm *(s / ppm)* | `two_column` *(s / CER / Rec)* | `dense_table` *(s / CER / Rec)* | `noisy_receipt` *(s / CER / Rec)* | `mixed_fineprint` *(s / CER / Rec)* |
| :--- | ---: | :--- | :--- | :--- | :--- | :--- |
| **`Qwen2.5-VL-3B-Instruct`** *(4-bit NF4 generalist / Apache-2.0)* | `3,202–3,252 MiB` | `4.77–4.88 s` (`12.3–12.6 ppm`) | `7.55 s` / **`0.0000`** / **`100%`** | `12.26 s` / **`0.0000`** / **`100%`** | `8.60 s` / **`0.0000`** / **`100%`** | `9.74 s` / **`0.0000`** / **`100%`** |
| **`Qwen3-VL-4B-Instruct`** *(4-bit NF4 generalist / Apache-2.0)* | `3,672 MiB` | `4.86–4.95 s` (`12.1–12.3 ppm`) | `8.68 s` / **`0.0000`** / **`100%`** | `15.79 s` / **`0.0000`** / **`100%`** | `8.98 s` / **`0.0000`** / **`100%`** | `10.77 s` / **`0.0000`** / **`100%`** |
| **`Nanonets-OCR2-3B`** *(4-bit NF4 specialist / Apache-2.0)* | `3,202–3,256 MiB` | `8.86–9.56 s` (`6.3–6.8 ppm`) | `8.44 s` / **`0.0000`** / **`100%`** | `23.75 s` / **`0.0000`** / **`100%`** | `13.88 s` / **`0.0000`** / **`100%`** | `9.94 s` / **`0.0000`** / **`100%`** |
| **`ByteDance Dolphin-v2`** *(3.75B 4-bit NF4 2-stage / MIT)* | `3,202–3,254 MiB` | `8.79–8.88 s` (`6.8 ppm`)§ | `11.42 s` / **`0.0000`** / **`100%`** | `20.07 s` / **`0.0000`** / **`100%`** | `14.18 s` / `0.0233` / **`100%`** | `12.77 s` / **`0.0000`** / **`100%`** |
| **`Nemotron-3.5-Parse`** *(0.63B BF16 / OpenMDW-1.1)* | `2,030–2,032 MiB` | `2.47–2.51 s` (`23.9–24.3 ppm`) | `3.03 s` / **`0.0000`** / **`100%`** | `3.95 s` / `0.0052` / **`100%`** | **`2.08 s`** / `0.0067` / **`100%`** | `3.51 s` / `0.0159` / `88.9%` |
| **`Granite-Docling-V2-500M`** *(0.50B BF16 / Apache-2.0)* | **`1,668–1,672 MiB`** | `1.87–2.07 s` (`29–32 ppm`) | `3.97 s` / **`0.0000`** / **`100%`** | `5.28 s` / **`0.0000`** / **`100%`** | `4.56 s` / **`0.0000`** / **`100%`** | `5.70 s` / `0.0072` / `88.9%` |
| **`HunyuanOCR-1.5` (`plain`)** *(1.12B BF16 / Community)* | `2,464 MiB` | `2.36–2.38 s` (`25.2–25.5 ppm`) | `4.36 s` / **`0.0000`** / **`100%`** | `6.51 s` / **`0.0000`** / **`100%`** | `3.99 s` / **`0.0000`** / **`100%`** | `5.73 s` / `0.0304`* / `88.9%`* |
| **`Qwen3-VL-2B-Instruct`** *(2B BF16 generalist / Apache-2.0)* | `4,700 MiB` | `3.10–3.11 s` (`19.3–19.4 ppm`) | `5.36 s` / **`0.0000`** / **`100%`** | `9.06 s` / **`0.0000`** / **`100%`** | `5.61 s` / **`0.0000`** / **`100%`** | `6.84 s` / `0.0014` / `88.9%` |
| **`FireRed-OCR-2B`** *(2.13B BF16 Qwen3-VL SFT / Apache-2.0)* | `4,796 MiB` | `4.31–4.71 s` (`12.7–13.9 ppm`) | `4.67 s` / `0.0789` / `85.7%` | `12.33 s` / **`0.0000`** / **`100%`** | `5.51 s` / **`0.0000`** / **`100%`** | **`6.63 s`** / **`0.0000`** / **`100%`** |
| **`LFM2.5-VL-3B`** *(3.12B hybrid conv+attn 4-bit NF4 / LFM 1.0)* | `3,022 MiB` | `2.53–3.69 s` (`16.3–23.7 ppm`) | `5.04 s` / **`0.0000`** / **`100%`** | `7.95 s` / `0.0779`¶ / **`100%`** | `5.10 s` / **`0.0000`** / **`100%`** | `6.76 s` / `0.0043` / `77.8%` |
| **`MinerU2.5-Pro-1.2B`** *(1.2B BF16 2-stage / Apache-2.0)* | `2,988–2,992 MiB` | `3.88–3.89 s` (`15.4–15.5 ppm`) | `6.26 s` / `0.0044` / **`100%`** | `7.63 s` / **`0.0000`** / **`100%`** | `10.27 s` / `0.0233` / **`100%`** | `8.06 s` / `0.0029` / `88.9%` |
| **`GLM-OCR` 0.9B** *(0.9B BF16 / MIT)* | `3,490 MiB` | `3.57–3.60 s` (`16.7 ppm`) | `4.80 s` / `0.0789` / `85.7%` | `6.19 s` / **`0.0000`** / **`100%`** | `3.99 s` / **`0.0000`** / **`100%`** | `5.99 s` / `0.1172` / `77.8%` |
| **`DeepSeek-OCR-2` 3B MoE** *(4-bit NF4 `Free OCR.` / Apache-2.0)* | `4,748–4,768 MiB` | `4.03–4.06 s` (`14.8 ppm`) | `7.77 s` / **`0.0000`** / **`100%`** | `13.38 s` / `0.0026` / **`100%`** | `7.95 s` / **`0.0000`** / **`100%`** | `10.49 s` / `0.0398` / `88.9%` |
| **`LightOnOCR-3-1B`** *(1B BF16 / Apache-2.0)* | `2,722–3,064 MiB` | `6.58–6.63 s` (`9.1 ppm`) | `5.51 s` / **`0.0000`** / **`100%`** | `16.27 s` / **`0.0000`** / **`100%`** | `11.61 s` / **`0.0000`** / **`100%`** | `7.53 s` / `0.0601` / `77.8%` |
| **`LightOnOCR-3-1B-grounding`** *(1B BF16 / Apache-2.0)* | `2,720 MiB` | — | `11.02 s` / `0.0044` / **`100%`** | `17.64 s` / `0.0831` / **`100%`** | `12.03 s` / `0.0233` / **`100%`** | `10.00 s` / `0.0420` / `88.9%` |
| **`LightOnOCR-3-0.8B`** *(0.8B BF16 + `fla` / Apache-2.0)* | `2,376–2,526 MiB` | `71.7–73.0 s` (`0.8 ppm`) | `48.75 s` / **`0.0000`** / **`100%`** | `211.83 s` / **`0.0000`** / **`100%`** | `76.37 s` / **`0.0000`** / **`100%`** | `69.76 s` / `0.0058` / **`100%`** |
| **`ByteDance Dolphin` v1** *(0.39B FP16 2-stage / MIT)* | `1,594–3,106 MiB` | `1.23–1.43 s` (`42–49 ppm`)† | **`2.98 s`** / `0.0029` / **`100%`** | **`2.80 s`** / `0.0026` / **`100%`** | `0.92 s` / `0.5316` / `50.0%` | **`2.64 s`** / `0.0058` / `88.9%` |
| **`PaddleOCR-VL v1.8`** *(0.96B BF16+FP32 / Apache-2.0)* | `3,824–4,112 MiB` | `3.35–3.37 s` (`17.9 ppm`) | `7.31 s` / **`0.0000`** / **`100%`** | `11.09 s` / **`0.0000`** / **`100%`** | `9.58 s` / **`0.0000`** / **`100%`** | `9.55 s` / `0.3792` / `66.7%` |
| **`GOT-OCR-2.0` (`plain`)** *(0.56B BF16 / Apache-2.0)* | `4,264–4,282 MiB` | `1.39–1.49 s` (`40–43 ppm`)† | `3.16 s` / **`0.0000`** / **`100%`** | `4.26 s` / `0.2539` / **`100%`** | `3.57 s` / `0.0800` / `14.3%`‡ | `17.43 s` / `2.4370` / `77.8%` |
| **`Granite-Docling-258M`** *(0.26B BF16 v1 / Apache-2.0)* | **`1,230–1,234 MiB`** | `2.98–9.58 s` | `8.35 s` / **`0.0000`** / **`100%`** | `9.69 s` / **`0.0000`** / **`100%`** | `11.65 s` / `0.1200` / **`100%`** | `9.10 s` / `0.3936` / `55.6%` |
| **`ocria-nano` 1.5.0** *(CPU ONNX / OpenRAIL-M)* | **`0 MiB` (CPU)** | `1.11–1.27 s` *(cold)* | **`1.27 s`** / `0.0015` / `85.7%` | `1.91 s` / **`0.0000`** / **`100%`** | `1.12 s` / `0.0167` / `57.1%` | **`1.27 s`** / `0.0101` / `77.8%` |
| **`RapidOCR` PP-OCRv4** *(Classic CPU ONNX / Apache-2.0)* | **`0 MiB` (CPU)** | `1.09–1.11 s` (`54–55 ppm`) | `1.48 s` / `0.6284`# / `100%` | **`1.45 s`** / **`0.0000`** / **`100%`** | **`0.87 s`** / **`0.0000`** / **`100%`** | `1.49 s` / `0.0051` / `88.9%` |
| **`EasyOCR` CRAFT+CRNN** *(Classic GPU FP32 / Apache-2.0)* | `2,778 MiB` | **`0.59–0.61 s`** (**`98–101 ppm`**) | `0.92 s` / `0.6272`# / `100%` | `0.91 s` / `0.0169` / **`100%`** | `0.48 s` / `0.0501` / `64.3%` | `0.94 s` / `0.0405` / `55.6%` |

\* *`HunyuanOCR-1.5` (`plain`) made zero true transcription errors on `mixed_fineprint`; its `0.0304` CER reflects valid LaTeX math wrapping.*  
† *`Dolphin` v1 (`0.06–0.42` parity CER) and `GOT-OCR-2.0` (`0.21–0.50` parity CER) hit `40–49 ppm` on parity with significant layout/table errors.*  
‡ *`GOT-OCR-2.0` in `format=True` mode jumped to `100%` recall (`0.0334` CER, `3.39 s`) on `noisy_receipt`.*  
§ *`Dolphin-v2` scored `0.0000` median parity CER (`25/30` invoices exact) but suffered Stage-1 table-crop truncation on `5/30` sparse borderless parity invoices (`0.026–0.052` mean CER).*  
¶ *`LFM2.5-VL-3B` transcribed every `dense_table` cell with `100%` recall; its `0.0779` clean CER comes solely from Markdown alignment colons (`:---:`) surviving markdown normalization.*  
\# *Classic det+rec engines (`RapidOCR`, `EasyOCR`) lack 2D layout reading order, interleaving left and right columns line-by-line on `two_column` (`~0.63` CER).*

---

## 5. Final Pareto Frontier (6 GB Consumer GPU & CPU)

1. **The `192/192` Perfect-Zero Accuracy Champions (`0.0000` CER across all 7 categories):**
   - **Fastest `192/192` Exact:** **`Qwen2.5-VL-3B-Instruct` (4-bit NF4)** — `3,252 MiB` VRAM, `4.77–4.88 s` parity, `7.55–12.26 s` hard.
   - **Cleanest Markdown + `192/192` Exact:** **`Qwen3-VL-4B-Instruct` (4-bit NF4)** — `3,672 MiB` VRAM (`1.0 GiB` less than BF16 `2B`!), `4.86–4.95 s` parity, `8.68–15.79 s` hard, `0.0000` raw CER on `two_column` and `noisy_receipt`.
   - **Richest Semantic HTML + `192/192` Exact:** **`Nanonets-OCR2-3B` (4-bit NF4)** — `3,256 MiB` VRAM, clean `<table><thead>` + semantic tags (`<img>`/`<watermark>`).
2. **Fastest Reliable GPU Hard-Suite Parser (`<2.1 GiB` VRAM):** **`Nemotron-3.5-Parse`** (`2,032 MiB`, `2.08–3.95 s` hard, `192/192` ParseOK — pin `transformers<5.20`).
3. **Lowest-VRAM & Fastest Accurate Parity GPU Model (Apache-2.0):** **`Granite-Docling-V2-500M`** (`1,672 MiB`, `1.87–2.07 s` warm parity / `29–32 ppm`, lossless DocLang XML).
4. **Fastest 4-Bit Non-Transformer VLM (Hybrid Conv+Attention):** **`LFM2.5-VL-3B` (4-bit NF4)** (`3,022 MiB`, `29.8–32.3 tok/s` — `1.5×` faster decode than 4-bit `Qwen2.5-VL-3B` / `Qwen3-VL-4B` and `10×` faster than Qwen3.5 DeltaNet, `0.0000` CER on parity, `two_column`, and `noisy_receipt`; skip `SigLIP2` `patch_embedding` during 4-bit quantization!).
5. **Best Grounded 2D Bounding Boxes on Complex Layouts:** **`Dolphin-v2`** (`3,254 MiB`, `0.0000` CER on `two_column`/`dense_table`/`mixed_fineprint`, `100%` receipt recall) or **`MinerU2.5-Pro-1.2B`** (`2,992 MiB`, `0.0000` parity CER, faster on tables).
6. **Zero-GPU CPU Champions:** **`RapidOCR` PP-OCRv4** (`0 MiB` VRAM, `0.87–1.49 s`, `0.0000` CER on `dense_table` & `noisy_receipt` — beats GPU `EasyOCR` in accuracy at zero VRAM) for single-column documents; **`ocria-nano` 1.5.0** (`0 MiB` VRAM, `1.27 s`) when CPU two-column reading order is mandatory.
