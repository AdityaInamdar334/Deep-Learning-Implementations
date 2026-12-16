# InternVL3.5-2B-HF (Native BF16) Benchmark Results — RTX 3060 6 GB

**Hardware:** NVIDIA GeForce RTX 3060 Laptop GPU (`6,144 MiB` total VRAM, `5,806 MiB` usable in CUDA, Compute Capability 8.6, Driver `595.112.07`, CUDA `13.2`) · AMD Ryzen 7 5800H (16 logical CPUs) · Linux  
**Model:** `OpenGVLab/InternVL3_5-2B-HF` (`2B` parameters, `4.37 GiB` safetensors, Apache-2.0, native Hugging Face `InternVLForConditionalGeneration`: `InternViT-300M` dynamic `448×448` multi-tile encoder + `Qwen3-1.7B` decoder, native BF16 — zero quantization)  
**Runtime Stack:** Python `3.11.18`, `torch==2.15.0`, `transformers==5.27.1`, `accelerate==1.16.0`, `ziglang==0.17.1` (`zig-cc` wrapper for Triton on gcc-less Linux)  
**Total Completed Runs:** **192 / 192 (100% OK, `174 / 192` at exact `0.0000` Clean CER and `100.0%` Field Recall)**

---

## 1. Controlled Vision-Encoder Ablation: Dynamic Tiling (`InternVL3.5-2B`) vs. Native-Resolution ViT (`Qwen3-VL-2B`)

Both `OpenGVLab/InternVL3_5-2B-HF` and [`Qwen/Qwen3-VL-2B-Instruct`](../qwen3_vl_ocr_lab) run in **native BF16** (zero quantization), share a **`Qwen3` ~1.7B LLM decoder**, and were tested under the **exact same 3-sentence OCR prompt, `180 DPI` / `1600px` renderer, and RTX 3060 6 GB GPU**. The defining architectural difference is how each encodes high-resolution document pages:

| Metric / Category | [`Qwen3-VL-2B-Instruct`](../qwen3_vl_ocr_lab) *(Native-Res ViT, BF16)* | **`InternVL3_5-2B-HF`** *(Dynamic `448×448` Tiling, BF16)* | Controlled Delta |
| :--- | :--- | :--- | :--- |
| **Peak Device VRAM** | **`4,700 MiB`** (`4.59 GiB`) | `5,308 MiB` (`5.18 GiB`) | **`+608 MiB` higher VRAM** (`498 MiB` left on 6 GB) |
| **Peak PyTorch VRAM** | **`4,484.4 MiB`** | `5,077.7 MiB` | `+593.3 MiB` tile activation overhead |
| **Model Load Time** | **`3.32–3.40 s`** | `6.46–6.69 s` | `+3.2 s` cold load overhead |
| **`parity` warm** *(90 runs)* | `3.10–3.11 s` (`0.0000` / `100%`) | **`3.09–3.10 s`** (`0.0000` / `100%`) | **Tied** (`19.3–19.4 ppm`, `0/90` errors each) |
| **`parity` cold** *(30 runs)* | **`11.53–11.58 s`** (`0.0000` / `100%`) | `14.50–14.66 s` (`0.0000` / `100%`) | `+3.0 s` slower cold start |
| **`two_column`** *(18 runs)* | **`5.36 s`** / `0.0000` / `100%` | `5.65 s` / **`0.0000`** / **`100%`** | Tied `0.0000` CER (`+5%` slower) |
| **`dense_table`** *(18 runs)* | **`9.06 s`** / `0.0000` / `100%` | `10.44 s` / **`0.0000`** / **`100%`** | Tied `0.0000` CER (`+15%` slower) |
| **`noisy_receipt`** *(18 runs)* | **`5.61 s`** / `0.0000` / `100%` | `5.87 s` / **`0.0000`** / **`100%`** | Tied `0.0000` CER (`+5%` slower) |
| **`mixed_fineprint`** *(18 runs)* | **`6.84 s`** / **`0.0014`** / `88.9%` (`lr → Ir`) | `7.46 s` / `0.0072` / `88.9%` (`lr → Ir`) | Both hit exact same sans-serif `lr → Ir` error |

**Engineering Takeaway:** On a 6 GB GPU, **dynamic `448×448` tiling (`InternViT-300M`) ties native-resolution ViT (`Qwen3-VL-2B`) on accuracy (`174/192` exact each)**—including matching `0.0000` CER on parity, two-column prose, dense 6-column tables, and noisy receipts—but pays a **`+608 MiB` VRAM penalty (`5,308` vs. `4,700 MiB`)** and **`5–15%` higher hard-page latency**, leaving less than `500 MiB` of VRAM headroom on a 6 GB card.

---

## 2. Measured Results (192 / 192 Runs)

Auto-generated summary table: [`summary.md`](./summary.md).

### A. Hard Failure-Mode Suite (24 Scanned PDFs × 3 Repeats = 72 Warm Runs)

| Failure Mode | OK | Med Sec | P95 Sec | Pages/Min | Clean CER *(Med / Max)* | Clean Recall | Raw CER | Med Tokens | Tok/s | Peak Torch VRAM (MiB) | Peak Device VRAM (MiB) | Peak RSS (MB) |
| :--- | ---: | ---: | ---: | ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`two_column`** *(reading order)* | 18/18 | `5.649` | `5.973` | `10.6` | **`0.0000`** / `0.0000` | **`1.0000`** | `0.0132` | `160` | `28.2` | `5,077.7` | `5,308` | `5,066` |
| **`dense_table`** *(6-col borderless)* | 18/18 | `10.442` | `10.907` | `5.7` | **`0.0000`** / `0.0000` | **`1.0000`** | `0.1837` | `327` | `31.5` | `5,077.7` | `5,308` | `5,066` |
| **`noisy_receipt`** *(110 DPI skewed/noisy)* | 18/18 | `5.873` | `6.179` | `10.2` | **`0.0000`** / `0.0000` | **`1.0000`** | `0.0300` | `187` | `31.7` | `4,805.9` | `5,308` | `5,066` |
| **`mixed_fineprint`** *(math/code/7.5pt)* | 18/18 | `7.462` | `7.760` | `8.0` | `0.0072` / `0.0072` | `0.8889` | `0.0232` | `219` | `29.3` | `5,077.7` | `5,308` | `5,066` |

### B. Parity Suite (30 Synthetic Invoices: 90 Warm + 30 Cold = 120 Runs)

| Mode | Variant | OK | Med Load (s) | Med Sec | P95 Sec | Pages/Min | Clean CER *(Med / Max)* | Clean Recall | Raw CER | Med Tokens | Tok/s | Peak Device VRAM (MiB) | Peak RSS (MB) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **warm** | `digital` | 30/30 | `6.69` | `3.103` | `3.183` | `19.3` | **`0.0000`** / `0.0000` | **`1.0000`** | `0.0783` | `68` | `21.9` | `5,306` | `4,735` |
| **warm** | `scan` | 30/30 | `6.69` | `3.086` | `3.183` | `19.4` | **`0.0000`** / `0.0000` | **`1.0000`** | `0.0783` | `68` | `22.0` | `5,306` | `4,735` |
| **warm** | `degraded` | 30/30 | `6.69` | `3.101` | `3.220` | `19.4` | **`0.0000`** / `0.0000` | **`1.0000`** | `0.0783` | `69` | `22.2` | `5,306` | `4,735` |
| **cold** | `digital` | 10/10 | `6.58` | `14.659` | `15.153` | `4.1` | **`0.0000`** / `0.0000` | **`1.0000`** | `0.0783` | `68` | `18.0` | `5,306` | `5,245` |
| **cold** | `scan` | 10/10 | `6.56` | `14.560` | `14.838` | `4.1` | **`0.0000`** / `0.0000` | **`1.0000`** | `0.0783` | `68` | `18.1` | `5,306` | `5,258` |
| **cold** | `degraded` | 10/10 | `6.46` | `14.497` | `14.598` | `4.1` | **`0.0000`** / `0.0000` | **`1.0000`** | `0.0783` | `69` | `18.2` | `5,306` | `5,102` |

---

## 3. Qualitative Error Audit

Direct inspection of outputs in `results/{parity,hard}/warm/internvl3.5-2b-bf16/*.md`:

1. **Zero Errors Across `parity`, `two_column`, `dense_table`, and `noisy_receipt` (`174 / 174` Exact Runs):**
   - `parity` (`0.0000` clean CER, `0.0783` raw CER): Produced ultra-compact 68-token space-aligned invoices wrapped in a ```` ```markdown ```` fence across digital, scanned, and 85 DPI degraded pages.
   - `two_column` & `noisy_receipt` (`0.0000` clean CER): Exact reading order with clean `#`/`##` Markdown headings on two-column briefs, and exact SKU/quantity/dollar/tax/auth-code transcription on 110 DPI skewed receipts.
   - `dense_table` (`0.0000` clean CER): Clean standalone `#` heading, well-aligned 6-column GFM pipe table with bold `**Total**` row and `(16.7)` negative parentheses, and italicized `*Note: ... Audit Ref AUD-3100.*`.
2. **`mixed_fineprint` (`0.0072` clean CER, `88.9%` recall — `18/18` identical):**
   - Preserved `O(n log n)`, `eps = 1e-8`, `||W||_2^2`, the 4-space indented ```` ```python ```` block (`lr=3e-4` read correctly in monospace!), and the full 7.5pt `LEGAL NOTICE` (`Section 14.2(b)`, `\$36,000`, `REF-5500`).
   - Its only real character error across all 192 runs was the exact same sans-serif `lr = 3e-4` → `Ir = 3e-4` glyph ambiguity observed in `Qwen3-VL-2B-Instruct` (plus minor bold punctuation spacing around `**Complexity and Convergence**:`).
3. **Formatting Quirk:** Like `Qwen3-VL-2B-Instruct`, `InternVL3_5-2B-HF` wrapped `parity`, `two_column`, `dense_table`, and `noisy_receipt` outputs inside an outer ```` ```markdown ... ``` ```` fence despite the prompt requesting raw Markdown only.
