# Tencent HunyuanOCR-1.5 (1.12B) Benchmark Results — RTX 3060 6 GB

**Hardware:** NVIDIA GeForce RTX 3060 Laptop GPU (`6,144 MiB` total VRAM, `5,806 MiB` usable in CUDA, Compute Capability 8.6, Driver `595.112.07`, CUDA `13.2`) · AMD Ryzen 7 5800H (16 logical CPUs) · Linux  
**Model:** `tencent/HunyuanOCR` (`HunyuanOCR-1.5` root weights, `1.12B` parameters, `2.25 GB` safetensors, `HunYuanVLForConditionalGeneration`, native BF16)  
**Runtime Stack:** Python `3.11.18`, `torch==2.15.0+cu132`, `transformers==5.27.1`  
**Total Completed Runs:** **216 / 216 (100% OK: 192 `plain` + 24 `parse`)**

---

## 1. Headline Finding: A Massive Prompt Trap Inside Official `HunyuanOCR-1.5`

`tencent/HunyuanOCR` ships two official prompts in its README:
- **`parse` (README snippet 0):** *"提取文档图片中正文的所有信息用markdown格式表示，其中页眉、页脚部分忽略，表格用html格式表达，文档中公式用latex格式表示，按照阅读顺序组织进行解析。"* (Explicitly instructs the model to ignore headers & footers and convert formulas to LaTeX.)
- **`plain` (README snippet 1):** *"请提取图片中的文字内容。"* ("Extract the text content from the image.")

Benchmarking both on the exact same RTX 3060 6 GB reveals a **dramatic split**:
- **`hunyuan-ocr-1.5-plain`** is one of the **strongest overall 1B-class models in our entire series**: just **`2,464 MiB` device VRAM** (`2,241.2 MiB` PyTorch), **`2.36–2.38 s/page` warm parity** (`25.2–25.5 ppm`), **`9.65 s` cold parity** (**fastest `0.0000`-CER cold GPU model tested!**), compact GFM pipe tables (`0.0623` raw CER on `dense_table`), and **zero actual transcription errors across all 192 runs** (its only diff on `mixed_fineprint` is valid LaTeX `$ O(n \log n) $` math wrapping).
- **`hunyuan-ocr-1.5-parse`** literally obeys "ignore headers and footers" by **dropping top title banners** (`two_column` recall `100%` → `85.7%`), **dropping the 7.5pt legal notice footer**, and **mis-converting the Python code block into garbled LaTeX** (`0.7496` CER / `0%` recall on `mixed_fineprint`)!

---

## 2. Measured Results (216 / 216 Runs)

Auto-generated summary table: [`summary.md`](./summary.md).

### A. Hard Failure-Mode Suite (72 Warm `plain` + 24 Warm `parse` = 96 Runs)

| Failure Mode | Prompt Mode | OK | Med Sec | Pages/Min | Clean CER | Clean Recall | Raw CER | Tok/s | Peak Torch VRAM (MiB) | Peak Device VRAM (MiB) | Peak RSS (MB) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`two_column`** *(reading order)* | **`hunyuan-ocr-1.5-plain`** | 18/18 | **`4.357`** | **`13.8`** | **`0.0000`** | **`1.0000`** | **`0.0000`** | `34.9` | `2,241.2` | `2,464` | `2,555` |
| **`two_column`** | `hunyuan-ocr-1.5-parse` | 6/6 | `3.880` | `15.5` | `0.0789`† | `0.8571`† | `0.0789` | `32.7` | `2,245.0` | `2,464` | `2,645` |
| **`dense_table`** *(6-col borderless)* | **`hunyuan-ocr-1.5-plain`** | 18/18 | **`6.507`** | **`9.2`** | **`0.0000`** | **`1.0000`** | **`0.0623`** | `38.9` | `2,241.2` | `2,464` | `2,555` |
| **`dense_table`** | `hunyuan-ocr-1.5-parse` | 6/6 | `9.599` | `6.3` | `0.2296`† | `0.9500`† | `1.3400` | `40.0` | `2,245.0` | `2,464` | `2,645` |
| **`noisy_receipt`** *(110 DPI skewed/noisy)* | **`hunyuan-ocr-1.5-plain`** | 18/18 | **`3.986`** | **`15.1`** | **`0.0000`** | **`1.0000`** | **`0.0000`** | `39.1` | `2,139.4` | `2,464` | `2,555` |
| **`noisy_receipt`** | `hunyuan-ocr-1.5-parse` | 6/6 | `4.121` | `14.6` | **`0.0000`** | **`1.0000`** | **`0.0000`** | `37.9` | `2,144.1` | `2,464` | `2,645` |
| **`mixed_fineprint`** *(math/code/7.5pt)* | **`hunyuan-ocr-1.5-plain`** | 18/18 | **`5.725`** | **`10.5`** | `0.0304`* | `0.8889`* | `0.0405` | `37.4` | `2,241.2` | `2,464` | `2,555` |
| **`mixed_fineprint`** | `hunyuan-ocr-1.5-parse` | 6/6 | `7.239` | `8.3` | `0.7496`† | `0.0000`† | `0.7496` | `38.6` | `2,245.0` | `2,464` | `2,645` |

### B. Parity Suite (`hunyuan-ocr-1.5-plain`: 90 Warm + 30 Cold = 120 Runs)

| Mode | Variant | OK | Med Sec | Pages/Min | Med Load (s) | Clean CER | Clean Recall | Raw CER | Tok/s | Peak Device VRAM (MiB) | Peak RSS (MB) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **warm** | `digital` | 30/30 | **`2.357`** | **`25.5`** | `2.76` | **`0.0000`** | **`1.0000`** | `0.0696` | `25.4` | `2,464` | `2,506` |
| **warm** | `scan` | 30/30 | **`2.377`** | **`25.2`** | `2.76` | **`0.0000`** | **`1.0000`** | `0.0696` | `25.2` | `2,464` | `2,506` |
| **warm** | `degraded` | 30/30 | **`2.375`** | **`25.3`** | `2.76` | **`0.0000`** | **`1.0000`** | `0.1739` | `25.3` | `2,464` | `2,506` |
| **cold** | `digital` | 10/10 | **`9.652`** | **`6.2`** | `2.76` | **`0.0000`** | **`1.0000`** | `0.0696` | `21.3` | `2,464` | `2,379` |
| **cold** | `scan` | 10/10 | **`9.650`** | **`6.2`** | `2.76` | **`0.0000`** | **`1.0000`** | `0.0696` | `21.5` | `2,464` | `2,308` |
| **cold** | `degraded` | 10/10 | **`9.648`** | **`6.2`** | `2.76` | **`0.0000`** | **`1.0000`** | `0.1739` | `21.4` | `2,464` | `2,418` |

\* *On `mixed_fineprint`, `hunyuan-ocr-1.5-plain` made **zero actual OCR errors**—capturing `lr = 3e-4`, `||W||_2^2`, the indented ```` ```python ```` code block, and the full 7.5pt legal notice. Its `0.0304` CER and `8/9` substring recall come strictly from valid LaTeX inline-math formatting (`$ O(n \log n) $` instead of plain `O(n log n)`).*  
† *`hunyuan-ocr-1.5-parse` dropped top title banners on `6/6` `two_column` docs, dropped footers on `dense_table` and `mixed_fineprint`, and over-converted Python code into corrupted LaTeX (`\operatorname{c o n f i g u t e} _ \operatorname{k e n o r l}`).*

---

## 3. Qualitative Error Audit

Audited directly on generated outputs in `results/{parity,hard}/warm/{hunyuan-ocr-1.5-plain,hunyuan-ocr-1.5-parse}/`:

1. **`parity` (`digital`, `scan`, `degraded` — 120/120 exact):** Compact 60-token GFM Markdown pipe tables with **`0.0000` clean CER**, **`100%` recall**, and **zero degradation sensitivity** (`2.357 s` digital vs. `2.375 s` degraded).
2. **`two_column`, `dense_table`, `noisy_receipt` (`plain` mode — 54/54 exact):** All three categories achieved **`0.0000` clean CER and `100%` recall**, with `0.0000` raw CER on both `two_column` and `noisy_receipt` and ultra-clean `0.0623` raw CER on `dense_table` (pipe-table Markdown instead of bloated HTML).
3. **`mixed_fineprint` (`plain` vs. `parse`):**
   - `plain` preserved every character accurately—including sans-serif `lr = 3e-4` (no `lr` → `Ir` bug), `||W||_2^2`, properly indented fenced Python code, and `Section 14.2(b)` / `\$36,000` / `REF-5500`—simply wrapping inline math expressions in `$ ... $` (`$ O(n \log n) $`).
   - `parse` dropped both the top document title and bottom 7.5pt legal notice and tried to typeset the Python function inside LaTeX math mode, illustrating why "ignore headers/footers + LaTeX formulas" prompts are dangerous on mixed technical/legal documents.
