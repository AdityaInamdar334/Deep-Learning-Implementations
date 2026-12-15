# FireRed-OCR (2.13B Qwen3-VL) Benchmark Results — RTX 3060 6 GB

**Hardware:** NVIDIA GeForce RTX 3060 Laptop GPU (`6,144 MiB` total VRAM, `5,806 MiB` usable in CUDA, Compute Capability 8.6, Driver `595.112.07`, CUDA `13.2`) · AMD Ryzen 7 5800H (16 logical CPUs) · Linux  
**Model:** `FireRedTeam/FireRed-OCR` (`2.13B` parameters, `4.27 GB` safetensors, Apache-2.0, `Qwen3VLForConditionalGeneration` fine-tuned from `Qwen/Qwen3-VL-2B-Instruct`, native BF16 — zero quantization)  
**Runtime Stack:** Python `3.11.18`, `torch==2.15.0+cu132`, `transformers==5.27.1`  
**Total Completed Runs:** **192 / 192 (100% OK, 0 OOMs, 174 / 192 at `0.0000` Clean CER)**

---

## 1. Controlled Ablation: Base `Qwen3-VL-2B-Instruct` vs. OCR-Finetuned `FireRed-OCR-2B`

Because `FireRedTeam/FireRed-OCR` is fine-tuned directly on **`Qwen/Qwen3-VL-2B-Instruct`** (`Qwen3VLForConditionalGeneration`, identical `4.27 GB` BF16 weights, identical `180 DPI` / `1600px` input pipeline, identical RTX 3060 6 GB GPU), pairing [`../qwen3_vl_ocr_lab`](../qwen3_vl_ocr_lab) and `firered_ocr_lab` gives a **100% controlled specialist OCR fine-tuning ablation**:

| Category | Base `Qwen3-VL-2B-Instruct` *(BF16, `4,700 MiB`)* | Specialist `FireRed-OCR-2B` *(BF16, `4,796 MiB`)* | What Specialist SFT Changed |
| :--- | :--- | :--- | :--- |
| `parity` warm (`90` runs) | **`3.10–3.11 s`** (`0.0000` CER, `100%`, `76` tok GFM) | `4.31–4.71 s` (`0.0000` CER, `100%`, `123` tok HTML) | HTML `<table>` tags added `+47` tokens (`+40%` latency) |
| `two_column` (`18` runs) | `5.36 s` / **`0.0000`** / **`100%`** | **`4.67 s`** / `0.0789` / `85.7%` | **OmniDocBench header-stripping prior** dropped top `OPS-200x` banner |
| `dense_table` (`18` runs) | **`9.06 s`** / **`0.0000`** / **`100%`** (`292` tok) | `12.33 s` / **`0.0000`** / **`100%`** (`425` tok) | HTML `<table>` added `+133` tokens (`+36%` latency) |
| `noisy_receipt` (`18` runs) | `5.61 s` / **`0.0000`** / **`100%`** (`0.030` raw) | **`5.51 s`** / **`0.0000`** / **`100%`** (**`0.000`** raw) | Eliminated ```` ```markdown ```` chat-VLM fence |
| `mixed_fineprint` (`18` runs) | `6.84 s` / `0.0014` / `88.9%` (`lr` → `Ir`) | **`6.63 s`** / **`0.0000`** / **`100%`** (**`0.000`** raw) | **Fixed sans-serif `lr → Ir` error** — fastest 100%-exact fineprint model! |

**Core Scientific Takeaway:** Specialist OmniDocBench SFT on `Qwen3-VL-2B` delivers two real wins—fixing fine-grained sans-serif glyph confusion (`lr` → `Ir`) and removing conversational ```` ```markdown ```` wrapper chatter—while introducing two real trade-offs: an **HTML-table token latency tax (+36–40%)** and an **OmniDocBench running-header stripping prior** (`0.0789` CER on `two_column`, identical to `GLM-OCR`, `DeepSeek-OCR-2` grounded, and `HunyuanOCR-1.5-parse`).

---

## 2. Measured Results (192 / 192 Runs)

Auto-generated summary table: [`summary.md`](./summary.md).

### A. Hard Failure-Mode Suite (24 Scanned PDFs × 3 Repeats = 72 Warm Runs)

| Failure Mode | OK | Med Sec | Pages/Min | Clean CER | Clean Recall | Raw CER | Tok/s | Peak Torch VRAM (MiB) | Peak Device VRAM (MiB) | Peak RSS (MB) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`two_column`** *(reading order)* | 18/18 | `4.673` | `12.8` | `0.0789`* | `0.8571`* | `0.0789` | `29.0` | `4,522.6` | `4,796` | `4,122` |
| **`dense_table`** *(6-col borderless)* | 18/18 | `12.330` | `4.9` | **`0.0000`** | **`1.0000`** | `1.1844` | `34.5` | `4,522.6` | `4,796` | `4,122` |
| **`noisy_receipt`** *(110 DPI skewed/noisy)* | 18/18 | `5.505` | `10.9` | **`0.0000`** | **`1.0000`** | **`0.0000`** | `33.0` | `4,388.5` | `4,796` | `4,122` |
| **`mixed_fineprint`** *(math/code/7.5pt)* | 18/18 | **`6.627`** | **`9.1`** | **`0.0000`** | **`1.0000`** | **`0.0000`** | `31.1` | `4,522.6` | `4,796` | `4,122` |

### B. Parity Suite (30 Synthetic Invoices: 90 Warm + 30 Cold = 120 Runs)

| Mode | Variant | OK | Med Sec | Pages/Min | Med Load (s) | Clean CER | Clean Recall | Raw CER | Tok/s | Peak Device VRAM (MiB) | Peak RSS (MB) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **warm** | `digital` | 30/30 | `4.313` | `13.9` | `3.18` | **`0.0000`** | **`1.0000`** | `1.3043` | `28.4` | `4,796` | `4,304` |
| **warm** | `scan` | 30/30 | `4.381` | `13.7` | `3.18` | **`0.0000`** | **`1.0000`** | `1.3043` | `28.1` | `4,796` | `4,304` |
| **warm** | `degraded` | 30/30 | `4.709` | `12.7` | `3.18` | **`0.0000`** | **`1.0000`** | `1.5391` | `28.6` | `4,796` | `4,304` |
| **cold** | `digital` | 10/10 | `12.602` | `4.8` | `3.38` | **`0.0000`** | **`1.0000`** | `1.3043` | `25.3` | `4,796` | `4,483` |
| **cold** | `scan` | 10/10 | `12.533` | `4.8` | `3.38` | **`0.0000`** | **`1.0000`** | `1.3043` | `25.3` | `4,796` | `4,437` |
| **cold** | `degraded` | 10/10 | `12.868` | `4.7` | `3.38` | **`0.0000`** | **`1.0000`** | `1.5391` | `26.2` | `4,796` | `4,321` |

\* *Across all 192 runs, the **only** 18 non-zero runs were `18/18` on `two_column`, where `FireRed-OCR` consistently omitted the top page banner (`Quarterly Operations Brief Q1 2024 Report ID OPS-200x`) as a running header (`0.0789` CER) while transcribing both columns verbatim.*

---

## 3. Qualitative Error Audit

Audited directly on generated outputs in `results/{parity,hard}/warm/firered-ocr-2b/`:

1. **`mixed_fineprint` (`0.0000` raw & clean CER, `100%` recall, `6.627 s`):** Fastest **`0.0000`-CER / `100%`-recall** fineprint score across our entire benchmark series—preserving `lr = 3e-4`, `||W||_2^2`, 4-space indented Python code, and the entire 7.5pt `LEGAL NOTICE` (`Section 14.2(b)`, `\$36,000`, `REF-5500`) verbatim with zero Markdown wrapper noise.
2. **`noisy_receipt` (`0.0000` raw & clean CER, `100%` recall, `5.505 s`) & `dense_table` (`0.0000` clean CER, `100%` recall, `12.330 s`):** Zero text or numeric errors across all 36 runs; `dense_table` emits compact valid HTML `<table><tr><td>...</table>`.
3. **`two_column` (`0.0789` CER, `85.7%` recall):** Started directly at `### 1. Revenue and Margin Summary`, omitting the top bold title banner (`OPS-2000..2005`) on `6/6` documents—confirming that training on OmniDocBench's header-ignored Markdown targets creates a systematic title-omission bias on standalone single-page reports.
