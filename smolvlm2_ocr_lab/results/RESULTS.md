# SmolVLM2-2.2B-Instruct (Native BF16) Benchmark Results — RTX 3060 6 GB

**Hardware:** NVIDIA GeForce RTX 3060 Laptop GPU (`6,144 MiB` total VRAM, `5,806 MiB` usable in CUDA, Compute Capability 8.6, Driver `595.112.07`, CUDA `13.2`) · AMD Ryzen 7 5800H (16 logical CPUs) · Linux  
**Model:** `HuggingFaceTB/SmolVLM2-2.2B-Instruct` (`2.2B` parameters, `8.37 GiB` FP32 safetensors loaded in native BF16 `~4.2 GiB`, Apache-2.0, native Hugging Face `SmolVLMForConditionalGeneration`: `SigLIP-SO400M` tiled vision encoder + `SmolLM2-1.7B` `LlamaForCausalLM` decoder — zero quantization, completely non-Qwen stack)  
**Runtime Stack:** Python `3.11.18`, `torch==2.15.0`, `transformers==5.27.1`, `accelerate==1.16.0`, `num2words==0.5.14`, `ziglang==0.17.1` (`zig-cc` wrapper for Triton on gcc-less Linux)  
**Total Completed Runs:** **192 / 192 (100% OK, 0 OOMs)**

---

## 1. Architectural Significance: Non-Qwen Open-Data `2.2B` VLM at `42–45 tok/s`

Almost every top-performing `2B–4B` generalist and OCR VLM on our RTX 3060 leaderboard uses a Qwen2.5 or Qwen3 language backbone. **`SmolVLM2-2.2B-Instruct`** is a completely independent Western open-data stack (**`SigLIP-SO400M`** + **`SmolLM2-1.7B`** Llama architecture, trained on `Docmatix` and `The Cauldron`), evaluated under the exact same 3-sentence OCR prompt and `180 DPI` / `1600px` renderer as `Qwen3-VL-2B` and `InternVL3.5-2B`:

| Metric / Category | [`Qwen3-VL-2B-Instruct`](../qwen3_vl_ocr_lab) *(Qwen3, BF16)* | [`InternVL3_5-2B-HF`](../internvl35_ocr_lab) *(InternViT+Qwen3, BF16)* | **`SmolVLM2-2.2B-Instruct`** *(SigLIP+SmolLM2, BF16)* |
| :--- | :--- | :--- | :--- |
| **Peak Device VRAM** | **`4,700 MiB`** | `5,308 MiB` | `4,956 MiB` (`4,728 MiB` PyTorch) |
| **Hard Decode Speed** | `29.9–33.1 tok/s` | `28.2–31.7 tok/s` | **`42.3–45.4 tok/s`** (**`1.4×` faster!**) |
| **`parity` warm (`digital`/`scan`)** | `3.10–3.11 s` / **`0.0000`** (`0/60` err) | `3.09–3.10 s` / **`0.0000`** (`0/60` err) | **`2.15–2.18 s`** / `0.0000` med (`15/60` drop header) |
| **`parity` warm (`degraded`)** | `3.11 s` / **`0.0000`** / **`100%`** | `3.10 s` / **`0.0000`** / **`100%`** | **`2.34 s`** / `0.2348`* / `83.3%`* |
| **`two_column`** *(18 runs)* | `5.36 s` / **`0.0000`** / **`100%`** | `5.65 s` / **`0.0000`** / **`100%`** | **`4.55 s`** / `0.3584`† / **`100%`** |
| **`dense_table`** *(18 runs)* | `9.06 s` / **`0.0000`** / **`100%`** | `10.44 s` / **`0.0000`** / **`100%`** | **`5.83 s`** / **`0.0000`** / **`100%`** (`0.0000` raw!) |
| **`noisy_receipt`** *(18 runs)* | `5.61 s` / **`0.0000`** / **`100%`** | `5.87 s` / **`0.0000`** / **`100%`** | **`4.47 s`** / `0.0017` / `92.9%` (`9/18` exact `0.0000`) |
| **`mixed_fineprint`** *(18 runs)* | `6.84 s` / **`0.0014`** / `88.9%` | `7.46 s` / `0.0072` / `88.9%` | **`5.03 s`** / `0.2424`‡ / `61.1%`‡ |

\* *On `degraded` parity invoices (`30/30`), `SmolVLM2` omitted the top `Invoice reference INV-10xx` line while keeping every line item and total intact.*  
† *`SmolVLM2` did not interleave columns; it moved the trailing sentence of column 1 into a fabricated `## 3.` heading at the end and repeated it.*  
‡ *Strong LLM-prior hallucination over visual tokens (`Convergence → Concurrency`, hallucinated code arguments `dtype='float16'` / `dct_type='bflat16'`) and dropped the 7.5pt `LEGAL NOTICE` on half the pages.*

---

## 2. Measured Results (192 / 192 Runs)

Auto-generated summary table: [`summary.md`](./summary.md).

### A. Hard Failure-Mode Suite (24 Scanned PDFs × 3 Repeats = 72 Warm Runs)

| Failure Mode | OK | Med Sec | P95 Sec | Pages/Min | Clean CER *(Med / Mean)* | Clean Recall *(Med / Mean)* | Raw CER | Med Tokens | Tok/s | Peak Torch VRAM (MiB) | Peak Device VRAM (MiB) | Peak RSS (MB) |
| :--- | ---: | ---: | ---: | ---: | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **`two_column`** *(reading order)* | 18/18 | `4.546` | `4.765` | `13.2` | `0.3584` / `0.3630` | **`1.0000`** / `1.0000` | `0.3584` | `186` | `42.3` | `4,728.0` | `4,956` | `8,477` |
| **`dense_table`** *(6-col borderless)* | 18/18 | **`5.825`** | `6.114` | `10.3` | **`0.0000`** / `0.0000` | **`1.0000`** / `1.0000` | **`0.0000`** | `256` | `44.0` | `4,728.0` | `4,956` | `8,477` |
| **`noisy_receipt`** *(110 DPI skewed/noisy)* | 18/18 | **`4.470`** | `4.681` | `13.4` | `0.0017` / `0.0022` | `0.9286` / `0.9286` | `0.0017` | `204` | `45.4` | `4,627.6` | `4,956` | `8,477` |
| **`mixed_fineprint`** *(math/code/7.5pt)* | 18/18 | `5.031` | `5.745` | `11.9` | `0.2424` / `0.2397` | `0.6111` / `0.6111` | `0.2424` | `212` | `42.6` | `4,728.0` | `4,956` | `8,477` |

### B. Parity Suite (30 Synthetic Invoices: 90 Warm + 30 Cold = 120 Runs)

| Mode | Variant | OK | Med Load (s) | Med Sec | P95 Sec | Pages/Min | Clean CER *(Med / Mean)* | Nonzero Runs | Clean Recall *(Med / Mean)* | Raw CER | Tok/s | Peak Device VRAM (MiB) | Peak RSS (MB) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | :--- | ---: | :--- | ---: | ---: | ---: | ---: |
| **warm** | `digital` | 30/30 | `16.09` | `2.184` | `2.339` | `27.5` | **`0.0000`** / `0.0706` | `9/30` | **`1.0000`** / `0.9500` | **`0.0000`** | `29.2` | `4,956` | `8,779` |
| **warm** | `scan` | 30/30 | `16.09` | `2.145` | `2.397` | `28.0` | **`0.0000`** / `0.0470` | `6/30` | **`1.0000`** / `0.9667` | **`0.0000`** | `29.0` | `4,956` | `8,779` |
| **warm** | `degraded` | 30/30 | `16.09` | `2.337` | `2.424` | `25.7` | `0.2348` / `0.2402` | `30/30` | `0.8333` / `0.8000` | `0.2957` | `31.2` | `4,956` | `8,779` |
| **cold** | `digital` | 10/10 | `6.51` | `13.744` | `14.006` | `4.4` | **`0.0000`** / `0.0706` | `3/10` | **`1.0000`** / `0.9500` | **`0.0000`** | `21.3` | `4,956` | `9,452` |
| **cold** | `scan` | 10/10 | `6.46` | `13.627` | `13.794` | `4.4` | **`0.0000`** / `0.0470` | `2/10` | **`1.0000`** / `0.9667` | **`0.0000`** | `21.4` | `4,956` | `9,255` |
| **cold** | `degraded` | 10/10 | `6.53` | `13.827` | `14.065` | `4.3` | `0.2348` / `0.2402` | `10/10` | `0.8333` / `0.8000` | `0.2957` | `23.5` | `4,956` | `9,525` |

---

## 3. Qualitative Error Audit: Speed vs. LLM-Prior Hallucination

Direct inspection of outputs in `results/{parity,hard}/warm/smolvlm2-2.2b-bf16/*.md` reveals a striking split between visual speed and text-prior discipline:

1. **Where `SmolVLM2-2.2B` Excels (`dense_table` & `noisy_receipt`):**
   - `dense_table` (`18/18` at `0.0000` raw+clean CER, `5.83 s`): Every single numeric entry, negative parenthesized value `(16.7)`, signed YoY percentage, and `Audit Ref AUD-3100` was exact—though emitted as newline-separated cell text rather than Markdown `|...|` pipes (so downstream HTML/table consumers would need a post-parser).
   - `noisy_receipt` (`4.47 s`, `0.0017` median CER): `9/18` runs (`3/6` receipts) scored exact `0.0000` raw+clean CER; on the remaining `3/6`, errors were tiny 1–2 character slips (`TXN-8800-K9` → `TYN-8800-K9`, `DISCS` → `DISC`) with every price, tax, total, and auth code exact.
2. **Parity Header-Drop Under Degradation (`0.2348` CER on `30/30` `degraded`):**
   - On `100%` of `degraded` invoices (and `3/10` digital, `2/10` scan), `SmolVLM2` jumped directly into `| Service | Amount |` and dropped the top `Invoice reference INV-10xx` line while getting every line item and `Total` 100% right.
3. **Layout Fabrication on `two_column` (`0.3584` CER with `100%` Recall):**
   - Unlike classical line-box OCR (`RapidOCR`/`EasyOCR`, which interleave left/right columns at `~0.63` CER), `SmolVLM2` read both columns in order with `100%` key-field recall—but detached the last sentence of column 1 (`Operating discipline reduced unit compute costs...`), invented a spurious `## 3.` section heading from that sentence at the bottom of the document, and repeated it verbatim.
4. **LLM-Prior Hallucination on `mixed_fineprint` (`0.2424` CER, `61.1%` Recall):**
   - On technical formulas, Python code, and 7.5pt legal fine print, `SmolLM2-1.7B`'s language prior repeatedly overrode the visual pixels: `"Convergence"` became `"Concurrency"`, `Loss(x, y)` gained an extra `* k *`, `def configure_kernel(layers=20, eps=1e-8)` was rewritten with hallucinated parameters and `dtype='float16'` / `dct_type='bflat16'`, and the 7.5pt `LEGAL NOTICE` was dropped completely on `05_mixed_fineprint`.
   - **Takeaway:** High `Docmatix` table speed (`44 tok/s`) does not substitute for strong OCR-grounded pretraining when transcribing code, equations, and dense fine print—at the same `~2B` BF16 footprint, `Qwen3-VL-2B` (`4,700 MiB`) and `InternVL3.5-2B` (`5,308 MiB`) are dramatically more faithful.
