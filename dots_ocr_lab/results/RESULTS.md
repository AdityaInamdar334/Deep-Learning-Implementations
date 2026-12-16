# dots.ocr (3B 4-Bit NF4) Benchmark Results & Complete 21-Lab RTX 3060 6 GB Leaderboard

**Hardware:** NVIDIA GeForce RTX 3060 Laptop GPU (`6,144 MiB` total VRAM, `5,806 MiB` usable in CUDA, Compute Capability 8.6, Driver `595.112.07`, CUDA `13.2`) · AMD Ryzen 7 5800H (16 logical CPUs) · Linux  
**Model:** `dots-studio/dots.ocr` (`~2.7B–3B` parameters: `1.2B` 42-layer custom `DotsVisionTransformer` + `1.5B` `Qwen2.5` LLM, `5.66 GiB` BF16 safetensors, **MIT License**, `DotsOCRForCausalLM` quantized to 4-bit NF4 double-quantization via `bitsandbytes`, `bnb_4bit_compute_dtype=bfloat16`, native SDPA vision & LLM attention)  
**Runtime Stack:** Python `3.11.18`, `torch==2.15.0`, `transformers==5.19.0`, `bitsandbytes==0.51.0`, `accelerate==1.16.0`, `qwen-vl-utils==0.0.14`, `ziglang==0.17.1` (`zig-cc` wrapper for Triton on gcc-less Linux)  
**Total Completed Runs:** **264 / 264 (100% OK: `192/192` flagship `layout` runs with `192/192` `ParseOK` & `192/192` `100.0%` field recall + `72/72` `hard` `ocr` prompt-ablation runs)**

---

## 1. Critical Systems Discovery: Why `dots.ocr` Goes Blind Under `transformers 5.x` (and How We Fixed It)

Running `dots-studio/dots.ocr` (`custom_code`, authored for `transformers 4.51.x`) on modern `transformers 5.x` triggers **two distinct compatibility failures**, the second of which is completely silent and blinds the vision encoder:

1. **Prefill `cache_position=None` Crash:** `transformers 5.x` `_prefill()` calls `prepare_inputs_for_generation(..., cache_position=None)`, crashing `modeling_dots_ocr.py:128` (`if cache_position[0] == 0`) with `TypeError: 'NoneType' object is not subscriptable`. Fixed cleanly via a runtime `types.MethodType` wrapper on `Qwen2ForCausalLM.prepare_inputs_for_generation` that passes `pixel_values`/`image_grid_thw` strictly when `past_key_values` is empty (`get_seq_length() == 0`), plus pinning `transformers==5.19.0` (avoiding `transformers>=5.20`'s `cache=` deprecation) and dropping the unused `mm_token_type_ids` kwarg.
2. **Silent Meta-Tensor Initialization Overwriting 2D Vision RoPE (`inv_freq`):** Even after fixing prefill and loading `0` missing keys, `dots.ocr` initially classified every PDF page as a single blank `[{"category": "Picture"}]` (`0%` recall)! Inspecting `model.vision_tower.rotary_pos_emb.inv_freq` exposed the root cause:
   - `VisionRotaryEmbedding` registers `inv_freq` with `persistent=False` and does not implement a custom `_init_weights` hook.
   - Under `transformers 5.x` meta-device materialization, `inv_freq` was overwritten with random `N(0, 0.02)` Gaussian noise (`[-0.0260, -0.0040, -0.0206, ...]`) instead of `1.0 / (10000 ** (arange(0, dim, 2) / dim))` (`[1.0000, 0.7499, 0.5623, ...]`, **max diff `= 1.026`**), scrambling every 2D positional embedding across all 42 ViT layers!
   - Restoring `vision_tower.rotary_pos_emb.inv_freq` in 4 lines immediately lifted recall from **`0.0%` → `100.0%` across all 192 `layout` runs**.

---

## 2. Prompt Ablation (`layout` vs. `ocr`) & 4-Way Grounded 2D BBox Showdown

### A. Controlled Prompt Ablation on Hard Suite (`prompt_layout_all_en` vs. `prompt_ocr`)

| Hard Failure Mode | **`dots-ocr-nf4-layout`** *(`prompt_layout_all_en`, JSON + bboxes)* | `dots-ocr-nf4-ocr` *(`"Extract the text content..."`)* | Controlled Delta |
| :--- | :--- | :--- | :--- |
| **`two_column`** *(18 runs)* | `13.72 s` / **`0.0000`** / **`100%`** (`5` blocks, `0.0000` raw) | **`8.15 s`** / `0.0789` / `85.7%` *(drops `Page-header`!)* | **`layout` recovers header (`0.0000` CER)** |
| **`dense_table`** *(18 runs)* | `19.19 s` / **`0.0000`** / **`100%`** (`3` blocks, HTML) | **`16.06 s`** / `0.1273` / `90.0%` *(drops title banner!)* | **`layout` recovers title (`0.0000` CER)** |
| **`noisy_receipt`** *(18 runs)* | `19.06 s` / **`0.0000`** / **`100%`** (`13` blocks, `0.0000` raw) | **`7.57 s`** / **`0.0000`** / **`100%`** (`0.0000` raw) | `ocr` is `2.5×` faster (tied `0.0000` CER) |
| **`mixed_fineprint`** *(18 runs)* | `15.96 s` / **`0.0203`** / **`100%`** (`6` blocks, LaTeX) | **`10.38 s`** / `0.0246` / **`100%`** (LaTeX) | Both `100%` recall; `ocr` is `1.5×` faster |

**Prompt Trap Takeaway:** Like `GLM-OCR`, `FireRed-OCR`, and `HunyuanOCR` (`parse`), `dots.ocr`'s minimal `prompt_ocr` inherits an **OmniDocBench header/title-stripping prior** (`0.0789` CER on `two_column`, `0.1273` on `dense_table`). Using its official structured **`prompt_layout_all_en` (`layout`)** mode forces explicit `Page-header` and `Section-header` JSON objects—eliminating header drops completely and achieving **`100.0%` recall across all 7 benchmark categories**.

### B. Best Grounded 2D Bounding-Box Parser on RTX 3060 6 GB (4-Way Showdown)

| Grounded Parser *(Arch / License)* | Peak VRAM | `parity` Warm | `two_column` | `dense_table` | `noisy_receipt` | `mixed_fineprint` |
| :--- | ---: | :--- | :--- | :--- | :--- | :--- |
| **`dots.ocr` (`layout`)** *(3B NF4 1-stage JSON / MIT)* | `3,168–3,230 MiB` | `10.39–11.08 s` / **`0.0000`** / **`100%`** | `13.72 s` / **`0.0000`** / **`100%`** | `19.19 s` / **`0.0000`** / **`100%`** | `19.06 s` / **`0.0000`** / **`100%`** | `15.96 s` / `0.0203`* / **`100%`** |
| [`Dolphin-v2`](../dolphin_v2_ocr_lab) *(3.75B NF4 2-stage / MIT)* | `3,202–3,254 MiB` | `8.79–8.88 s` / `0.0000` med (`5/30` cropped) | `11.42 s` / **`0.0000`** / **`100%`** | `20.07 s` / **`0.0000`** / **`100%`** | `14.18 s` / `0.0233` / **`100%`** | `12.77 s` / **`0.0000`** / **`100%`** |
| [`MinerU2.5-Pro-1.2B`](../mineru_ocr_lab) *(1.2B BF16 2-stage / Apache-2.0)* | `2,988–2,992 MiB` | `3.88–3.89 s` / **`0.0000`** / **`100%`** | `6.26 s` / `0.0044` / **`100%`** | `7.63 s` / **`0.0000`** / **`100%`** | `10.27 s` / `0.0233` / **`100%`** | `8.06 s` / `0.0029` / `88.9%` |
| [`Nemotron-3.5-Parse`](../nemotron_parse_lab) *(0.63B BF16 1-stage / OpenMDW)* | **`2,030–2,032 MiB`** | **`2.47–2.51 s`** / **`0.0000`** / **`100%`** | **`3.03 s`** / **`0.0000`** / **`100%`** | **`3.95 s`** / `0.0052` / **`100%`** | **`2.08 s`** / `0.0067` / **`100%`** | **`3.51 s`** / `0.0159` / `88.9%` |

\* *`dots.ocr` (`layout`) is the **only** grounded 2D bounding-box parser in the entire 21-lab series to achieve **`100.0%` field recall on all 192 runs (`min_rec = 1.0000`)** with zero Stage-1 crop truncations (`0.0000` raw+clean CER on `two_column` and `noisy_receipt`, valid LaTeX on `mixed_fineprint`).*

---

## 3. Measured Results (264 / 264 Runs)

Auto-generated summary table: [`summary.md`](./summary.md).

### A. Hard Failure-Mode Suite (`72` `layout` + `72` `ocr` = `144` Warm Runs)

| Backend | Failure Mode | OK | ParseOK | Med Blks | Med Sec | P95 Sec | Pages/Min | Clean CER | Clean Recall | Raw CER | Med Tok | Tok/s | Peak Torch VRAM (MiB) | Peak Device VRAM (MiB) | Peak RSS (MB) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `dots-ocr-nf4-layout` | **`two_column`** | 18/18 | 18/18 | `5.0` | `13.721` | `13.907` | `4.4` | **`0.0000`** | **`1.0000`** | **`0.0000`** | `340` | `24.7` | `2,725.4` | `3,230` | `6,674` |
| `dots-ocr-nf4-layout` | **`dense_table`** | 18/18 | 18/18 | `3.0` | `19.190` | `19.491` | `3.1` | **`0.0000`** | **`1.0000`** | `1.2623` | `533` | `27.8` | `2,725.4` | `3,230` | `6,674` |
| `dots-ocr-nf4-layout` | **`noisy_receipt`** | 18/18 | 18/18 | `13.0` | `19.062` | `19.453` | `3.1` | **`0.0000`** | **`1.0000`** | **`0.0000`** | `602` | `31.5` | `2,487.5` | `3,230` | `6,674` |
| `dots-ocr-nf4-layout` | **`mixed_fineprint`** | 18/18 | 18/18 | `6.0` | `15.962` | `16.224` | `3.8` | `0.0203` | **`1.0000`** | `0.0304` | `421` | `26.2` | `2,725.4` | `3,230` | `6,674` |
| `dots-ocr-nf4-ocr` | `two_column` | 18/18 | 18/18 | `1.0` | `8.152` | `8.313` | `7.4` | `0.0789` | `0.8571` | `0.0789` | `136` | `16.6` | `2,724.8` | `3,226` | `6,467` |
| `dots-ocr-nf4-ocr` | `dense_table` | 18/18 | 18/18 | `1.0` | `16.064` | `16.521` | `3.7` | `0.1273` | `0.9000` | `1.2961` | `416` | `25.9` | `2,724.8` | `3,226` | `6,467` |
| `dots-ocr-nf4-ocr` | `noisy_receipt` | 18/18 | 18/18 | `1.0` | `7.567` | `7.755` | `7.9` | **`0.0000`** | **`1.0000`** | **`0.0000`** | `182` | `23.9` | `2,486.9` | `3,226` | `6,467` |
| `dots-ocr-nf4-ocr` | `mixed_fineprint` | 18/18 | 18/18 | `1.0` | `10.381` | `10.706` | `5.8` | `0.0246` | **`1.0000`** | `0.0347` | `218` | `21.0` | `2,724.8` | `3,226` | `6,467` |

### B. Parity Suite (`dots-ocr-nf4-layout`: `90` Warm + `30` Cold = `120` Runs)

| Mode | Variant | OK | ParseOK | Med Blks | Med Load (s) | Med Sec | P95 Sec | Pages/Min | Clean CER *(Med / Max)* | Clean Recall *(Min)* | Med Tok | Tok/s | Peak Device VRAM (MiB) | Peak RSS (MB) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- | ---: | ---: | ---: | ---: | ---: |
| **warm** | `digital` | 30/30 | 30/30 | `2.0` | `5.20` | `10.478` | `10.693` | `5.7` | **`0.0000`** / `0.0870`* | **`1.0000`** | `217` | `20.5` | `3,168` | `6,750` |
| **warm** | `scan` | 30/30 | 30/30 | `3.0` | `5.20` | `11.083` | `11.175` | `5.4` | **`0.0000`** / `0.0000` | **`1.0000`** | `233` | `21.0` | `3,168` | `6,750` |
| **warm** | `degraded` | 30/30 | 30/30 | `2.0` | `5.20` | `10.388` | `10.665` | `5.8` | **`0.0000`** / `0.0000` | **`1.0000`** | `215` | `20.7` | `3,168` | `6,750` |
| **cold** | `digital` | 10/10 | 10/10 | `2.0` | `5.22` | `20.504` | `20.906` | `2.9` | **`0.0000`** / `0.0870`* | **`1.0000`** | `217` | `20.4` | `3,168` | `6,889` |
| **cold** | `scan` | 10/10 | 10/10 | `3.0` | `5.22` | `21.070` | `21.272` | `2.8` | **`0.0000`** / `0.0000` | **`1.0000`** | `233` | `21.0` | `3,168` | `6,785` |
| **cold** | `degraded` | 10/10 | 10/10 | `2.0` | `5.23` | `20.353` | `20.547` | `2.9` | **`0.0000`** / `0.0000` | **`1.0000`** | `215` | `20.4` | `3,168` | `6,838` |

\* *On `07_digital` (the lone nonzero parity doc), `dots.ocr` labeled the body `'Text'` instead of `'Table'` and emitted a GFM pipe table with `:---` alignment colons (`0.0870` CER from colons only, zero character errors, `100%` recall).*

---

## 4. Qualitative Audit (`dots-ocr-nf4-layout`)

1. **`parity` (`120/120` `ParseOK`, `100%` recall):** Emitted clean `<table><thead>...<tbody>...<tfoot>` HTML on 29/30 invoices (`0.0000` CER) and exact GFM Markdown on `07_digital` (`0` transcription errors).
2. **`two_column` & `noisy_receipt` (`36/36` exact `0.0000` RAW + Clean CER):** Preserved `Page-header` (`OPS-2000`), exact reading order across both columns, and every receipt line as 13 individually grounded JSON blocks with zero space/currency errors.
3. **`dense_table` (`18/18` exact `0.0000` clean CER):** Clean `Section-header` + semantic `<table><thead><tr><th>...` + `Text` footnote (`Audit Ref AUD-3100`).
4. **`mixed_fineprint` (`18/18` `ParseOK`, `100%` recall, `0.0203` clean CER):** Nailed `O(n log n)`, `lr = 3e-4` (no `lr → Ir` error!), `eps = 1e-8`, `||W||_2^2`, and the full 7.5pt `LEGAL NOTICE` (`Section 14.2(b)`, `\$36,000`, `REF-5500`); its tiny `0.0203` CER comes from formatting the reference equation in valid LaTeX (`-\sum_k y_k * \log(\mathrm{softmax}(z_k))`) plus dropping one opening parenthesis in `def configure_kernel layers=20, eps=1e-8):`.

---

## 5. Complete 21-Lab RTX 3060 6 GB Master Leaderboard (26 Models, 4,772 Measured Runs)

Every model below was measured on the exact same **RTX 3060 Laptop 6 GB** (`5,806 MiB` usable VRAM, full AC power) and identical **30 parity invoices + 24 hard scanned PDFs** across all 21 labs:

| Model *(Precision / Architecture / License)* | Peak Device VRAM | Parity Warm *(s / ppm)* | `two_column` *(s / CER / Rec)* | `dense_table` *(s / CER / Rec)* | `noisy_receipt` *(s / CER / Rec)* | `mixed_fineprint` *(s / CER / Rec)* |
| :--- | ---: | :--- | :--- | :--- | :--- | :--- |
| **`Qwen2.5-VL-3B-Instruct`** *(4-bit NF4 generalist / Apache-2.0)* | `3,202–3,252 MiB` | `4.77–4.88 s` (`12.3–12.6 ppm`) | `7.55 s` / **`0.0000`** / **`100%`** | `12.26 s` / **`0.0000`** / **`100%`** | `8.60 s` / **`0.0000`** / **`100%`** | `9.74 s` / **`0.0000`** / **`100%`** |
| **`Qwen3-VL-4B-Instruct`** *(4-bit NF4 generalist / Apache-2.0)* | `3,672 MiB` | `4.86–4.95 s` (`12.1–12.3 ppm`) | `8.68 s` / **`0.0000`** / **`100%`** | `15.79 s` / **`0.0000`** / **`100%`** | `8.98 s` / **`0.0000`** / **`100%`** | `10.77 s` / **`0.0000`** / **`100%`** |
| **`Nanonets-OCR2-3B`** *(4-bit NF4 specialist / Apache-2.0)* | `3,202–3,256 MiB` | `8.86–9.56 s` (`6.3–6.8 ppm`) | `8.44 s` / **`0.0000`** / **`100%`** | `23.75 s` / **`0.0000`** / **`100%`** | `13.88 s` / **`0.0000`** / **`100%`** | `9.94 s` / **`0.0000`** / **`100%`** |
| **`dots.ocr` (`layout`)** *(3B 4-bit NF4 1-stage JSON / MIT)* | `3,168–3,230 MiB` | `10.39–11.08 s` (`5.4–5.8 ppm`) | `13.72 s` / **`0.0000`** / **`100%`** | `19.19 s` / **`0.0000`** / **`100%`** | `19.06 s` / **`0.0000`** / **`100%`** | `15.96 s` / `0.0203`◆ / **`100%`** |
| **`ByteDance Dolphin-v2`** *(3.75B 4-bit NF4 2-stage / MIT)* | `3,202–3,254 MiB` | `8.79–8.88 s` (`6.8 ppm`)§ | `11.42 s` / **`0.0000`** / **`100%`** | `20.07 s` / **`0.0000`** / **`100%`** | `14.18 s` / `0.0233` / **`100%`** | `12.77 s` / **`0.0000`** / **`100%`** |
| **`Nemotron-3.5-Parse`** *(0.63B BF16 1-stage / OpenMDW-1.1)* | `2,030–2,032 MiB` | `2.47–2.51 s` (`23.9–24.3 ppm`) | `3.03 s` / **`0.0000`** / **`100%`** | `3.95 s` / `0.0052` / **`100%`** | **`2.08 s`** / `0.0067` / **`100%`** | `3.51 s` / `0.0159` / `88.9%` |
| **`Granite-Docling-V2-500M`** *(0.50B BF16 / Apache-2.0)* | **`1,668–1,672 MiB`** | `1.87–2.07 s` (`29–32 ppm`) | `3.97 s` / **`0.0000`** / **`100%`** | `5.28 s` / **`0.0000`** / **`100%`** | `4.56 s` / **`0.0000`** / **`100%`** | `5.70 s` / `0.0072` / `88.9%` |
| **`HunyuanOCR-1.5` (`plain`)** *(1.12B BF16 / Community)* | `2,464 MiB` | `2.36–2.38 s` (`25.2–25.5 ppm`) | `4.36 s` / **`0.0000`** / **`100%`** | `6.51 s` / **`0.0000`** / **`100%`** | `3.99 s` / **`0.0000`** / **`100%`** | `5.73 s` / `0.0304`* / `88.9%`* |
| **`Qwen3-VL-2B-Instruct`** *(2B BF16 generalist / Apache-2.0)* | `4,700 MiB` | `3.10–3.11 s` (`19.3–19.4 ppm`) | `5.36 s` / **`0.0000`** / **`100%`** | `9.06 s` / **`0.0000`** / **`100%`** | `5.61 s` / **`0.0000`** / **`100%`** | `6.84 s` / `0.0014` / `88.9%` |
| **`InternVL3.5-2B-HF`** *(2B BF16 dynamic-tile / Apache-2.0)* | `5,306–5,308 MiB` | `3.09–3.10 s` (`19.3–19.4 ppm`) | `5.65 s` / **`0.0000`** / **`100%`** | `10.44 s` / **`0.0000`** / **`100%`** | `5.87 s` / **`0.0000`** / **`100%`** | `7.46 s` / `0.0072` / `88.9%` |
| **`FireRed-OCR-2B`** *(2.13B BF16 Qwen3-VL SFT / Apache-2.0)* | `4,796 MiB` | `4.31–4.71 s` (`12.7–13.9 ppm`) | `4.67 s` / `0.0789` / `85.7%` | `12.33 s` / **`0.0000`** / **`100%`** | `5.51 s` / **`0.0000`** / **`100%`** | **`6.63 s`** / **`0.0000`** / **`100%`** |
| **`LFM2.5-VL-3B`** *(3.12B hybrid conv+attn 4-bit NF4 / LFM 1.0)* | `3,022 MiB` | `2.53–3.69 s` (`16.3–23.7 ppm`) | `5.04 s` / **`0.0000`** / **`100%`** | `7.95 s` / `0.0779`¶ / **`100%`** | `5.10 s` / **`0.0000`** / **`100%`** | `6.76 s` / `0.0043` / `77.8%` |
| **`MinerU2.5-Pro-1.2B`** *(1.2B BF16 2-stage / Apache-2.0)* | `2,988–2,992 MiB` | `3.88–3.89 s` (`15.4–15.5 ppm`) | `6.26 s` / `0.0044` / **`100%`** | `7.63 s` / **`0.0000`** / **`100%`** | `10.27 s` / `0.0233` / **`100%`** | `8.06 s` / `0.0029` / `88.9%` |
| **`GLM-OCR` 0.9B** *(0.9B BF16 / MIT)* | `3,490 MiB` | `3.57–3.60 s` (`16.7 ppm`) | `4.80 s` / `0.0789` / `85.7%` | `6.19 s` / **`0.0000`** / **`100%`** | `3.99 s` / **`0.0000`** / **`100%`** | `5.99 s` / `0.1172` / `77.8%` |
| **`DeepSeek-OCR-2` 3B MoE** *(4-bit NF4 `Free OCR.` / Apache-2.0)* | `4,748–4,768 MiB` | `4.03–4.06 s` (`14.8 ppm`) | `7.77 s` / **`0.0000`** / **`100%`** | `13.38 s` / `0.0026` / **`100%`** | `7.95 s` / **`0.0000`** / **`100%`** | `10.49 s` / `0.0398` / `88.9%` |
| **`LightOnOCR-3-1B`** *(1B BF16 / Apache-2.0)* | `2,722–3,064 MiB` | `6.58–6.63 s` (`9.1 ppm`) | `5.51 s` / **`0.0000`** / **`100%`** | `16.27 s` / **`0.0000`** / **`100%`** | `11.61 s` / **`0.0000`** / **`100%`** | `7.53 s` / `0.0601` / `77.8%` |
| **`LightOnOCR-3-1B-grounding`** *(1B BF16 / Apache-2.0)* | `2,720 MiB` | — | `11.02 s` / `0.0044` / **`100%`** | `17.64 s` / `0.0831` / **`100%`** | `12.03 s` / `0.0233` / **`100%`** | `10.00 s` / `0.0420` / `88.9%` |
| **`LightOnOCR-3-0.8B`** *(0.8B BF16 + `fla` / Apache-2.0)* | `2,376–2,526 MiB` | `71.7–73.0 s` (`0.8 ppm`) | `48.75 s` / **`0.0000`** / **`100%`** | `211.83 s` / **`0.0000`** / **`100%`** | `76.37 s` / **`0.0000`** / **`100%`** | `69.76 s` / `0.0058` / **`100%`** |
| **`SmolVLM2-2.2B-Instruct`** *(2.2B BF16 non-Qwen / Apache-2.0)* | `4,956 MiB` | `2.15–2.34 s` (`25.7–28.0 ppm`) | `4.55 s` / `0.3584` / **`100%`** | `5.83 s` / **`0.0000`** / **`100%`** | `4.47 s` / `0.0017` / `92.9%` | `5.03 s` / `0.2424` / `61.1%` |
| **`ByteDance Dolphin` v1** *(0.39B FP16 2-stage / MIT)* | `1,594–3,106 MiB` | `1.23–1.43 s` (`42–49 ppm`)† | **`2.98 s`** / `0.0029` / **`100%`** | **`2.80 s`** / `0.0026` / **`100%`** | `0.92 s` / `0.5316` / `50.0%` | **`2.64 s`** / `0.0058` / `88.9%` |
| **`PaddleOCR-VL v1.8`** *(0.96B BF16+FP32 / Apache-2.0)* | `3,824–4,112 MiB` | `3.35–3.37 s` (`17.9 ppm`) | `7.31 s` / **`0.0000`** / **`100%`** | `11.09 s` / **`0.0000`** / **`100%`** | `9.58 s` / **`0.0000`** / **`100%`** | `9.55 s` / `0.3792` / `66.7%` |
| **`GOT-OCR-2.0` (`plain`)** *(0.56B BF16 / Apache-2.0)* | `4,264–4,282 MiB` | `1.39–1.49 s` (`40–43 ppm`)† | `3.16 s` / **`0.0000`** / **`100%`** | `4.26 s` / `0.2539` / **`100%`** | `3.57 s` / `0.0800` / `14.3%`‡ | `17.43 s` / `2.4370` / `77.8%` |
| **`Granite-Docling-258M`** *(0.26B BF16 v1 / Apache-2.0)* | **`1,230–1,234 MiB`** | `2.98–9.58 s` | `8.35 s` / **`0.0000`** / **`100%`** | `9.69 s` / **`0.0000`** / **`100%`** | `11.65 s` / `0.1200` / **`100%`** | `9.10 s` / `0.3936` / `55.6%` |
| **`ocria-nano` 1.5.0** *(CPU ONNX / OpenRAIL-M)* | **`0 MiB` (CPU)** | `1.11–1.27 s` *(cold)* | **`1.27 s`** / `0.0015` / `85.7%` | `1.91 s` / **`0.0000`** / **`100%`** | `1.12 s` / `0.0167` / `57.1%` | **`1.27 s`** / `0.0101` / `77.8%` |
| **`RapidOCR` PP-OCRv4** *(Classic CPU ONNX / Apache-2.0)* | **`0 MiB` (CPU)** | `1.09–1.11 s` (`54–55 ppm`) | `1.48 s` / `0.6284`# / `100%` | **`1.45 s`** / **`0.0000`** / **`100%`** | **`0.87 s`** / **`0.0000`** / **`100%`** | `1.49 s` / `0.0051` / `88.9%` |
| **`EasyOCR` CRAFT+CRNN** *(Classic GPU FP32 / Apache-2.0)* | `2,778 MiB` | **`0.59–0.61 s`** (**`98–101 ppm`**) | `0.92 s` / `0.6272`# / `100%` | `0.91 s` / `0.0169` / **`100%`** | `0.48 s` / `0.0501` / `64.3%` | `0.94 s` / `0.0405` / `55.6%` |

\* *`HunyuanOCR-1.5` (`plain`) made zero true transcription errors on `mixed_fineprint`; `0.0304` CER reflects LaTeX wrapping.*  
† *`Dolphin` v1 and `GOT-OCR-2.0` achieved `40–49 ppm` on parity with significant layout/table errors.*  
‡ *`GOT-OCR-2.0` in `format=True` jumped to `100%` recall (`0.0334` CER, `3.39 s`) on `noisy_receipt`.*  
§ *`Dolphin-v2` scored `0.0000` median parity CER (`25/30` exact) with Stage-1 crop truncation on `5/30` borderless invoices.*  
¶ *`LFM2.5-VL-3B` transcribed every `dense_table` cell (`100%` recall); `0.0779` CER comes from `:---:` alignment colons.*  
◆ *`dots.ocr` (`layout`) achieved `192/192` `ParseOK` & `100%` recall across all 7 categories; `0.0203` on `mixed_fineprint` reflects valid LaTeX (`\sum`, `\log`, `\mathrm{softmax}`) + 1 missing `(`.*  
\# *Classic det+rec OCR (`RapidOCR`, `EasyOCR`) interleaves left/right columns line-by-line on `two_column` (`~0.63` CER).*
