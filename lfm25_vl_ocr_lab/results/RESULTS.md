# LiquidAI LFM2.5-VL-3B (Hybrid Non-Transformer, 4-Bit NF4) Benchmark Results — RTX 3060 6 GB

**Hardware:** NVIDIA GeForce RTX 3060 Laptop GPU (`6,144 MiB` total VRAM, `5,806 MiB` usable in CUDA, Compute Capability 8.6, Driver `595.112.07`, CUDA `13.2`) · AMD Ryzen 7 5800H (16 logical CPUs) · Linux  
**Model:** `LiquidAI/LFM2.5-VL-3B` (`3.12B` parameters, `6.26 GB` BF16 safetensors, `Lfm2VlForConditionalGeneration` — SigLIP2 vision encoder + LiquidAI hybrid gated short-convolution / attention language backbone, 4-bit NF4 double-quantization via `bitsandbytes` with BF16 `vision_tower` & `multi_modal_projector`)  
**Runtime Stack:** Python `3.11.18`, `torch==2.15.0+cu132`, `transformers==5.27.1`, `bitsandbytes==0.51.0`, `ziglang==0.17.1`  
**Total Completed Runs:** **192 / 192 (100% OK, 0 OOMs)**

---

## 1. Critical Engineering Discovery: The Silent `bitsandbytes` + `SigLIP2` Blinding Bug

When `LiquidAI/LFM2.5-VL-3B` was initially loaded with default `BitsAndBytesConfig(load_in_4bit=True)`, the model became **completely blind** (`0.0%` field recall across all 4 hard smoke documents, emitting `<fcel>••••••...` loops or hallucinated novel text).

**Root Cause:** Unlike standard ViTs that use `nn.Conv2d` for patch embedding (which `bitsandbytes` skips automatically), `Siglip2VisionEmbeddings.patch_embedding` is an **`nn.Linear`**. Default 4-bit `bitsandbytes` therefore quantized `patch_embedding.weight` to **`torch.uint8`**. Inside `transformers/models/siglip2/modeling_siglip2.py:187`, `patch_embeds = self.patch_embedding(pixel_values.to(dtype=target_dtype))` casts normalized `[-1, +1]` floating-point image pixels to `self.patch_embedding.weight.dtype` (`torch.uint8`!), **silently destroying the entire visual input into binary/zero noise**.

**Fix:** Explicitly preserving the vision stack in BF16 via `llm_int8_skip_modules=["vision_tower", "model.vision_tower", "patch_embedding", "multi_modal_projector", "model.multi_modal_projector", "lm_head"]` kept peak VRAM at just **`3,022 MiB` device VRAM** (`2,762.5 MiB` PyTorch) and immediately restored **`0.0000` CER verbatim reading** at **`29.8–32.3 tok/s`**!

---

## 2. Measured Results (192 / 192 Runs)

Auto-generated summary table: [`summary.md`](./summary.md).

### A. Hard Failure-Mode Suite (24 Scanned PDFs × 3 Repeats = 72 Warm Runs)

| Failure Mode | OK | Med Sec | Pages/Min | Clean CER | Clean Recall | Raw CER | Tok/s | Peak Torch VRAM (MiB) | Peak Device VRAM (MiB) | Peak RSS (MB) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`two_column`** *(reading order)* | 18/18 | **`5.035`** | **`11.9`** | **`0.0000`** | **`1.0000`** | **`0.0000`** | `29.8` | `2,762.5` | `3,022` | `6,412` |
| **`dense_table`** *(6-col borderless)* | 18/18 | **`7.948`** | **`7.5`** | `0.0779`* | **`1.0000`** | `0.0779`* | `32.3` | `2,762.5` | `3,022` | `6,412` |
| **`noisy_receipt`** *(110 DPI skewed/noisy)* | 18/18 | **`5.095`** | **`11.8`** | **`0.0000`** | **`1.0000`** | **`0.0000`** | `30.0` | `2,762.2` | `3,022` | `6,412` |
| **`mixed_fineprint`** *(math/code/7.5pt)* | 18/18 | **`6.761`** | **`8.9`** | **`0.0043`** | `0.7778` | **`0.0043`** | `31.4` | `2,762.5` | `3,022` | `6,412` |

### B. Parity Suite (30 Synthetic Invoices: 90 Warm + 30 Cold = 120 Runs)

| Mode | Variant | OK | Med Sec | Pages/Min | Med Load (s) | Clean CER | Clean Recall | Raw CER† | Tok/s | Peak Device VRAM (MiB) | Peak RSS (MB) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **warm** | `digital` | 30/30 | `3.376` | `17.8` | `11.85` | **`0.0000`** | **`1.0000`** | `0.6957` | `26.1` | `3,022` | `6,493` |
| **warm** | `scan` | 30/30 | `3.685` | `16.3` | `11.85` | **`0.0000`** | **`1.0000`** | `0.8348` | `26.9` | `3,022` | `6,493` |
| **warm** | `degraded` | 30/30 | **`2.532`** | **`23.7`** | `11.85` | **`0.0000`** | **`1.0000`** | `0.0696` | `22.5` | `3,022` | `6,493` |
| **cold** | `digital` | 10/10 | `20.593` | `2.9` | `12.03` | **`0.0000`** | **`1.0000`** | `0.6957` | `21.3` | `3,022` | `6,491` |
| **cold** | `scan` | 10/10 | `20.805` | `2.9` | `12.03` | **`0.0000`** | **`1.0000`** | `0.8348` | `22.5` | `3,022` | `6,550` |
| **cold** | `degraded` | 10/10 | `19.624` | `3.1` | `12.03` | **`0.0000`** | **`1.0000`** | `0.0696` | `17.6` | `3,022` | `6,441` |

\* *On `dense_table`, every single region, numeric cell, parenthesized negative, YoY percentage, total, and `Audit Ref AUD-3100` was transcribed with **zero text errors**; the `0.0779` CER comes solely from left-aligned Markdown separator colons (`| :--- | :--- | ...`), which `clean_norm` does not strip.*  
† *On clean `digital`/`scan` invoices, `LFM2.5-VL-3B` spontaneously emitted IBM Docling OTSL table tags (`<fcel>Storage<fcel>874.00<nl>`), inflating `Raw CER` (`0.70–0.83`) while keeping `Clean CER = 0.0000`; on `degraded` invoices it emitted compact GFM pipe tables (`57` tokens, `2.532 s`).*

---

## 3. Architectural Takeaway: Hybrid Conv+Attention Without the Qwen3.5 Decode Cliff

Unlike `LightOnOCR-3-0.8B` (Qwen3.5 Gated DeltaNet), which collapsed to `3.0–3.6 tok/s` (`49–212 s/page`) in `transformers` without compiled `causal_conv1d`, **`LiquidAI/LFM2.5-VL-3B` decoded at `29.8–32.3 tok/s` in 4-bit NF4**:
- **~1.5× faster decode** than 4-bit Transformer rivals `Qwen2.5-VL-3B-Instruct` (`20–23 tok/s`), `Nanonets-OCR2-3B` (`20–24 tok/s`), and `DeepSeek-OCR-2` (`19–21 tok/s`).
- **Faster on all 4 hard categories** than native BF16 `Qwen3-VL-2B-Instruct` (`5.04` vs `5.36 s` `two_column`, `7.95` vs `9.06 s` `dense_table`, `5.10` vs `5.61 s` `noisy_receipt`, `6.76` vs `6.84 s` `mixed_fineprint`) while using **`1.68 GiB` LESS VRAM** (`3,022` vs `4,700 MiB`)!
- **Only genuine OCR errors across all 192 runs:** On 7.5pt `mixed_fineprint`, `LFM2.5-VL-3B` consistently misread `REF-550x` as `BEE-550x` (`6/6`) and `lr` as `Ir` (`4/6`), while nailing `||W||_2^2`, Python code, `$36,000`, and `Section 14.2(b)`.
