# ByteDance Dolphin (0.39B Swin+mBART) Benchmark Results — RTX 3060 6 GB

**Hardware:** NVIDIA GeForce RTX 3060 Laptop GPU (`6,144 MiB` total VRAM, `5,806 MiB` usable in CUDA, Compute Capability 8.6, Driver `595.112.07`, CUDA `13.2`) · AMD Ryzen 7 5800H (16 logical CPUs) · Linux  
**Model:** `ByteDance/Dolphin` (`0.39B` parameters, `804 MB` safetensors, MIT License, ACL 2025, `VisionEncoderDecoderModel` — Swin Transformer vision encoder + 10-layer mBART decoder, FP16, two-stage parallel-batched heterogeneous anchor prompting)  
**Runtime Stack:** Python `3.11.18`, `torch==2.15.0+cu132`, `transformers==5.27.1`  
**Total Completed Runs:** **192 / 192 (100% OK)**

---

## 1. Architectural Significance: Parallel-Batched Two-Stage Parsing at `0.39B`

`ByteDance/Dolphin` (ACL 2025) pairs an ultra-compact **Swin Transformer + mBART** `VisionEncoderDecoderModel` (`804 MB`) with a two-stage analyze-then-parse pipeline:

1. **Stage 1 (Reading-Order Layout Anchors):** Runs `"Parse the reading order of this document."` to emit `[x1,y1,x2,y2][label]` anchors (`header`, `sec`, `para`, `tab`, `code`, `anno`, `cap`).
2. **Stage 2 (Parallel-Batched Element Decoding):** Groups crops by anchor type (`tab`, `equ`, `code`, `text`) and runs **batched** inference (`max_batch_size=8`) with heterogeneous prompts (`"Parse the table in the image."`, `"Read code in the image."`, `"Read text in the image."`).

This lab provides a direct contrast against both **sequential two-stage parsing** (`MinerU2.5-Pro-1.2B`) and **single-pass end-to-end parsers** (`Nemotron-3.5-Parse`, `Granite-Docling-V2-500M`), exposing both the **massive throughput advantage** (`42–49 ppm` warm parity, `9.88–9.99 s` fastest cold GPU) and the **classic Stage-1 cascading-failure vulnerability** of two-stage crop pipelines.

---

## 2. Measured Results (192 / 192 Runs)

Auto-generated summary table: [`summary.md`](./summary.md).

### A. Hard Failure-Mode Suite (24 Scanned PDFs × 3 Repeats = 72 Warm Runs)

| Failure Mode | OK | Med Blocks | Med S1 (s) | Med S2 (s) | Med Sec | Pages/Min | Clean CER | Clean Recall | Raw CER | Peak Device VRAM (MiB) | Peak RSS (MB) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`two_column`** *(reading order)* | 18/18 | `9.5` | `1.429` | `1.467` | **`2.980`** | **`20.1`** | **`0.0029`** | **`1.0000`** | `0.0029` | `3,106` | `1,929` |
| **`dense_table`** *(6-col borderless)* | 18/18 | `3.0` | `0.484` | `2.214` | **`2.795`** | **`21.5`** | **`0.0026`** | **`1.0000`** | `1.1870` | `3,106` | `1,929` |
| **`noisy_receipt`** *(110 DPI skewed/noisy)* | 18/18 | `1.0` | `0.206` | `0.697` | `0.920` | `65.2` | `0.5316`* | `0.5000`* | `0.5316` | `3,106` | `1,929` |
| **`mixed_fineprint`** *(math/code/7.5pt)* | 18/18 | `6.0` | `0.901` | `1.648` | **`2.638`** | **`22.7`** | **`0.0058`** | `0.8889` | `0.0058` | `3,106` | `1,929` |

### B. Parity Suite (30 Synthetic Invoices: 90 Warm + 30 Cold = 120 Runs)

| Mode | Variant | OK | Med Blocks | Med S1 (s) | Med S2 (s) | Med Sec | Pages/Min | Clean CER | Clean Recall | Peak Device VRAM (MiB) | Peak RSS (MB) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **warm** | `digital` | 30/30 | `2.5` | `0.521` | `0.762` | **`1.352`** | **`44.4`** | `0.0609`† | `0.9167`† | **`1,594`** | `1,886` |
| **warm** | `scan` | 30/30 | `2.0` | `0.417` | `0.716` | **`1.227`** | **`48.9`** | `0.4174`† | `0.6667`† | **`1,594`** | `1,886` |
| **warm** | `degraded` | 30/30 | `2.5` | `0.519` | `0.814` | **`1.428`** | **`42.0`** | `0.1870`† | `0.8333`† | **`1,594`** | `1,886` |
| **cold** | `digital` | 10/10 | `2.5` | `1.001` | `0.801` | **`9.991`** | **`6.0`** | `0.0609`† | `0.9167`† | **`1,405`** | `1,843` |
| **cold** | `scan` | 10/10 | `2.0` | `0.923` | `0.761` | **`9.877`** | **`6.1`** | `0.4174`† | `0.6667`† | **`1,216`** | `1,842` |
| **cold** | `degraded` | 10/10 | `2.5` | `0.998` | `0.865` | **`9.891`** | **`6.1`** | `0.1870`† | `0.8333`† | **`1,405`** | `1,839` |

\* *Bimodal Stage-1 failure on `noisy_receipt`: `3/6` receipts (`00`, `02`, `04`) achieved `100%` field recall (`0.067–0.077` CER), while `3/6` (`01`, `03`, `05`) produced a collapsed Stage-1 box returning only `4` characters (`0.987` CER, `0%` recall).*  
† *Stage-1 layout drop on `parity`: every invoice segmented as 3 blocks (`['para', 'tab', 'para']`: `5/10` digital, `2/10` scan, `4/10` degraded) scored `0.0000` CER and `100%` recall; invoices mis-segmented as `['tab', 'cap']` (2 blocks) dropped the trailing `Total` line (`0.4174` CER, `66.7%` recall).*

---

## 3. Qualitative Error Audit: Anatomy of Stage-1 Cascading Failure

Audited directly on generated outputs in `results/{parity,hard}/warm/dolphin-0.39b/`:

1. **Why Structured Academic/Report Layouts Shine (`two_column`, `dense_table`, `mixed_fineprint`):**
   - On `mixed_fineprint` (`0.0058` CER — **lower than `Granite-Docling-V2-500M` (`0.0072`) and `Nemotron-3.5-Parse` (`0.0159`)**!), Dolphin nailed BOTH `lr = 3e-4` AND `||W||_2^2`, preserved the Python code snippet, and transcribed the 7.5pt `LEGAL NOTICE` (`100%` recall on `01_mixed_fineprint`). Its only systematic miss on the other 5/6 fineprint pages was inserting a space inside the currency amount (`\$ 36,000` instead of `\$36,000`).
   - On `dense_table` (`0.0026` CER, `100%` recall) and `two_column` (`0.0029` CER, `100%` recall), reading order and HTML tables were near-flawless; the tiny `0.0029` CER came from tight Stage-1 crop boxes clipping 1–2 leftmost characters (`the` → `he`).
2. **Why Minimal Invoices & Noisy Receipts Trigger Unrecoverable Stage-1 Drops:**
   - On `parity` scans, Stage 1 frequently predicted `['tab', 'cap']` (2 blocks) instead of `['para', 'tab', 'para']` (3 blocks), omitting the `Total` footer before Stage 2 ever saw the pixels.
   - On `noisy_receipt`, Stage 1 classified the monospace receipt as a single `['code']` block: on 3/6 documents it clipped right-edge prices (`\$49.95` → `\$4`) while keeping totals (`100%` recall), and on 3/6 documents the predicted crop collapsed to `"2015"` (`0%` recall).
3. **VRAM Scaling Under Parallel Batching:**
   - Single-block / 3-block parity pages used just **`978.5–1,191.3 MiB` PyTorch (`1,216–1,594 MiB` device VRAM)**—making Dolphin the lightest 2025/2026 GPU model on simple documents. Batching 8 crops simultaneously on 11-block `two_column` pages raised peak VRAM to `2,466.3 MiB` PyTorch (`3,106 MiB` device VRAM), still with `2.7 GiB` of headroom on a 6 GB GPU.
