# NVIDIA Nemotron-3.5-Parse (0.63B) Benchmark Results — RTX 3060 6 GB

**Hardware:** NVIDIA GeForce RTX 3060 Laptop GPU (`6,144 MiB` total VRAM, `5,806 MiB` usable in CUDA, Compute Capability 8.6, Driver `595.112.07`, CUDA `13.2`) · AMD Ryzen 7 5800H (16 logical CPUs) · Linux  
**Model:** `nvidia/Nemotron-3.5-Parse` (`0.631B` parameters, `2.73 GB` safetensors, OpenMDW-1.1, C-RADIOv4-SO400M vision encoder + causal visual-prefix mBART GQA decoder, BF16)  
**Runtime Stack:** Python `3.11.18`, `torch==2.15.0+cu132`, `transformers==5.19.0`, `timm==1.0.32`, `beautifulsoup4==4.14.3`  
**Total Completed Runs:** **192 / 192 (100% OK, 192 / 192 `ParseOK`)**

---

## 1. Critical Engineering Finding: `transformers>=5.20` Silent KV-Cache Regression (>50× Slowdown)

When first tested with `transformers==5.27.1`, `nvidia/Nemotron-3.5-Parse` emitted `[transformers] past_key_values/cache_params are deprecated. Use cache instead.` and took **>5 minutes for 4 pages** at 100% GPU utilization.

**Root Cause:** In `transformers>=5.20`, `GenerationMixin` passes the KV cache via `cache=...` in `kwargs` instead of `past_key_values=...`. Inside the checkpoint's shipped `hf_nemotron_parse_modeling.py`, both `prepare_inputs_for_generation(...)` and `forward(...)` execute `del kwargs`, silently discarding `cache` on every decode step. As a result, `past_key_values` stayed `None`, forcing the model to **re-run the entire 400M-parameter C-RADIO vision encoder and full decoder prefill on every single output token**.

**Fix:** Pinning `transformers>=5.14.1,<5.20` (`transformers==5.19.0`, matching the checkpoint's own `pyproject.toml`) restored KV caching immediately, cutting single-page latency on `00_two_column.pdf` from >75 s to **3.38 s cold / 2.96 s warm (`68.7–135.7 tok/s`)**.

---

## 2. Measured Results (192 / 192 Runs)

Auto-generated summary table: [`summary.md`](./summary.md).

### A. Hard Failure-Mode Suite (24 Scanned PDFs × 3 Repeats = 72 Warm Runs)

| Failure Mode | OK | ParseOK | Med Sec | Pages/Min | Clean CER | Clean Recall | Raw CER* | Tok/s | Peak Torch VRAM (MiB) | Peak Device VRAM (MiB) | Peak RSS (MB) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`two_column`** *(reading order)* | 18/18 | 18/18 | **`3.025`** | **`19.8`** | **`0.0000`** | **`1.0000`** | `0.0000` | `67.2` | `1,558.0` | `2,032` | `4,432` |
| **`dense_table`** *(6-col borderless)* | 18/18 | 18/18 | **`3.950`** | **`15.2`** | **`0.0052`** | **`1.0000`** | `1.2987` | `91.3` | `1,558.0` | `2,032` | `4,432` |
| **`noisy_receipt`** *(110 DPI skewed/noisy)* | 18/18 | 18/18 | **`2.081`** | **`28.8`** | **`0.0067`** | **`1.0000`** | `0.0067` | `132.6` | `1,440.8` | `2,032` | `4,432` |
| **`mixed_fineprint`** *(math/code/7.5pt)* | 18/18 | 18/18 | **`3.508`** | **`17.1`** | **`0.0159`** | **`0.8889`** | `0.0159` | `81.1` | `1,558.0` | `2,032` | `4,432` |

### B. Parity Suite (30 Synthetic Invoices: 90 Warm + 30 Cold = 120 Runs)

| Mode | Variant | OK | ParseOK | Med Sec | Pages/Min | Med Load (s) | Clean CER | Clean Recall | Raw CER* | Tok/s | Peak Device VRAM (MiB) | Peak RSS (MB) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **warm** | `digital` | 30/30 | 30/30 | **`2.465`** | **`24.3`** | `3.82` | **`0.0000`** | **`1.0000`** | `1.3043` | `43.9` | `2,030` | `4,461` |
| **warm** | `scan` | 30/30 | 30/30 | **`2.485`** | **`24.1`** | `3.82` | **`0.0000`** | **`1.0000`** | `1.3043` | `43.0` | `2,030` | `4,461` |
| **warm** | `degraded` | 30/30 | 30/30 | **`2.513`** | **`23.9`** | `3.82` | **`0.0000`** | **`1.0000`** | `1.5391` | `44.7` | `2,030` | `4,461` |
| **cold** | `digital` | 10/10 | 10/10 | `11.143` | `5.4` | `3.81` | **`0.0000`** | **`1.0000`** | `1.3043` | `37.3` | `2,030` | `4,431` |
| **cold** | `scan` | 10/10 | 10/10 | `11.154` | `5.4` | `3.81` | **`0.0000`** | **`1.0000`** | `1.3043` | `37.5` | `2,030` | `4,431` |
| **cold** | `degraded` | 10/10 | 10/10 | `11.143` | `5.4` | `3.81` | **`0.0000`** | **`1.0000`** | `1.5391` | `39.2` | `2,030` | `4,453` |

\* *`Raw CER` is inflated (`1.30–1.54`) on tabular documents (`parity` invoices and `dense_table`) solely because `nemotron_parse.postprocess_document()` exports structured tables as compact HTML `<table><tr><td>...</td></tr></table>` tags rather than plain text. Stripping HTML/Markdown markup (`Clean CER`) confirms `0.0000` error across all 120 parity runs and `0.0052` on `dense_table`.*

---

## 3. Qualitative Error Audit

Audited directly on generated outputs in `results/{parity,hard}/warm/nemotron-3.5-parse/`:

1. **`parity` (`digital`, `scan`, `degraded` — 120/120 exact):** Zero text or numeric errors across all 30 invoices. On `00_degraded`, `Total 2985.00` was placed inside the bottom row of the HTML `<table>` rather than as a trailing paragraph, preserving 100% of invoice text (`0.0000` clean CER, `100%` field recall) — notably cleaner than `Granite-Docling-V2-500M`, which duplicated `Total` on degraded scans (`0.1217` CER).
2. **`two_column` (`0.0000` CER, `100%` recall):** Flawless two-column reading order with structured Markdown headings (`# **...**`, `## 1. ...`, `## 2. ...`) and every financial KPI preserved verbatim.
3. **`dense_table` (`0.0052` CER, `100%` recall):** All 6 columns, negative parenthesized entries `(16.7)`, signed YoY percentages (`-0.4%`, `+0.5%`, `+14.3%`), bold totals, and `Audit Ref AUD-3100` were extracted cleanly inside valid HTML `<table>` markup.
4. **`noisy_receipt` (`0.0067` CER, `100%` recall):** Captured every SKU, quantity, dollar amount, tax, total due, receipt ID, and auth code at **28.8 pages/min**. The `0.0067` CER comes solely from dropped whitespace between adjacent left/right columns on 3 lines (`DATE2026-11-10`, `SUBTOTAL$131.54`, `AUTH CODE731000`, `**TOTAL DUE****$142.39**`).
5. **`mixed_fineprint` (`0.0159` CER, `88.9%` recall):** Captured the complete 7.5pt `LEGAL NOTICE` (`Section 14.2(b)`, `\$36,000`, `REF-5500`), every hyperparameter, and the Python code block. The **single missed field across all 24 hard documents** (`6/6` on `mixed_fineprint`) was `||W||_2^2`, which Nemotron emitted as `\[|W\]_2^2`. Minor Markdown escaping (`configure\_kernel`, `clip\_norm`) also contributed to the `0.0159` CER.

---

## 4. Comparison vs. Wave-1 RTX 3060 GPU Champion (`Granite-Docling-V2-500M`)

| Metric | `Nemotron-3.5-Parse` (0.63B) | `Granite-Docling-V2-500M` (0.50B) | Delta |
| :--- | ---: | ---: | :--- |
| Peak Device VRAM | `2,030–2,032 MiB` | **`1,668–1,672 MiB`** | Granite uses `360 MiB` less VRAM |
| Parity Warm (`digital`/`scan`/`degraded`) | `2.47 / 2.49 / 2.51 s` (`0.0000` CER all) | **`1.87 / 1.88 / 2.07 s`** (`0.1217` CER degraded) | Granite 24% faster; Nemotron cleaner on degraded |
| Hard `two_column` | **`3.025 s`** (`0.0000` CER, `100%`) | `3.973 s` (`0.0000` CER, `100%`) | **Nemotron 24% faster** |
| Hard `dense_table` | **`3.950 s`** (`0.0052` CER, `100%`) | `5.280 s` (`0.0000` CER, `100%`) | **Nemotron 25% faster** |
| Hard `noisy_receipt` | **`2.081 s`** (`0.0067` CER, `100%`) | `4.560 s` (`0.0000` CER, `100%`) | **Nemotron 2.19× faster** |
| Hard `mixed_fineprint` | **`3.508 s`** (`0.0159` CER, `88.9%`) | `5.703 s` (`0.0072` CER, `88.9%`) | **Nemotron 38% faster** |

**Takeaway:** `Nemotron-3.5-Parse` establishes a **new RTX 3060 6 GB speed record on all four hard failure-mode categories** (`15.2–28.8 pages/min`, `67–133 tok/s`) while staying under `2.0 GiB` device VRAM and achieving `0.0000` clean CER across all 120 parity invoice runs.
