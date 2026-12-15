# Classic Non-VLM Industrial OCR Lab (`RapidOCR` CPU vs. `EasyOCR` GPU) — RTX 3060 6 GB / Ryzen 7 5800H

**Hardware:** AMD Ryzen 7 5800H (16 logical CPUs) · NVIDIA GeForce RTX 3060 Laptop GPU (`6,144 MiB` total VRAM, `5,806 MiB` usable in CUDA, Driver `595.112.07`, CUDA `13.2`) · Linux  
**Engines:**
- **`rapidocr-cpu`:** `rapidocr==3.10.1` + `onnxruntime==1.32.0` (PP-OCRv4 detection + classification + recognition ONNX pipeline, pure CPU, **`0 MiB` VRAM**)
- **`easyocr-gpu`:** `easyocr==1.7.2` (CRAFT text detector + ResNet/LSTM CRNN recognizer on CUDA, `2,778 MiB` device VRAM)  
**Total Completed Runs:** **384 / 384 (100% OK: 192 `rapidocr-cpu` + 192 `easyocr-gpu`)**

---

## 1. The Enterprise Reality Check: When Is Classic Non-VLM OCR Enough vs. When Do You Need a VLM?

Most production pipelines still run classical two-module **text-detector + line-recognizer** engines (`RapidOCR` / PaddleOCR ONNX, `EasyOCR`, `Tesseract`) instead of vision-language models. Putting `rapidocr-cpu` and `easyocr-gpu` directly on the exact same 30-PDF parity suite and 24-PDF hard failure-mode suite as our 17 VLMs produces an unmistakable boundary:

1. **Where `RapidOCR` (PP-OCRv4 ONNX, `0 MiB` VRAM) Wins Decisively:**
   - On single-column receipts (`noisy_receipt`: **`0.870 s`, `68.9 ppm`, `0.0000` CER, `100%` recall**), flat tables (`dense_table`: **`1.448 s`, `41.4 ppm`, `0.0000` CER, `100%` recall**), clean invoices (`1.09–1.11 s`, `54–55 ppm`, `0.0000` CER), and even technical fineprint (`mixed_fineprint`: **`1.486 s`, `40.4 ppm`, `0.0051` CER**, beating `ocria-nano` and matching `LightOnOCR-3-0.8B` at **46× faster speed** with zero GPU!), `RapidOCR` on CPU is astonishingly strong.
2. **Where Classical Detector+Recognizer OCR Breaks Catastrophically (`0.628` CER on `two_column`):**
   - Without a 2D layout reading-order model, standard Y-bucketed line sorting **interleaves left-column and right-column lines** (`"1. Revenue and Margin Summary 2. Capital Outlook and Risk"` → `"Total quarterly revenue reached \$194.4M, Planned capital expenditure is \$60.0M,"`), driving CER to **`0.6284` (`RapidOCR`)** and **`0.6272` (`EasyOCR`)** even when every individual word is recognized accurately!
   - Classical OCR also emits **unstructured flat text** (no HTML `<table>`, no Markdown pipe tables, no fenced code blocks, no headings).
3. **Why `EasyOCR` on GPU Is Now Obsoleted by Sub-1B VLMs:**
   - `easyocr-gpu` uses **`2,778 MiB` VRAM**—**more VRAM than `Granite-Docling-V2-500M` (`1,672 MiB`), `Nemotron-3.5-Parse` (`2,032 MiB`), and `HunyuanOCR-1.5` (`2,464 MiB`)**—yet corrupts financial currency symbols (`\$49.95` → `549.95`, `\$131.54` → `8131 .54`, `64.3%` recall on receipts) and technical symbols (`=` → `-`, `||W||_2^2` → `IIWII_2^2`, `55.6%` recall on fine print).

---

## 2. Measured Results (384 / 384 Runs)

Auto-generated summary table: [`summary.md`](./summary.md).

### A. Hard Failure-Mode Suite (24 Scanned PDFs × 3 Repeats × 2 Engines = 144 Warm Runs)

| Failure Mode | Engine | OK | Med Boxes | Med Sec | Pages/Min | Clean CER | Clean Recall | Raw CER | Peak VRAM (MiB) | Peak RSS (MB) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`two_column`** *(reading order)* | `rapidocr-cpu` | 18/18 | `17.0` | `1.483` | `40.5` | `0.6284`* | `1.0000` | `0.6284` | **`0`** | `809` |
| **`two_column`** | `easyocr-gpu` | 18/18 | `19.0` | `0.922` | `65.1` | `0.6272`* | `1.0000` | `0.6272` | `2,778` | `1,477` |
| **`dense_table`** *(6-col borderless)* | **`rapidocr-cpu`** | 18/18 | `44.0` | **`1.448`** | **`41.4`** | **`0.0000`** | **`1.0000`** | **`0.0000`** | **`0`** | `809` |
| **`dense_table`** | `easyocr-gpu` | 18/18 | `44.0` | `0.909` | `66.0` | `0.0169` | `1.0000` | `0.0169` | `2,778` | `1,477` |
| **`noisy_receipt`** *(110 DPI skewed/noisy)* | **`rapidocr-cpu`** | 18/18 | `13.0` | **`0.870`** | **`68.9`** | **`0.0000`** | **`1.0000`** | **`0.0000`** | **`0`** | `809` |
| **`noisy_receipt`** | `easyocr-gpu` | 18/18 | `30.5` | `0.475` | `126.4` | `0.0501`† | `0.6429`† | `0.0501` | `2,778` | `1,477` |
| **`mixed_fineprint`** *(math/code/7.5pt)* | **`rapidocr-cpu`** | 18/18 | `10.0` | **`1.486`** | **`40.4`** | **`0.0051`** | `0.8889` | **`0.0051`** | **`0`** | `809` |
| **`mixed_fineprint`** | `easyocr-gpu` | 18/18 | `22.0` | `0.935` | `64.2` | `0.0405`† | `0.5556`† | `0.0405` | `2,778` | `1,477` |

### B. Parity Suite (30 Synthetic Invoices × 2 Engines: 180 Warm + 60 Cold = 240 Runs)

| Mode | Engine | Variant | OK | Med Sec | Pages/Min | Clean CER | Clean Recall | Peak VRAM (MiB) | Peak RSS (MB) |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **warm** | `rapidocr-cpu` | `digital` / `scan` | 60/60 | **`1.09–1.11`** | **`54.1–54.8`** | **`0.0000`** | **`1.0000`** | **`0`** | `805` |
| **warm** | `rapidocr-cpu` | `degraded` | 30/30 | `1.094` | `54.8` | `0.0087`‡ | `0.8333`‡ | **`0`** | `805` |
| **cold** | `rapidocr-cpu` | `digital` / `scan` / `degraded` | 30/30 | **`2.42–2.56`** | **`23.5–24.8`** | `0.0000` / `0.0087` | `1.00` / `0.833` | **`0`** | `485–504` |
| **warm** | `easyocr-gpu` | `digital` / `scan` | 60/60 | **`0.59–0.61`** | **`97.8–101.0`** | **`0.0000`** | **`1.0000`** | `2,778` | `1,455` |
| **warm** | `easyocr-gpu` | `degraded` | 30/30 | `0.604` | `99.4` | `0.0087`‡ | `0.8333`‡ | `2,778` | `1,455` |
| **cold** | `easyocr-gpu` | `digital` / `scan` / `degraded` | 30/30 | `6.03–6.05` | `9.9` | `0.0000` / `0.0087` | `1.00` / `0.833` | `2,778` | `1,308` |

\* *Both `rapidocr-cpu` and `easyocr-gpu` interleaved left and right columns line-by-line on `two_column` (`0.627–0.628` CER).*  
† *`easyocr-gpu` systematically misread `\$` as `5`/`8`/`S` on thermal receipts (`\$49.95` → `549.95`, `\$131.54` → `8131 .54`) and corrupted `=`/`||W||_2^2`/`SPEC-5000` on `mixed_fineprint`.*  
‡ *On 85 DPI `degraded` invoices, both engines read `Invoice reference` as `Invoice reterence` (`0.0087` CER).*

---

## 3. CPU-Only Showdown: `RapidOCR` (PP-OCRv4 ONNX) vs. `ocria-nano` 1.5.0

| Category | `RapidOCR` (PP-OCRv4 ONNX, `0 MiB`) | `ocria-nano` 1.5.0 (ONNX, `0 MiB`) | Winner |
| :--- | :--- | :--- | :--- |
| `parity` cold (`digital`/`scan`/`degraded`) | `2.42–2.56 s` (`0.0000` / `0.0087` deg) | **`1.11–1.27 s`** (**`0.0000` all**) | `ocria-nano` (2× faster cold & cleaner degraded) |
| `two_column` | `1.48 s` / `0.6284` CER (scrambled!) | **`1.27 s`** / **`0.0015`** CER (`85.7%` rec) | `ocria-nano` (preserves 2-col reading order!) |
| `dense_table` | **`1.45 s`** / **`0.0000`** CER / **`100%`** | `1.91 s` / **`0.0000`** CER / **`100%`** | `RapidOCR` (24% faster) |
| `noisy_receipt` | **`0.87 s`** / **`0.0000`** CER / **`100%`** | `1.12 s` / `0.0167` CER / `57.1%` | **`RapidOCR` (huge win: 100% vs 57% recall!)** |
| `mixed_fineprint` | `1.49 s` / **`0.0051`** CER / **`88.9%`** | **`1.27 s`** / `0.0101` CER / `77.8%` | **`RapidOCR` (2× lower CER, higher recall!)** |
