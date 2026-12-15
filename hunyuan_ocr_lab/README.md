# Tencent HunyuanOCR-1.5 (1.12B) Benchmark Lab — RTX 3060 6 GB

[![Python 3.11](https://img.shields.io/badge/Python-3.11-3776AB?style=flat-square&logo=python&logoColor=white)](./bench.py)
[![License: Hunyuan Community](https://img.shields.io/badge/Model%20License-Hunyuan%20Community-2563eb?style=flat-square)](https://huggingface.co/tencent/HunyuanOCR)
[![Measured](https://img.shields.io/badge/Measured-RTX%203060%206GB%20%7C%20Ryzen%207%205800H-111827?style=flat-square)](./results/summary.md)
[![Completed Runs](https://img.shields.io/badge/Completed%20Runs-216%2F216%20(100%25)-2ea44f?style=flat-square)](./results/summary.md)

**How does Tencent's `1.12B` `HunyuanOCR-1.5` (`tencent/HunyuanOCR`, 538k+ HF downloads) perform in native BF16 on an RTX 3060 6 GB—and how dramatically does prompt choice (`plain` vs. `parse`) affect titles, code, and legal footers?**

Wave-3 companion benchmark evaluating **`tencent/HunyuanOCR`** (`HunyuanOCR-1.5`, `2.25 GB` safetensors, `HunYuanVLForConditionalGeneration`, BF16) on the exact same 30-PDF parity suite and 24-PDF hard failure-mode suite.

---

## Measured Results — RTX 3060 Laptop 6 GB (216 / 216 Runs)

Full auto-generated summary: [`results/summary.md`](./results/summary.md) · Detailed qualitative audit & `plain` vs. `parse` prompt ablation: [`results/RESULTS.md`](./results/RESULTS.md).

### 1. Hard Suite — 24 Challenging Scanned PDFs (`plain` vs. `parse`)

| Failure Mode | Prompt Mode | OK | Med Sec | Pages/Min | Clean CER | Clean Recall | Raw CER | Tok/s | Peak VRAM (MiB) | Peak RSS (MB) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`two_column`** *(reading order)* | **`hunyuan-ocr-1.5-plain`** | 18/18 | **`4.357`** | **`13.8`** | **`0.0000`** | **`1.0000`** | **`0.0000`** | `34.9` | `2,464` | `2,555` |
| **`two_column`** | `hunyuan-ocr-1.5-parse` | 6/6 | `3.880` | `15.5` | `0.0789`† | `0.8571`† | `0.0789` | `32.7` | `2,464` | `2,645` |
| **`dense_table`** *(6-col borderless)* | **`hunyuan-ocr-1.5-plain`** | 18/18 | **`6.507`** | **`9.2`** | **`0.0000`** | **`1.0000`** | **`0.0623`** | `38.9` | `2,464` | `2,555` |
| **`dense_table`** | `hunyuan-ocr-1.5-parse` | 6/6 | `9.599` | `6.3` | `0.2296`† | `0.9500`† | `1.3400` | `40.0` | `2,464` | `2,645` |
| **`noisy_receipt`** *(110 DPI skewed/noisy)* | **`hunyuan-ocr-1.5-plain`** | 18/18 | **`3.986`** | **`15.1`** | **`0.0000`** | **`1.0000`** | **`0.0000`** | `39.1` | `2,464` | `2,555` |
| **`noisy_receipt`** | `hunyuan-ocr-1.5-parse` | 6/6 | `4.121` | `14.6` | **`0.0000`** | **`1.0000`** | **`0.0000`** | `37.9` | `2,464` | `2,645` |
| **`mixed_fineprint`** *(math/code/7.5pt)* | **`hunyuan-ocr-1.5-plain`** | 18/18 | **`5.725`** | **`10.5`** | `0.0304`* | `0.8889`* | `0.0405` | `37.4` | `2,464` | `2,555` |
| **`mixed_fineprint`** | `hunyuan-ocr-1.5-parse` | 6/6 | `7.239` | `8.3` | `0.7496`† | `0.0000`† | `0.7496` | `38.6` | `2,464` | `2,645` |

### 2. Parity Suite (`hunyuan-ocr-1.5-plain`: 30 Synthetic Invoices)

| Mode | Variant | OK | Med Sec | Pages/Min | Clean CER | Clean Recall | Raw CER | Tok/s | Peak VRAM (MiB) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **warm** | `digital` / `scan` / `degraded` | 90/90 | **`2.36–2.38`** | **`25.2–25.5`** | **`0.0000`** | **`1.0000`** | `0.07–0.17` | `25.2–25.4` | `2,464` |
| **cold** | `digital` / `scan` / `degraded` | 30/30 | **`9.65`** | **`6.2`** | **`0.0000`** | **`1.0000`** | `0.07–0.17` | `21.3–21.5` | `2,464` |

\* *Zero actual OCR errors on `mixed_fineprint` in `plain` mode (`lr = 3e-4`, `||W||_2^2`, fenced Python, and the 7.5pt legal notice are all verbatim); the `0.0304` CER comes strictly from valid LaTeX inline-math formatting (`$ O(n \log n) $`).*  
† *`parse` mode obeyed its "ignore headers/footers" clause by dropping top titles and 7.5pt legal footers, and mis-rendered Python code inside LaTeX math.*

---

## Key Findings (RTX 3060 6 GB)

1. **Best All-Around ~1B Native BF16 VLM (`2,464 MiB` VRAM, Fastest Exact Cold GPU Start at `9.65 s`):**
   - Outperforms `GLM-OCR` (`3,490 MiB`), `LightOnOCR-3-1B` (`3,064 MiB`), `PaddleOCR-VL` (`4,112 MiB`), and `MinerU2.5-Pro` (`2,992 MiB`) in both VRAM and parity throughput (`25.2–25.5 ppm` warm, `9.65 s` cold), while producing clean GFM Markdown tables (`0.0623` raw CER on `dense_table`).
2. **Zero True Transcription Errors Across All 192 `plain` Runs:**
   - Scored `0.0000` clean CER across 6 of 7 categories and nailed every single character of `mixed_fineprint` (only formatting `O(n log n)` as `$ O(n \log n) $`).
3. **Avoid the README's Default "Ignore Headers/Footers" `parse` Prompt on General Documents:**
   - Switching from `parse` to `plain` (`请提取图片中的文字内容。`) jumped `two_column` recall from `85.7%` → `100%`, `dense_table` CER from `0.2296` → `0.0000`, and `mixed_fineprint` recall from `0%` → `88.9%` (`100%` semantically).

---

## Quick Start & Reproduction

Requires the sibling datasets in [`../ocr_benchmark_lab/dataset`](../ocr_benchmark_lab/dataset) and [`../lighton_ocr_lab/hard_dataset`](../lighton_ocr_lab/hard_dataset):

```bash
cd hunyuan_ocr_lab
uv venv --python 3.11 --seed .venv
uv pip install --python .venv/bin/python -r requirements.txt

.venv/bin/python bench.py --suite parity --mode warm --prompt-mode plain --repeats 3
.venv/bin/python bench.py --suite parity --mode cold --prompt-mode plain --repeats 1
.venv/bin/python bench.py --suite hard   --mode warm --prompt-mode plain --repeats 3
.venv/bin/python bench.py --suite hard   --mode warm --prompt-mode parse --repeats 1
.venv/bin/python summarize.py --root results | tee results/summary.md
```

---

## Folder Structure

```text
hunyuan_ocr_lab/
├── README.md          # This guide & 216-run RTX 3060 benchmark overview
├── hunyuan_worker.py  # HunyuanOCR-1.5 BF16 worker supporting plain & parse prompt modes
├── bench.py           # Unified warm/cold benchmark harness reusing parity & hard manifests
├── summarize.py       # Aggregates metrics.jsonl with token throughput & VRAM telemetry
├── requirements.txt   # Python dependencies (torch, transformers>=5.0.0, accelerate)
└── results/
    ├── RESULTS.md     # Detailed qualitative audit & plain-vs-parse prompt ablation
    ├── summary.md     # Auto-generated 216-run summary table
    ├── gpu.txt        # Captured nvidia-smi snapshot
    ├── cpu.txt        # Captured lscpu snapshot
    └── packages.txt   # Exact pip list of the measured .venv
```
