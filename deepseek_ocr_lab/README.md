# DeepSeek-OCR-2 (4-Bit NF4) Benchmark Lab — RTX 3060 6 GB

[![Python 3.11](https://img.shields.io/badge/Python-3.11-3776AB?style=flat-square&logo=python&logoColor=white)](./bench.py)
[![License: Apache 2.0](https://img.shields.io/badge/Model%20License-Apache%202.0-2563eb?style=flat-square)](https://huggingface.co/deepseek-ai/DeepSeek-OCR-2)
[![Quantization](https://img.shields.io/badge/Quantization-4--bit%20NF4%20(bitsandbytes)-7c3aed?style=flat-square)](./deepseek_worker.py)
[![Completed Runs](https://img.shields.io/badge/Completed%20Runs-216%2F216%20(100%25)-2ea44f?style=flat-square)](./results/summary.md)

**Can you squeeze DeepSeek's 3B MoE `DeepSeek-OCR-2` (`6.78 GB` in BF16) onto a 6 GB RTX 3060 Laptop GPU via 4-bit NF4 quantization—and how does its Visual Causal Flow architecture hold up against native BF16 sub-1B OCR VLMs (`Granite-Docling-V2-500M`, `GLM-OCR`, `LightOnOCR-3`, `PaddleOCR-VL`)?**

Wildcard 4-bit companion benchmark to [`../ocr_benchmark_lab`](../ocr_benchmark_lab), [`../lighton_ocr_lab`](../lighton_ocr_lab), [`../glm_ocr_lab`](../glm_ocr_lab), and [`../granite_docling_lab`](../granite_docling_lab) evaluating **`deepseek-ai/DeepSeek-OCR-2`** (`bitsandbytes 0.51.0` 4-bit NF4 + double quant, `transformers 4.46.3`, eager attention) on the exact same 30-PDF parity suite and 24-PDF hard failure-mode suite.

---

## Measured Results — RTX 3060 Laptop 6 GB (216 / 216 Runs)

Full auto-generated summary: [`results/summary.md`](./results/summary.md) · Complete **5-Lab RTX 3060 6 GB Master Leaderboard**: [`results/RESULTS.md`](./results/RESULTS.md).

### 1. Hard Suite — 24 Challenging Scanned PDFs Across 4 Failure Modes

| Failure Mode | Prompt Mode | OK | Med Sec | Pages/Min | Clean CER | Clean Recall | Tok/s | Peak VRAM (MiB) | Peak RSS (MB) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`two_column`** *(reading order)* | **`Free OCR.`** | 18/18 | **`7.767`** | **`7.7`** | **`0.0000`** | **`1.0000`** | `19.4` | `4,766` | `7,373` |
| **`two_column`** | `<\|grounding\|>` MD | 6/6 | `10.013` | `6.0` | `0.0789`* | `0.8571`* | `20.2` | `4,748` | `7,344` |
| **`dense_table`** *(6-col borderless)* | **`Free OCR.`** | 18/18 | **`13.380`** | **`4.5`** | `0.0026` | **`1.0000`** | `21.2` | `4,766` | `7,373` |
| **`dense_table`** | `<\|grounding\|>` MD | 6/6 | `15.224` | `3.9` | **`0.0000`** | **`1.0000`** | `21.2` | `4,748` | `7,344` |
| **`noisy_receipt`** *(110 DPI skewed/noisy)* | **`Free OCR.`** | 18/18 | **`7.954`** | **`7.5`** | **`0.0000`** | **`1.0000`** | `19.1` | `4,766` | `7,373` |
| **`noisy_receipt`** | `<\|grounding\|>` MD | 6/6 | `18.198` | `3.3` | **`0.0000`** | **`1.0000`** | `21.2` | `4,748` | `7,344` |
| **`mixed_fineprint`** *(math/code/7.5pt)* | **`Free OCR.`** | 18/18 | **`10.489`** | **`5.7`** | `0.0398` | **`0.8889`** | `20.5` | `4,766` | `7,373` |
| **`mixed_fineprint`** | `<\|grounding\|>` MD | 6/6 | `15.341` | `3.9` | `0.0391`† | `0.8333`† | `21.0` | `4,748` | `7,344` |

\* *`<|grounding|>Convert the document to markdown.` skipped the top bold title banner (`OPS-2000`) on `6/6` `two_column` PDFs; `Free OCR.` preserved every title (`0.0000` CER).*  
† *Grounded mode dropped the 7.5pt legal clause on `1/6` `mixed_fineprint` PDFs (`00_mixed_fineprint`, `0.4096` CER); `Free OCR.` kept all `18/18`.*

### 2. Parity Suite — 30 Synthetic Invoices (`digital`, `scan`, `degraded`)

| Mode | Prompt Mode | Variant | OK | Med Sec | Pages/Min | Clean CER | Clean Recall | Tok/s | Peak VRAM (MiB) | Peak RSS (MB) |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **warm** | `Free OCR.` | `digital` / `scan` / `degraded` | 90/90 | **`4.03–4.06`** | **`14.8–14.9`** | **`0.0000`** | **`1.0000`** | `16.0–16.1` | `4,768` | `7,370` |
| **cold** | `Free OCR.` | `digital` / `scan` / `degraded` | 30/30 | `17.24–17.29` | `3.5` | **`0.0000`** | **`1.0000`** | `13.9–14.0` | `4,766` | `7,361–7,416` |

---

## Key Findings (RTX 3060 6 GB)

1. **Fits Cleanly on 6 GB VRAM via 4-Bit NF4:** Compresses the `6.78 GB` BF16 checkpoint down to **`3.37 GiB` PyTorch / `4.75–4.77 GiB` device VRAM** (`216/216` runs with zero OOMs), with no `flash-attn` build required (`_attn_implementation="eager"`).
2. **Faster Than BF16 `LightOnOCR-3-1B` Despite 3× More Total Parameters:** At **`4.05 s/page` (`14.8 ppm`)** on warm invoices, **`7.95 s`** on `noisy_receipt`, and **`13.38 s`** on `dense_table`, 4-bit `DeepSeek-OCR-2` (`Free OCR.`) outpaces BF16 `LightOnOCR-3-1B` (`6.60 s` / `11.61 s` / `16.27 s`) while trailing BF16 `Granite-Docling-V2-500M` (`1.88 s` / `4.56 s` / `5.28 s`) and `GLM-OCR` (`3.59 s` / `3.99 s` / `6.19 s`).
3. **Prompt Mode Tradeoff (`Free OCR.` vs. Grounded Markdown):** `Free OCR.` is up to **2.3× faster** (on `noisy_receipt`) and avoids grounded mode's header/footer omission traps, while `<|grounding|>Convert the document to markdown.` gives `0.0000` CER HTML tables and exact `[[x1,y1,x2,y2]]` bounding boxes.
4. **4-Bit Fine-Print Caveat:** On 7.5pt legal print (`00_mixed_fineprint`), 4-bit NF4 preserved exact numbers and IDs (`Section 14.2(b)`, `$36,000`, `REF-5500`) but occasionally substituted visually similar words (`"incurs liquidated damages"` → `"includes duplicated damages"`).

---

## Quick Start & Reproduction

Requires the sibling datasets in [`../ocr_benchmark_lab/dataset`](../ocr_benchmark_lab/dataset) and [`../lighton_ocr_lab/hard_dataset`](../lighton_ocr_lab/hard_dataset):

```bash
cd deepseek_ocr_lab
uv venv --python 3.11 --seed .venv
uv pip install --python .venv/bin/python -r requirements.txt

# Parity suite (warm & cold Free OCR)
.venv/bin/python bench.py --suite parity --mode warm --backend deepseek-ocr2-nf4-free --repeats 3
.venv/bin/python bench.py --suite parity --mode cold --backend deepseek-ocr2-nf4-free --repeats 1

# Hard suite (Free OCR vs grounded Markdown)
.venv/bin/python bench.py --suite hard --mode warm --backend deepseek-ocr2-nf4-free --repeats 3
.venv/bin/python bench.py --suite hard --mode warm --backend deepseek-ocr2-nf4-md   --repeats 1

# Summarize
.venv/bin/python summarize.py | tee results/summary.md
```

---

## Folder Structure

```text
deepseek_ocr_lab/
├── README.md          # This guide & 216-run RTX 3060 4-bit benchmark analysis
├── deepseek_worker.py # DeepSeek-OCR-2 4-bit NF4 (bitsandbytes) warm/cold worker
├── bench.py           # Unified benchmark harness reusing parity & hard manifests
├── summarize.py       # Aggregates metrics.jsonl into markdown summary tables
├── requirements.txt   # Pinned transformers==4.46.3, tokenizers==0.20.3, bitsandbytes
├── .gitignore         # Excludes .venv/, smoke_results/, model binaries
└── results/           # summary.md, RESULTS.md (5-lab leaderboard), logs & 216 run outputs
```
