# FireRed-OCR (2.13B Qwen3-VL) Benchmark Lab — RTX 3060 6 GB

[![Python 3.11](https://img.shields.io/badge/Python-3.11-3776AB?style=flat-square&logo=python&logoColor=white)](./bench.py)
[![License: Apache 2.0](https://img.shields.io/badge/Model%20License-Apache%202.0-2563eb?style=flat-square)](https://huggingface.co/FireRedTeam/FireRed-OCR)
[![Measured](https://img.shields.io/badge/Measured-RTX%203060%206GB%20%7C%20Ryzen%207%205800H-111827?style=flat-square)](./results/summary.md)
[![Completed Runs](https://img.shields.io/badge/Completed%20Runs-192%2F192%20(100%25)-2ea44f?style=flat-square)](./results/summary.md)

**What actually changes when you fine-tune `Qwen3-VL-2B-Instruct` into a specialist OCR model (`FireRedTeam/FireRed-OCR`, 92.94% OmniDocBench v1.5)—controlled head-to-head in native BF16 on an RTX 3060 6 GB?**

Wave-3 controlled fine-tuning ablation evaluating **`FireRedTeam/FireRed-OCR`** (`4.27 GB` safetensors, Apache-2.0, `Qwen3VLForConditionalGeneration`, unquantized BF16) with its official `conv_for_infer.py` prompt on the exact same 30-PDF parity suite and 24-PDF hard failure-mode suite as [`../qwen3_vl_ocr_lab`](../qwen3_vl_ocr_lab).

---

## Measured Results — RTX 3060 Laptop 6 GB (192 / 192 Runs)

Full auto-generated summary: [`results/summary.md`](./results/summary.md) · Controlled ablation vs. base `Qwen3-VL-2B-Instruct` & qualitative audit: [`results/RESULTS.md`](./results/RESULTS.md).

### 1. Hard Suite — 24 Challenging Scanned PDFs Across 4 Failure Modes

| Failure Mode | OK | Med Sec | Pages/Min | Clean CER | Clean Recall | Raw CER | Tok/s | Peak VRAM (MiB) | Peak RSS (MB) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`two_column`** *(reading order)* | 18/18 | `4.673` | `12.8` | `0.0789`* | `0.8571`* | `0.0789` | `29.0` | `4,796` | `4,122` |
| **`dense_table`** *(6-col borderless)* | 18/18 | `12.330` | `4.9` | **`0.0000`** | **`1.0000`** | `1.1844` | `34.5` | `4,796` | `4,122` |
| **`noisy_receipt`** *(110 DPI skewed/noisy)* | 18/18 | `5.505` | `10.9` | **`0.0000`** | **`1.0000`** | **`0.0000`** | `33.0` | `4,796` | `4,122` |
| **`mixed_fineprint`** *(math/code/7.5pt)* | 18/18 | **`6.627`** | **`9.1`** | **`0.0000`** | **`1.0000`** | **`0.0000`** | `31.1` | `4,796` | `4,122` |

### 2. Parity Suite — 30 Synthetic Invoices (`digital`, `scan`, `degraded`)

| Mode | Variant | OK | Med Sec | Pages/Min | Clean CER | Clean Recall | Raw CER | Tok/s | Peak VRAM (MiB) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **warm** | `digital` / `scan` / `degraded` | 90/90 | `4.31–4.71` | `12.7–13.9` | **`0.0000`** | **`1.0000`** | `1.30–1.54` | `28.1–28.6` | `4,796` |
| **cold** | `digital` / `scan` / `degraded` | 30/30 | `12.53–12.87` | `4.7–4.8` | **`0.0000`** | **`1.0000`** | `1.30–1.54` | `25.3–26.2` | `4,796` |

\* *`174/192` runs scored `0.0000` clean CER; the only `18` non-zero runs were `two_column` where `FireRed-OCR` stripped the top page title banner (`OPS-200x`) as a running header.*

---

## Key Findings (Controlled Ablation vs. Base `Qwen3-VL-2B-Instruct`)

1. **Fastest `0.0000`-CER / `100%`-Recall `mixed_fineprint` Score (`6.63 s`):**
   - Specialist SFT eliminated base `Qwen3-VL-2B-Instruct`'s sans-serif `lr` → `Ir` error (`88.9%` → **`100%`**) and removed ```` ```markdown ```` chat-VLM fencing (`0.0000` raw & clean CER on both `mixed_fineprint` and `noisy_receipt`).
2. **HTML Token Tax (+36–40% Latency on Tables):**
   - Because `FireRed-OCR` outputs HTML `<table>` tags (`123` tokens on parity, `425` on `dense_table`) instead of base `Qwen3-VL-2B`'s compact GFM pipe tables (`76` and `292` tokens), tabular pages ran 36–40% slower at identical decode speed (`28–35 tok/s`).
3. **OmniDocBench Header-Stripping Prior:**
   - Like `GLM-OCR`, `DeepSeek-OCR-2` grounded, and `HunyuanOCR-1.5-parse`, `FireRed-OCR` omitted the standalone top banner on `18/18` `two_column` pages (`0.0789` CER), whereas base `Qwen3-VL-2B-Instruct` preserved `100%`.

---

## Quick Start & Reproduction

Requires the sibling datasets in [`../ocr_benchmark_lab/dataset`](../ocr_benchmark_lab/dataset) and [`../lighton_ocr_lab/hard_dataset`](../lighton_ocr_lab/hard_dataset):

```bash
cd firered_ocr_lab
uv venv --python 3.11 --seed .venv
uv pip install --python .venv/bin/python -r requirements.txt

.venv/bin/python bench.py --suite parity --mode warm --repeats 3
.venv/bin/python bench.py --suite parity --mode cold --repeats 1
.venv/bin/python bench.py --suite hard   --mode warm --repeats 3
.venv/bin/python summarize.py --root results | tee results/summary.md
```

---

## Folder Structure

```text
firered_ocr_lab/
├── README.md          # This guide & 192-run RTX 3060 benchmark overview
├── firered_worker.py  # FireRed-OCR 2B native BF16 worker with official conv_for_infer prompt
├── bench.py           # Unified warm/cold benchmark harness reusing parity & hard manifests
├── summarize.py       # Aggregates metrics.jsonl with token throughput & VRAM telemetry
├── requirements.txt   # Python dependencies (torch, transformers>=5.0.0, accelerate)
└── results/
    ├── RESULTS.md     # Controlled ablation vs Qwen3-VL-2B-Instruct & qualitative audit
    ├── summary.md     # Auto-generated 192-run summary table
    ├── gpu.txt        # Captured nvidia-smi snapshot
    ├── cpu.txt        # Captured lscpu snapshot
    └── packages.txt   # Exact pip list of the measured .venv
```
