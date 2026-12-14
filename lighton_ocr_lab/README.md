# LightOnOCR-3 vs OCRia-nano vs PaddleOCR-VL Benchmark Lab

[![Python 3.11](https://img.shields.io/badge/Python-3.11-3776AB?style=flat-square&logo=python&logoColor=white)](./bench.py)
[![Measured](https://img.shields.io/badge/Measured-RTX%203060%206GB%20%7C%20Ryzen%207%205800H-111827?style=flat-square)](./results/summary.md)
[![Completed Runs](https://img.shields.io/badge/Completed%20Runs-464%2F464%20(100%25)-2ea44f?style=flat-square)](./results/summary.md)

**When you keep OCR VLMs warm in VRAM on a 6 GB RTX 3060—and stress-test them on two-column briefs, dense borderless tables, noisy receipts, and 7.5pt math/code fine print—how does single-pass `LightOnOCR-3-1B` compare against two-stage `PaddleOCR-VL v1.8` and CPU ONNX `ocria-nano`?**

Follow-up benchmark to [`../ocr_benchmark_lab`](../ocr_benchmark_lab) comparing:
- **`lighton-3-1b`** (`lightonai/LightOnOCR-3-1B`, Apache-2.0, `2.01 GB` safetensors, single-pass Mistral3 VLM) — transcription (`""`) and **`lighton-3-1b-grounding`** modes
- **`paddle`** (`PaddleOCR-VL v1.8`, Apache-2.0, `PP-DocLayoutV4` + `0.9B` VLM, CPU-staged warm worker)
- **`ocria`** (`ocria-nano@1.5.0`, `89.6 MB` CPU ONNX via LiteParse)
- **`lighton-3-0.8b`** (`lightonai/LightOnOCR-3-0.8B`, Apache-2.0, `1.71 GB` safetensors, Qwen3.5 Gated DeltaNet VLM backbone + Triton `flash-linear-attention`)

---

## Measured Results — RTX 3060 Laptop 6 GB & Ryzen 7 5800H (464 / 464 Runs)

Full auto-generated summary table: [`results/summary.md`](./results/summary.md) · Deep-dive report: [`results/RESULTS.md`](./results/RESULTS.md).

### 1. Hard Suite — 24 Challenging Scanned PDFs Across 4 Failure Modes

Each variant has 6 synthetic scanned PDFs (`× 3` repeats = `18` runs/variant for `ocria`, `lighton-3-1b`, `paddle`; `× 1` repeat = `6` runs/variant for `lighton-3-1b-grounding`; `2` templates × `1` repeat = `2` runs/variant for `lighton-3-0.8b`):

| Failure Mode | Backend (Mode) | OK | Med Sec | Pages/Min | Clean CER | Clean Recall | Tok/s | Peak VRAM (MiB) | Peak RSS (MB) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`two_column`** *(reading order)* | **`ocria`** (cold CPU) | 18/18 | **`1.272`** | **`47.2`** | `0.0015` | `0.8571` | N/A | N/A | `326` |
| **`two_column`** | **`lighton-3-1b`** (warm GPU) | 18/18 | `5.510` | `10.9` | **`0.0000`** | **`1.0000`** | `28.3` | `2,722` | `2,613` |
| **`two_column`** | **`lighton-3-1b-grounding`** (warm) | 6/6 | `11.016` | `5.4` | `0.0044` | **`1.0000`** | `32.1` | `2,720` | `2,677` |
| **`two_column`** | **`lighton-3-0.8b`** (warm GPU) | 2/2 | `48.745` | `1.2` | **`0.0000`** | **`1.0000`** | `3.2` | **`2,376`** | `2,435` |
| **`two_column`** | **`paddle`** (warm GPU) | 18/18 | `7.310` | `8.2` | **`0.0000`** | **`1.0000`** | N/A | `4,004` | `7,774` |
| **`dense_table`** *(6-col borderless)* | **`ocria`** (cold CPU) | 18/18 | **`1.912`** | **`31.4`** | **`0.0000`** | **`1.0000`** | N/A | N/A | `527` |
| **`dense_table`** | **`lighton-3-1b`** (warm GPU) | 18/18 | `16.273` | `3.7` | **`0.0000`** | **`1.0000`** | `35.7` | `2,722` | `2,613` |
| **`dense_table`** | **`lighton-3-1b-grounding`** (warm) | 6/6 | `17.636` | `3.4` | `0.0831` | **`1.0000`** | `35.1` | `2,720` | `2,677` |
| **`dense_table`** | **`lighton-3-0.8b`** (warm GPU) | 2/2 | `211.833` | `0.3` | **`0.0000`** | **`1.0000`** | `3.0` | **`2,376`** | `2,435` |
| **`dense_table`** | **`paddle`** (warm GPU) | 18/18 | `11.093` | `5.4` | **`0.0000`** | **`1.0000`** | N/A | `4,004` | `7,774` |
| **`noisy_receipt`** *(110 DPI skewed/noisy)* | **`ocria`** (cold CPU) | 18/18 | **`1.116`** | **`53.7`** | `0.0167` | `0.5714` | N/A | N/A | `288` |
| **`noisy_receipt`** | **`lighton-3-1b`** (warm GPU) | 18/18 | `11.612` | `5.2` | **`0.0000`** | **`1.0000`** | `35.2` | `2,722` | `2,613` |
| **`noisy_receipt`** | **`lighton-3-1b-grounding`** (warm) | 6/6 | `12.031` | `5.0` | `0.0233` | **`1.0000`** | `34.7` | `2,720` | `2,677` |
| **`noisy_receipt`** | **`lighton-3-0.8b`** (warm GPU) | 2/2 | `76.366` | `0.8` | **`0.0000`** | **`1.0000`** | `3.6` | **`2,376`** | `2,435` |
| **`noisy_receipt`** | **`paddle`** (warm GPU) | 18/18 | `9.582` | `6.3` | **`0.0000`** | **`1.0000`** | N/A | `4,004` | `7,774` |
| **`mixed_fineprint`** *(math/code/7.5pt)* | **`lighton-3-0.8b`** (warm GPU) | 2/2 | `69.759` | `0.9` | **`0.0058`** | **`1.0000`** | `3.2` | **`2,376`** | `2,435` |
| **`mixed_fineprint`** | **`ocria`** (cold CPU) | 18/18 | **`1.273`** | **`47.1`** | `0.0101` | `0.7778` | N/A | N/A | `335` |
| **`mixed_fineprint`** | **`lighton-3-1b`** (warm GPU) | 18/18 | `7.529` | `8.0` | `0.0601` | `0.7778` | `31.4` | `2,722` | `2,613` |
| **`mixed_fineprint`** | **`lighton-3-1b-grounding`** (warm) | 6/6 | `10.000` | `6.0` | `0.0420` | `0.8889` | `32.7` | `2,720` | `2,677` |
| **`mixed_fineprint`** | **`paddle`** (warm GPU) | 18/18 | `9.547` | `6.3` | `0.3792` | `0.6667` | N/A | `4,004` | `7,774` |

### 2. Parity Suite — Exact Same 30 Synthetic Invoices as `ocr_benchmark_lab`

| Mode | Backend | Variant | OK | Med Sec | Pages/Min | Clean CER | Clean Recall | Raw CER | Tok/s | Peak VRAM (MiB) | Peak RSS (MB) |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **warm** | **`paddle`** | `digital` / `scan` / `degraded` | 90/90 | **`3.35–3.37`** | **`17.8–17.9`** | **`0.0000`** | **`1.0000`** | `6.4696` | N/A | `4,112` | `7,891` |
| **warm** | **`lighton-3-1b`** | `digital` / `scan` / `degraded` | 90/90 | `6.58–6.63` | `9.1` | **`0.0000`** | **`1.0000`** | `1.9565` | `30.2–30.4` | `3,064` | `2,504` |
| **warm** | **`lighton-3-0.8b`** | `digital` / `scan` / `degraded` | 6/6 | `71.73–73.04` | `0.8` | **`0.0000`** | **`1.0000`** | `1.9565` | `3.1–3.2` | **`2,451–2,526`** | **`2,213`** |
| **cold** | **`lighton-3-1b`** | `digital` / `scan` / `degraded` | 30/30 | `14.13–14.19` | `4.2` | **`0.0000`** | **`1.0000`** | `1.9565` | `28.4–28.5` | `2,720–2,730` | `2,520–2,614` |

*(For reference from [`../ocr_benchmark_lab`](../ocr_benchmark_lab): cold `ocria-nano` runs the same parity suite in `1.11–1.27 s/page` at `0.0000` clean CER; cold `paddle` takes `28.02–28.22 s/page`.)*

---

## Key Findings (RTX 3060 6 GB)

1. **Where GPU VLMs genuinely beat CPU ONNX (`noisy_receipt` & `two_column`):**
   - On clean/moderate invoices and `dense_table`, CPU `ocria-nano` achieves `0.0000` Clean CER at `31–54 pages/min` with `< 530 MB` RAM and no GPU.
   - On **`noisy_receipt`** (110 DPI skewed, blurred, shadowed thermal receipts), `ocria-nano`'s field recall drops to **`57.1%`** (and `85.7%` on `two_column`), whereas both **`LightOnOCR-3-1B`** and **`PaddleOCR-VL v1.8`** maintain **`0.0000` Clean CER and `100%` field recall**.
2. **Single-pass `LightOnOCR-3-1B` vs. two-stage `PaddleOCR-VL v1.8`:**
   - **Memory efficiency:** `LightOnOCR-3-1B` fits natively on a 6 GB RTX 3060 in **`2.72–3.06 GiB` VRAM** and **`2.5–2.7 GB` RAM** (vs. `PaddleOCR-VL v1.8`'s `4.00–4.11 GiB` VRAM and `7.8–7.9 GB` RAM requiring CPU-staged loading).
   - **Cold startup:** Cold `LightOnOCR-3-1B` (`14.1–14.2 s`) is **~2× faster** than cold `PaddleOCR-VL v1.8` (`28.0–28.2 s`).
   - **Warm throughput:** Warm `PaddleOCR-VL v1.8` is faster on invoices (`3.35 s` vs `6.60 s`), `dense_table` (`11.09 s` vs `16.27 s`), and `noisy_receipt` (`9.58 s` vs `11.61 s`), while `LightOnOCR-3-1B` is faster on `two_column` (`5.51 s` vs `7.31 s`) and `mixed_fineprint` (`7.53 s` vs `9.55 s`).
   - **Fine-print & mixed math/code robustness (`mixed_fineprint`):** `PaddleOCR-VL v1.8` silently dropped the entire 7.5pt legal clause (`0.3792` Clean CER, `66.7%` recall) because `PP-DocLayoutV4` tagged it as `footer`/`footnote` and Paddle's default `markdown_ignore_labels` filters those out. Single-pass `LightOnOCR-3-1B` kept every clause (`0.0601` Clean CER from LaTeX math formatting), `LightOnOCR-3-1B-grounding` reached `88.9%` recall while tagging `![footer](...)` explicitly, and **`LightOnOCR-3-0.8B` hit `100%` recall (`0.0058` Clean CER)** across all 7 parity + hard categories!
3. **The `LightOnOCR-3-0.8B` Transformers Architecture Trap:**
   - Despite having fewer parameters (`0.8B` vs `1B`) and lower VRAM (**`2.38–2.53 GiB`** device / `2.05 GiB` PyTorch), `LightOnOCR-3-0.8B` uses the **Qwen3.5 Gated DeltaNet** hybrid linear-attention backbone.
   - Without fused CUDA kernels in plain `transformers`, it ran at `83.5 s/page` (`1.9 tok/s`); even with Triton `flash-linear-attention` (compiled via `ziglang`), decode stayed bottlenecked at **`3.0–3.6 tok/s`** (`48.7–211.8 s/page`) due to eager `causal_conv1d` fallback — **9–13× slower** than `LightOnOCR-3-1B` (`28–36 tok/s`, standard SDPA). Use `LightOnOCR-3-1B` for plain `transformers`, or serve `LightOnOCR-3-0.8B` via `vLLM`.

---

## Suites

1. **`parity` (`parity_manifest.json`):** Exact same 30 synthetic 1-page invoice PDFs (`digital`, `scan`, `degraded`) as [`../ocr_benchmark_lab`](../ocr_benchmark_lab).
2. **`hard` (`hard_manifest.json`, `hard_dataset/`):** 24 harder scanned 1-page PDFs across 4 failure modes (`two_column`, `dense_table`, `noisy_receipt`, `mixed_fineprint`).

---

## Quick Start & Reproduction

```bash
cd lighton_ocr_lab
uv venv --python 3.11 --seed .venv
uv pip install --python .venv/bin/python torch torchvision "transformers>=5.5.4" accelerate pillow pypdfium2 pymupdf reportlab rapidfuzz psutil huggingface-hub
.venv/bin/python generate_datasets.py

# Warm persistent-model throughput & accuracy
.venv/bin/python bench.py --suite parity --mode warm --backend lighton-3-1b
.venv/bin/python bench.py --suite parity --mode warm --backend paddle
.venv/bin/python bench.py --suite hard   --mode warm --backend lighton-3-1b
.venv/bin/python bench.py --suite hard   --mode warm --backend lighton-3-1b-grounding --repeats 1
.venv/bin/python bench.py --suite hard   --mode warm --backend paddle
.venv/bin/python bench.py --suite hard   --mode cold --backend ocria

# Cold single-document CLI latency (parity check)
.venv/bin/python bench.py --suite parity --mode cold --backend lighton-3-1b --repeats 1

# Optional: LightOnOCR-3-0.8B (Qwen3.5 VLM backbone)
.venv/bin/python bench.py --suite hard   --mode warm --backend lighton-3-0.8b --repeats 1

# Summarize all completed runs
.venv/bin/python summarize.py | tee results/summary.md
```

---

## Folder Structure

```text
lighton_ocr_lab/
├── README.md              # This guide & 464-run RTX 3060 benchmark analysis
├── generate_datasets.py   # Generates hard_dataset/ + parity/hard manifests
├── bench.py               # Warm/cold benchmark harness across all OCR backends
├── lighton_worker.py      # LightOnOCR-3 (1B / 0.8B / grounding) persistent GPU worker
├── paddle_warm_worker.py  # CPU-staged persistent PaddleOCR-VL v1.8 GPU worker
├── summarize.py           # Aggregates metrics.jsonl into markdown summary tables
├── parity_manifest.json   # Ground truth for the 30-PDF invoice parity suite
├── hard_manifest.json     # Ground truth for the 24-PDF hard failure-mode suite
├── hard_dataset/          # 24 scanned hard-suite PDFs
├── .gitignore             # Excludes .venv/, smoke_results/, model binaries
└── results/               # summary.md, RESULTS.md, gpu/cpu/pkg logs & 464 completed run logs/.md outputs
```
