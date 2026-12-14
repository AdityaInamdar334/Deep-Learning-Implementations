# CPU vs GPU Document Parsing Benchmark Results (RTX 3060 Laptop 6 GB)

**Date:** 2026-12-14  
**Dataset:** 30 synthetic 1-page invoice PDFs (10 templates × `{digital, scan, degraded}`) × 3 repeats = **90 runs per backend** (270 total).  
**Scope:** End-to-end single-document cold-process latency (including process startup and model loading), sampled process RSS, sampled device-wide GPU VRAM, and character/field/table accuracy. Smoke tests (3 PDFs × 1 repeat per backend) were run first to exclude initial model downloads and are archived in `smoke_results/`.

---

## 1. Hardware & Software Stack

| Component | Details |
|---|---|
| **GPU** | NVIDIA GeForce RTX 3060 Laptop GPU — 6144 MiB total VRAM (5806 MiB usable in CUDA), Compute Capability 8.6, 55–95W TDP, Driver `595.112.07`, CUDA `13.2` (`results/gpu.txt`) |
| **CPU** | AMD Ryzen 7 5800H with Radeon Graphics — 16 logical CPUs (`results/cpu.txt`) |
| **CPU Environment (`.venv`)** | Python `3.11.18`, `liteparse==2.23.4`, `onnxruntime==1.32.0`, `pymupdf==2.2`, `rapidfuzz==3.14.7`, `psutil==7.2.2` (`results/cpu_packages.txt`) |
| **OCRia Model** | `ocria-nano@1.5.0` (89.6 MB ONNX weights + ONNX Runtime 1.31.1). **License:** *OCRia-nano-1 Model License* (LlamaIndex, Inc., modified AI Pubs OpenRAIL-M v0.1 — non-OSI; weights are not under LiteParse's open-source license). |
| **GPU Environment (`.venv-paddle`)** | Python `3.11.18`, `paddlepaddle-gpu==3.2.1` (`cu126`), `paddleocr==3.8.0`, `paddlex==3.8.0` (`results/gpu_packages.txt`) |
| **PaddleOCR-VL Model** | `PaddleOCR-VL` pipeline `v1.8`: `PP-DocLayoutV4` (131 MB) + `PaddleOCR-VL-1.8-0.9B` (1.8 GB safetensors). **License:** Apache-2.0. |

---

## 2. Full Benchmark Results (30 PDFs × 3 Repeats = 90 Runs / Backend)

### Summary Table

| Backend | Variant | Success | Latency: Min / Med / P95 / Max (s) | Raw CER (`bench.py`) | Raw Field Recall (`bench.py`) | Clean-Text CER* (Med / Max) | Clean-Text Recall* (Med / Min) | Table Row Errors | Peak Process RSS Med / Max (MB) | Peak Device VRAM Med / Max (MiB) |
|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| **`native`** (PyMuPDF) | `digital` | 30 / 30 | `0.0012 / 0.0012 / 0.0014 / 0.0133` | 0.0000 | 1.0000 | 0.0000 / 0.0000 | 1.0000 / 1.0000 | N/A | N/A | N/A |
| **`native`** (PyMuPDF) | `scan` | 30 / 30 | `0.0004 / 0.0004 / 0.0007 / 0.0009` | 1.0000 | 0.0000 | 1.0000 / 1.0000 | 0.0000 / 0.0000 | N/A | N/A | N/A |
| **`native`** (PyMuPDF) | `degraded` | 30 / 30 | `0.0003 / 0.0003 / 0.0005 / 0.0005` | 1.0000 | 0.0000 | 1.0000 / 1.0000 | 0.0000 / 0.0000 | N/A | N/A | N/A |
| **`ocria`** (`ocria-nano` CPU) | `digital` | 30 / 30 | `0.9502 / 1.1077 / 1.1108 / 1.1152` | 0.1043 | 1.0000 | 0.0000 / 0.0000 | 1.0000 / 1.0000 | 0 / 120 | `342.0 / 346.9` | N/A |
| **`ocria`** (`ocria-nano` CPU) | `scan` | 30 / 30 | `1.1004 / 1.1926 / 1.4319 / 1.4356` | 0.0696 | 1.0000 | 0.0000 / 0.0000 | 1.0000 / 1.0000 | 0 / 120 | `345.6 / 368.8` | N/A |
| **`ocria`** (`ocria-nano` CPU) | `degraded` | 30 / 30 | `1.2596 / 1.2708 / 1.4268 / 1.4293` | 0.0696 | 1.0000 | 0.0000 / 0.0000 | 1.0000 / 1.0000 | 0 / 120 | `363.3 / 369.7` | N/A |
| **`paddle`** (`PaddleOCR-VL v1.8` GPU) | `digital` | 30 / 30 | `27.7945 / 28.2173 / 28.9353 / 41.4456` | 6.4696 | 0.3333 | 0.0000 / 0.0000 | 1.0000 / 1.0000 | 0 / 120 | `7883.8 / 7906.4` | `3824 / 5352`† |
| **`paddle`** (`PaddleOCR-VL v1.8` GPU) | `scan` | 30 / 30 | `27.8028 / 28.0238 / 28.5318 / 29.5204` | 6.4696 | 0.3333 | 0.0000 / 0.0000 | 1.0000 / 1.0000 | 0 / 120 | `7814.9 / 7906.2` | `3824 / 3824` |
| **`paddle`** (`PaddleOCR-VL v1.8` GPU) | `degraded` | 30 / 30 | `27.6699 / 28.0237 / 28.4317 / 28.5169` | 6.4696 | 0.3333 | 0.0000 / 0.0000 | 1.0000 / 1.0000 | 0 / 120 | `7766.7 / 7905.1` | `3840 / 3840` |

\* *Clean-Text CER and Recall strip HTML tags (`<[^>]+>`) and Markdown divider rules (`---`) from the saved `.md` outputs before computing Levenshtein CER and field substring recall. Table row association checks confirm every `(Service, Amount)` pair appears on the same table row across all 360 rows per OCR backend (`| Service | Amount |` for `ocria`, `<tr><td>Service</td><td>Amount</td></tr>` for `paddle`).*  
† *Two repeats on `dataset/03_digital.pdf` recorded transient device-wide VRAM spikes (`5070` and `5352 MiB`, with one latency outlier at `41.45s`); all other 88 runs peaked at `3824–3842 MiB`.*

---

## 3. Raw `summarize.py` Output (`results/summary.txt`)

```text
 native
degraded success 30 / 30
seconds 0.0003
cer 1.0
field_recall 0.0
peak_sampled_process_rss_mb N/A
peak_sampled_device_vram_mib N/A
digital success 30 / 30
seconds 0.0012
cer 0.0
field_recall 1.0
peak_sampled_process_rss_mb N/A
peak_sampled_device_vram_mib N/A
scan success 30 / 30
seconds 0.0004
cer 1.0
field_recall 0.0
peak_sampled_process_rss_mb N/A
peak_sampled_device_vram_mib N/A

 ocria
degraded success 30 / 30
seconds 1.2708
cer 0.0696
field_recall 1.0
peak_sampled_process_rss_mb 363.2949
peak_sampled_device_vram_mib N/A
digital success 30 / 30
seconds 1.1077
cer 0.1043
field_recall 1.0
peak_sampled_process_rss_mb 341.9805
peak_sampled_device_vram_mib N/A
scan success 30 / 30
seconds 1.1926
cer 0.0696
field_recall 1.0
peak_sampled_process_rss_mb 345.5996
peak_sampled_device_vram_mib N/A

 paddle
degraded success 30 / 30
seconds 28.0237
cer 6.4696
field_recall 0.3333
peak_sampled_process_rss_mb 7766.6699
peak_sampled_device_vram_mib 3840.0
digital success 30 / 30
seconds 28.2173
cer 6.4696
field_recall 0.3333
peak_sampled_process_rss_mb 7883.8398
peak_sampled_device_vram_mib 3824.0
scan success 30 / 30
seconds 28.0238
cer 6.4696
field_recall 0.3333
peak_sampled_process_rss_mb 7814.9277
peak_sampled_device_vram_mib 3824.0
```

---

## 4. Key Findings on RTX 3060 (6 GB)

### 1. Stock `PaddleOCR-VL v1.8` OOMs During Weight Loading on 6 GB VRAM
- Unmodified `PaddleOCRVL(pipeline_version='v1.8', device='gpu:0')` failed deterministically with `ResourceExhaustedError` (`5.574 GB` allocated, needing `144 MB` more out of `5.67 GB` usable VRAM).
- **Root cause:** PaddleX's `PaddleOCRVLForConditionalGeneration.from_pretrained` instantiates the model directly on `gpu:0`, loads the 1.8 GB `safetensors` `state_dict` onto `gpu:0` simultaneously, and upcasts `_keep_in_fp32_modules = ["visual", "mlp_AR"]` to FP32 on GPU before releasing the temporary copies.
- **Fix applied in `paddle_worker.py`:** Staged `PaddleOCRVLForConditionalGeneration.from_pretrained` on CPU before moving the initialized model to `gpu:0` (`model.to('gpu:0')`). Weights, dtypes (`bfloat16` LLM + `fp32` visual/projector), and GPU inference are identical, while peak VRAM drops from `>5.7 GB` (OOM) to **`3.82–3.84 GiB`** (with ~7.8 GB peak host RAM during staging).

### 2. Intermittent CUDA First-Call Hang Fixed with `CUDA_LAUNCH_BLOCKING=1`
- Under `paddlepaddle-gpu==3.2.1` (`cu126`) on NVIDIA Driver `595.112.07` (CUDA `13.2`), ~10% of fresh cold launches hung indefinitely at 100% CPU / 0% GPU inside `_C_ops.embedding` on the first generation forward pass (`faulthandler` verified).
- Setting `CUDA_LAUNCH_BLOCKING=1`, `use_queues=False`, `PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK=True`, and `gc.collect(); paddle.device.synchronize()` after `.to('gpu:0')` eliminated hangs completely (**90/90 clean runs**, ~1s overhead vs non-blocking runs at ~27.0–27.4s).

### 3. Cold-Process Latency vs. Warm Inference
- **Cold single-document latency:** `ocria-nano` (CPU) finishes in **1.11–1.27s** (~342–363 MB RSS) vs. `PaddleOCR-VL v1.8` (RTX 3060) at **28.02–28.22s** (~7.8 GB RSS, ~3.82 GiB VRAM) — roughly **22–25× faster** for one-off CLI invocations.
- **Warm breakdown (`paddle`):** Diagnostic profiling showed ~24–25s of each `paddle` run is Python startup + weight loading/GPU transfer, while warm single-page GPU inference takes **~2.08–2.14s** (65 autoregressive decode steps). A persistent warm service would narrow the latency gap substantially, though `ocria-nano` still runs ~2× faster per page on CPU without requiring a GPU.

### 4. Raw `bench.py` CER & Recall vs. Actual Recognition Quality
- `bench.py`'s `norm()` strips `|*#` `` ` ``, but leaves `-` and HTML tags intact:
  - **`ocria`** outputs clean Markdown pipe tables (`|---|---|`) plus a `---` rule on digital PDFs → raw CER `0.0696` (scan/degraded) and `0.1043` (digital), raw field recall `1.0000`.
  - **`paddle`** outputs HTML inside `.md` (`<div style="...">` and `<table border=1 ...><tr><td ...>Service</td><td ...>Amount</td></tr>...`) → raw CER `6.4696` and raw field recall `0.3333` (only header and total match because `</td><td ...>` sits between service name and amount).
- Stripping markup confirms **both `ocria` and `paddle` achieved 100% character accuracy (`0.0000` CER), 100% field recall (`1.0000`), and 360/360 exact table row pairings** across digital, clean scan, and degraded scan invoices.
- **`native` (PyMuPDF)** achieves `0.0000` CER in `1.2 ms` on born-digital PDFs, and `1.0000` CER / `0.0000` recall on rasterized scans (`scan` and `degraded`) as expected.

---

## 5. Script Adaptations & Artifacts

- `bench.py`: Explicitly passes `--ocr-backend ocria-nano` to `lit parse`, adds a 90s per-run timeout watchdog, and adds optional `--resume`. Scoring logic (`norm()`, CER, field recall) was kept **unchanged**.
- `paddle_worker.py`: Added CPU-staged GPU loading, `use_queues=False`, `CUDA_LAUNCH_BLOCKING=1`, `PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK=True`, and `gc.collect(); paddle.device.synchronize()`.
- Raw per-run logs and generated Markdown outputs:
  - `results/native/metrics.jsonl` + `results/native/*.md`
  - `results/ocria/metrics.jsonl` + `results/ocria/*.md`
  - `results/paddle/metrics.jsonl` + `results/paddle/*.md`
  - `results/summary.txt`, `results/gpu.txt`, `results/cpu.txt`, `results/cpu_packages.txt`, `results/gpu_packages.txt`
  - `smoke_results/` (initial 3-PDF smoke test archive)

> **Caveat (per `README.md`):** Results reflect 30 single-page synthetic invoice PDFs measured with cold-process startup per document. Do not generalize directly to complex real-world documents or warm batched server throughput.
