# CPU vs GPU Document Parsing Lab (`ocr_benchmark_lab`)

[![Python 3.11](https://img.shields.io/badge/Python-3.11-3776AB?style=flat-square&logo=python&logoColor=white)](./bench.py)
[![Measured](https://img.shields.io/badge/Measured-Ryzen%207%205800H%20%7C%20RTX%203060%206GB-111827?style=flat-square)](./results/RESULTS.md)
[![Runs](https://img.shields.io/badge/Completed%20Runs-270%2F270%20(100%25)-2ea44f?style=flat-square)](./results/summary.txt)

**When does a lightweight CPU ONNX OCR model (`ocria-nano`) outperform a 0.9B GPU Vision-Language OCR pipeline (`PaddleOCR-VL v1.8`) on a 6 GB laptop GPU—and what breaks when running modern OCR VLMs inside 6 GB VRAM?**

Controlled single-document cold-process benchmark on **30 synthetic 1-page invoice PDFs** (10 independent templates × `{digital, scan, degraded}`) × 3 repeats = **90 runs per backend (270 total)** comparing:
- **`native`** — PyMuPDF (`pymupdf==2.2`) direct text extraction baseline
- **`ocria`** — LiteParse `ocria-nano@1.5.0` (89.6 MB ONNX model on CPU, AMD Ryzen 7 5800H)
- **`paddle`** — `PaddleOCR-VL` pipeline `v1.8` (`PP-DocLayoutV4` 131 MB + `PaddleOCR-VL-1.8-0.9B` 1.8 GB safetensors on NVIDIA RTX 3060 Laptop 6 GB)

Full analysis, raw `summarize.py` output, and hardware logs: [`results/RESULTS.md`](./results/RESULTS.md)

*(See [`../lighton_ocr_lab`](../lighton_ocr_lab) for the follow-up warm persistent-model benchmark adding `LightOnOCR-3` and a harder 24-PDF multi-column / dense-table / noisy-receipt / fine-print suite.)*

---

## Measured Results — Ryzen 7 5800H & RTX 3060 Laptop 6 GB (270 / 270 Runs)

| Backend | Variant | Success | Latency: Min / Med / P95 / Max (s) | Raw CER (`bench.py`) | Raw Field Recall | Clean-Text CER* (Med / Max) | Clean-Text Recall* | Table Row Errors | Peak RSS Med / Max (MB) | Peak VRAM Med / Max (MiB) |
| :--- | :--- | ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`native`** (PyMuPDF) | `digital` | 30/30 | `0.0012 / 0.0012 / 0.0014 / 0.0133` | `0.0000` | `1.0000` | `0.0000 / 0.0000` | `1.0000` | N/A | N/A | N/A |
| **`native`** (PyMuPDF) | `scan` | 30/30 | `0.0004 / 0.0004 / 0.0007 / 0.0009` | `1.0000` | `0.0000` | `1.0000 / 1.0000` | `0.0000` | N/A | N/A | N/A |
| **`native`** (PyMuPDF) | `degraded` | 30/30 | `0.0003 / 0.0003 / 0.0005 / 0.0005` | `1.0000` | `0.0000` | `1.0000 / 1.0000` | `0.0000` | N/A | N/A | N/A |
| **`ocria`** (`ocria-nano` CPU) | `digital` | 30/30 | `0.9502 / 1.1077 / 1.1108 / 1.1152` | `0.1043` | `1.0000` | **`0.0000 / 0.0000`** | **`1.0000`** | **`0 / 120`** | `342.0 / 346.9` | N/A |
| **`ocria`** (`ocria-nano` CPU) | `scan` | 30/30 | `1.1004 / 1.1926 / 1.4319 / 1.4356` | `0.0696` | `1.0000` | **`0.0000 / 0.0000`** | **`1.0000`** | **`0 / 120`** | `345.6 / 368.8` | N/A |
| **`ocria`** (`ocria-nano` CPU) | `degraded` | 30/30 | `1.2596 / 1.2708 / 1.4268 / 1.4293` | `0.0696` | `1.0000` | **`0.0000 / 0.0000`** | **`1.0000`** | **`0 / 120`** | `363.3 / 369.7` | N/A |
| **`paddle`** (`PaddleOCR-VL v1.8` GPU) | `digital` | 30/30 | `27.7945 / 28.2173 / 28.9353 / 41.4456` | `6.4696` | `0.3333` | **`0.0000 / 0.0000`** | **`1.0000`** | **`0 / 120`** | `7883.8 / 7906.4` | `3824 / 5352`† |
| **`paddle`** (`PaddleOCR-VL v1.8` GPU) | `scan` | 30/30 | `27.8028 / 28.0238 / 28.5318 / 29.5204` | `6.4696` | `0.3333` | **`0.0000 / 0.0000`** | **`1.0000`** | **`0 / 120`** | `7814.9 / 7906.2` | `3824 / 3824` |
| **`paddle`** (`PaddleOCR-VL v1.8` GPU) | `degraded` | 30/30 | `27.6699 / 28.0237 / 28.4317 / 28.5169` | `6.4696` | `0.3333` | **`0.0000 / 0.0000`** | **`1.0000`** | **`0 / 120`** | `7766.7 / 7905.1` | `3840 / 3840` |

*\* Clean-Text CER and Recall strip HTML tags (`<[^>]+>`) and Markdown divider rules (`---`) from the saved `.md` outputs before scoring. Table row checks verified every `(Service, Amount)` pair appeared on the exact same row across all `360 / 360` rows per OCR backend.*  
*† Two repeats on `03_digital.pdf` recorded transient device-wide VRAM spikes (`5070` / `5352 MiB`); all other 88 runs peaked at `3824–3842 MiB`.*

---

## Key Engineering Findings (RTX 3060 6 GB)

1. **Stock `PaddleOCR-VL v1.8` OOMs during weight loading on 6 GB VRAM — fixed via CPU staging:**
   - Unmodified `PaddleOCRVL(pipeline_version='v1.8', device='gpu:0')` fails deterministically with `ResourceExhaustedError` (`5.574 GB` allocated, needing `144 MB` more than `5.67 GB` usable VRAM) because `from_pretrained` instantiates directly on GPU while loading the 1.8 GB `safetensors` `state_dict` and upcasting visual/projector modules to FP32 simultaneously.
   - Staging `from_pretrained` on CPU before calling `model.to('gpu:0')` in [`paddle_worker.py`](./paddle_worker.py) preserves identical weights, dtypes, and GPU inference while cutting peak VRAM from `>5.7 GB` (OOM) to **`3.82–3.84 GiB`** (~`7.8 GB` host RAM during staging).
2. **Intermittent CUDA first-call hang eliminated (`90/90` clean runs):**
   - Under `paddlepaddle-gpu==3.2.1` (`cu126`) on NVIDIA Driver `595.112.07` (CUDA `13.2`), ~10% of cold launches hung inside `_C_ops.embedding` on the first generation pass. Setting `CUDA_LAUNCH_BLOCKING=1`, `use_queues=False`, `PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK=True`, and `gc.collect(); paddle.device.synchronize()` eliminated hangs completely.
3. **Cold CLI latency vs. warm GPU inference:**
   - For cold one-off CLI invocations, `ocria-nano` on CPU is **22–25× faster** (`1.11–1.27 s`, `~350 MB` RSS) than `PaddleOCR-VL v1.8` (`28.02–28.22 s`, `~7.8 GB` RSS, `~3.82 GiB` VRAM).
   - Profiling showed ~24–25 s of each `paddle` cold run is startup/loading while warm single-page GPU inference takes **`~2.08–2.14 s`** (further benchmarked in warm server mode in [`../lighton_ocr_lab`](../lighton_ocr_lab)).
4. **Markup trap in raw CER / field recall:**
   - Raw `bench.py` `norm()` strips `|*#` `` ` `` but leaves `-` and HTML tags (`<table ...><tr><td>...`). That inflates `paddle`'s raw CER to `6.4696` and lowers raw recall to `0.3333`.
   - Stripping HTML/Markdown rules shows **both `ocria` and `paddle` achieved `0.0000` CER, `1.0000` field recall, and `360 / 360` exact table row pairings** across digital, scan, and degraded invoices.

---

## Hardware & Software Stack

- **CPU:** AMD Ryzen 7 5800H (16 logical CPUs, [`results/cpu.txt`](./results/cpu.txt))
- **GPU:** NVIDIA GeForce RTX 3060 Laptop GPU (`6,144 MiB` total / `5,806 MiB` usable CUDA VRAM, Driver `595.112.07`, CUDA `13.2`, [`results/gpu.txt`](./results/gpu.txt))
- **CPU env (`.venv`):** Python `3.11.18`, `liteparse==2.23.4`, `ocria-nano@1.5.0` (*OCRia-nano-1 Model License*, non-OSI modified OpenRAIL-M v0.1), `onnxruntime==1.32.0`, `pymupdf==2.2`, `rapidfuzz==3.14.7`, `psutil==7.2.2` ([`results/cpu_packages.txt`](./results/cpu_packages.txt))
- **GPU env (`.venv-paddle`):** Python `3.11.18`, `paddlepaddle-gpu==3.2.1` (`cu126`), `paddleocr==3.8.0`, `paddlex==3.8.0`, `PaddleOCR-VL v1.8` (Apache-2.0) ([`results/gpu_packages.txt`](./results/gpu_packages.txt))

---

## Setup & Reproduction (Linux)

Stop other GPU workloads before running.

```bash
# 1. CPU & harness environment (LiteParse + OCRia-nano)
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install 'liteparse>=2.23'
lit models pull ocria-nano
python generate.py

# 2. Separate GPU environment (PaddleOCR-VL, CUDA 12.6 wheel)
python3 -m venv .venv-paddle
.venv-paddle/bin/pip install paddlepaddle-gpu==3.2.1 -i https://www.paddlepaddle.org.cn/packages/stable/cu126/
.venv-paddle/bin/pip install 'paddleocr[doc-parser]>=3.8.0,<3.9.0'
```

Install `libgl1` and `libgomp1` on Ubuntu if needed. Run a smoke test first so initial model downloads don't pollute full timings:

```bash
python bench.py --backend native --limit 3 --repeats 1
python bench.py --backend ocria  --limit 3 --repeats 1
python bench.py --backend paddle --limit 3 --repeats 1
python summarize.py
mv results smoke_results

# Full benchmark (30 PDFs x 3 repeats = 90 runs/backend)
python bench.py --backend native
python bench.py --backend ocria
python bench.py --backend paddle
python summarize.py | tee results/summary.txt
```

---

## Methodology & Honest Limitations

- Measures **end-to-end single-document cold-process latency** (including process startup and model loading), not warm persistent server throughput.
- RSS is the sampled sum across child processes (shared memory may be counted twice); GPU memory is sampled device-wide via `nvidia-smi`; native PyMuPDF RSS is not sampled.
- Repeated runs (3 repeats) are timing replicates, not independent accuracy samples.
- Synthetic invoices test clean vs. degraded layouts under controlled ground truth; do not generalize directly to complex real-world documents or vendor parallel throughput without real transcribed corpora.

---

## Folder Structure

```text
ocr_benchmark_lab/
├── README.md          # This guide & benchmark summary
├── generate.py        # Generates the 30 synthetic invoice PDFs + manifest.json
├── bench.py           # Benchmark runner (native, ocria-nano, paddle) with timeout & --resume
├── paddle_worker.py   # CPU-staged GPU PaddleOCR-VL v1.8 worker for 6 GB VRAM
├── summarize.py       # Aggregates metrics.jsonl into median summary tables
├── manifest.json      # Ground-truth text & fields for all 30 PDFs
├── requirements.txt   # Core Python dependencies
├── dataset/           # 30 synthetic 1-page invoice PDFs (digital, scan, degraded)
└── results/           # RESULTS.md, summary.txt, hardware/env logs, JSONL & 270 .md outputs
```
