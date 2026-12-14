# Bonsai Ternary Companion Lab

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=flat-square&logo=python&logoColor=white)](./ternary_quantization.py)
[![Tests](https://img.shields.io/badge/Tests-3%2F3%20passing-2ea44f?style=flat-square)](./test_lab.py)
[![Measured](https://img.shields.io/badge/Measured-Apple%20M5%20Pro%20%7C%20RTX%203060%206GB-111827?style=flat-square)](./results/rtx3060_results.txt)
[![Article](https://img.shields.io/badge/Article-Full%20Walkthrough-2563eb?style=flat-square)](./article.md)

Educational companion lab and full walkthrough ([`article.md`](./article.md)) exploring ternary (`{-1, 0, +1}`) weight quantization, 5-weights-per-byte packing, Hadamard/orthogonal rotation for outlier mitigation, Straight-Through Estimator (STE) ternary training, and a localhost OpenAI-compatible benchmark harness for `Ternary-Bonsai-2.5-27B` measured across both **Apple M5 Pro 64 GB (Metal)** and **NVIDIA RTX 3060 Laptop 6 GB (CUDA)**.

Full reports:
- Apple M5 Pro CPU/MPS & demo report: [`results/results.txt`](./results/results.txt)
- NVIDIA RTX 3060 6 GB live 27B transcript & metrics: [`results/rtx3060_results.txt`](./results/rtx3060_results.txt)
- Comprehensive RTX 3060 + CPU lab walkthrough report: [`benchmark_report.txt`](./benchmark_report.txt)

---

## Cross-Platform Headline: 27B Ternary Inference (`PTQ1_0-mtp`, Context 2,048)

Both devices ran the exact same `Ternary-Bonsai-2.5-27B-PTQ1_0-mtp.gguf` checkpoint (`5.80 GiB` on disk) on `PrismML/llama.cpp` (`build 12368, commit cefef7c9d`, `-fa on -c 2048`) across 4 prompts × 3 repeats = **12 runs per mode**:

| Metric | Apple M5 Pro `mac_off` (MTP Off) | Apple M5 Pro `mac_on` (MTP On) | RTX 3060 6 GB `rtx_off` (MTP Off) | RTX 3060 6 GB `rtx_on` (MTP On) |
| :--- | ---: | ---: | ---: | ---: |
| **GPU Layers Offloaded** | All (`-ngl 99`, unified) | All (`-ngl 99`, unified) | **60 / 65** (`--fit on`) | 52 / 66 (`--fit on`) |
| **Peak Memory** | 7.25 GiB RSS (`0 MB` swap) | 8.65 GiB RSS (`0 MB` swap) | **5,574 / 6,144 MiB VRAM** | 5,600 / 6,144 MiB VRAM |
| **Median Throughput** | 15.03 tok/s (decode) | **16.42 tok/s** (`+9.2%`) | **17.69 tok/s** (E2E) | 8.39 tok/s (`-52.6%`) |
| **Peak Throughput** | 15.30 tok/s (decode) | **18.10 tok/s** (`+18.3%`) | **18.88 tok/s** (E2E) | 10.12 tok/s |
| **Median TTFT** | **721.8 ms** | 751.6 ms | 1,352 ms | 1,940 ms |
| **MTP Draft Acceptance** | — | **`86.8%`** (`5,353/6,165`) | — | `49.8%` (`2.49 tok/step`) |
| **Total 12-Run Wall Time** | `16m 34s` | **`14m 47s`** (`-10.8%`) | **`13m 55s`** | `25m 16s` (`+81.7%`) |
| **Completed within `2,048` ctx** | 8 / 12 (`66.7%`) | 9 / 12 (`75.0%`) | 10 / 12 (`83.3%`) | **11 / 12 (`91.7%`)** |
| **Accuracy When Completed** | **8 / 8 (`100%`)** | **9 / 9 (`100%`)** | **10 / 10 (`100%`)** | **11 / 11 (`100%`)** |

> **Core architectural takeaway:** Built-in MTP speculative decoding helps when unified memory holds the entire model on GPU (**+9.2%** median decode, **-10.8%** wall time on Apple M5 Pro 64 GB), but **hurts sharply on a 6 GB VRAM card**. On the RTX 3060 6 GB, enabling MTP consumed ~700 MiB of extra VRAM, forcing `--fit on` to spill 8 additional transformer layers onto host RAM (`60/65 → 52/66` GPU layers) and cutting net throughput by **~2.1×** (`17.69 → 8.39 tok/s`) despite a `2.49 tok/step` mean accepted length. With MTP disabled (`rtx_off`), the 6 GB RTX 3060 finished all 12 runs faster than both M5 Pro modes (`13m 55s`, peak `18.88 tok/s`). Across both platforms, **38 / 38 (`100%`)** responses that completed inside the `2,048`-token cap were verified correct.

---

## 1. Live 27B Ternary Inference — NVIDIA RTX 3060 Laptop 6 GB (CUDA, Context 2,048)

Executed on Ubuntu 26.04 (AMD Ryzen 7 5800H, 30 GiB RAM, NVIDIA RTX 3060 Laptop GPU `6,144 MiB` / `55 W` cap, Driver `595.112.07`, CUDA `13.2`) using [`run_bonsai_rtx3060.sh`](./run_bonsai_rtx3060.sh) (`-np 1 -fa on --fit on --fit-target 256 -c 2048`):

| Metric | `rtx_off` (Speculative OFF) | `rtx_on` (MTP Speculative ON) | Delta |
| :--- | ---: | ---: | ---: |
| **GPU Layers Offloaded** | **60 / 65 layers** | 52 / 66 layers | `-8` GPU layers |
| **Peak VRAM Used** | **5,574 / 6,144 MiB** | 5,600 / 6,144 MiB | `+26 MiB` |
| **GPU Temp / Power** | `~58 °C / ~38.5 W` | `~60 °C / ~39.2 W` | `+2 °C` |
| **Total 12-Run Wall Time** | **`834.56 s` (`13m 55s`)** | `1,516.00 s` (`25m 16s`) | `+81.7%` slower |
| **Median Latency (successful)** | **`58.27 s`** | `94.74 s` | `1.63×` slower |
| **Mean Latency (all 12 runs)** | **`69.55 s`** | `126.33 s` | `1.82×` slower |
| **Median TTFT (`first_output`)** | **`1.352 s`** | `1.940 s` | `+588 ms` |
| **Median Time to Final Answer** | **`8.49 s`** | `16.49 s` | `1.94×` slower |
| **E2E Throughput (Med / Max)** | **`17.69 / 18.88 tok/s`** | `8.39 / 10.12 tok/s` | **`-52.6%`** |
| **Strict Task Success (`stop` + correct)** | 10 / 12 (`83.3%`) | **11 / 12 (`91.7%`)** | `21 / 21` (`100%`) when completed |
| **Budget Truncations (`length`)** | 2 / 12 | **1 / 12** | All on long CoT |
| **MTP Draft Acceptance** | N/A | `49.8%` (`2.49 tok/step`) | `6,884 / 13,836` |

Raw logs & transcripts: [`results/rtx_off.json`](./results/rtx_off.json), [`results/rtx_on.json`](./results/rtx_on.json), [`results/rtx3060_results.txt`](./results/rtx3060_results.txt).

![RTX 3060 27B latency comparison (MTP off vs on)](results/rtx_latency.png)

![RTX 3060 27B task completion (MTP off vs on)](results/rtx_task_success.png)

---

## 2. Live 27B Ternary Inference — Apple M5 Pro 64 GB (`PTQ1_0-mtp`, Metal, Context 2,048)

Executed on `PrismML/llama.cpp` (`version 0.7.0-dev, build 12368, commit cefef7c9d`, Metal, `-ngl 99 -fa on -c 2048`) with `Ternary-Bonsai-2.5-27B-PTQ1_0-mtp.gguf` (`5.80 GiB` on disk) across 4 prompts × 3 repeats = 12 runs per mode:

| Metric | `mac_off` (MTP Disabled) | `mac_on` (MTP Enabled) | Delta |
| :--- | ---: | ---: | ---: |
| **Peak `llama-server` RSS** | 7.25 GiB (`11.3%`) | 8.65 GiB (`13.5%`) | `+1.40 GiB` |
| **System swap used** | `0.00 MB` | `0.00 MB` | Zero swap |
| **Median prompt processing** | **34.13 tok/s** | 32.11 tok/s | `-5.9%` |
| **Median decode throughput** | 15.03 tok/s | **16.42 tok/s** | **`+9.2%` (`1.09×`)** |
| **Peak decode throughput** | 15.30 tok/s | **18.10 tok/s** | **`+18.3%` (`1.18×`)** |
| **Median TTFT (first token)** | **721.8 ms** | 751.6 ms | `+29.8 ms` |
| **MTP draft acceptance rate** | — | **`5,353 / 6,165` (`86.8%`)** | `93–96%` on code/math |
| **Total 12-run wall time** | `16m 34s` | **`14m 47s`** | **`-10.8%`** |
| **Completed within `2,048` ctx** | 8 / 12 (`66.7%`) | **9 / 12 (`75.0%`)** | `17 / 17` (`100%`) correct |

> **Key observations:** Every response that finished within the `2,048`-token context cap (`17/17`) was verified accurate (`reasoning = $120` `6/6`, `merge_sort` `6/6`, base-3 packing `4/4`, binary-search debugging `1/1`). All 7 incomplete runs hit `finish_reason = length` during chain-of-thought reasoning under the tight `2,048`-token cap chosen to match a 6 GB VRAM laptop GPU.

![M5 Pro 27B latency comparison (MTP off vs on)](results/latency.png)

![M5 Pro 27B task completion (MTP off vs on)](results/task_success.png)

---

## 3. Verified CPU & MPS Math Demo Results (No Model Download Required)

| Experiment | Script | Apple M5 Pro Verified Result | Ryzen 7 5800H (Linux) Verified Result |
| :--- | :--- | :--- | :--- |
| **Unit tests** | [`test_lab.py`](./test_lab.py) | **3 / 3 passing** (`0.085 s`) | **3 / 3 passing** (`0.026 s`) |
| **Group ternary quantization** | [`ternary_quantization.py`](./ternary_quantization.py) | `(1024, 1024)` → `{-1, 0, +1}`, **MSE `0.002111`**, FP16 `2,097,152 B`, scales `16,384 B` | `3.780 ms` (`277.4 M w/s`), **MSE `0.002109`**, cosine `0.8883`, `1.75 bits/weight` (`9.14×` vs FP16) |
| **Base-3 packing (5 weights/byte)** | [`packing.py`](./packing.py) | `2,000,000 B → 200,000 B` (**10.0×** smaller, `1.60 bits/weight`), `Exact round-trip: True` | `8.58 ms` pack (`116.6 M w/s`), `2.51 ms` unpack (`399.2 M w/s`), `Exact round-trip: True` |
| **Orthogonal rotation** | [`rotation.py`](./rotation.py) | Spreads `8.0` outlier → `[4.0, 3.8, 4.1, 4.1]`, cutting MSE **-21.0%** (`0.010938 → 0.008646`) | **-20.95%** MSE on repo demo; up to **-93.52%** on `(1024, 1024)` with 1% `5.0`-outliers |
| **STE ternary classifier (CPU)** | [`train_classifier.py --device cpu`](./train_classifier.py) | 100 epochs in **`59.93 ms`**: loss `0.5891 → 0.1948`, **959 / 1,024 (`93.65%`)** | **92.68%** test acc vs `98.34%` FP32 baseline (`58.20%` zero sparsity in Layer 0) |
| **STE ternary classifier (MPS)** | [`train_classifier.py --device mps`](./train_classifier.py) | 100 epochs in **`1,737.49 ms`**: loss `0.5891 → 0.1924`, **955 / 1,024 (`93.26%`)** | — |

> **CPU vs. MPS note:** On this tiny `16 → 64 → 2` MLP (`3,072` samples), Metal kernel-launch overhead across 100 STE/Adam steps makes MPS `~29×` slower than M5 Pro CPU (`1,737.49 ms` vs. `59.93 ms`), and discrete ternary rounding boundaries amplify tiny FP32 backend differences (`959/1024` vs. `955/1024`).

---

## Run the CPU Demonstrations Locally

Python 3.10+. Create a virtual environment and install dependencies (on Windows activate with `.venv\Scripts\Activate.ps1`; on macOS/Linux use `source .venv/bin/activate`).

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

python3 -m unittest discover -s . -v
python3 ternary_quantization.py
python3 packing.py
python3 rotation.py
python3 train_classifier.py
```

These educational examples do not implement the official packing format or optimized GPU kernels.

---

## Local 27B Inference Benchmark (Mac or RTX 3060)

Follow [PrismML-Eng/Bonsai-demo](https://github.com/PrismML-Eng/Bonsai-demo) and [prism-ml/Ternary-Bonsai-2.5-27B-GGUF](https://huggingface.co/prism-ml/Ternary-Bonsai-2.5-27B-GGUF) for supported runtime and checkpoint installation. Start a local OpenAI-compatible server at `http://127.0.0.1:8080/v1` with context `2048` on both devices (text-only). On Linux + RTX 3060 6 GB, [`run_bonsai_rtx3060.sh`](./run_bonsai_rtx3060.sh) launches `llama-server` with `--fit on --fit-target 256` (set `BONSAI_SPECULATIVE=1` to toggle MTP).

```bash
python3 chat.py
python3 benchmark.py --label mac_off --hardware "Apple M5 Pro 64GB" --runtime "llama.cpp" --format PTQ1_0-mtp --speculative off --context 2048 --repeats 3
```

Repeat on RTX with `--label rtx_off` (and `rtx_on` with `BONSAI_SPECULATIVE=1`). Review answers in the results JSON and set `correct` (`true`/`false`) manually; expected reasoning answer is `$120`. Plot with:

```bash
python3 plot_results.py results/mac_off.json results/mac_on.json
python3 plot_results.py results/rtx_off.json results/rtx_on.json
```

---

## Folder Structure

```text
bonsai-ternary-lab/
├── README.md                  # This guide & cross-platform M5 Pro vs RTX 3060 results
├── article.md                 # Full walkthrough article
├── benchmark_report.txt       # Detailed RTX 3060 + Ryzen 7 5800H micro-benchmark report
├── run_bonsai_rtx3060.sh      # RTX 3060 6 GB llama-server launcher (--fit on, optional MTP)
├── ternary_quantization.py    # Group-wise ternary quantization + least-squares scaling
├── packing.py                 # Lossless 5-trits-per-byte base-3 packing
├── rotation.py                # Hadamard orthogonal rotation outlier smoothing
├── ternary_layer.py           # Straight-Through Estimator (STE) TernaryLinear layer
├── train_classifier.py        # STE ternary MLP classifier (--device cpu|mps|cuda)
├── benchmark.py               # Localhost OpenAI-compatible streaming benchmark harness
├── chat.py                    # Interactive CLI chat client
├── plot_results.py            # Latency & task-completion chart generator
├── test_lab.py                # Offline unit tests (3/3 passing)
├── requirements.txt           # numpy, torch, matplotlib, openai
└── results/                   # M5 Pro & RTX 3060 JSON logs, reports, and PNG charts
```

## Agent Follow-Up

Reuse [`nanbeige-local-agent`](../nanbeige-local-agent) with unchanged tasks and evaluator; see its README for the current CLI. Compare strict grounded success and manually reviewed semantic correctness separately.
