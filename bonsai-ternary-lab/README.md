# Bonsai Ternary Companion Lab

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=flat-square&logo=python&logoColor=white)](./ternary_quantization.py)
[![Tests](https://img.shields.io/badge/Tests-3%2F3%20passing-2ea44f?style=flat-square)](./test_lab.py)
[![Measured](https://img.shields.io/badge/Measured-Apple%20M5%20Pro-111827?style=flat-square)](./results/results.txt)
[![Article](https://img.shields.io/badge/Article-Full%20Walkthrough-2563eb?style=flat-square)](./article.md)

Educational companion lab and full walkthrough ([`article.md`](./article.md)) exploring ternary (`{-1, 0, +1}`) weight quantization, 5-weights-per-byte packing, Hadamard/orthogonal rotation for outlier mitigation, Straight-Through Estimator (STE) ternary training, and a localhost OpenAI-compatible benchmark harness for `Ternary-Bonsai-2.5-27B`.

Full plain-text CPU demo report: [`results/results.txt`](./results/results.txt)

---

## Live 27B Ternary Inference — Apple M5 Pro 64 GB (`PTQ1_0-mtp`, Metal, Context 2,048)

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

## Verified CPU & MPS Math Demo Results — Apple M5 Pro (No Model Download Required)

| Experiment | Script | Verified Result |
| :--- | :--- | :--- |
| **Unit tests** | [`test_lab.py`](./test_lab.py) | **3 / 3 passing** (`0.085 s`: `test_gradient`, `test_packing`, `test_quantization`) |
| **Group ternary quantization** | [`ternary_quantization.py`](./ternary_quantization.py) | `(1024, 1024)` → `{-1, 0, +1}`, **MSE `0.002111`**, FP16 `2,097,152 B`, scales `16,384 B` |
| **Base-3 packing (5 weights/byte)** | [`packing.py`](./packing.py) | FP16 `2,000,000 B` → Packed **`200,000 B`** (**10.0×** smaller, `1.60 bits/weight`), `Exact round-trip: True` |
| **Orthogonal rotation** | [`rotation.py`](./rotation.py) | Spreads `8.0` outlier → `[4.0, 3.8, 4.1, 4.1]`, cutting MSE **-21.0%** (`0.010938 → 0.008646`) |
| **STE ternary classifier (M5 Pro CPU)** | [`train_classifier.py --device cpu`](./train_classifier.py) | 100 epochs in **`59.93 ms`**: loss `0.5891 → 0.1948`, **959 / 1,024 (`93.65%`)** |
| **STE ternary classifier (M5 Pro MPS)** | [`train_classifier.py --device mps`](./train_classifier.py) | 100 epochs in **`1,737.49 ms`**: loss `0.5891 → 0.1924`, **955 / 1,024 (`93.26%`)** |

> **CPU vs. MPS note:** On this tiny `16 → 64 → 2` MLP (`3,072` samples), Metal kernel-launch overhead across 100 STE/Adam steps makes MPS `~29×` slower than M5 Pro CPU (`1,737.49 ms` vs. `59.93 ms`), and discrete ternary rounding boundaries amplify tiny FP32 backend differences (`959/1024` vs. `955/1024`). Pass `--device cpu` or `--device cuda` on an NVIDIA laptop to complete the 4-way cross-platform comparison.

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

These educational examples do not implement the official packing format or optimized GPU kernels. The classifier runs on CPU as written.

---

## Local 27B Inference Benchmark (Mac or RTX 3060)

Follow [PrismML-Eng/Bonsai-demo](https://github.com/PrismML-Eng/Bonsai-demo) and [prism-ml/Ternary-Bonsai-2.5-27B-GGUF](https://huggingface.co/prism-ml/Ternary-Bonsai-2.5-27B-GGUF) for supported runtime and checkpoint installation. Start a local OpenAI-compatible server at `http://127.0.0.1:8080/v1` with context `2048` on both devices (text-only). A 6 GB laptop GPU may need CPU offload; record actual GPU layers, system RAM, GPU memory, runtime version, checkpoint, context, and launch flags. Use `nvidia-smi` on NVIDIA and Activity Monitor on Mac. Do not assume checkpoint size equals peak memory.

```bash
python3 chat.py
python3 benchmark.py --label mac_off --hardware "Apple M5 Pro 64GB" --runtime "llama.cpp" --format PQ2_0 --speculative off --context 2048 --repeats 3
```

Repeat on RTX with `--label rtx_off` and actual hardware/format. For MTP comparison, restart with speculation enabled on the same MTP checkpoint and use distinct labels `mac_on` / `rtx_on`. Arguments record metadata only. Review answers in the results JSON and set `correct` (`true`/`false`) manually; expected reasoning answer is `$120`. Plot with:

```bash
python3 plot_results.py results/mac_off.json results/rtx_off.json
```

Apple M5 Pro (`64 GB`, Metal) live 27B results (`mac_off` and `mac_on`) are recorded above; RTX 3060 live results are pending. Record failures, not just successful runs. The script measures end-to-end latency, streamed usage, and `llama.cpp` server `timings` (including `draft_n` / `draft_n_accepted`).

## Agent Follow-Up

Reuse [`nanbeige-local-agent`](../nanbeige-local-agent) with unchanged tasks and evaluator; see its README for the current CLI. Compare strict grounded success and manually reviewed semantic correctness separately.
