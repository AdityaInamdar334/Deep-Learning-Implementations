# Bonsai Ternary Companion Lab

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=flat-square&logo=python&logoColor=white)](./ternary_quantization.py)
[![Tests](https://img.shields.io/badge/Tests-3%2F3%20passing-2ea44f?style=flat-square)](./test_lab.py)
[![Measured](https://img.shields.io/badge/Measured-Apple%20M5%20Pro-111827?style=flat-square)](./results/results.txt)
[![Article](https://img.shields.io/badge/Article-Full%20Walkthrough-2563eb?style=flat-square)](./article.md)

Educational companion lab and full walkthrough ([`article.md`](./article.md)) exploring ternary (`{-1, 0, +1}`) weight quantization, 5-weights-per-byte packing, Hadamard/orthogonal rotation for outlier mitigation, Straight-Through Estimator (STE) ternary training, and a localhost OpenAI-compatible benchmark harness for `Ternary-Bonsai-2.5-27B`.

Full plain-text CPU demo report: [`results/results.txt`](./results/results.txt)

---

## Verified CPU Demo Results — Apple M5 Pro (No Model Download Required)

| Experiment | Script | Verified Result |
| :--- | :--- | :--- |
| **Unit tests** | [`test_lab.py`](./test_lab.py) | **3 / 3 passing** (`0.085 s`: `test_gradient`, `test_packing`, `test_quantization`) |
| **Group ternary quantization** | [`ternary_quantization.py`](./ternary_quantization.py) | `(1024, 1024)` → `{-1, 0, +1}`, **MSE `0.002111`**, FP16 `2,097,152 B`, scales `16,384 B` |
| **Base-3 packing (5 weights/byte)** | [`packing.py`](./packing.py) | FP16 `2,000,000 B` → Packed **`200,000 B`** (**10.0×** smaller, `1.60 bits/weight`), `Exact round-trip: True` |
| **Orthogonal rotation** | [`rotation.py`](./rotation.py) | Spreads `8.0` outlier → `[4.0, 3.8, 4.1, 4.1]`, cutting MSE **-21.0%** (`0.010938 → 0.008646`) |
| **STE ternary classifier** | [`train_classifier.py`](./train_classifier.py) | 100 epochs: loss `0.5891 → 0.1948`, **Test accuracy `93.65%`** (`0.936523`) |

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

No live 27B results are supplied. Record failures, not just successful runs. The script measures end-to-end latency and streamed usage, not isolated decode throughput.

## Agent Follow-Up

Reuse [`nanbeige-local-agent`](../nanbeige-local-agent) with unchanged tasks and evaluator; see its README for the current CLI. Compare strict grounded success and manually reviewed semantic correctness separately.
