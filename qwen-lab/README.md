# Can a 2B Model Outthink a 4B Model? (`qwen-lab`)

[![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB?style=flat-square&logo=python&logoColor=white)](./lab.py)
[![Runtime](https://img.shields.io/badge/Runtime-llama.cpp%20CUDA-76B900?style=flat-square&logo=nvidia&logoColor=white)](./engine.py)
[![Models](https://img.shields.io/badge/Models-Qwen3.5%202B%20vs%204B%20(Q4__K__M)-111827?style=flat-square)](./sources.json)
[![Status](https://img.shields.io/badge/RTX%203060%206GB-Smoke%20Tested%20(4B%208K%20OOM)-d97706?style=flat-square)](#measured-rtx-3060-6-gb-smoke-test-findings)

A controlled text-only **Qwen3.5** experiment for Linux CUDA (`llama.cpp`, Python 3.12) designed to test whether a **2B model with thinking enabled (`2B-on`)** can outperform a **4B model answering directly (`4B-off`)** under a shared 2,048-token generation ceiling—alongside `2B-off` and `4B-on` to isolate what thinking changes within each parameter scale.

---

## Measured RTX 3060 6 GB Smoke Test Findings

An initial smoke run (`bash run.sh smoke`, `--ctx 8192 --limit 2048`, seed `42`) was executed on an **NVIDIA GeForce RTX 3060 Laptop GPU (`6,144 MiB` VRAM, Driver `595.112.07`, CUDA `13.2`)** with `llama-server` built from source (`build 13265, commit d6d4bb970`, GNU 13.3.0) using pinned revisions in [`sources.json`](./sources.json):

| Condition | Task | Status | Finish | Tokens (Reasoning) | Decode Speed | Latency (First / Visible) | Peak VRAM | Power / Energy |
| :--- | :--- | :---: | :---: | :---: | ---: | :---: | ---: | ---: |
| **`2B-on`** (`Qwen3.5-2B-Q4_K_M`) | `json/0` | **Pass** | `stop` | `1,040` (`1,022`) | **`134.3 tok/s`** | `7.82 s` (`0.08 s` / `7.71 s`) | `5,689 MiB` | `94.8 W` / `740.7 J` |
| **`2B-on`** (`Qwen3.5-2B-Q4_K_M`) | `order/0` | Fail (truncated) | `length` | `2,048` (`2,048`) | **`149.1 tok/s`** | `13.82 s` (`0.09 s` / —) | `5,415 MiB` | `94.6 W` / `1,306.9 J` |
| **`4B-on`** (`Qwen3.5-4B-Q4_K_M`) | Server boot (`ctx=8192`) | **CUDA OOM** | — | — | — | Failed on load | `> 6,144 MiB` | — |

### Key Finding on 6 GB VRAM
- **`Qwen3.5-2B-Q4_K_M` fits fully on a 6 GB RTX 3060 at `ctx=8192`**, decoding at **`134–149 tok/s`** (`5.4–5.7 GiB` peak VRAM), though verbose thinking can exhaust the `2,048`-token budget without emitting a visible answer (as seen on `order/0`).
- **`Qwen3.5-4B-Q4_K_M` at `ctx=8192` OOMs on 6 GB VRAM** during full GPU offload (`cudaMalloc failed: out of memory` while allocating a `2,603.50 MiB` CUDA0 buffer on top of context/runtime buffers).
- **Next step on 6 GB cards:** Re-run with a smaller matched context window (`bash run.sh smoke --ctx 4096 --out runs/smoke4k`) across all four conditions, or run `ctx=8192` on an 8 GB+ GPU. Full pilot/full benchmark results are not yet bundled.

---

## First Run & Setup

Use a Linux terminal in this directory. Plug in your laptop, keep the same power profile, close GPU-heavy programs, and check free VRAM with `nvidia-smi`. Allow ~20 GB free disk space for models, build, data, and logs.

You need Python 3.12 with `venv`, Git, CMake, a C++ compiler, OpenSSL development headers, the NVIDIA driver, and CUDA Toolkit (`nvcc`):

```bash
sudo apt install python3.12-venv git cmake build-essential libssl-dev
nvidia-smi
nvcc --version
bash setup.sh
bash run.sh smoke
```

- Already have a recent CUDA `llama-server` with Qwen3.5 support? Export `LLAMA_SERVER=/absolute/path/to/llama-server` before setup and runs to skip compilation. Otherwise `setup.sh` compiles `llama.cpp` for compute capability `8.6` (set `JOBS=1` if compilation exhausts host RAM).
- On 6 GB GPUs where `ctx=8192` OOMs on the 4B checkpoint, keep context matched across all four conditions using:
  ```bash
  bash run.sh smoke --ctx 4096 --out runs/smoke4k
  ```
- Offline unit checks (no GPU, model download, or Docker required):
  ```bash
  .venv/bin/python test_lab.py
  ```

---

## Pilot and Full Experiment

Pilot and full runs execute model-generated Python for HumanEval. Only proceed on a disposable, isolated machine or VM with a working Docker daemon (ideally rootless). Every candidate solution runs in a separate non-root container with networking disabled, no host mounts, a read-only filesystem, resource limits, and a 6-second timeout. The IFEval grader downloads and imports Google Research Python code on the host—review [`tasks.py`](./tasks.py) before opting in.

```bash
docker info
bash run.sh pilot --allow-code
cat runs/pilot/report.md
bash run.sh full --allow-code
```

- **Smoke:** 8 scored requests (2 synthetic tasks × 4 conditions) + 4 warmups.
- **Pilot:** 3 examples per suite × 4 conditions × 1 seed (**72 requests**), estimating full inference hours per suite.
- **Full:** 864 prompts per condition × 3 seeds `42, 43, 44` (**10,368 requests**). Atomic per-response JSON files allow safe `Ctrl+C` interruption and resume. Summarize an interrupted run with:
  ```bash
  bash run.sh report --out runs/full
  ```

---

## Evaluation Suites, Protocol & Telemetry

### Benchmarks (864 Prompts / Condition)
- **[GSM8K](https://huggingface.co/datasets/openai/gsm8k)** (`200` test problems): Exact numeric match after a final `####` marker.
- **[MMLU](https://huggingface.co/datasets/cais/mmlu)** (`200` pooled test questions): Single case-insensitive letter only.
- **[HumanEval](https://huggingface.co/datasets/openai/openai_humaneval)** (`164` test problems): Isolated Docker execution, single-sample pass@1 averaged across seeds; timeouts count as failures.
- **[IFEval](https://huggingface.co/datasets/google/IFEval)** (`100` train-split prompts): Strict all-instructions pass using [Google Research checkers](https://github.com/google-research/google-research/tree/master/instruction_following_eval).
- **Synthetic JSON & Race Order** (`100` JSON winner selections + `100` race order puzzles): Deterministic narrow templates measuring structural consistency.

### Fixed Protocol & Metrics
- **Shared budget:** `2,048` generated tokens (including reasoning), `ctx=8192` (or matched `--ctx 4096`), `temperature=0.6`, `top_p=0.95`, `top_k=20`, `min_p=0`, `repetition_penalty=1`, no prompt cache. Truncation (`finish=length`) counts as a failure even if a partial answer looks right.
- **Telemetry:** Measures first-chunk latency (`first_s`), visible-answer latency (`visible_s`), server decode throughput (`tok/s`), retokenized reasoning length, and NVML whole-device power/temperature/VRAM/Joules sampled at `~100 ms` intervals.
- **Statistics:** Primary contrast in `paired.csv` is `2B-on − 4B-off` in percentage points with 3,000-draw paired bootstrap intervals across prompts after averaging seeds.

---

## Folder Structure

```text
qwen-lab/
├── README.md          # This guide & RTX 3060 6 GB smoke findings
├── lab.py             # Main experiment runner & atomic per-request recorder
├── engine.py          # llama-server lifecycle, streaming client & NVML telemetry
├── tasks.py           # Dataset loaders, synthetic generators & sandboxed graders
├── report.py          # Paired bootstrap stats, markdown report, CSVs & share.zip builder
├── test_lab.py        # Offline unit tests with simulated responses
├── setup.sh           # Venv + CUDA llama.cpp build script (sm_86)
├── run.sh             # CLI wrapper for smoke / pilot / full / report
├── sources.json       # Pinned Hugging Face GGUF snapshot revisions
├── requirements.txt   # Python dependencies
└── .gitignore         # Excludes .venv/, llama.cpp/, vendor/, runs/, *.gguf
```
