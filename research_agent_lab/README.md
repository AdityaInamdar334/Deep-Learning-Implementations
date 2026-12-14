# Mini Research-Agent Lab

[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB?style=flat-square&logo=python&logoColor=white)](./lab.py)
[![PyTorch](https://img.shields.io/badge/Framework-PyTorch%20(CUDA%20%7C%20MPS%20%7C%20CPU)-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)](./lab.py)
[![Tests](https://img.shields.io/badge/Tests-3%2F3%20passing-2ea44f?style=flat-square)](./test_lab.py)
[![Strategies](https://img.shields.io/badge/Strategies-Random%20%7C%20Local%20%7C%20Explore%20%7C%20Agent-111827?style=flat-square)](./lab.py)

**Can a local LLM "research agent" beat simple search baselines when every strategy gets the exact same training budget?**

Inspired by *Mini-Frontier-Lab* (an independent educational implementation, not a reproduction), this lab sets up a **controlled, paired hyperparameter-search benchmark** on a tiny 2-layer causal character transformer. Instead of unrestricted code editing or open-ended scientific discovery, every strategy proposes configurations from the exact same **108-point discrete grid**, trains for the exact same number of updates, and is evaluated on held-out test data with three fresh seeds.

---

## What It Compares

### 1. Four Proposal Strategies (Paired on Every Search Seed)

| Strategy | How It Picks the Next Configuration |
| :--- | :--- |
| **`random`** | Uniform random sample from remaining unseen configurations. |
| **`local`** | Nearest unseen Hamming-distance neighbor to the best valid configuration found so far. |
| **`explore`** | Exploration-aware heuristic: `65%` nearest unseen neighbor + `35%` maximin exploration (maximizing minimum Hamming distance to all previously tried configs). |
| **`agent`** | Local Ollama LLM (`qwen2.5:7b` by default) prompted with the search space and trial history to return a JSON `config` + `hypothesis`. Invalid, malformed, or duplicate proposals trigger a **logged random fallback**. |

### 2. Fixed Model & 108-Configuration Search Space

- **Model:** 2-layer pre-norm causal `TransformerEncoder` (`d_model=64`, `4` heads, `d_ff=256`, GELU, causal mask).
- **Dataset:** Contiguous `80% / 10% / 10%` train/val/test split of Tiny Shakespeare (`input.txt`), with fixed validation and test batches across all runs.
- **Search budget per strategy per seed:** `12` trials × `300` updates × `16` batch × `64` block = **`3,686,400` planned character positions** (first trial is shared across strategies by design).

| Hyperparameter | Discrete Values | Count |
| :--- | :--- | ---: |
| `lr` (AdamW learning rate) | `0.0001`, `0.0003`, `0.001`, `0.003` | 4 |
| `dropout` | `0.0`, `0.1`, `0.2` | 3 |
| `weight_decay` | `0.0`, `0.01`, `0.1` | 3 |
| `clip` (gradient norm clip) | `0.5`, `1.0`, `2.0` | 3 |
| **Total discrete grid** | `4 × 3 × 3 × 3` | **108** |

---

## Step-by-Step Setup & Follow Along

Works on **RTX 3060 (Linux/Windows CUDA)**, **Apple Silicon (`--device mps`)**, or **CPU (`--device cpu`)**.

### Step 1 — Create environment & install dependencies

Use Python 3.11+. If `pip` installs CPU-only PyTorch on an NVIDIA machine, install the CUDA wheel for your driver from [pytorch.org/get-started/locally](https://pytorch.org/get-started/locally/).

```bash
cd research_agent_lab
python3 -m venv .venv
source .venv/bin/activate   # Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -r requirements.txt

# Verify PyTorch device
python3 -c "import torch; print('cuda:', torch.cuda.is_available(), 'mps:', torch.backends.mps.is_available())"
```

### Step 2 — Run the offline unit tests (no dataset or Ollama needed)

```bash
python3 -m unittest discover -s . -v
```

Verifies the 108-point grid, Hamming distance, tiny transformer training smoke test, and strategy/fallback logic (`3/3` passing in `~0.5s`).

### Step 3 — Download the Tiny Shakespeare corpus

```bash
curl -L https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt -o input.txt
```

### Step 4 — Start Ollama (required only for the `agent` strategy)

Install [Ollama](https://ollama.com) and pull a model (default `qwen2.5:7b`):

```bash
ollama pull qwen2.5:7b
```

- **6 GB VRAM GPUs (e.g., RTX 3060 Laptop):** Prefer a smaller quantized model (e.g., `qwen2.5:3b` via `--model qwen2.5:3b`) or host Ollama on another machine (`--url http://HOST:11434`), and record the exact model and hardware.
- **12 GB+ GPUs:** The tiny transformer fits alongside a quantized 7B model, but monitor VRAM.
- **CPU Ollama / no Ollama:** Ollama can run on CPU (report proposal time separately), or run baselines only with `--strategies random local explore`.

### Step 5 — Run a quick smoke test

```bash
python3 lab.py --device cuda --steps 5 --trials 2 --eval-batches 2 --final-seeds 101 --out smoke
```

*(Swap `--device cuda` for `--device mps` on Apple Silicon or `--device cpu`.)*

### Step 6 — Run the full 3-seed paired experiment & plot results

```bash
python3 lab.py --device cuda --seed 42
python3 lab.py --device cuda --seed 43
python3 lab.py --device cuda --seed 44
python3 plot.py
```

Save your environment for reproducibility:

```bash
pip freeze > results/environment.txt
nvidia-smi > results/gpu.txt   # NVIDIA machines
```

---

## Experimental Controls & Honest Limitations

- **Paired search & test seeds:** Search seeds (`42`, `43`, `44`) are paired across all strategies with a shared initial trial. After search finishes, each strategy's best configuration is retrained separately on three fresh final seeds (`101`, `102`, `103`) to measure held-out test loss. Never tune after inspecting test results.
- **Fallback transparency:** Agent errors, invalid JSON, and duplicate proposals trigger a random fallback and are explicitly counted in the logs. High fallback rates invalidate strong claims about LLM-guided search.
- **Compute accounting:** Equal training tokens do **not** mean equal total wall-clock compute — always report LLM proposal time, training time, and actual tokens separately (failed/non-finite runs consume fewer tokens and are logged).
- **Scope:** `local` and `explore` are simple discrete heuristics (not Bayesian optimization). Vocabulary is derived from the full corpus character inventory, GPU determinism is not guaranteed, and this single-dataset toy experiment is not a general claim about autonomous AI research.
- **No pre-baked results included:** `plot.py` plots only measured results from your own `results/` directory.

---

## Folder Structure

```text
research_agent_lab/
├── README.md          # This guide
├── lab.py             # Paired search harness, tiny transformer, Ollama agent client
├── plot.py            # Aggregates multi-seed JSON logs and plots research_efficiency.png
├── test_lab.py        # Offline unit tests (3/3 passing)
├── requirements.txt   # torch, matplotlib
└── .gitignore         # Excludes .venv/, input.txt, smoke/
```

Running `lab.py` and `plot.py` writes `results/meta_<seed>.json`, `results/<strategy>_<seed>.json`, `results/final_<strategy>_<seed>.json`, and `results/research_efficiency.png`.
