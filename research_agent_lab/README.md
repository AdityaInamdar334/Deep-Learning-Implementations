# Mini research-agent lab

[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB?style=flat-square&logo=python&logoColor=white)](./lab.py)
[![PyTorch](https://img.shields.io/badge/Framework-PyTorch-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)](./lab.py)
[![Tests](https://img.shields.io/badge/Tests-3%2F3%20passing-2ea44f?style=flat-square)](./test_lab.py)
[![Strategies](https://img.shields.io/badge/Strategies-Random%20%7C%20Local%20%7C%20Explore%20%7C%20Agent-111827?style=flat-square)](./lab.py)

A controlled hyperparameter search experiment inspired by Mini-Frontier-Lab, not a reproduction. Compares four proposal strategies (`random`, `local` nearest-neighbor, `explore` 35%-maximin, and Ollama LLM `agent`) over a 108-configuration discrete search space (`lr`, `dropout`, `weight_decay`, `clip`) for a 2-layer causal character transformer. No unrestricted code editing or scientific discovery is tested.

| File | Role |
| :--- | :--- |
| [`lab.py`](./lab.py) | Paired search harness (`12` trials × `300` updates of `16×64` chars = `3,686,400` planned positions/strategy), Ollama JSON proposal client with logged fallback, and 3-seed final test retraining. |
| [`plot.py`](./plot.py) | Aggregates per-seed JSON logs, prints token/time/fallback summaries and final test means, and saves `research_efficiency.png`. |
| [`test_lab.py`](./test_lab.py) | Unit tests verifying the 108-point grid, Hamming distance, tiny transformer training smoke test, and strategy/fallback logic (`3/3` passing in `0.53s`). |

### Verify unit tests locally (no dataset or Ollama required)

```sh
python3 -m unittest discover -s . -v
```

## Setup (RTX 3060, Linux or Windows with CUDA-enabled PyTorch)
Create a Python 3.11 virtual environment and install dependencies. Use the CUDA wheel appropriate for your driver from https://pytorch.org/get-started/locally/ if pip installs CPU-only PyTorch.

```sh
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"
curl -L https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt -o input.txt
```
Windows PowerShell activation: `.venv\Scripts\Activate.ps1`. Install Ollama from https://ollama.com and run `ollama pull qwen2.5:7b`. Ensure the server is running. On a 6 GB GPU prefer a smaller model or host Ollama on a separate machine; record model and hardware. For a 12 GB card the tiny training model should fit alongside a quantized 7B model, but monitor VRAM. Ollama can also run on CPU; proposal time must be reported separately.

## Smoke test
```sh
python lab.py --device cuda --steps 5 --trials 2 --eval-batches 2 --final-seeds 101 --out smoke
```
## Main experiment
```sh
python lab.py --device cuda --seed 42
python lab.py --device cuda --seed 43
python lab.py --device cuda --seed 44
python plot.py
```
Each strategy gets 12 attempted trials, each with 300 updates of 16 x 64 character positions (3,686,400 planned positions per strategy per search seed). Failed runs may consume fewer positions; actual positions are logged. First trial is shared across strategies by design. Final evaluation retrains the selected configuration with three new seeds, separately from search budget. Do not tune after inspecting test results. Search seeds are paired across strategies; the three final seeds are reused for paired comparisons. Report individual runs, not just medians. Agent errors and duplicate proposals trigger random fallback and are logged; high fallback rates invalidate a strong interpretation of agent performance. Local search uses nearest unseen neighbors; exploration-aware search uses 35% maximin exploration. These are simple heuristics, not Bayesian optimization.

The validation and test batches are fixed across runs; vocabulary is derived from the full corpus (character inventory only). The split is contiguous. GPU determinism is not guaranteed. This is a small single-dataset experiment, not a general claim about AI research. Equal training positions do not imply equal total compute; report proposal time, training time, and actual tokens. No results are supplied. Save `pip freeze > results/environment.txt` and `nvidia-smi > results/gpu.txt` for reproducibility. The plotting script uses only measured results.
