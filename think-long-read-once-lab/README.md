# Think long, read once: companion experiment

[![Python 3.9+](https://img.shields.io/badge/Python-3.9%2B-3776AB?style=flat-square&logo=python&logoColor=white)](./attention.py)
[![Tests](https://img.shields.io/badge/Tests-8%2F8%20passing-2ea44f?style=flat-square)](./test_lab.py)
[![Paper](https://img.shields.io/badge/Inspired%20By-arXiv%3A2612.46915-B31B1B?style=flat-square)](https://arxiv.org/abs/2612.46915)
[![Optional](https://img.shields.io/badge/Optional-Ollama%20Qwen3%20Benchmark-FF9900?style=flat-square)](./local_model.py)

This is an independent teaching lab inspired by [Fang et al. (2026)](https://arxiv.org/abs/2612.46915). It is not their implementation and does not claim to reproduce their model-level results.

---

## Verified Numerical Results (`results/*.csv`, Seed 42)

### 1. Softmax Attention Dilution vs. Top-1 Rank (`results/candidate_sweep.csv`, `1,024` Positions, `3,000` Trials)

| Competitors | Mean Target Mass (Random) | Target Top-1 Rate | Deterministic Target Mass |
| ---: | ---: | ---: | ---: |
| **4** | **89.45%** | 100.00% | 93.16% |
| **16** | 67.89% | 99.93% | 77.33% |
| **64** | 34.40% | 99.77% | 46.03% |
| **256** | 11.50% | 99.17% | 17.58% |
| **1,023** | **3.14%** | **96.27%** | **5.07%** |

### 2. Inverse-Temperature Sharpening (`results/sharpening.csv`) & Alignment (`results/alignment.csv`)

| Inverse Temp (`β`) | Target > Rival (`4` vs `3`) Target Mass | Rival > Target (`4` vs `5`) Target Mass |
| ---: | ---: | ---: |
| **0.25** | 4.01% | 3.93% |
| **1.00** | 39.65% | 20.52% |
| **2.00** | 86.47% | 11.89% |
| **8.00** | **99.97%** | **0.03%** *(amplifies wrong winner)* |

- **Constructed 2D alignment (`alignment.csv`):** `initial = 1.0`, `key_only = 0.0`, `query_only = 0.0`, **`joint = 4.0`**.
- **Unit tests:** `8 / 8` passing in `0.022s` ([`test_lab.py`](./test_lab.py)).

## Run the numerical demo (CPU)

Python 3.9+ and NumPy.

```bash
python -m pip install -r requirements.txt
python -m unittest -v
python attention.py
```

Outputs are CSV files in results/. Fixed 1,024 positions, synthetic target score 4, filler -12, standard-normal competitors and matched seeds (42; 3,000 trials per condition). Target mass means softmax weight, not answer accuracy. The deterministic control has all competitor logits equal to zero. The sharpening demo has a separate 65-position synthetic distribution. The alignment example uses constructed 2D vectors, not genuine hidden states.

Eight tests passed. In the random sweep the mean target mass is 89.45% with 4 competitors and 3.14% with 1,023; target remains top-1 in 96.27% of the latter trials. No real model or cache was used.

## Optional real-model benchmark (not yet run against Ollama)

On a machine with Ollama installed and running, for an RTX 3060 6 GB start with the quantized 4B model and a modest context. Weight size is not total memory. Adjust context and output budget if necessary. The local machine requires network access only if it needs to obtain the model; requests in this script are sent to localhost.

```bash
ollama pull qwen3:4b-thinking
python local_model.py --model qwen3:4b-thinking --cases 12 --total 128 --low 16
```

On a larger machine, choose an installed Qwen3 thinking model with --model. This script compares four paired prompt variants: short, long_unique, long_padding, long_repetition. The three long variants match row count and target-row positions, **not exact tokenizer length**. Inspect prompt_eval_count, output counts and stop reasons; token counting/truncation requires runtime-specific validation. Treat this as an exploratory benchmark, not an exact reproduction. Use a sufficiently large context for all variants, maintain a fixed model, record its version and quantization, and increase the number of cases before making claims. The generated examples are fictional. Per-case raw results including response and returned thinking are saved to results/local.csv. There is no completed real-model results CSV in this bundle.

The runner does not change KV caches. It was tested for graph construction and scoring inputs, not live inference. Compare paired answers, report truncation as its own outcome, and avoid interpreting raw attention mass as accuracy.

## Files

- attention.py: synthetic mathematical experiments
- local_model.py: optional local Ollama runner
- test_lab.py: eight deterministic checks
- results/: precomputed numerical demonstration outputs
