# Transformer Depth Pruning Research Lab

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-CPU-EE4C2C.svg)](https://pytorch.org/)
[![Tests](https://img.shields.io/badge/Tests-unittest-238636.svg)](#verification)

A fully offline PyTorch depth-pruning laboratory accompanying [`article.md`](./article.md). Trains a 6-block pre-norm causal transformer across 3 seeds on a synthetic 2-step modular recurrence (`12`-symbol vocab, `10%` noise; `30%` shifted test), compares six layer-ranking strategies (**tail**, **head**, **cosine / Block Influence**, **static ablation**, **random**, and **greedy re-scored calibration**), contrasts **attention vs. FFN sublayer bypass**, evaluates **post-pruning recovery vs. native 3-block training**, and benchmarks **physical deletion latency** — plus an optional local Hugging Face checkpoint sweep ([`hf_sweep.py`](./hf_sweep.py)).

> **Scope note:** All original experiments use a small synthetic token process (`52,608` parameters, CPU forward latency without KV caching), **not** Mistral 7B, Llama 13B, or MMLU. Recovery fine-tuning inherits the parent's 180 training steps and is not compute-matched to scratch training.

---

## Key Measured Results (`results.json`, 3 Seeds: `0, 1, 2`)

### 1. Six Layer-Ranking Strategies at 50% Depth Pruning (`k = 3` Removed, `26,976` Params)

Baseline 6-block model (`52,608` params): **mean `PPL = 1.98`**, **`85.7%`** accuracy. Physical deletion of 3 blocks yields **`1.77×`** median CPU forward speedup.

| Ranking strategy | `k = 3` Mean PPL (↓) | `k = 3` Mean accuracy (↑) |
| --- | ---: | ---: |
| **`greedy`** (re-scored calibration NLL) | **`3.29`** | **`73.3%`** |
| `ablation` (static calibration NLL) | `3.74` | `70.7%` |
| `tail` (drop final blocks) | `3.74` | `70.7%` |
| `cosine` (Block Influence) | `3.78` | `63.2%` |
| `random` | `3.83` | `64.0%` |
| `head` (drop earliest blocks) | `6.21` | `44.0%` |

![Depth pruning sweep across six ranking strategies](figures/01_pruning_sweep.png)

![Cosine Block Influence vs ablation ranking](figures/02_cosine_ablation.png)

### 2. Attention vs. FFN Sublayer Asymmetry & Shifted Distribution
- Bypassing all 6 **attention** sublayers collapses mean perplexity to **`33.25`**, whereas bypassing all 6 **FFN** sublayers reaches only **`3.79`** (task-specific to the 2-step lookback rule).

![Attention vs FFN sublayer bypass](figures/03_sublayers.png)

![Shifted test distribution (30% noise)](figures/06_shift.png)

### 3. Post-Pruning Recovery vs. Native 3-Block Scratch & Latency Tradeoff
- **Before recovery (`k = 3` greedy):** `PPL = 3.29`
- **After 80 recovery steps (`lr = 0.001`):** **`PPL = 2.00`**
- **Native 3-block from scratch (180 steps):** **`PPL = 1.99`**

![Post-pruning recovery vs native 3-block training](figures/04_recovery.png)

![Quality vs physical-deletion latency tradeoff](figures/05_tradeoff.png)

---

## Quickstart

```bash
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python3 -m unittest -v
python3 lab.py
python3 figures.py
```

*(For a quick smoke test without reproducing the full 3-seed run: `python3 lab.py --seeds 0 --steps 50`. Preserve `results.json` first.)*

### Optional: Local Hugging Face Checkpoint Sweep (`hf_sweep.py`)

```bash
pip install transformers sentencepiece
python3 hf_sweep.py --model /path/to/local-model --calibration cal.txt --test test.txt \
    --device cpu --counts 0 1 2 --strategy ablation
```

*(Syntax-checked only; evaluates non-overlapping windows without KV caching and retains original modules in memory for restoration.)*

## Verification

[`test_lab.py`](./test_lab.py) runs 7 unit tests verifying skip-vs-physical deletion equivalence, strict causal masking, physical parameter reduction without mutating the parent, deterministic data generation, trace length, `ppl == exp(nll)`, and distinct attention vs. FFN sublayer bypass behavior.

## Files

| Path | Description |
| --- | --- |
| [`lab.py`](./lab.py) | 6-block causal transformer, 6 pruning strategies, sublayer bypass, recovery, and CPU timing |
| [`figures.py`](./figures.py) | Generates all 6 high-resolution plots from `results.json` |
| [`hf_sweep.py`](./hf_sweep.py) | Optional local Hugging Face Llama/Mistral depth-pruning sweep |
| [`test_lab.py`](./test_lab.py) | Fast CPU unit test suite (7 tests) |
| [`results.json`](./results.json), [`run.log`](./run.log), [`tests.log`](./tests.log) | Recorded 3-seed results and logs |
| [`figures/`](./figures) | All 6 figures (`01_pruning_sweep.png` – `06_shift.png`) |
| [`article.md`](./article.md) | Companion research article |
