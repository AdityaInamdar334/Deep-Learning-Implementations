# Platonic Alignment Lab

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![Dependencies](https://img.shields.io/badge/Deps-NumPy%20%7C%20Matplotlib-013243.svg)](#reproduce)
[![Tests](https://img.shields.io/badge/Tests-3%2F3%20passing-238636.svg)](#reproduce)

Two constructed CPU-only numerical experiments examining **representational alignment metrics** (linear CKA, permutation nulls, Orthogonal Procrustes, and $k$-NN overlap) and why high global CKA can mask either high-dimensional null inflation or missing instance-level detail.

![Platonic Alignment Results](results/alignment.png)

> [!NOTE]
> These are constructed synthetic experiments, **not** pretrained LLM or vision-model benchmarks. Permutation subtraction is an educational diagnostic, not a reproduction of a full statistical calibration framework. See [article.md](article.md) for the full mathematical explanation and limitations.

## Recorded Results (`results/results.json` — Seeds 42–44)

### Experiment A: Null Linear CKA vs Feature Width (`n = 128` observations, `40` row permutations)

Independent Gaussian matrices with zero shared signal still yield high raw linear CKA as feature width $d$ outgrows sample size $n$:

| Width ($d$) | Mean Raw CKA | Mean Permuted Null CKA | Mean Difference (`raw − null`) |
| ---: | ---: | ---: | ---: |
| **8** | `0.05242` | `0.05793` | `-0.00551` |
| **32** | `0.20599` | `0.20193` | `+0.00406` |
| **128** | `0.50169` | `0.50030` | `+0.00139` |
| **512** | `0.80081` | `0.79969` | `+0.00112` |
| **2,048** | **`0.94159`** | **`0.94146`** | `+0.00014` |

### Experiment B: Shared vs Private Instance Details (`8` classes, `256` train / `256` test Procrustes, `k = 5`)

When two representations share class geometry but carry independent private instance details, linear CKA and class retrieval stay high while local neighbor overlap and exact instance retrieval collapse:

| Condition | Mean Linear CKA | Mean `k=5` NN Overlap | Class Retrieval | Exact Instance Retrieval |
| --- | ---: | ---: | ---: | ---: |
| **Shared instance details** (`True`) | `1.00000` | `100.00%` | `100.00%` | **`100.00%`** |
| **Private instance details** (`False`) | `0.78519` | `17.81%` | `100.00%` | **`1.95%`** |

## Reproduce

Run from inside the lab directory — no GPU, dataset download, or API key required:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python3 lab.py
python3 -m unittest -v test_lab.py
```

On Windows, activate with `.venv\Scripts\activate`. Optional `hero.py` regenerates an animated white-background graphic (requires Pillow and DejaVu fonts).

## Files

- `lab.py` — Experiment A (width-scaling null CKA + row permutations) and Experiment B (Orthogonal Procrustes + $k$-NN overlap + retrieval).
- `test_lab.py` — `3` unit tests covering Procrustes recovery, rotational invariance, and shared-detail retrieval.
- `results/results.json` & `results/alignment.png` — per-seed measurements (`Python 3.12.16`, `NumPy 2.3.5`, `Matplotlib 3.10.8`) and comparison figure.
- `article.md` & `publishing-guide.md` — full write-up, mathematical derivations, and publishing notes.
- `run.log` & `tests.log` — recorded execution and test logs.
- `hero.py` — optional animated graphic generator.

## Extensions

Vary sample count and feature width independently; sweep class-signal vs private-detail strength; compare neighbor overlap across $k$ and class-conditional nulls; test paired vs unpaired mappings on controlled learned encoders.
