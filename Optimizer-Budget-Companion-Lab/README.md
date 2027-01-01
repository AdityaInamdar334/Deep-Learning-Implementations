# Optimizer Budget: Matching Effective Weight Decay

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![NumPy](https://img.shields.io/badge/Dependency-NumPy-013243.svg)](#quick-start)
[![Tests](https://img.shields.io/badge/Tests-4%2F4%20passing-238636.svg)](#quick-start)
[![Paper](https://img.shields.io/badge/Inspired%20by-arXiv%3A2612.45397-b31b1b.svg)](https://arxiv.org/abs/2612.45397)

A self-contained, CPU-only NumPy companion lab isolating the difference between reusing the **same nominal weight-decay coefficient** vs **matching actual per-step multiplicative shrinkage** ($\prod_t (1 - \eta_t \lambda)$) when switching optimizers (e.g., AdamW → Muon-like updates).

## Recorded Results (`results/summary.json` — 2,400 Steps, 5 Paired Seeds)

Synthetic `16 × 32` linear regression with heteroscedastic inputs (feature scales `0.3–2.0`), additive observation noise (`~0.01` MSE floor), warmup/cosine schedule, and 5 paired seeds (`101, 202, 303, 404, 505`) sharing data, initialization, and minibatch order.

| Optimizer Arm | Mean Final Val MSE | Sample SD (5 seeds) | Pure-Decay Retention |
| --- | ---: | ---: | ---: |
| **Muon-like, matched shrinkage** | **`0.01060`** | `0.00015` | `0.8766` (`87.66%`) |
| **Muon-like, same coefficient** | `16.98835` | `7.46397` | `0.0051` (`0.51%`) |
| **AdamW** *(untuned illustrative LR)* | `62.63926` | `8.47225` | `0.8766` (`87.66%`) |

Comparing the two Muon-like arms directly isolates effective weight decay because every other setting is identical: reusing the nominal decay coefficient collapses pure-decay retention from `87.66%` to `0.51%` and inflates final validation MSE **`1,602×`** (`0.01060` → `16.98835`).

> [!NOTE]
> The AdamW baseline uses an untuned illustrative learning rate motivated by Ravi (2026)'s 300M Transformer setting and is far from convergence on this synthetic regression task — **do not interpret the AdamW row as an optimizer ranking**.

## Quick Start

No GPU, model download, or dataset download is needed.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python3 experiment.py
python3 -m unittest -v
```

On Windows PowerShell, activate with `.venv\Scripts\Activate.ps1`. Try extending the horizon in a separate output directory:

```bash
python3 experiment.py --steps 4800 --out longer
```

## Files & Caveats

- `experiment.py` — heteroscedastic regression generator, warmup/cosine scheduler, AdamW and simplified Muon-like arms, and CSV/JSON exporter.
- `test_experiment.py` — 4 unit tests verifying update direction, shrinkage matching, retention calculation, and end-to-end run reproducibility.
- `results/curves.csv` — per-checkpoint validation MSE curves across all 5 seeds and 3 arms.
- `results/summary.json` — final MSE, sample SD, per-seed MSEs, and pure-decay retention (generated with NumPy `2.3.5`).
- The pure-decay retention follows a hypothetical zero-update parameter and is not a prediction of learned weight norms. MSE is per output coordinate; sample SDs are not confidence intervals. This CPU demonstration does not benchmark GPU runtime or language-modeling accuracy.

## References

- Ravi (2026): https://arxiv.org/abs/2612.45397
- Muon background: https://kellerjordan.github.io/posts/muon/
