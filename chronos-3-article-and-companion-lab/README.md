# Chronos-3 Text-Conditioned Forecasting Lab

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=flat-square&logo=python&logoColor=white)](./chronos-concert-lab/lab.py)
[![Tests](https://img.shields.io/badge/Tests-4%2F4%20passing-2ea44f?style=flat-square)](./chronos-concert-lab/test_lab.py)
[![Model](https://img.shields.io/badge/Chronos--3-Tiny%20%2B%20Qwen3--0.6B-FF9900?style=flat-square)](./chronos-concert-lab/example-chronos-output/run.json)
[![Article](https://img.shields.io/badge/Article-Full%20Walkthrough-111827?style=flat-square)](./the-forecast-was-missing-one-sentence.md)

**The Forecast Had Every Number. It Was Missing One Sentence.**

Companion research lab and article comparing the exact same synthetic restaurant order history (26 training weeks + 12 held-out 7-day rolling folds, 84 forecast days, 6 concert days, seed `42`) under three competing event-note conditions:

1. **`no_note`** — order history only.
2. **`correct_note`** — as-of calendar sentence known at cutoff (`known_at <= cutoff`).
3. **`wrong_note`** — stale/spurious calendar sentence (shifted one day late on concert weeks, or Friday on quiet weeks).

Both a transparent weekday + event-uplift OLS reference model (`--engine reference`, offline CPU) and **Amazon Chronos-3 Tiny** (`amazon/chronos-3-tiny` with `Qwen/Qwen3-Embedding-0.6B` via `ForecastTexts`, `--engine chronos`) are evaluated across all 12 rolling folds with saved artifacts.

![Concert rush cover](chronos-restaurant-cover.png)

---

## Verified 12-Fold Results (Seed 42, 84 Forecast Days)

### 1. Transparent Reference Model (`example-output/metrics.csv`)

| Slice | Arm | Days | MAE | Signed Bias | Mean Pinball | 80% Coverage | Interval Width |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **All days** | `correct_note` | 84 | **5.757** | -0.794 | **1.866** | **73.8%** | 16.22 |
| **All days** | `no_note` | 84 | 7.849 | -3.286 | 2.869 | 69.0% | 16.22 |
| **All days** | `wrong_note` | 84 | 11.760 | +1.711 | 4.679 | 58.3% | 16.22 |
| **All days** | `seasonal_naive` | 84 | 11.976 | +0.024 | 4.285 | 69.0% | 28.97 |
| **Concert days** | `correct_note` | 6 | **8.985** | -3.398 | **2.745** | **66.7%** | 16.20 |
| **Concert days** | `no_note` | 6 | 38.282 | -38.282 | 16.784 | 0.0% | 16.20 |
| **Concert days** | `wrong_note` | 6 | 38.282 | -38.282 | 16.784 | 0.0% | 16.20 |
| **Concert days** | `seasonal_naive` | 6 | 36.000 | -36.000 | 13.958 | 0.0% | 29.08 |
| **Ordinary days** | `correct_note` | 78 | **5.508** | -0.594 | **1.799** | **74.4%** | 16.22 |
| **Ordinary days** | `no_note` | 78 | 5.508 | -0.594 | 1.799 | 74.4% | 16.22 |
| **Ordinary days** | `wrong_note` | 78 | 9.719 | +4.787 | 3.748 | 62.8% | 16.22 |

### 2. Amazon Chronos-3 Tiny (`example-chronos-output/metrics.csv`)

Executed 12-fold CPU run (`chronos-forecasting 3.0.0`, `amazon/chronos-3-tiny` snapshot `2e83f14`, `Qwen/Qwen3-Embedding-0.6B` snapshot `97b0c61`).

| Slice | Arm | Days | MAE | Signed Bias | Mean Pinball | 80% Coverage | Interval Width |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **All days** | `correct_note` | 84 | **6.690** | +0.190 | **2.235** | **86.9%** | 27.15 |
| **All days** | `no_note` | 84 | 8.345 | -1.583 | 2.834 | 82.1% | 28.54 |
| **All days** | `wrong_note` | 84 | 11.738 | +2.214 | 4.105 | 65.5% | 25.17 |
| **Concert days** | `correct_note` | 6 | **10.500** | -9.167 | **3.289** | **83.3%** | 39.50 |
| **Concert days** | `no_note` | 6 | 35.667 | -35.667 | 11.461 | 0.0% | 35.50 |
| **Concert days** | `wrong_note` | 6 | 38.333 | -38.333 | 14.628 | 0.0% | 27.17 |
| **Ordinary days** | `no_note` | 78 | **6.244** | +1.038 | 2.171 | 88.5% | 28.00 |
| **Ordinary days** | `correct_note` | 78 | 6.397 | +0.910 | **2.153** | 87.2% | 26.21 |
| **Ordinary days** | `wrong_note` | 78 | 9.692 | +5.333 | 3.295 | 70.5% | 25.01 |

**Key Takeaway:** Conditioning on an accurate as-of calendar note cuts concert-day MAE by **76.5%** in the reference model (`38.28 → 8.98`) and **70.6%** in Chronos-3 Tiny (`35.67 → 10.50`) while restoring 80% interval coverage from `0.0%` to `66.7%` / `83.3%`. Conversely, a stale or misdated note hurts overall MAE more than having no note at all (`11.74–11.76` vs `7.85–8.35`), double-penalizing both the missed concert day and the falsely inflated ordinary day.

---

## Figures

### Text-Conditioned Forecasting Architecture
![Chronos-3 text conditioning architecture](chronos-conditioning.png)

### Fold 0 Forecast Comparison — Reference OLS vs. Chronos-3 Tiny
![Reference model fold-0 forecast comparison](chronos-reference-forecast.png)
![Chronos-3 Tiny fold-0 forecast comparison](chronos-tiny-forecast.png)

---

## Repository Structure

```text
chronos-3-article-and-companion-lab/
├── README.md                                # This overview and verified results
├── the-forecast-was-missing-one-sentence.md # Full article walkthrough
├── chronos-restaurant-cover.png             # Cover illustration
├── chronos-conditioning.png                 # Text-conditioning diagram
├── chronos-reference-forecast.png           # Fold-0 reference forecast plot
├── chronos-tiny-forecast.png                # Fold-0 Chronos-3 Tiny forecast plot
└── chronos-concert-lab/
    ├── README.md                            # Lab setup & experiment guide
    ├── lab.py                               # Reference & Chronos-3 experiment runner
    ├── test_lab.py                          # Unit tests (determinism, parser, leakage, metrics)
    ├── requirements.txt                     # Offline reference dependencies
    ├── requirements-chronos.txt             # Chronos-3 Tiny dependencies
    ├── example-output/                      # Saved 12-fold reference run (seed 42)
    └── example-chronos-output/              # Saved 12-fold Chronos-3 Tiny CPU run + translations
```

---

## Quick Start & Tests

```bash
# Run the offline reference experiment (12 folds, seed 42)
python3 chronos-concert-lab/lab.py --output chronos-concert-lab/output/reference

# Run the unit test suite (4/4 passing)
python3 -m unittest discover -s chronos-concert-lab -v
```

See [chronos-concert-lab/README.md](./chronos-concert-lab/README.md) for instructions on running the live `amazon/chronos-3-tiny` checkpoint.
