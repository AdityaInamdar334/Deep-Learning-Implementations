# Local LLM Economics Laboratory

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![Analytical](https://img.shields.io/badge/Model-Unit%20Economics%20%26%20Cascades-013243.svg)](./cost_model.py)
[![Tests](https://img.shields.io/badge/Tests-unittest-238636.svg)](#verification)

A reproducible analytical cost-modeling laboratory accompanying [`article.md`](./article.md). Models **amortized hardware depreciation**, **idle + active electricity**, **monthly throughput capacity**, **API break-even volumes** (including prompt-cache pricing), and **local-to-frontier hybrid cascades**, alongside an optional OpenAI-compatible streaming throughput benchmark ([`throughput_benchmark.py`](./throughput_benchmark.py)).

> **Scope note:** All numbers in [`results.json`](./results.json) are analytical model outputs, not measured GPU hardware benchmarks or model quality claims. Scenarios exclude taxes and financing unless explicitly folded into the inputs.

---

## Key Analytical Results (`results.json`)

### 1. Base vs. Full-Burden Monthly Cost Structure

| Regime | Monthly fixed cost | Variable electricity (`/M out`) | Monthly capacity (`M out`) |
| --- | ---: | ---: | ---: |
| **Base** (amortized hardware + active power) | `$97.22` | `$0.0414` | `525.6 M` |
| **Full** (+ idle power, overhead & prefill) | `$202.01` | `$0.0534` | `486.7 M` |

### 2. Break-Even Monthly Output Volume vs. Equivalent API Rate

| Effective API rate (`/M out`) | Base break-even (`M/mo`) | Full break-even (`M/mo`) |
| ---: | ---: | ---: |
| `$0.25` | `466.0 M` | *Infeasible (`> capacity`)* |
| `$0.50` | `212.0 M` | `452.3 M` |
| `$2.00` | `49.6 M` | `103.8 M` |
| `$5.00` | `19.6 M` | `40.8 M` |
| `$10.00` | `9.8 M` | `20.3 M` |
| `$40.00` | `2.4 M` | `5.1 M` |
| `$60.00` | `1.6 M` | `3.4 M` |

### 3. Effective Local Unit Cost vs. Monthly Volume

| Monthly output volume | Base unit cost (`/M out`) | Full unit cost (`/M out`) |
| ---: | ---: | ---: |
| `1 M` | `$97.26` | `$202.06` |
| `10 M` | `$9.76` | `$20.25` |
| `50 M` | `$1.99` | `$4.09` |
| `120 M` | `$0.85` | `$1.74` |

### 4. Hybrid Local-to-Frontier Cascade
At `70%` local acceptance (`98%` local precision, `95%` frontier precision, `$0.001` local / `$0.01` frontier task cost):
- **Cost per task:** `$0.0045`
- **Composite success rate:** `97.1%`
- **Cost per successful task:** **`$0.00463`**

![Unit cost vs monthly token volume](figures/cost_vs_volume.png)

![Break-even volume across API rates](figures/break_even.png)

![Throughput speed and energy sensitivity](figures/speed_energy.png)

![Quality-adjusted unit cost](figures/quality.png)

![Hybrid local-to-frontier cascade economics](figures/cascade.png)

---

## Quickstart

```bash
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python3 analyze.py
```

### Optional: Live Local Server Benchmark

Run against any OpenAI-compatible local inference server supporting streamed usage counts (measure whole-system wall power with a meter if available — do not confuse GPU board power with wall power):

```bash
python3 throughput_benchmark.py --model your-local-model --base-url http://localhost:8000/v1 --concurrency 1
python3 throughput_benchmark.py --model your-local-model --base-url http://localhost:8000/v1 --concurrency 8 --output batch8.json
```

## Verification

```bash
python3 -m unittest -v
```

[`test_cost_model.py`](./test_cost_model.py) runs 6 unit tests verifying variable electricity (`$0.041368/M`), break-even identity (`unit(breakeven(r)) == r`), infeasible crossing detection (`None`), capacity overflow enforcement (`ValueError`), cached API rate arithmetic, and hybrid cascade success/cost equations.

## Files

| Path | Description |
| --- | --- |
| [`cost_model.py`](./cost_model.py) | `System`, `api_rate`, and `cascade` unit-economics equations |
| [`analyze.py`](./analyze.py) | Generates [`results.json`](./results.json) and all 5 analytical figures |
| [`throughput_benchmark.py`](./throughput_benchmark.py) | Optional OpenAI-compatible streaming concurrency & TTFT harness |
| [`test_cost_model.py`](./test_cost_model.py) | Unit test suite (6 tests) |
| [`results.json`](./results.json), [`run.log`](./run.log), [`tests.log`](./tests.log) | Recorded analytical outputs and test logs |
| [`figures/`](./figures) | All 5 analytical figures (`cost_vs_volume.png`, `break_even.png`, `speed_energy.png`, `quality.png`, `cascade.png`) |
| [`article.md`](./article.md) | Companion technical essay |
