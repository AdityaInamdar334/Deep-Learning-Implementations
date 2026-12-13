# GPU Bandwidth Contention Lab

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=flat-square&logo=python&logoColor=white)](./benchmark.py)
[![PyTorch](https://img.shields.io/badge/PyTorch-CUDA%20%7C%20MPS%20%7C%20CPU-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)](./benchmark.py)
[![Tests](https://img.shields.io/badge/Tests-4%2F4%20passing-2ea44f?style=flat-square)](./test_lab.py)
[![Article](https://img.shields.io/badge/Article-Edro%20Companion-111827?style=flat-square)](./article.md)

Educational companion to the Edro article ([`article.md`](./article.md) / [`article.html`](./article.html)). Models memory-bandwidth contention between foreground inference and background work, comparing hindsight-static partitioning against causal adaptive allocation across update periods (`1`–`100` steps) and safety margins (`10`–`30`).

---

## Verified Results

### 1. Adaptive vs. Static Bandwidth Controller (`results/controller.json`, seed `42`, `1,000` steps, capacity `100`)

| Policy | Period | Safety Margin | Mean Background Work | Contention Rate | p99 Overload | Unused Capacity |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Static (hindsight peak)** | — | — | 17.29 | **0.0%** | 0.00 | 37.15 |
| **Adaptive** | 1 | 10 | **44.25** | 6.1% | 5.15 | 10.19 |
| **Adaptive** | 1 | 20 | **34.44** | **0.1%** | **0.00** | 20.00 |
| **Adaptive** | 1 | 30 | 24.74 | **0.0%** | **0.00** | 29.70 |
| **Adaptive** | 5 | 20 | 34.89 | 0.9% | 0.00 | 19.55 |
| **Adaptive** | 10 | 20 | 34.74 | 2.9% | 6.62 | 19.70 |
| **Adaptive** | 25 | 20 | 33.87 | 10.7% | 21.12 | 20.57 |
| **Adaptive** | 50 | 20 | 32.03 | 23.1% | 37.77 | 22.41 |
| **Adaptive** | 100 | 20 | 33.46 | 33.4% | 34.11 | 20.98 |

- **Key Takeaway:** Causal adaptive allocation at `period=1, margin=20` nearly **doubles** mean background work over hindsight-static partitioning (`34.44` vs `17.29`, `+99.2%`) with `0.1%` contention and `0.00` p99 overload (`margin=30` achieves `24.74` with `0.0%` contention). Slowing the control loop to `period=100` drives contention up to `33.4%` (`44.6%` at `margin=10`).

### 2. Device Memory-Transfer Benchmark (`results/device_32.json`, 32 MiB × 10 repeats × 50 trials)

- **Included baseline (`CPU`, PyTorch `2.10.0+cpu`, 2 threads):** Median isolated `13.87 ms` vs. median interleaved `32.98 ms` (`2.38×` combined completion time).

---

## Figures

![Architecture overview](results/architecture.png)

![Roofline bandwidth model](results/roofline.png)

![Dynamic vs static allocation trace](results/allocation.png)

![Background work vs contention](results/work.png)

![Control frequency sensitivity](results/frequency.png)

---

## Run locally

Python 3.10+, PyTorch, NumPy, and Matplotlib.

```sh
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python3 -m unittest discover -s . -v
python3 benchmark.py --size 32 --trials 50
python3 controller.py
python3 plot_results.py
```

## Notes & Limitations

The device benchmark uses serial submission and measures combined completion, not isolated concurrent interference. It selects CUDA, MPS, or CPU automatically. Four buffers require four times the selected size. The included run used CPU-only PyTorch 2.10.0 on Linux, two threads. The simulation uses seed 42, 1,000 steps, normalized capacity 100, and a static baseline with hindsight knowledge of peak demand. Adaptive allocation uses only past observations. Overload is not measured latency or SLO failure. No CUDA-level Edro implementation is included. Results are single-trace exploratory findings, not a guarantee on unseen workloads.
