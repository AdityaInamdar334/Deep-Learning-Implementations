# LLM Persistent Resource Lab

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=flat-square&logo=python&logoColor=white)](./persistent_weights.py)
[![Tests](https://img.shields.io/badge/Tests-4%2F4%20passing-2ea44f?style=flat-square)](./test_lab.py)
[![Measured](https://img.shields.io/badge/Measured-Apple%20M5%20Pro%2064%20GB-111827?style=flat-square)](./results/results.txt)
[![Paper](https://img.shields.io/badge/Inspired%20By-SwiftReboot-FF9900?style=flat-square)](https://arxiv.org/abs/2612.16000)

Companion to *Why Restarting an LLM Server Shouldn't Mean Starting From Scratch*. Inspired by [SwiftReboot](https://arxiv.org/abs/2612.16000), not a reproduction of its GPU runtime.

Full plain-text report: [`results/results.txt`](./results/results.txt)

---

## Verified Sequential Results — Apple M5 Pro (64 GB)

### Experiment A: Persistent Shared-Memory Weights (40 MB, 10M `float32`, 5 paired trials)

| Metric | Cold Median | Warm (Shared Memory) Median | Speedup |
| :--- | ---: | ---: | ---: |
| **Worker initialization** | 31.217 ms | 0.049 ms | **631.17×** |
| **End-to-end readiness (`total`)** | 90.732 ms | 59.501 ms | **1.52×** |

- **Persistent owner setup:** `102.253 ms` (one-time)
- **Cumulative 5-restart cost:** Cold `455.62 ms` vs. Persistent (including owner setup) `400.30 ms` (**12.1% faster** across 5 restarts)
- **Checksum integrity:** `22.217323303222656` matched on all 5 cold/warm pairs

> **Interpretation note:** The cold baseline generates random weights rather than reading a checkpoint, and warm attachment does not touch every page of the 40 MB array. The `631.17×` initialization-only ratio must not be interpreted as an LLM serving speedup; end-to-end worker readiness (`1.52×`) is the meaningful local comparison here.

### Experiment B: Dependency-Aware Resource Reconstruction (Synthetic Costs)

| Restart Case | Reused Resources | Rebuilt Resources | Cost (s) | Saved vs. Cold |
| :--- | :--- | :--- | ---: | ---: |
| **Cold start** | — | `weights`, `kv_cache`, `kernels`, `graphs` | **10.0** | 0% |
| **Identical restart** | `weights`, `kv_cache`, `kernels`, `graphs` | — | **0.0** | **100%** |
| **Backend change** | `weights`, `kv_cache` | `kernels`, `graphs` | **5.0** | **50%** |
| **Cache change** | `weights`, `kernels` | `kv_cache`, `graphs` | **4.0** | **60%** |
| **Model change** | `kernels` | `weights`, `kv_cache`, `graphs` | **8.0** | **20%** |

---

## Figures

![Initialization](results/initialization.png)

![Readiness](results/total.png)

![Resource reconstruction](results/resource_reuse.png)

---

## Run locally (macOS, Linux, Windows)

Python 3.10+; no GPU required. Allow at least 40 MB of shared memory plus normal Python process memory.

```bash
python3 -m venv .venv
source .venv/bin/activate # Windows: .venv\Scripts\activate
python3 -m pip install -r requirements.txt
python3 persistent_weights.py
python3 resource_manager.py
python3 plot_results.py
```

### Run unit tests

```bash
python3 -m unittest discover -s . -v
```

---

## Experiment Details

### Experiment A: Persistent weights
Five paired cold/warm trials use spawned processes. Cold workers generate 10 million deterministic `float32` values; warm workers attach to a 40 MB shared memory array owned by the parent. Each pair checks a sample checksum. The timer inside the worker includes array generation or attachment and checksum; the total timer includes process launch and imports until readiness, but excludes final worker teardown. Owner setup is separately recorded and included in cumulative warm cost. The checksum is not a full integrity check. Workers are restarted normally, not forcibly crashed.

### Experiment B: Resource dependencies
Resources are ordered by dependencies (`weights` = 4s, `kv_cache` = 1s, `kernels` = 2s, `graphs` = 3s). Configuration attributes and dependency generations determine reuse. The five cases assert assigned reconstruction costs of 10, 0, 5, 4, and 8 seconds. These costs are synthetic delays, not GPU measurements. Real kernel and cache compatibility is more complex.

## Limitations

CPU shared memory only. No CUDA interception, GPU memory persistence, actual model inference, KV cache preservation, distributed recovery, resource repair, or crash-safe ownership transfer. The resource manager models dependencies rather than constructing real GPU resources. The original paper's reported speedups are separate from these results.
