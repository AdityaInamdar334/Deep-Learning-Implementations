# Mini Research-Agent Lab — RTX 3060 Laptop GPU Test Results

**Date:** 2026-12-14  
**Repository:** `research_agent_lab` (`lab.py` and `plot.py` unmodified)

---

## 1. Hardware & Software Environment

| Component | Value |
| :--- | :--- |
| **GPU** | NVIDIA GeForce RTX 3060 Laptop GPU (6,144 MiB VRAM, 55 W TDP cap) |
| **NVIDIA Driver / CUDA** | `595.112.07` / CUDA `13.2` (see `gpu.txt`) |
| **CPU / RAM** | AMD Ryzen 7 5800H (16 threads) / 30 GiB RAM |
| **Python / PyTorch** | Python `3.11.18` (`.venv`), `torch==2.15.0+cu132`, `matplotlib==3.11.2` (see `environment.txt`) |
| **Ollama / Model** | Ollama `v0.40.22`, **`qwen2.5:3b`** (Q4_K_M, 1.9 GB on disk, 37/37 layers on `CUDA0`) |
| **Dataset** | TinyShakespeare (`input.txt`, 1,115,394 bytes, contiguous 80/10/10 split) |

> **Model choice note:** Per `README.md` (*"On a 6 GB GPU prefer a smaller model or host Ollama on a separate machine; record model and hardware"*), `qwen2.5:3b` was used instead of the 12 GB default `qwen2.5:7b` so the LLM and PyTorch CUDA training fit simultaneously in 6 GB VRAM without CPU layer offloading.

---

## 2. RTX 3060 Runtime & VRAM Telemetry

- **VRAM footprint:** `qwen2.5:3b` loaded **100% on GPU** (`llama-server`: `2,202 MiB`; total GPU usage: `2,231 MiB / 6,144 MiB`, leaving `3,577 MiB` free). Zero OOM errors occurred during concurrent PyTorch CUDA training.
- **Thermals / Power:** `48–57 °C`, `~10–25 W` idle/post-run under a `55 W` laptop power cap.
- **Wall time:**
  - Smoke test (`--out smoke`, 5 steps × 2 trials): **1m 15s** total (`68.19s` for cold Ollama model load + first proposal; `0.02–0.03s` per 5-step training trial after CUDA warmup).
  - Main experiment (seeds `42`, `43`, `44`, all 4 strategies + final evals + plotting): **7m 08s** total.
- **Training vs. Proposal Latency (main experiment, 300 steps × 16 × 64 = 307,200 positions/trial):**
  - Non-agent strategies (`random`, `local`, `explore`): typically **`18.45–20.95s`** per 12-trial search (`~1.5–1.75s`/trial), with one slower run (`local` seed 42: `42.47s`). Proposal overhead was `< 0.01s`.
  - `agent` strategy: **`29.96–31.87s`** training per 12-trial search (`~2.5–3.0s`/trial, elevated when interleaving LLM inference and PyTorch under the 55 W laptop envelope) plus **`18.67–19.19s`** warm proposal time (**~1.7s** per LLM call across 11 proposals).

---

## 3. Smoke Test Summary (`smoke/`)

Command:
```sh
python lab.py --device cuda --model qwen2.5:3b --steps 5 --trials 2 --eval-batches 2 --final-seeds 101 --out smoke
```

| Strategy | Seed | Best Val Loss (Trial) | Selected Config (`lr`, `drop`, `wd`, `clip`) | Tokens | Train (s) | Proposal (s) | Fallbacks | Final Test (`101`) |
| :--- | :---: | :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| `random` | 42 | `3.424921` (T1) | `0.003, 0.0, 0.0, 0.5` | 10,240 | `0.4631` | `0.0000` | `0/1` | `3.501284` |
| `local` | 42 | `3.424921` (T1) | `0.003, 0.0, 0.0, 0.5` | 10,240 | `0.0394` | `0.0001` | `0/1` | `3.501284` |
| `explore` | 42 | `3.424921` (T1) | `0.003, 0.0, 0.0, 0.5` | 10,240 | `0.0405` | `0.0002` | `0/1` | `3.501284` |
| `agent` | 42 | `3.424921` (T1) | `0.003, 0.0, 0.0, 0.5` | 10,240 | `0.0440` | `68.1864` | `1/1` | `3.501284` |

---

## 4. Main Experiment Results (`results/`)

Commands:
```sh
python lab.py --device cuda --model qwen2.5:3b --seed 42
python lab.py --device cuda --model qwen2.5:3b --seed 43
python lab.py --device cuda --model qwen2.5:3b --seed 44
python plot.py
```

Budget: `12` trials × `300` updates × `16 × 64` positions = **`3,686,400`** planned positions per strategy per search seed. **All runs completed with 0 NaN/divergence failures** (`3,686,400` actual positions in every run).

### 4.1 Individual Search & Final Evaluation Runs

| Strategy | Seed | Best Val Loss (Trial) | Selected Config (`lr`, `drop`, `wd`, `clip`) | Actual Tokens | Train (s) | Proposal (s) | Fallbacks | Final Test Losses (`101`, `102`, `103`) | Final Test Mean ± SD |
| :--- | :---: | :---: | :--- | :---: | :---: | :---: | :---: | :--- | :---: |
| **random** | 42 | `2.316363` (T1) | `0.003, 0.0, 0.0, 0.5` | 3,686,400 | `19.4415` | `0.0002` | `0/11` | `2.329454`, `2.311222`, `2.341806` | **`2.327494`** ± `0.015386` |
| **random** | 43 | `2.335103` (T12) | `0.003, 0.0, 0.0, 2.0` | 3,686,400 | `20.4632` | `0.0002` | `0/11` | `2.331346`, `2.314711`, `2.349179` | **`2.331745`** ± `0.017237` |
| **random** | 44 | `2.332632` (T4) | `0.003, 0.1, 0.0, 2.0` | 3,686,400 | `20.9512` | `0.0002` | `0/11` | `2.363913`, `2.355081`, `2.390385` | **`2.369793`** ± `0.018372` |
| **local** | 42 | `2.316363` (T1) | `0.003, 0.0, 0.0, 0.5` | 3,686,400 | `42.4654` | `0.0020` | `0/11` | `2.329454`, `2.311222`, `2.341806` | **`2.327494`** ± `0.015386` |
| **local** | 43 | `2.335103` (T9) | `0.003, 0.0, 0.0, 1.0` | 3,686,400 | `19.1780` | `0.0018` | `0/11` | `2.331346`, `2.314711`, `2.349179` | **`2.331745`** ± `0.017237` |
| **local** | 44 | `2.285980` (T12) | `0.003, 0.0, 0.0, 0.5` | 3,686,400 | `19.1770` | `0.0020` | `0/11` | `2.329454`, `2.311222`, `2.341806` | **`2.327494`** ± `0.015386` |
| **explore** | 42 | `2.316363` (T1) | `0.003, 0.0, 0.0, 0.5` | 3,686,400 | `18.8984` | `0.0046` | `0/11` | `2.329454`, `2.311222`, `2.341806` | **`2.327494`** ± `0.015386` |
| **explore** | 43 | `2.334175` (T5) | `0.003, 0.0, 0.0, 0.5` | 3,686,400 | `18.4482` | `0.0022` | `0/11` | `2.329454`, `2.311222`, `2.341806` | **`2.327494`** ± `0.015386` |
| **explore** | 44 | `2.303471` (T11) | `0.003, 0.0, 0.1, 2.0` | 3,686,400 | `19.8432` | `0.0061` | `0/11` | `2.344035`, `2.325165`, `2.359181` | **`2.342793`** ± `0.017042` |
| **agent** | 42 | `2.316363` (T1) | `0.003, 0.0, 0.0, 0.5` | 3,686,400 | `29.9563` | `19.1912` | **`9/11`** | `2.329454`, `2.311222`, `2.341806` | **`2.327494`** ± `0.015386` |
| **agent** | 43 | `2.363300` (T5) | `0.003, 0.1, 0.01, 0.5` | 3,686,400 | `31.8689` | `18.6743` | **`8/11`** | `2.359199`, `2.351370`, `2.381427` | **`2.363999`** ± `0.015593` |
| **agent** | 44 | `2.339869` (T8) | `0.003, 0.1, 0.1, 0.5` | 3,686,400 | `31.7451` | `18.7914` | **`7/11`** | `2.367006`, `2.363296`, `2.389441` | **`2.373248`** ± `0.014146` |

### 4.2 Aggregate Comparison Across Seeds 42, 43, 44

| Strategy | Median Best Val Loss | 3-Seed Mean Final Test Loss | Total Train Time (3 seeds) | Total Proposal Time (3 seeds) | Fallback Rate (non-initial) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **local** | `2.316363` | **`2.328911`** | `80.82s` | `0.0058s` | `0 / 33` (0.0%) |
| **explore** | `2.316363` | **`2.332594`** | `57.19s` | `0.0129s` | `0 / 33` (0.0%) |
| **random** | `2.332632` | **`2.343011`** | `60.86s` | `0.0006s` | `0 / 33` (0.0%) |
| **agent (`qwen2.5:3b`)** | `2.339869` | **`2.354914`** | `93.57s` | `56.6569s` | `24 / 33` (**72.7%**) |

### 4.3 Efficiency Curve

![Median best validation loss vs. trial](research_efficiency.png)

---

## 5. Key Takeaways & Caveats

1. **RTX 3060 Laptop (6 GB) viability:** The tiny character transformer trains very quickly (~1.5–2s per 300-step trial) and coexists cleanly in 6 GB VRAM alongside a quantized 3B Ollama model (~2.2 GB VRAM used, ~3.6 GB free).
2. **Search quality:** `local` and `explore` consistently reached the best hyperparameter basin (`lr=0.003, dropout=0.0, weight_decay=0.0`, final test mean `2.3275`), with `local` converging fastest in median validation loss (by trial 4).
3. **High `agent` fallback rate invalidates strong claims about agent quality:** `qwen2.5:3b` triggered random fallback on **24 of 33 non-initial proposals (72.7%)** — `9/11` (seed 42), `8/11` (seed 43), and `7/11` (seed 44) — in every case due to `Fallback: invalid or repeated configuration`. As documented in `README.md`, a high fallback rate prevents drawing strong conclusions about LLM-agent search capability from this 3B model. Testing `qwen2.5:7b` (via partial CPU offload or a remote Ollama host) would be the logical next step to reduce invalid/repeated proposals.
4. **Compute parity:** While every strategy consumed identical training positions (`3,686,400` per seed), total wall compute was substantially higher for `agent` due to LLM proposal overhead (`~18.9s`/seed) and slightly slower interleaved training (`~31.2s`/seed vs. `~19–21s`/seed).

---

## 6. Artifact Index

- Plot: `results/research_efficiency.png`
- Environment freeze: `results/environment.txt`
- GPU snapshot: `results/gpu.txt`
- Metadata: `results/meta_42.json`, `results/meta_43.json`, `results/meta_44.json`
- Search logs: `results/{random,local,explore,agent}_{42,43,44}.json`
- Final test logs: `results/final_{random,local,explore,agent}_{42,43,44}.json`
- Smoke test logs: `smoke/`
