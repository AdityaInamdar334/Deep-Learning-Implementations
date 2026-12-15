# Qwen3-VL-4B-Instruct (4-Bit NF4) Benchmark Lab & 18-Lab RTX 3060 6 GB Leaderboard

Reproducible **Scale-vs-Precision ablation** benchmarking **[`Qwen/Qwen3-VL-4B-Instruct`](https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct)** (`4.44B` parameters, Apache-2.0, quantized to 4-bit NF4 double-quantization via `bitsandbytes`) directly against unquantized BF16 [`Qwen3-VL-2B-Instruct`](../qwen3_vl_ocr_lab) on an **NVIDIA RTX 3060 Laptop GPU (6 GB VRAM)** — plus the complete **18-Lab / 23-Model / 4,124-Run Master Leaderboard**.

---

## Headline Finding: 4-Bit `4B` Beats Native BF16 `2B` on *Both* VRAM and Accuracy

| Metric | [`Qwen3-VL-2B-Instruct`](../qwen3_vl_ocr_lab) *(Native BF16)* | **`Qwen3-VL-4B-Instruct`** *(4-Bit NF4)* | Controlled Delta |
| :--- | :--- | :--- | :--- |
| **Peak Device VRAM** | `4,700 MiB` (`4.59 GiB`) | **`3,672 MiB` (`3.59 GiB`)** | **`-1,028 MiB` (`-1.00 GiB` less VRAM!)** |
| **Exact `0.0000` CER Runs** | `174 / 192` (`lr → Ir` on `mixed_fineprint`) | **`192 / 192` (`0` errors total!)** | **Joins `192/192` Perfect-Zero Club** |
| **Raw Markdown Cleanliness** | Wrapped in ```` ```markdown ```` fences | **`0.0000` raw CER** (`two_column` & `noisy_receipt`) | **Cleanest raw output of all 23 models** |
| **Warm Latency (`parity` / `hard`)** | **`3.10–3.11 s`** / **`5.36–9.06 s`** | `4.86–4.95 s` / `8.68–15.79 s` | `1.57–1.74×` warm latency cost |

Full ablation tables, qualitative audit, and the **18-Lab / 23-Model / 4,124-Run Master Leaderboard** live in [`results/RESULTS.md`](./results/RESULTS.md) and [`results/summary.md`](./results/summary.md).

---

## Measured Summary (`192 / 192` Exact Runs)

| Suite / Category | OK | Med Sec | P95 Sec | Pages/Min | Clean CER | Clean Recall | Raw CER | Tok/s | Peak Device VRAM |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `parity` warm (`digital` / `scan` / `degraded`) | 90/90 | `4.86–4.95` | `4.99–5.06` | `12.1–12.3` | **`0.0000`** | **`1.0000`** | `0.1652` | `15.3–15.5` | `3,672 MiB` |
| `parity` cold (`digital` / `scan` / `degraded`) | 30/30 | `18.60–18.75` | `18.78–19.48` | `3.2` | **`0.0000`** | **`1.0000`** | `0.1652` | `13.3–13.4` | `3,672 MiB` |
| `hard` / `two_column` | 18/18 | `8.680` | `8.911` | `6.9` | **`0.0000`** | **`1.0000`** | **`0.0000`** | `18.6` | `3,672 MiB` |
| `hard` / `dense_table` | 18/18 | `15.786` | `15.979` | `3.8` | **`0.0000`** | **`1.0000`** | `0.1608` | `20.2` | `3,672 MiB` |
| `hard` / `noisy_receipt` | 18/18 | `8.980` | `9.127` | `6.7` | **`0.0000`** | **`1.0000`** | **`0.0000`** | `20.3` | `3,672 MiB` |
| `hard` / `mixed_fineprint` | 18/18 | `10.770` | `11.022` | `5.6` | **`0.0000`** | **`1.0000`** | `0.0101` | `19.5` | `3,672 MiB` |

---

## Reproducing the Benchmark

```bash
python3.11 -m venv .venv
.venv/bin/pip install -r requirements.txt
# If the host has no system gcc/cc (for Triton + bitsandbytes):
printf '#!/bin/sh\nexec "%s/bin/python" -m ziglang cc "$@"\n' "$(pwd)/.venv" > .venv/bin/zig-cc
chmod +x .venv/bin/zig-cc

# Quick 4-doc hard smoke test
.venv/bin/python bench.py --suite hard --mode warm --limit 4 --repeats 1 --out-root smoke_results
.venv/bin/python summarize.py --root smoke_results

# Full 192-run benchmark (reuses ../ocr_benchmark_lab/manifest.json and ../lighton_ocr_lab/hard_manifest.json)
.venv/bin/python bench.py --suite parity --mode warm --repeats 3 --out-root results
.venv/bin/python bench.py --suite parity --mode cold --repeats 1 --out-root results
.venv/bin/python bench.py --suite hard --mode warm --repeats 3 --out-root results
.venv/bin/python summarize.py --root results > results/summary.md
```

---

## Files in This Lab

- [`qwen3_vl_4b_worker.py`](./qwen3_vl_4b_worker.py) — Single-stage `Qwen/Qwen3-VL-4B-Instruct` 4-bit NF4 worker (`zig-cc` auto-detection, exact same prompt & `180 DPI` / `1600px` renderer as `qwen3_vl_ocr_lab`).
- [`bench.py`](./bench.py) — Benchmark harness reusing the shared 30-invoice `parity` and 24-PDF `hard` manifests with process RSS + device VRAM sampling.
- [`summarize.py`](./summarize.py) — Markdown summary generator across all suites and modes.
- [`results/RESULTS.md`](./results/RESULTS.md) — Scale-vs-Precision ablation, qualitative audit, and the complete **18-Lab / 23-Model / 4,124-Run RTX 3060 6 GB Master Leaderboard**.
- [`results/summary.md`](./results/summary.md) — Auto-generated summary table across all 192 runs.
