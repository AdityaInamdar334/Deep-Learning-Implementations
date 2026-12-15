# ByteDance Dolphin-v2 (3.75B `Qwen2.5-VL` 4-Bit NF4) Benchmark Lab — RTX 3060 6 GB

Reproducible hardware benchmark and qualitative audit of **[`ByteDance/Dolphin-v2`](https://huggingface.co/ByteDance/Dolphin-v2)** (`3.75B` parameters, `Qwen2_5_VLForConditionalGeneration` quantized to 4-bit NF4 via `bitsandbytes`, two-stage heterogeneous anchor-then-parse pipeline) on an **NVIDIA RTX 3060 Laptop GPU (6 GB VRAM)**.

This lab runs **two controlled experiments** on the exact same 30-invoice `parity` suite and 24-document `hard` failure-mode suite used across our RTX 3060 OCR benchmark series:

1. **Generational Leap (`Dolphin v1` → `Dolphin-v2`):** Compares `Dolphin-v2` (`3.75B` `Qwen2.5-VL`, 4-bit NF4) directly against [`dolphin_ocr_lab`](../dolphin_ocr_lab) (`Dolphin v1`, `0.39B` Swin+mBART FP16).
2. **3-Way `Qwen2.5-VL-3B` 4-Bit Showdown:** Compares three distinct uses of the exact same `Qwen2.5-VL-3B` backbone at `3,202–3,256 MiB` VRAM:
   - Single-stage generalist [`Qwen2.5-VL-3B-Instruct`](../qwen25_vl_ocr_lab)
   - Single-stage OCR fine-tune [`Nanonets-OCR2-3B`](../nanonets_ocr_lab)
   - Two-stage anchor-then-parse fine-tune **`Dolphin-v2`** (this lab)

---

## Headline Results (`192 / 192` Runs)

Full tables, generational comparisons, and qualitative error audit live in [`results/RESULTS.md`](./results/RESULTS.md) and [`results/summary.md`](./results/summary.md).

| Suite / Category | OK | Med Blocks | Med S1 (s) | Med S2 (s) | Med Sec | Clean CER *(Med / Mean)* | Clean Recall | Peak Device VRAM |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- | ---: | ---: |
| `parity` warm (`digital` / `scan` / `degraded`) | 90/90 | `3.0` | `4.08–4.09` | `4.70–4.80` | `8.79–8.88` | **`0.0000`** / `0.026–0.052`* | `1.000` med (`93–97%` mean) | `3,206 MiB` |
| `parity` cold (`digital` / `scan` / `degraded`) | 30/30 | `3.0` | `4.83–4.85` | `4.63–4.67` | `21.53–21.57` | **`0.0000`** / `0.026–0.052`* | `1.000` med (`93–97%` mean) | `3,204 MiB` |
| `hard` / `two_column` | 18/18 | `5.0` | `5.801` | `5.570` | `11.415` | **`0.0000`** / `0.0000` | **`1.0000`** | `3,254 MiB` |
| `hard` / `dense_table` | 18/18 | `3.0` | `4.127` | `15.864` | `20.074` | **`0.0000`** / `0.0000` | **`1.0000`** | `3,254 MiB` |
| `hard` / `noisy_receipt` | 18/18 | `6.0` | `5.664` | `8.510` | `14.181` | `0.0233` / `0.0206`† | **`1.0000`** | `3,254 MiB` |
| `hard` / `mixed_fineprint` | 18/18 | `6.0` | `6.408` | `6.298` | `12.771` | **`0.0000`** / `0.0000` | **`1.0000`** | `3,254 MiB` |

\* *Stage-1 tight-crop truncation dropped 1–2 trailing rows on `5/30` sparse borderless parity invoices (`15/90` warm runs), while the remaining `25/30` scored `0.0000` CER.*  
† *Completely cured Dolphin v1's 50% receipt collapse (`0.5316` CER / `50%` recall → `0.0233` CER / `100%` recall); the `0.0233` residual is missing whitespace before `\$` inside HTML table cells (`5\$49.95`).*

---

## Key Engineering Insights

1. **Cures Dolphin v1's Receipt Collapse & Hits `0.0000` Raw+Clean CER on `two_column` & `mixed_fineprint`:** Upgrading from `0.39B` Swin+mBART to `3.75B` `Qwen2.5-VL` (4-bit NF4) lifted `noisy_receipt` recall from `50%` to `100%` and `mixed_fineprint` recall from `88.9%` to `100%` (`0.0000` raw+clean CER), all within `3,254 MiB` device VRAM (`2.5 GiB` headroom on a 6 GB GPU).
2. **Two-Stage Crop-Error Propagation Persists Even at `3.75B`:** Because Stage 2 only sees pixels inside Stage 1's bounding boxes, tight Stage-1 `tab` boxes on `5/30` sparse borderless parity invoices clipped bottom rows (`Support`, `Network`) before Stage 2 could read them. Single-stage `Qwen2.5-VL-3B-Instruct` on the exact same backbone scored `192/192` exact (`0` truncations) at `1.3–1.8×` higher speed.
3. **When to Use `Dolphin-v2`:** Reach for `Dolphin-v2` when you explicitly need **reading-order 2D bounding boxes and semantic block labels** (`para`, `tab`, `equ`, `code`, `fig`) for citation highlighting or grounded RAG; reach for single-stage `Qwen2.5-VL-3B-Instruct` when you only need fast, zero-truncation Markdown transcription.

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

- [`dolphin_v2_worker.py`](./dolphin_v2_worker.py) — Two-stage `ByteDance/Dolphin-v2` 4-bit NF4 worker (`zig-cc` auto-detection, `smart_resize` coordinate mapping, batched Stage-2 element decoding).
- [`bench.py`](./bench.py) — Benchmark harness reusing the shared 30-invoice `parity` and 24-PDF `hard` manifests with process RSS + device VRAM sampling.
- [`summarize.py`](./summarize.py) — Markdown summary generator reporting Stage-1/Stage-2 latencies, block counts, CER, field recall, and memory peaks.
- [`results/RESULTS.md`](./results/RESULTS.md) — Full benchmark report, generational & 3-way `Qwen2.5-VL-3B` comparison tables, and qualitative error audit.
- [`results/summary.md`](./results/summary.md) — Auto-generated metrics summary table across all 192 runs.
