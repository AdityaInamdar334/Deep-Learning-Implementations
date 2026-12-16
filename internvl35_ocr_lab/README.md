# InternVL3.5-2B-HF (Native BF16) Benchmark Lab — RTX 3060 6 GB

Reproducible hardware benchmark and vision-encoder ablation of **[`OpenGVLab/InternVL3_5-2B-HF`](https://huggingface.co/OpenGVLab/InternVL3_5-2B-HF)** (`2B` parameters, Apache-2.0, native Hugging Face `InternVLForConditionalGeneration`: `InternViT-300M` dynamic `448×448` tiling + `Qwen3-1.7B` decoder, native BF16 — zero quantization) on an **NVIDIA RTX 3060 Laptop GPU (6 GB VRAM)**.

Comparing `InternVL3_5-2B-HF` directly against [`Qwen3-VL-2B-Instruct`](../qwen3_vl_ocr_lab) isolates **Dynamic `448×448` Tile Cropping (`InternViT-300M`) vs. Native-Resolution ViT (`Qwen3-VL`)** on a shared ~`2B` BF16 `Qwen3` backbone.

---

## Headline Results (`192 / 192` Runs, `174 / 192` Exact `0.0000` CER)

Full ablation tables and qualitative audit live in [`results/RESULTS.md`](./results/RESULTS.md) and [`results/summary.md`](./results/summary.md).

| Suite / Category | OK | Med Sec | P95 Sec | Pages/Min | Clean CER | Clean Recall | Raw CER | Tok/s | Peak Device VRAM |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `parity` warm (`digital` / `scan` / `degraded`) | 90/90 | `3.09–3.10` | `3.18–3.22` | `19.3–19.4` | **`0.0000`** | **`1.0000`** | `0.0783` | `21.9–22.2` | `5,306 MiB` |
| `parity` cold (`digital` / `scan` / `degraded`) | 30/30 | `14.50–14.66` | `14.60–15.15` | `4.1` | **`0.0000`** | **`1.0000`** | `0.0783` | `18.0–18.2` | `5,306 MiB` |
| `hard` / `two_column` | 18/18 | `5.649` | `5.973` | `10.6` | **`0.0000`** | **`1.0000`** | `0.0132` | `28.2` | `5,308 MiB` |
| `hard` / `dense_table` | 18/18 | `10.442` | `10.907` | `5.7` | **`0.0000`** | **`1.0000`** | `0.1837` | `31.5` | `5,308 MiB` |
| `hard` / `noisy_receipt` | 18/18 | `5.873` | `6.179` | `10.2` | **`0.0000`** | **`1.0000`** | `0.0300` | `31.7` | `5,308 MiB` |
| `hard` / `mixed_fineprint` | 18/18 | `7.462` | `7.760` | `8.0` | `0.0072` | `0.8889` | `0.0232` | `29.3` | `5,308 MiB` |

### Key Takeaways

1. **Strong Native-BF16 Generalist OCR (`174/192` Exact):** Zero character errors on `parity`, `two_column`, `dense_table`, and `noisy_receipt`; only misses sans-serif `lr → Ir` on `mixed_fineprint` (matching `Qwen3-VL-2B-Instruct`).
2. **Dynamic Tiling VRAM Cost (`+608 MiB` vs. Native-Res ViT):** `InternVL3_5-2B-HF` peaks at **`5,308 MiB` device VRAM** (`5,077.7 MiB` PyTorch), leaving `<500 MiB` free on a 6 GB RTX 3060 vs. `4,700 MiB` for `Qwen3-VL-2B-Instruct`, while running `5–15%` slower on hard pages.

---

## Reproducing the Benchmark

```bash
python3.11 -m venv .venv
.venv/bin/pip install -r requirements.txt
# If the host has no system gcc/cc (for Triton kernels under torch 2.15):
printf '#!/bin/sh\nexec "%s/bin/python" -m ziglang cc "$@"\n' "$(pwd)/.venv" > .venv/bin/zig-cc
chmod +x .venv/bin/zig-cc

# Full 192-run benchmark
.venv/bin/python bench.py --suite parity --mode warm --repeats 3 --out-root results
.venv/bin/python bench.py --suite parity --mode cold --repeats 1 --out-root results
.venv/bin/python bench.py --suite hard --mode warm --repeats 3 --out-root results
.venv/bin/python summarize.py --root results > results/summary.md
```

---

## Files in This Lab

- [`internvl35_worker.py`](./internvl35_worker.py) — Native Hugging Face `InternVLForConditionalGeneration` BF16 worker (`zig-cc` auto-detection, shared `180 DPI` / `1600px` renderer and 3-sentence OCR prompt).
- [`bench.py`](./bench.py) — Benchmark harness reusing the shared 30-invoice `parity` and 24-PDF `hard` manifests.
- [`summarize.py`](./summarize.py) — Summary table generator.
- [`results/RESULTS.md`](./results/RESULTS.md) — Full benchmark report, controlled `InternVL3.5-2B` vs. `Qwen3-VL-2B` ablation, and qualitative audit.
- [`results/summary.md`](./results/summary.md) — Auto-generated metrics summary across all 192 runs.
