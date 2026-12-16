# dots.ocr (3B 4-Bit NF4) Benchmark Lab & 21-Lab RTX 3060 6 GB Leaderboard

Reproducible hardware benchmark, systems bug diagnosis, and prompt ablation of **[`dots-studio/dots.ocr`](https://huggingface.co/dots-studio/dots.ocr)** (`~2.7B–3B`: `1.2B` 42-layer custom ViT + `1.5B` `Qwen2.5` LLM, **MIT License**, 4-bit NF4 via `bitsandbytes`, native SDPA) on an **NVIDIA RTX 3060 Laptop GPU (6 GB VRAM)** — plus the complete **21-Lab / 26-Model / 4,772-Run Master Leaderboard**.

---

## Headline Findings (`264 / 264` Runs)

1. **Best Grounded 2D Bounding-Box Parser on RTX 3060 6 GB (`192/192` `ParseOK` & `100.0%` Recall Across All 7 Categories):** In its flagship single-pass JSON `layout` mode (`3,168–3,230 MiB` VRAM), `dots.ocr` hits **`0.0000` CER** on `parity` (`digital`/`scan`/`degraded`), `two_column` (`0.0000` raw+clean), `dense_table`, and `noisy_receipt` (`0.0000` raw+clean), plus **`100%` recall** (`0.0203` valid-LaTeX CER) on `mixed_fineprint`—with zero Stage-1 crop truncations.
2. **Critical `transformers 5.x` Vision-RoPE Blinding Bug Caught & Fixed:** Under `transformers 5.x` meta-tensor initialization, `dots.ocr`'s non-persistent `vision_tower.rotary_pos_emb.inv_freq` buffer is overwritten with random `N(0, 0.02)` noise (`max diff = 1.026`), scrambling 2D ViT RoPE so every page is classified as a blank `Picture` (`0%` recall). Restoring `inv_freq` in 4 lines (plus a clean `prepare_inputs_for_generation` prefill shim) lifts recall from `0%` → **`100.0%`**.
3. **Prompt Ablation (`layout` vs. `ocr`):** `prompt_ocr` runs `1.2–2.5×` faster on hard pages (`7.57–16.06 s`), but triggers header/title stripping (`0.0789` CER on `two_column`, `0.1273` on `dense_table`), whereas `prompt_layout_all_en` (`layout`) preserves every header and title at `0.0000` CER.

Full tables, bug analysis, 4-way grounded-parser comparison, and the **21-Lab / 26-Model / 4,772-Run Master Leaderboard** live in [`results/RESULTS.md`](./results/RESULTS.md) and [`results/summary.md`](./results/summary.md).

---

## Measured Summary (`dots-ocr-nf4-layout` & `dots-ocr-nf4-ocr`)

| Backend | Suite / Category | OK | ParseOK | Med Blks | Med Sec | Clean CER | Clean Recall | Tok/s | Peak VRAM |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `dots-ocr-nf4-layout` | `parity` warm (`digital`/`scan`/`degraded`) | 90/90 | 90/90 | `2–3` | `10.39–11.08` | **`0.0000`** | **`1.0000`** | `20.5–21.0` | `3,168 MiB` |
| `dots-ocr-nf4-layout` | `parity` cold (`digital`/`scan`/`degraded`) | 30/30 | 30/30 | `2–3` | `20.35–21.07` | **`0.0000`** | **`1.0000`** | `20.4–21.0` | `3,168 MiB` |
| `dots-ocr-nf4-layout` | `hard` / `two_column` | 18/18 | 18/18 | `5.0` | `13.721` | **`0.0000`** | **`1.0000`** | `24.7` | `3,230 MiB` |
| `dots-ocr-nf4-layout` | `hard` / `dense_table` | 18/18 | 18/18 | `3.0` | `19.190` | **`0.0000`** | **`1.0000`** | `27.8` | `3,230 MiB` |
| `dots-ocr-nf4-layout` | `hard` / `noisy_receipt` | 18/18 | 18/18 | `13.0` | `19.062` | **`0.0000`** | **`1.0000`** | `31.5` | `3,230 MiB` |
| `dots-ocr-nf4-layout` | `hard` / `mixed_fineprint` | 18/18 | 18/18 | `6.0` | `15.962` | `0.0203` | **`1.0000`** | `26.2` | `3,230 MiB` |
| `dots-ocr-nf4-ocr` | `hard` (`2-col` / `table` / `receipt` / `fineprint`) | 72/72 | 72/72 | `1.0` | `7.57–16.06` | `0.000–0.127` | `85.7–100%` | `16.6–25.9` | `3,226 MiB` |

---

## Reproducing the Benchmark

```bash
python3.11 -m venv .venv
.venv/bin/pip install -r requirements.txt
# If the host has no system gcc/cc (for Triton + bitsandbytes):
printf '#!/bin/sh\nexec "%s/bin/python" -m ziglang cc "$@"\n' "$(pwd)/.venv" > .venv/bin/zig-cc
chmod +x .venv/bin/zig-cc

# Full 264-run benchmark (192 flagship layout + 72 hard ocr ablation)
.venv/bin/python bench.py --suite parity --mode warm --prompt-mode layout --repeats 3 --out-root results
.venv/bin/python bench.py --suite parity --mode cold --prompt-mode layout --repeats 1 --out-root results
.venv/bin/python bench.py --suite hard --mode warm --prompt-mode layout --repeats 3 --out-root results
.venv/bin/python bench.py --suite hard --mode warm --prompt-mode ocr --repeats 3 --out-root results
.venv/bin/python summarize.py --root results > results/summary.md
```

---

## Files in This Lab

- [`dots_ocr_worker.py`](./dots_ocr_worker.py) — 4-bit NF4 SDPA worker with `zig-cc` auto-detection, `VisionRotaryEmbedding.inv_freq` restoration fix, `transformers 5.x` prefill shim, and strict JSON layout parser.
- [`bench.py`](./bench.py) — Benchmark harness supporting `--prompt-mode layout` and `--prompt-mode ocr` across the shared `parity` and `hard` suites.
- [`summarize.py`](./summarize.py) — Markdown summary generator tracking `ParseOK`, block count, latency, CER, recall, and memory peaks.
- [`results/RESULTS.md`](./results/RESULTS.md) — Full benchmark report, bug diagnosis, prompt ablation, grounded-parser showdown, and complete **21-Lab / 26-Model / 4,772-Run Master Leaderboard**.
- [`results/summary.md`](./results/summary.md) — Auto-generated metrics summary table across all 264 runs.
