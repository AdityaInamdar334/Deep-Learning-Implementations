# SmolVLM2-2.2B-Instruct (Native BF16) Benchmark Lab — RTX 3060 6 GB

Reproducible hardware benchmark and qualitative audit of **[`HuggingFaceTB/SmolVLM2-2.2B-Instruct`](https://huggingface.co/HuggingFaceTB/SmolVLM2-2.2B-Instruct)** (`2.2B` parameters, Apache-2.0, `SigLIP-SO400M` + `SmolLM2-1.7B` Llama architecture, native BF16 — zero quantization) on an **NVIDIA RTX 3060 Laptop GPU (6 GB VRAM)**.

This lab tests a completely **non-Qwen** Western open-data VLM (`Docmatix` + `The Cauldron`) under the exact same prompt, `180 DPI` / `1600px` renderer, and 192-run benchmark suite as `Qwen3-VL-2B` and `InternVL3.5-2B`.

---

## Headline Results (`192 / 192` Runs)

Full comparison tables and qualitative error audit live in [`results/RESULTS.md`](./results/RESULTS.md) and [`results/summary.md`](./results/summary.md).

| Suite / Category | OK | Med Sec | P95 Sec | Pages/Min | Clean CER *(Med / Mean)* | Clean Recall | Tok/s | Peak Device VRAM |
| :--- | ---: | ---: | ---: | ---: | :--- | ---: | ---: | ---: |
| `parity` warm (`digital` / `scan`) | 60/60 | `2.15–2.18` | `2.34–2.40` | `27.5–28.0` | **`0.0000`** / `0.047–0.071` | `1.000` med | `29.0–29.2` | `4,956 MiB` |
| `parity` warm (`degraded`) | 30/30 | `2.337` | `2.424` | `25.7` | `0.2348` / `0.2402` | `0.8333` | `31.2` | `4,956 MiB` |
| `parity` cold (`digital` / `scan` / `degraded`) | 30/30 | `13.63–13.83` | `13.79–14.07` | `4.3–4.4` | `0.0000`–`0.2348` | `0.833–1.000` | `21.3–23.5` | `4,956 MiB` |
| `hard` / `two_column` | 18/18 | `4.546` | `4.765` | `13.2` | `0.3584` / `0.3630` | **`1.0000`** | `42.3` | `4,956 MiB` |
| `hard` / `dense_table` | 18/18 | **`5.825`** | `6.114` | `10.3` | **`0.0000`** / `0.0000` | **`1.0000`** | `44.0` | `4,956 MiB` |
| `hard` / `noisy_receipt` | 18/18 | **`4.470`** | `4.681` | `13.4` | `0.0017` / `0.0022` | `0.9286` | `45.4` | `4,956 MiB` |
| `hard` / `mixed_fineprint` | 18/18 | `5.031` | `5.745` | `11.9` | `0.2424` / `0.2397` | `0.6111` | `42.6` | `4,956 MiB` |

### Key Takeaways

1. **Fastest ~`2B` BF16 Generalist on Clean Tables & Receipts (`42–45 tok/s`):** Hits `0.0000` raw+clean CER on `dense_table` in `5.83 s` (1.5–1.8× faster than `Qwen3-VL-2B` and `InternVL3.5-2B`) and `0.0017` median CER on `noisy_receipt` in `4.47 s` (`9/18` exact), though tables are flattened into newline-separated cells rather than Markdown pipes.
2. **Severe LLM-Prior Hallucination on Technical Text & Layout Drift on Multi-Column:** Rewrote `Convergence → Concurrency` and hallucinated Python function arguments (`dtype='float16'`, `dct_type='bflat16'`) on `mixed_fineprint`, dropped `Invoice reference` on `100%` of degraded invoices, and fabricated a `## 3.` heading repeating column 1's last sentence on `two_column`.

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

- [`smolvlm2_worker.py`](./smolvlm2_worker.py) — Native Hugging Face `SmolVLMForConditionalGeneration` BF16 worker (`zig-cc` auto-detection, shared `180 DPI` / `1600px` renderer and 3-sentence OCR prompt).
- [`bench.py`](./bench.py) — Benchmark harness reusing the shared 30-invoice `parity` and 24-PDF `hard` manifests.
- [`summarize.py`](./summarize.py) — Summary table generator.
- [`results/RESULTS.md`](./results/RESULTS.md) — Full benchmark report, 3-way `~2B` BF16 generalist comparison, and qualitative error audit.
- [`results/summary.md`](./results/summary.md) — Auto-generated metrics summary across all 192 runs.
