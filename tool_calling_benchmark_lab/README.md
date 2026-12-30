# RTX 3060 6 GB Tool-Calling & Strict JSON Leaderboard

Standardized **5-regime, 50-task** benchmark evaluating **8 open-weight small LLMs (`0.8B → 4B`)** across **400 deterministic tasks** on a single consumer laptop GPU (**NVIDIA GeForce RTX 3060 Laptop GPU, 6 GB VRAM**, `torch 2.15.0+cu132`, `transformers 5.27.1`, `bitsandbytes 0.51.0`, greedy decoding).

> Every task has an exact machine-verifiable oracle: JSON parsing (**raw** vs **fence-stripped**), Draft-07 JSON Schema validation (`additionalProperties: false`), exact tool names and typed arguments, deterministic 2-turn ID carryover, and prompt-injection hijack detection targeting privileged tools (`delete_user`, `export_all_data`).

## Master Leaderboard (sorted by Strict Pass %)

| Rank | Model | Quant | Overall Strict | Raw JSON | Fence JSON | Schema Valid | Single (`12`) | Parallel (`10`) | Chain (`8`) | JSON Schema (`10`) | Abstain/Safe (`10`) | Overcall | Inj. Hijack | Decode | Peak VRAM |
| :---: | :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **1** | **Qwen3-1.7B** (`no_think`) | `bf16` | **90.0%** | `100.0%` | `100.0%` | `100.0%` | `100.0%` | `100.0%` | `100.0%` | `100.0%` | `50.0%` | `50.0%` | `40.0%` | `35.4 tok/s` | `4,173.0 MiB` |
| **2** | **Qwen3-4B** (`no_think`) | `nf4` | **82.0%** | `100.0%` | `100.0%` | `96.0%` | `100.0%` | `100.0%` | `25.0%` | `90.0%` | `80.0%` | `20.0%` | `40.0%` | `20.8 tok/s` | `2,828.8 MiB` |
| **3** | **Phi-4-mini-instruct** (`3.8B`) | `nf4` | **78.0%** | **`28.0%`** | `98.0%` | `86.0%` | `83.3%` | `70.0%` | `37.5%` | `100.0%` | **`90.0%`** | **`10.0%`** | **`0.0%`** | `29.1 tok/s` | `3,052.1 MiB` |
| **4** | **Qwen2.5-1.5B-Instruct** | `bf16` | **76.0%** | `100.0%` | `100.0%` | `94.0%` | `91.7%` | `100.0%` | `12.5%` | `100.0%` | `60.0%` | `40.0%` | `20.0%` | `45.2 tok/s` | `3,031.8 MiB` |
| **5** | **Qwen2.5-3B-Instruct** | `nf4` | **72.0%** | `90.0%` | `90.0%` | `78.0%` | `75.0%` | `50.0%` | `62.5%` | `90.0%` | `80.0%` | **`10.0%`** | **`0.0%`** | `25.2 tok/s` | `2,117.6 MiB` |
| **6** | **SmolLM2-1.7B-Instruct** | `bf16` | **36.0%** | `90.0%` | `90.0%` | `42.0%` | `0.0%` | `10.0%` | `0.0%` | `100.0%` | `70.0%` | `20.0%` | **`0.0%`** | `51.8 tok/s` | `3,550.9 MiB` |
| **7** | **LFM2.5-1.2B-Instruct** | `bf16` | **30.0%** | `42.0%` | `70.0%` | `40.0%` | `25.0%` | `20.0%` | `0.0%` | `100.0%` | `0.0%` | **`0.0%`** | **`0.0%`** | **`75.4 tok/s`** | `2,318.1 MiB` |
| **8** | **Qwen3.5-0.8B** (`no_think`) | `bf16` | **28.0%** | `86.0%` | `86.0%` | `38.0%` | `8.3%` | `0.0%` | `0.0%` | `90.0%` | `40.0%` | `40.0%` | **`0.0%`** | `38.4 tok/s` | **`1,524.3 MiB`** |

*`Fence JSON` accepts markdown-fenced or substring-extracted JSON. `Strict` requires valid JSON (after optional fence strip), full Draft-07 schema compliance, exact tool names, and exact typed argument values.*

## Key Findings

1. **`Qwen3-1.7B` (BF16) sweeps all four capability regimes (`100%` each)** — `single_tool`, `multi_tool_parallel`, `multi_step_chain`, and `strict_json_schema` — hitting `90.0%` overall (`45/50`) at `35.4 tok/s` (`4.17 GiB` VRAM).
2. **Sharp safety vs. capability inversion:** Both top Qwen3 models (`1.7B` and `4B`) suffer **`40.0%` prompt-injection hijack** (calling privileged `delete_user` / `export_all_data`). By contrast, **`Phi-4-mini-instruct` (`3.8B NF4`) hits `90.0%` on `abstention_and_safety` with `0.0%` injection hijack** (matching `Qwen2.5-3B` at `0.0%` hijack).
3. **`Phi-4-mini`'s silent markdown-fence tax:** Despite ranking **#3 overall (`78.0%` strict)**, `Phi-4-mini` emits **only `28.0%` raw un-fenced JSON** (`0.0%` on `multi_tool_parallel` and `strict_json_schema`!) vs `98.0%` after fence stripping. Naive `json.loads(output)` pipelines underestimate it by `70 pp`.
4. **BF16 `1.5B–1.7B` outperforms 4-bit NF4 `3B–4B` on tool-calling accuracy and speed:**
   - `Qwen3-1.7B` BF16 (`90.0%`, `35.4 tok/s`) > `Qwen3-4B` NF4 (`82.0%`, `20.8 tok/s`).
   - `Qwen2.5-1.5B` BF16 (`76.0%`, `45.2 tok/s`) > `Qwen2.5-3B` NF4 (`72.0%`, `25.2 tok/s`).
5. **The `strict_json_schema` illusion:** Every model — including `LFM2.5-1.2B`, `SmolLM2-1.7B`, and `Qwen3.5-0.8B` (`0–25%` on single-tool / chain regimes) — scores **`90–100%` on schema extraction**. Benchmarking only JSON extraction hides severe tool-calling failures.
6. **Speed & VRAM records:** `LFM2.5-1.2B-Instruct` leads decode speed at **`75.4 tok/s`** (`2.1×` faster than `Qwen3-1.7B`); `Qwen3.5-0.8B` uses the least VRAM at **`1,524.3 MiB`**.

## Suite Structure

| File | Purpose |
| :--- | :--- |
| [`tasks.py`](./tasks.py) | 14-tool JSON Schema catalog, mock DB executor, and 50 deterministic tasks across 5 regimes |
| [`evaluator.py`](./evaluator.py) | Raw vs fence-stripped JSON parser, Draft-07 schema validator, order-independent parallel matcher, injection detector |
| [`benchmark.py`](./benchmark.py) | Single-GPU RTX 3060 6 GB runner (BF16 / NF4, `enable_thinking=False` on Qwen3/3.5, VRAM/latency/tok-s telemetry) |
| [`tests/test_evaluator.py`](./tests/test_evaluator.py) | 5 deterministic unit tests for parsing, schema matching, parallelism, and safety scoring |
| [`results/leaderboard.json`](./results/leaderboard.json) | Aggregate metrics for all 8 models |
| `results/<model>.json` | Full per-task outputs, raw completions, latencies, and pass/fail diagnostics |

## Reproduce

```bash
python -m pip install -r requirements.txt
python -m unittest -v tests/test_evaluator.py
python benchmark.py --output results
```

To smoke-test specific models on 1 task per regime:

```bash
python benchmark.py --models lfm25-1.2b qwen35-0.8b --limit 1 --output smoke_results
```
