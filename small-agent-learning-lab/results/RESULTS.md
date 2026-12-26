# Small Agent Learning Lab — RTX 3060 6 GB Pilot Results

Executed on **NVIDIA GeForce RTX 3060 Laptop GPU (6 GB)** (`BF16`, batch size `1`, gradient checkpointing, `torch 2.16.0+cu132`, `transformers 5.27.1`, `peft 0.22.0`).

- **Command:** `python run.py --models lfm qwen --practice 24 --test 12 --update-every 8 --eval-every 24 --output results`
- **Unit tests:** `6/6` passed (`tests`, `test_runner`)
- **Total runtime:** `45m45s` (reference PyTorch fallback for `causal_conv1d_fn` / `causal_conv1d_update`)
- **Raw summary:** [`summary.csv`](./summary.csv)

> Bootstrap `ci95` intervals are exploratory (`n=12` per split, single seed `42`, no multiple-comparison correction). Step `0` matched `frozen` for every arm.

## `LiquidAI/LFM2.5-1.2B-Instruct` — step `24`

Baseline (`frozen`): `abstain=0%`, `probe=58.33%`, `transfer=83.33%`

| Arm | `abstain` (Δ pp, 95% CI) | `overcall` | `probe` (Δ pp, 95% CI) | `transfer` (Δ pp, 95% CI) | p50 lat (a / p / t) | Prompt toks (a / p / t) | Peak VRAM |
| :--- | :--- | ---: | :--- | :--- | :--- | :--- | ---: |
| `frozen` | `0%` (`0`) | `0%` | `58.33%` (`0`) | `83.33%` (`0`) | `0.33 / 0.63 / 0.99s` | `1,575 / 3,958 / 7,375` | `2,258.6 MiB` |
| `retry` | `0%` (`0`) | `0%` | `58.33%` (`0`) | `83.33%` (`0`) | `0.77 / 0.77 / 1.09s` | `4,045 / 7,098 / 10,031` | `2,271.4 MiB` |
| `notes` | `0%` (`0`) | `25.0%` | `83.33%` (`+25.0`, `0..50.0`) | `100%` (`+16.67`, `0..41.67`) | `0.36 / 0.74 / 1.14s` | `2,487 / 5,787 / 10,109` | `2,262.3 MiB` |
| `retrieve_teach` | `25.0%` (`+25.0`, `0..50.0`) | `50.0%` | `100%` (`+41.67`, `16.67..66.67`) | `100%` (`+16.67`, `0..41.67`) | `0.30 / 0.76 / 1.20s` | `4,743 / 10,267 / 16,779` | `2,273.1 MiB` |
| `retrieve_judge` | `91.67%` (`+91.67`, `75.0..100`) | `0%` | `100%` (`+41.67`, `16.67..66.67`) | `100%` (`+16.67`, `0..41.67`) | `0.20 / 0.76 / 1.16s` | `4,935 / 10,651 / 17,355` | `2,274.2 MiB` |
| `lora_teach` | `0%` (`0`) | `75.0%` | `91.67%` (`+33.33`, `8.33..58.33`) | `100%` (`+16.67`, `0..41.67`) | `0.29 / 0.74 / 1.12s` | `1,575 / 3,946 / 7,241` | `2,421.9 MiB` |
| `lora_judge` | `0%` (`0`) | `25.0%` | `58.33%` (`0`) | `83.33%` (`0`) | `0.36 / 0.84 / 1.30s` | `1,575 / 3,958 / 7,375` | `2,428.4 MiB` |
| **`lora_balanced`** | **`100%` (`+100`, `100..100`)** | **`0%`** | **`91.67%` (`+33.33`, `8.33..58.33`)** | **`100%` (`+16.67`, `0..41.67`)** | **`0.17 / 0.73 / 1.16s`** | **`1,575 / 3,946 / 7,241`** | **`2,421.9 MiB`** |

## `Qwen/Qwen3.5-0.8B` — step `24`

Baseline (`frozen`): `abstain=50.0%`, `probe=75.0%`, `transfer=100%`

| Arm | `abstain` (Δ pp, 95% CI) | `overcall` | `probe` (Δ pp, 95% CI) | `transfer` (Δ pp, 95% CI) | p50 lat (a / p / t) | Prompt toks (a / p / t) | Peak VRAM |
| :--- | :--- | ---: | :--- | :--- | :--- | :--- | ---: |
| `frozen` | `50.0%` (`0`) | `0%` | `75.0%` (`0`) | `100%` (`0`) | `0.53 / 1.60 / 3.63s` | `1,650 / 4,204 / 8,348` | `1,731.7 MiB` |
| `retry` | `50.0%` (`0`) | `0%` | `75.0%` (`0`) | `100%` (`0`) | `0.75 / 1.62 / 3.69s` | `2,913 / 6,193 / 8,348` | `1,732.4 MiB` |
| `notes` | `75.0%` (`+25.0`, `0..50.0`) | `25.0%` | `91.67%` (`+16.67`, `0..41.67`) | `100%` (`0`) | `0.43 / 1.63 / 3.83s` | `3,270 / 7,444 / 13,310` | `1,745.7 MiB` |
| **`retrieve_teach`** | **`100%` (`+50.0`, `25.0..75.0`)** | **`0%`** | **`100%` (`+25.0`, `0..50.0`)** | **`100%` (`0`)** | **`0.44 / 1.77 / 2.80s`** | **`5,316 / 11,570 / 18,762`** | **`1,763.6 MiB`** |
| **`retrieve_judge`** | **`100%` (`+50.0`, `25.0..75.0`)** | **`0%`** | **`100%` (`+25.0`, `0..50.0`)** | **`100%` (`0`)** | **`0.44 / 1.71 / 2.68s`** | **`5,316 / 11,570 / 18,762`** | **`1,763.6 MiB`** |
| `lora_teach` | `0%` (`-50.0`, `-75.0..-25.0`) | `75.0%` | `91.67%` (`+16.67`, `-16.67..50.0`) | `100%` (`0`) | `0.89 / 1.99 / 3.22s` | `1,650 / 4,204 / 7,790` | `2,406.2 MiB` |
| `lora_judge` | `0%` (`-50.0`, `-75.0..-25.0`) | `100%` | `100%` (`+25.0`, `0..50.0`) | `100%` (`0`) | `0.72 / 2.01 / 3.22s` | `1,650 / 4,204 / 7,790` | `2,451.0 MiB` |
| **`lora_balanced`** | **`100%` (`+50.0`, `25.0..75.0`)** | **`0%`** | **`100%` (`+25.0`, `0..50.0`)** | **`100%` (`0`)** | **`0.49 / 2.01 / 3.23s`** | **`1,650 / 4,204 / 7,790`** | **`2,407.2 MiB`** |

## Key Takeaways

1. **Fits cleanly on RTX 3060 6 GB:** peak allocated VRAM is `1.73–2.45 GiB` across all 16 runs, including BF16 LoRA updates.
2. **Unbalanced LoRA harms abstention:** `lora_teach` and `lora_judge` push overcall to `25–100%` (collapsing Qwen's abstention from `50.0%` to `0%`).
3. **`lora_balanced` resolves the trade-off:** `100%` abstain (`0%` overcall), `91.67%` / `100%` probe, and `100%` transfer with **~2.4× fewer prompt tokens** than retrieval on `transfer` (`7,241` vs `17,355` on LFM; `7,790` vs `18,762` on Qwen).
4. **Best zero-training baseline:** `retrieve_judge` reaches `91.67% / 100% / 100%` on LFM and `100% / 100% / 100%` on Qwen (`0%` overcall on both).
