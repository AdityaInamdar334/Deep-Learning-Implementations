# RTX 3060 6 GB Speech-to-Text (ASR) & Audio Understanding Leaderboard (20 Models, 1,920 Runs)

Reproducible hardware benchmark, 7 controlled scientific studies, systems bug teardowns, and 6-failure-mode evaluation of **20 open-weight ASR models spanning 8 architectures** (`27.1M` → `4.7B` parameters across **PyTorch FP16/BF16**, **4-bit NF4 + LoRA**, **CTranslate2 INT8_FLOAT16 + Silero VAD**, and **ONNX Runtime CUDA**) on an **NVIDIA GeForce RTX 3060 Laptop GPU (6 GB VRAM)**.

- **Suite:** 30 real-human-speech 16 kHz clips (`495.2 s` = `8.25 min`, 22+ distinct speakers from LibriSpeech `test-clean`/`test-other` & `distil-whisper/earnings22`) across 6 failure modes: `clean_read`, `noisy_5db`, `telephone_8k`, `overlap_speech`, `earnings_jargon`, and `long_form_ts` (`65–70 s` with sample-exact ground-truth segment timestamps).
- **Measured Runs:** **1,920 / 1,920 (`100% OK`)** — `30` clips × `3` warm repeats + `6` cold-start runs per model, with 80 ms NVML power/energy (`Joules per audio hour`), VRAM, WER, CER, entity recall, RTF, and word/segment timestamp drift (`ms`).

---

## Headline Findings

1. **Three-Lab Audio-LLM Podium Sweep (`#1` Alibaba, `#2` IBM, `#3` Mistral):** `Qwen3-ASR-1.7B` leads overall (**`3.98%` WER**, `8.13%` 5 dB noise), `Granite-Speech-3.3-2B` (4-bit NF4 + LoRA) takes #2 (**`4.31%` WER**, **sole #1 on `earnings_jargon` at `11.05%`**) in just **`2,468 MiB` VRAM**, and `Voxtral-Mini-3B` (4.7B NF4) takes #3 (**`5.12%` WER**, `8.1×` RT, `4,132 MiB`) — all beating every Whisper and Conformer model.
2. **Controlled `Faster-Whisper` VAD + `temperature=0.0` Fix:** Cut `long_form_ts` WER from `13.54%` → **`1.86%`**, boosted speed **`1.5×` overall (`38.6×` RT; `55.1×` long-form)**, cut energy `36%` (`8.28 kJ/hr`), fit in **`1,510 MiB` VRAM**, and set the **#1 median word-timestamp drift of all 20 models (`267 ms`)**.
3. **Asymmetric Whisper Geometry & FastConformer Grand Slam:** At `~780M` params, `Whisper-v3-Turbo` (32+4, `5.77%`, `25.1×` RT) and `Distil-Whisper-v3.5` (32+2, `6.10%`, `35.0×` RT) crush balanced `Whisper-Medium` (24+24, `16.26%`, `8.1×` RT, `79.5%` jargon hallucination loop). Meanwhile `Parakeet-CTC-0.6B` hits **`6.42%` WER at `145.3×` RT (`1.72 kJ/hr`, `1.29 s` load)** — beating iso-size `Wav2Vec2-Conformer-RoPE` (`18.62%`) by `12.2 pp` via multi-domain data scale.
4. **Hardware Extremes:** `Wav2Vec2-Large-960h` hits **`257.0×` RT** (`1.19 kJ/hr`, **`652 ms` P95 word drift**); `Moonshine-Tiny` (27.1M) runs in just **`600 MiB` VRAM** and **`27.6 W`** at **`46.8×` RT**.

Full tables, 7 scientific studies, systems bug catalog, and qualitative audits live in [`results/RESULTS.md`](./results/RESULTS.md) and [`results/summary.md`](./results/summary.md).

---

## 20-Model Master Leaderboard (Warm Pooled, `1,800` Runs)

| Rank | Model | Pooled WER | CER | Entity Recall | Speed (`×RT`) | TS Drift *(Med/P95)* | Peak VRAM | Energy (`J/hr`) | Cold Load |
| :---: | :--- | ---: | ---: | ---: | ---: | :--- | ---: | ---: | ---: |
| **1** | **`Qwen3-ASR-1.7B`** *(BF16 Audio-LLM)* | **`3.98%`** | **`2.45%`** | **`93.5%`** | `11.1×` | `740 / 1727 ms` *(seg)* | `5,306 MiB` | `30,382 J` | `26.74 s` |
| **2** | **`Granite-Speech-3.3-2B`** *(NF4+LoRA Audio-LLM)* | `4.31%` | `3.36%` | `90.4%` | `5.6×` | `721 / 1661 ms` *(seg)* | `2,468 MiB` | `38,669 J` | `10.63 s` |
| **3** | **`Voxtral-Mini-3B`** *(4.7B NF4 Audio-LLM)* | `5.12%` | `3.07%` | `90.7%` | `8.1×` | `706 / 1661 ms` *(seg)* | `4,132 MiB` | `40,796 J` | `14.72 s` |
| **4** | **`Canary-1B-v2`** *(FastConformer-AED ONNX)* | `5.28%` | `3.46%` | `92.8%` | `29.0×` | `740 / 1700 ms` *(seg)* | `5,774 MiB` | `9,645 J` | `2.45 s` |
| **5** | **`Qwen3-ASR-0.6B`** *(BF16 Audio-LLM)* | `5.53%` | `4.10%` | `90.6%` | `11.9×` | `756 / 1727 ms` *(seg)* | `2,916 MiB` | `17,714 J` | `13.59 s` |
| **6** | **`Whisper-Large-v3`** *(1.55B 32+32 FP16)* | `5.53%` | `3.61%` | `91.6%` | `5.9×` | `919 / 2232 ms` *(seg)* | `5,138 MiB` | `57,614 J` | `4.99 s` |
| **7** | **`Whisper-v3-Turbo`** *(809M 32+4 FP16)* | `5.77%` | `3.74%` | `90.0%` | `25.1×` | `658 / 1931 ms` *(seg)* | `2,450 MiB` | `13,401 J` | `4.28 s` |
| **8** | **`Distil-Whisper-v3.5`** *(756M 32+2 FP16)* | `6.10%` | `3.83%` | `89.2%` | `35.0×` | `532 / 1452 ms` *(seg)* | `2,258 MiB` | `9,586 J` | `4.51 s` |
| **9** | **`Parakeet-RNNT-0.6B`** *(RNN-T CUDA ONNX)* | `6.18%` | `4.91%` | `91.1%` | `77.6×` | `488 / 1396 ms` *(word)* | `3,858 MiB` | `3,683 J` | `1.63 s` |
| **10** | **`Faster-Whisper-Turbo (VAD)`** *(CT2 INT8+VAD)* | `6.42%` | `4.72%` | `88.3%` | `38.6×` | **`267`** `/ 723 ms` *(word)* | `1,510 MiB` | `8,276 J` | `3.24 s` |
| **11** | **`Parakeet-CTC-0.6B`** *(CTC CUDA ONNX)* | `6.42%` | `4.90%` | `88.9%` | `145.3×` | `545 / 1463 ms` *(word)* | `3,704 MiB` | `1,717 J` | **`1.29 s`** |
| **12** | **`Parakeet-TDT-0.6B-v2`** *(EN TDT ONNX)* | `7.64%` | `5.20%` | `89.5%` | `109.1×` | `370 / 1369 ms` *(word)* | `3,858 MiB` | `2,489 J` | `1.35 s` |
| **13** | **`Parakeet-TDT-0.6B-v3`** *(Multi TDT ONNX)* | `8.54%` | `10.35%` | `84.6%` | `108.4×` | `270 / 1263 ms` *(word)* | `3,982 MiB` | `2,682 J` | `1.58 s` |
| **14** | **`Faster-Whisper-Turbo (raw)`** *(CT2 INT8)* | `11.73%` | `5.23%` | `89.4%` | `25.8×` | `391 / 844 ms` *(word)* | `1,606 MiB` | `12,972 J` | `3.19 s` |
| **15** | **`Moonshine-Tiny`** *(27.1M FP16)* | `15.37%` | `11.26%` | `81.6%` | `46.8×` | `700 / 1528 ms` *(seg)* | **`600 MiB`** | `2,147 J` | `5.09 s` |
| **16** | **`Moonshine-Base`** *(61.5M FP16)* | `16.18%` | `9.90%` | `86.6%` | `38.8×` | `735 / 1570 ms` *(seg)* | `676 MiB` | `2,853 J` | `5.02 s` |
| **17** | **`Whisper-Medium`** *(769M 24+24 FP16)* | `16.26%` | `13.31%` | `86.9%` | `8.1×` | `818 / 2149 ms` *(seg)* | `2,920 MiB` | `42,175 J` | `5.51 s` |
| **18** | **`Wav2Vec2-Large-960h`** *(317M CTC FP16)* | `18.29%` | `10.16%` | `63.6%` | **`257.0×`** | `542` / **`652 ms`** *(word)* | `2,336 MiB` | **`1,187 J`** | `4.37 s` |
| **19** | **`Wav2Vec2-Conformer-RoPE`** *(618M CTC FP16)* | `18.62%` | `10.57%` | `65.8%` | `192.7×` | `543 / 676 ms` *(word)* | `2,862 MiB` | `1,650 J` | `5.43 s` |
| **20** | **`HuBERT-Large-960h`** *(316M CTC FP16)* | `20.16%` | `10.00%` | `64.2%` | `250.9×` | `534 / 727 ms` *(word)* | `2,336 MiB` | `1,210 J` | `5.35 s` |

![Overview](./results/leaderboard_overview.png)

---

## Reproducing the Benchmark

```bash
uv venv --python 3.12 --seed .venv
uv pip install --python .venv/bin/python -r requirements.txt
# Ensure GPU ONNX Runtime is not shadowed by CPU onnxruntime, provide cuBLAS 12 for CTranslate2,
# and add zig-cc if the host has no system gcc (for Triton RMSNorm in Granite-Speech):
uv pip uninstall --python .venv/bin/python onnxruntime
uv pip install --python .venv/bin/python --reinstall --no-deps onnxruntime-gpu
uv pip install --python .venv/bin/python nvidia-cublas-cu12 ziglang
printf '#!/bin/sh\nexec "%s/.venv/bin/python" -m ziglang cc "$@"\n' "$(pwd)" > .venv/bin/zig-cc
chmod +x .venv/bin/zig-cc

# 1. Build the deterministic 30-clip 6-category real-speech dataset
.venv/bin/python build_dataset.py

# 2. Fast 1-clip-per-category smoke check (all 20 models)
.venv/bin/python bench.py --smoke --out-root smoke_results

# 3. Full 1,920-run 20-model sweep (3 warm repeats + 6 cold starts per model)
.venv/bin/python bench.py --repeats 3 --cold-per-cat 1 --out-root results
.venv/bin/python summarize.py --root results
```

---

## Files in This Lab

- [`build_dataset.py`](./build_dataset.py) — Deterministic 30-clip, 6-category real-speech dataset generator (`LibriSpeech` + `Earnings22` + controlled 5 dB babble/reverb, 8 kHz telephony, 7 dB speaker overlap, and 65–70 s timestamped long-form).
- [`asr_worker.py`](./asr_worker.py) — Isolated GPU worker for all 20 models with 80 ms NVML power/VRAM sampling, `Qwen3-ASR` exact key+padding fix, `Granite-Speech` & `Voxtral-Mini-3B` 4-bit NF4 loaders, `Parakeet`/`Canary` HF-cache hardlink + silence-aware chunking, CTC native 20 ms word alignment (`Wav2Vec2`/`Conformer`/`HuBERT`), and PyAV-free `faster-whisper` raw & VAD runners.
- [`bench.py`](./bench.py) — Subprocess harness with automatic `.venv` CUDA/cuDNN `LD_LIBRARY_PATH` and `zig-cc` setup, warm/cold runners, and per-clip transcript saving.
- [`metrics.py`](./metrics.py) — Normalized WER, CER, key-term recall, length ratio, and `SequenceMatcher`-aligned word/segment timestamp drift (`ms`).
- [`summarize.py`](./summarize.py) — Generates [`results/summary.md`](./results/summary.md), [`results/leaderboard.csv`](./results/leaderboard.csv), [`results/by_category.csv`](./results/by_category.csv), and PNG charts.
- [`results/RESULTS.md`](./results/RESULTS.md) — Complete 20-model RTX 3060 6 GB Master ASR Leaderboard, 7 controlled studies, systems bug catalog, and practical model selection guide.
