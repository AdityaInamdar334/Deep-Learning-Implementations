# RTX 3060 6 GB Speech-to-Text (ASR) & Audio Understanding Leaderboard (30 Models, 2,880 Runs)

Reproducible hardware benchmark, 12 controlled scientific studies, systems bug teardowns, and 6-failure-mode evaluation of **30 open-weight ASR models spanning 11 architectures** (`27.1M` → `4.7B` parameters across **PyTorch FP16/BF16**, **4-bit NF4 + LoRA**, **CTranslate2 INT8_FLOAT16 + Silero VAD**, and **ONNX Runtime CUDA**) on an **NVIDIA GeForce RTX 3060 Laptop GPU (6 GB VRAM)**.

- **Suite:** 30 real-human-speech 16 kHz clips (`495.2 s` = `8.25 min`, 22+ distinct speakers from LibriSpeech `test-clean`/`test-other` & `distil-whisper/earnings22`) across 6 failure modes: `clean_read`, `noisy_5db`, `telephone_8k`, `overlap_speech`, `earnings_jargon`, and `long_form_ts` (`65–70 s` with sample-exact ground-truth segment timestamps).
- **Measured Runs:** **2,880 / 2,880 (`100% OK`)** — `30` clips × `3` warm repeats + `6` cold-start runs per model, with 80 ms NVML power/energy (`Joules per audio hour`), VRAM, WER, CER, entity recall, RTF, and word/segment timestamp drift (`ms`).

---

## Headline Findings

1. **Audio-LLMs Sweep the Entire Top 4 (`#1`–`#4`):** `#1 Qwen3-ASR-1.7B` (**`3.98%`**, `8.13%` 5 dB noise), `#2 Granite-Speech-3.3-2B` NF4+LoRA (**`4.31%`**, **sole #1 on `earnings_jargon` at `11.05%`**, `2,468 MiB`), `#3 Fun-ASR-Nano-2512` SenseVoice+Qwen3 (**`4.88%`**, **#2 on 5 dB noise at `9.76%`**, `12.1×` RT, **`2,270 MiB`**), and `#4 Voxtral-Mini-3B` NF4 (**`5.12%`**, `8.1×` RT).
2. **Offline vs. Streaming Frame-Synchronous Audio-LLM (`Voxtral-Mini-3B` vs. `Voxtral-Mini-4B-Realtime`):** `Voxtral-Mini-4B-Realtime` hits `5.77%` WER (`3.57%` overlap, `1.71%` long-form), but 12.5 Hz frame-synchronous decoding limits batch speed to **`1.1×` RT (`250.2 kJ/hr`)** — proving streaming LLMs should be reserved for live mic streaming, not offline batch.
3. **Speed, Energy & Timestamp Champions:** `Wav2Vec2-Base-960h` (95M CTC) hits **`716.3×` RT** (`5.0 s / audio hr`, **`316 J/hr`**); `Parakeet-CTC-0.6B` hits `6.42%` WER at **`145.3×` RT (`1.72 kJ/hr`, `1.29 s` load)**; `Faster-Whisper-Turbo (CT2+VAD)` sets **#1 median word-timestamp drift (`267 ms`)** at `38.6×` RT in **`1,510 MiB` VRAM**; `Wav2Vec2-Large-960h` sets **#1 P95 word drift (`652 ms`)**.
4. **Micro-Edge Winner (`Moonshine-Tiny 27.1M` vs. `Whisper-Tiny 39M`):** `Moonshine-Tiny` beats `Whisper-Tiny` on every metric (`15.37%` vs `16.83%` WER, `48.8%` vs `70.7%` 5 dB noise, **`600 MiB` VRAM**, **`27.6 W`**, `2.2×` lower energy).

Full 30-model tables, 12 controlled studies, systems bug catalog, and qualitative audits live in [`results/RESULTS.md`](./results/RESULTS.md) and [`results/summary.md`](./results/summary.md).

---

## 30-Model Master Leaderboard (Warm Pooled, `2,700` Runs)

| Rank | Model | Pooled WER | CER | Entity Recall | Speed (`×RT`) | TS Drift *(Med/P95)* | Peak VRAM | Energy (`J/hr`) | Cold Load |
| :---: | :--- | ---: | ---: | ---: | ---: | :--- | ---: | ---: | ---: |
| **1** | **`Qwen3-ASR-1.7B`** *(BF16 Audio-LLM)* | **`3.98%`** | **`2.45%`** | **`93.5%`** | `11.1×` | `740 / 1727 ms` *(seg)* | `5,306 MiB` | `30,382 J` | `26.74 s` |
| **2** | **`Granite-Speech-3.3-2B`** *(NF4+LoRA Audio-LLM)* | `4.31%` | `3.36%` | `90.4%` | `5.6×` | `721 / 1661 ms` *(seg)* | `2,468 MiB` | `38,669 J` | `10.63 s` |
| **3** | **`Fun-ASR-Nano-2512`** *(SenseVoice+Qwen3 BF16)* | `4.88%` | `3.68%` | `92.7%` | `12.1×` | `740 / 1727 ms` *(seg)* | `2,270 MiB` | `17,508 J` | `6.00 s` |
| **4** | **`Voxtral-Mini-3B`** *(4.7B Offline NF4)* | `5.12%` | `3.07%` | `90.7%` | `8.1×` | `706 / 1661 ms` *(seg)* | `4,132 MiB` | `40,796 J` | `14.72 s` |
| **5** | **`Canary-1B-v2`** *(FastConformer-AED ONNX)* | `5.28%` | `3.46%` | `92.8%` | `29.0×` | `740 / 1700 ms` *(seg)* | `5,774 MiB` | `9,645 J` | `2.45 s` |
| **6** | **`Qwen3-ASR-0.6B`** *(BF16 Audio-LLM)* | `5.53%` | `4.10%` | `90.6%` | `11.9×` | `756 / 1727 ms` *(seg)* | `2,916 MiB` | `17,714 J` | `13.59 s` |
| **7** | **`Whisper-Large-v3`** *(1.55B 32+32 FP16)* | `5.53%` | `3.61%` | `91.6%` | `5.9×` | `919 / 2232 ms` *(seg)* | `5,138 MiB` | `57,614 J` | `4.99 s` |
| **8** | **`Voxtral-Mini-4B-Realtime`** *(12.5 Hz Stream NF4)* | `5.77%` | `4.35%` | `91.8%` | `1.1×` | `740 / 1727 ms` *(seg)* | `3,704 MiB` | `250,230 J` | `10.64 s` |
| **9** | **`Whisper-v3-Turbo`** *(809M 32+4 FP16)* | `5.77%` | `3.74%` | `90.0%` | `25.1×` | `658 / 1931 ms` *(seg)* | `2,450 MiB` | `13,401 J` | `4.28 s` |
| **10** | **`Distil-Whisper-v3.5`** *(756M 32+2 FP16)* | `6.10%` | `3.83%` | `89.2%` | `35.0×` | `532 / 1452 ms` *(seg)* | `2,258 MiB` | `9,586 J` | `4.51 s` |
| **11** | **`Parakeet-RNNT-0.6B`** *(RNN-T CUDA ONNX)* | `6.18%` | `4.91%` | `91.1%` | `77.6×` | `488 / 1396 ms` *(word)* | `3,858 MiB` | `3,683 J` | `1.63 s` |
| **12** | **`Faster-Whisper-Turbo (VAD)`** *(CT2 INT8+VAD)* | `6.42%` | `4.72%` | `88.2%` | `38.6×` | **`267`** `/ 723 ms` *(word)* | `1,510 MiB` | `8,276 J` | `3.24 s` |
| **13** | **`Parakeet-CTC-0.6B`** *(CTC CUDA ONNX)* | `6.42%` | `4.90%` | `88.9%` | `145.3×` | `545 / 1463 ms` *(word)* | `3,704 MiB` | `1,717 J` | **`1.29 s`** |
| **14** | **`Faster-Whisper-Large-v3 (VAD)`** *(CT2 INT8+VAD)* | `6.50%` | `4.72%` | `88.9%` | `17.4×` | `428 / 1176 ms` *(word)* | `2,310 MiB` | `19,254 J` | `5.08 s` |
| **15** | **`Whisper-Small`** *(244M 12+12 FP16)* | `7.64%` | `4.26%` | `89.8%` | `17.5×` | `759 / 1985 ms` *(seg)* | `1,356 MiB` | `19,069 J` | `4.59 s` |
| **16** | **`Parakeet-TDT-0.6B-v2`** *(EN TDT ONNX)* | `7.64%` | `5.20%` | `89.5%` | `109.1×` | `370 / 1369 ms` *(word)* | `3,858 MiB` | `2,489 J` | `1.35 s` |
| **17** | **`Parakeet-TDT-0.6B-v3`** *(Multi TDT ONNX)* | `8.54%` | `10.35%` | `84.6%` | `108.4×` | `270 / 1263 ms` *(word)* | `3,982 MiB` | `2,682 J` | `1.58 s` |
| **18** | **`Distil-Whisper-Medium.en`** *(394M 24+2 FP16)* | `8.86%` | `5.14%` | `89.2%` | `40.3×` | `672 / 1889 ms` *(seg)* | `1,410 MiB` | `7,927 J` | `4.48 s` |
| **19** | **`Faster-Whisper-Turbo (raw)`** *(CT2 INT8)* | `11.73%` | `5.23%` | `89.4%` | `25.8×` | `391 / 844 ms` *(word)* | `1,606 MiB` | `12,972 J` | `3.19 s` |
| **20** | **`Whisper-Base`** *(74M 6+6 FP16)* | `11.95%` | `9.22%` | `81.6%` | `32.1×` | `931 / 1919 ms` *(seg)* | `810 MiB` | `8,088 J` | `4.21 s` |
| **21** | **`SeamlessM4T-v2-Large`** *(w2v-BERT2 FP16)* | `14.88%` | `10.34%` | `83.4%` | `12.8×` | `740 / 1727 ms` *(seg)* | `4,262 MiB` | `22,668 J` | `8.84 s` |
| **22** | **`Moonshine-Tiny`** *(27.1M FP16)* | `15.37%` | `11.26%` | `81.6%` | `46.8×` | `700 / 1528 ms` *(seg)* | **`600 MiB`** | `2,147 J` | `5.09 s` |
| **23** | **`Moonshine-Base`** *(61.5M FP16)* | `16.18%` | `9.90%` | `86.6%` | `38.8×` | `735 / 1570 ms` *(seg)* | `676 MiB` | `2,853 J` | `5.02 s` |
| **24** | **`Whisper-Medium`** *(769M 24+24 FP16)* | `16.26%` | `13.31%` | `86.9%` | `8.1×` | `818 / 2149 ms` *(seg)* | `2,920 MiB` | `42,175 J` | `5.51 s` |
| **25** | **`Whisper-Tiny`** *(39M 4+4 FP16)* | `16.83%` | `12.92%` | `75.0%` | `46.0×` | `816 / 1923 ms` *(seg)* | `672 MiB` | `4,713 J` | `4.11 s` |
| **26** | **`Wav2Vec2-Large-960h`** *(317M CTC FP16)* | `18.29%` | `10.16%` | `63.6%` | `257.0×` | `542` / **`652 ms`** *(word)* | `2,336 MiB` | `1,187 J` | `4.37 s` |
| **27** | **`MMS-1B-All`** *(1.0B 1,100-Lang CTC FP16)* | `18.37%` | `7.74%` | `66.7%` | `137.1×` | `534 / 734 ms` *(word)* | `3,732 MiB` | `2,378 J` | `6.74 s` |
| **28** | **`Wav2Vec2-Conformer-RoPE`** *(618M CTC FP16)* | `18.62%` | `10.57%` | `65.8%` | `192.7×` | `543 / 676 ms` *(word)* | `2,862 MiB` | `1,650 J` | `5.43 s` |
| **29** | **`HuBERT-Large-960h`** *(316M CTC FP16)* | `20.16%` | `10.00%` | `64.2%` | `250.9×` | `534 / 727 ms` *(word)* | `2,336 MiB` | `1,210 J` | `5.35 s` |
| **30** | **`Wav2Vec2-Base-960h`** *(95M CTC FP16)* | `28.46%` | `16.43%` | `55.7%` | **`716.3×`** | `551 / 736 ms` *(word)* | `1,622 MiB` | **`316 J`** | `4.20 s` |

![Overview](./results/leaderboard_overview.png)

---

## Reproducing the Benchmark

```bash
uv venv --python 3.12 --seed .venv
uv pip install --python .venv/bin/python -r requirements.txt
uv pip uninstall --python .venv/bin/python onnxruntime
uv pip install --python .venv/bin/python --reinstall --no-deps onnxruntime-gpu
uv pip install --python .venv/bin/python nvidia-cublas-cu12 ziglang
printf '#!/bin/sh\nexec "%s/.venv/bin/python" -m ziglang cc "$@"\n' "$(pwd)" > .venv/bin/zig-cc
chmod +x .venv/bin/zig-cc

# 1. Build the deterministic 30-clip 6-category real-speech dataset
.venv/bin/python build_dataset.py

# 2. Fast 1-clip-per-category smoke check (all 30 models)
.venv/bin/python bench.py --smoke --out-root smoke_results

# 3. Full 2,880-run 30-model sweep (3 warm repeats + 6 cold starts per model)
.venv/bin/python bench.py --repeats 3 --cold-per-cat 1 --out-root results
.venv/bin/python summarize.py --root results
```

---

## Files in This Lab

- [`build_dataset.py`](./build_dataset.py) — Deterministic 30-clip, 6-category real-speech dataset generator (`LibriSpeech` + `Earnings22` + controlled 5 dB babble/reverb, 8 kHz telephony, 7 dB speaker overlap, and 65–70 s timestamped long-form).
- [`asr_worker.py`](./asr_worker.py) — Isolated GPU worker for all 30 models with 80 ms NVML power/VRAM sampling, `Qwen3-ASR` exact key+padding fix, `Fun-ASR-Nano` SenseVoice+Qwen3 loader, `Granite-Speech` & `Voxtral` (offline + 12.5 Hz streaming) 4-bit NF4 loaders, `SeamlessM4T-v2` UnitY2 loader, `Parakeet`/`Canary` HF-cache hardlink + silence-aware chunking, CTC 20 ms word alignment (`Wav2Vec2`/`Conformer`/`HuBERT`/`MMS-1B`), and PyAV-free `faster-whisper` runners.
- [`bench.py`](./bench.py) — Subprocess harness with automatic `.venv` CUDA/cuDNN `LD_LIBRARY_PATH` and `zig-cc` setup, warm/cold runners, and per-clip transcript saving.
- [`metrics.py`](./metrics.py) — Normalized WER, CER, key-term recall, length ratio, and `SequenceMatcher`-aligned word/segment timestamp drift (`ms`).
- [`summarize.py`](./summarize.py) — Generates [`results/summary.md`](./results/summary.md), [`results/leaderboard.csv`](./results/leaderboard.csv), [`results/by_category.csv`](./results/by_category.csv), and PNG charts.
- [`results/RESULTS.md`](./results/RESULTS.md) — Complete 30-model RTX 3060 6 GB Master ASR Leaderboard, 12 controlled studies, and practical model selection guide.
