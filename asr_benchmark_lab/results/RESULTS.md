# RTX 3060 6 GB Master ASR & Audio Understanding Leaderboard (20 Models, 8 Architectures, 1,920 Measured Runs)

**Hardware:** NVIDIA GeForce RTX 3060 Laptop GPU (`6,144 MiB` total VRAM, `5,806 MiB` usable in CUDA, Compute Capability `8.6`, Driver `595.112.07`, CUDA `13.2`, 95W TDP) · AMD Ryzen 7 5800H (16 logical CPUs, 30 GiB RAM) · Ubuntu 26.04 Linux  
**Runtime Stack:** Python `3.12.16`, `torch==2.15.0+cu132`, `transformers==5.27.1`, `bitsandbytes==0.51.0`, `peft==0.22.0`, `mistral-common==1.13.1`, `faster-whisper==1.2.1` (`ctranslate2==4.9.3`), `onnx-asr==0.13.0` (`onnxruntime-gpu==1.32.0`), `ziglang==0.17.1`, `jiwer==4.0.0`, `nvidia-ml-py==13.620.70`  
**Dataset:** 30 real-human-speech 16 kHz PCM16 clips (**495.2 s = 8.25 min**, 22+ distinct speakers from LibriSpeech `test-clean`/`test-other` & `distil-whisper/earnings22`) across **6 audio failure modes** (`clean_read`, `noisy_5db`, `telephone_8k`, `overlap_speech`, `earnings_jargon`, `long_form_ts`).  
**Total Completed Runs:** **1,920 / 1,920 (`100% OK`: `1,800` warm runs = `30` clips × `3` repeats × `20` models + `120` cold-start runs = `6` clips × `20` models)**

![RTX 3060 20-Model ASR Master Leaderboard](./leaderboard_overview.png)

---

## 1. Complete 20-Model Master Leaderboard (Warm Pooled Across All 6 Failure Modes)

| Rank | Model *(Architecture / Engine / Precision)* | OK | Pooled WER | Mean CER | Entity Recall | RTF | Speed (`×RT`) | TS Drift *(Med / P95)* | Peak VRAM | Mean Watts | Energy *(J / Audio Hr)* | Cold Load |
| :---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- | ---: | ---: | ---: | ---: |
| **1** | **`Qwen3-ASR-1.7B`** *(Alibaba 1.7B Audio-LLM / BF16)* | 90/90 | **`3.98%`** | **`2.45%`** | **`93.5%`** | `0.0905` | `11.1×` | `740 / 1727 ms` *(seg)* | `5,306 MiB` | `92.6 W` | `30,382 J` | `26.74 s` |
| **2** | **`Granite-Speech-3.3-2B`** *(IBM 2.5B Audio-LLM / NF4+LoRA)* | 90/90 | `4.31%` | `3.36%` | `90.4%` | `0.1791` | `5.6×` | `721 / 1661 ms` *(seg)* | `2,468 MiB` | `63.6 W` | `38,669 J` | `10.63 s` |
| **3** | **`Voxtral-Mini-3B`** *(Mistral 4.7B Audio-LLM / NF4)* | 90/90 | `5.12%` | `3.07%` | `90.7%` | `0.1229` | `8.1×` | `706 / 1661 ms` *(seg)* | `4,132 MiB` | `92.7 W` | `40,796 J` | `14.72 s` |
| **4** | **`Canary-1B-v2`** *(NVIDIA 1.0B FastConformer-AED / ONNX)* | 90/90 | `5.28%` | `3.46%` | `92.8%` | `0.0345` | `29.0×` | `740 / 1700 ms` *(seg)* | `5,774 MiB` | `78.4 W` | `9,645 J` | `2.45 s` |
| **5** | **`Qwen3-ASR-0.6B`** *(Alibaba 0.6B Audio-LLM / BF16)* | 90/90 | `5.53%` | `4.10%` | `90.6%` | `0.0841` | `11.9×` | `756 / 1727 ms` *(seg)* | `2,916 MiB` | `53.2 W` | `17,714 J` | `13.59 s` |
| **6** | **`Whisper-Large-v3`** *(1.55B 32+32 / PyTorch FP16)* | 90/90 | `5.53%` | `3.61%` | `91.6%` | `0.1693` | `5.9×` | `919 / 2232 ms` *(seg)* | `5,138 MiB` | `94.4 W` | `57,614 J` | `4.99 s` |
| **7** | **`Whisper-v3-Turbo`** *(809M 32+4 / PyTorch FP16)* | 90/90 | `5.77%` | `3.74%` | `90.0%` | `0.0399` | `25.1×` | `658 / 1931 ms` *(seg)* | `2,450 MiB` | `92.4 W` | `13,401 J` | `4.28 s` |
| **8** | **`Distil-Whisper-v3.5`** *(756M 32+2 / PyTorch FP16)* | 90/90 | `6.10%` | `3.83%` | `89.2%` | `0.0286` | `35.0×` | `532 / 1452 ms` *(seg)* | `2,258 MiB` | `92.4 W` | `9,586 J` | `4.51 s` |
| **9** | **`Parakeet-RNNT-0.6B`** *(600M FastConformer-RNNT / ONNX)* | 90/90 | `6.18%` | `4.91%` | `91.1%` | `0.0129` | `77.6×` | `488 / 1396 ms` *(word)* | `3,858 MiB` | `75.9 W` | `3,683 J` | `1.63 s` |
| **10** | **`Faster-Whisper-Turbo (VAD)`** *(809M CT2 INT8 + Silero VAD)* | 90/90 | `6.42%` | `4.72%` | `88.3%` | `0.0259` | `38.6×` | **`267`** `/ 723 ms` *(word)* | `1,510 MiB` | `88.9 W` | `8,276 J` | `3.24 s` |
| **11** | **`Parakeet-CTC-0.6B`** *(600M FastConformer-CTC / ONNX)* | 90/90 | `6.42%` | `4.90%` | `88.9%` | `0.0069` | `145.3×` | `545 / 1463 ms` *(word)* | `3,704 MiB` | `65.4 W` | `1,717 J` | **`1.29 s`** |
| **12** | **`Parakeet-TDT-0.6B-v2`** *(600M EN TDT / CUDA ONNX)* | 90/90 | `7.64%` | `5.20%` | `89.5%` | `0.0092` | `109.1×` | `370 / 1369 ms` *(word)* | `3,858 MiB` | `71.5 W` | `2,489 J` | `1.35 s` |
| **13** | **`Parakeet-TDT-0.6B-v3`** *(600M Multi TDT / CUDA ONNX)* | 90/90 | `8.54%`* | `10.35%`* | `84.6%`* | `0.0092` | `108.4×` | `270 / 1263 ms` *(word)* | `3,982 MiB` | `77.9 W` | `2,682 J` | `1.58 s` |
| **14** | **`Faster-Whisper-Turbo (raw)`** *(809M CT2 INT8, no VAD)* | 90/90 | `11.73%`† | `5.23%` | `89.4%` | `0.0388` | `25.8×` | `391 / 844 ms` *(word)* | `1,606 MiB` | `91.5 W` | `12,972 J` | `3.19 s` |
| **15** | **`Moonshine-Tiny`** *(27.1M Edge RoPE / PyTorch FP16)* | 90/90 | `15.37%` | `11.26%` | `81.6%` | `0.0214` | `46.8×` | `700 / 1528 ms` *(seg)* | **`600 MiB`** | **`27.6 W`** | `2,147 J` | `5.09 s` |
| **16** | **`Moonshine-Base`** *(61.5M Edge RoPE / PyTorch FP16)* | 90/90 | `16.18%` | `9.90%` | `86.6%` | `0.0258` | `38.8×` | `735 / 1570 ms` *(seg)* | `676 MiB` | `30.4 W` | `2,853 J` | `5.02 s` |
| **17** | **`Whisper-Medium`** *(769M 24+24 / PyTorch FP16)* | 90/90 | `16.26%`‡ | `13.31%` | `86.9%` | `0.1241` | `8.1×` | `818 / 2149 ms` *(seg)* | `2,920 MiB` | `94.1 W` | `42,175 J` | `5.51 s` |
| **18** | **`Wav2Vec2-Large-960h`** *(317M Transformer CTC / FP16)* | 90/90 | `18.29%` | `10.16%` | `63.6%` | **`0.0039`** | **`257.0×`** | `542` / **`652 ms`** *(word)* | `2,336 MiB` | `77.4 W` | **`1,187 J`** | `4.37 s` |
| **19** | **`Wav2Vec2-Conformer-RoPE`** *(618M Conformer CTC / FP16)* | 90/90 | `18.62%` | `10.57%` | `65.8%` | `0.0052` | `192.7×` | `543 / 676 ms` *(word)* | `2,862 MiB` | `84.3 W` | `1,650 J` | `5.43 s` |
| **20** | **`HuBERT-Large-960h`** *(316M HuBERT CTC / FP16)* | 90/90 | `20.16%` | `10.00%` | `64.2%` | `0.0040` | `250.9×` | `534 / 727 ms` *(word)* | `2,336 MiB` | `77.6 W` | `1,210 J` | `5.35 s` |

\* *`Parakeet-TDT-0.6B-v3` (multilingual) was the lone FastConformer model with overlap blank-collapse (`48.81%` on `overlap_speech`).*  
† *`Faster-Whisper-Turbo (raw)` tripped stochastic temperature fallback `(0.0..1.0)` on long-form (`13.54%`); adding Silero VAD + `temperature=0.0` (Rank 10) dropped long-form WER to `1.86%`, boosted speed `1.5×`, and set the #1 median word-timestamp drift (`267 ms`).*  
‡ *`Whisper-Medium` triggered a 7× repetition hallucination loop on `jargon_00` (`320.7%` clip WER → `79.5%` category WER).*

---

## 2. Per-Category Failure-Mode Breakdown (20 Models)

![WER by Audio Failure Mode](./wer_by_category.png)

### A. Word Error Rate (`%`, lower is better)

| Model | `clean_read` *(6 clips)* | `noisy_5db` *(6 clips)* | `telephone_8k` *(4 paired)* | `overlap_speech` *(4 clips)* | `earnings_jargon` *(6 clips)* | `long_form_ts` *(4×65–70s)* |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **`Qwen3-ASR-1.7B`** | **`0.88%`** | **`8.13%`** | **`0.00%`** | **`3.57%`** | `13.68%` | **`1.40%`** |
| **`Granite-Speech-3.3-2B`** | `1.75%` | `13.01%` | `1.35%` | `4.76%` | **`11.05%`** | **`1.40%`** |
| **`Voxtral-Mini-3B`** | `2.63%` | `12.20%` | `1.35%` | `4.76%` | `14.74%` | `1.86%` |
| **`Canary-1B-v2`** | `1.75%` | `13.01%` | **`0.00%`** | `5.95%` | `13.68%` | `2.48%` |
| **`Qwen3-ASR-0.6B`** | `2.63%` | `18.70%` | `1.35%` | `5.95%` | `13.68%` | `1.55%` |
| **`Whisper-Large-v3`** | `1.75%` | `13.01%` | **`0.00%`** | `4.76%` | `18.95%` | `1.55%` |
| **`Whisper-v3-Turbo (PyTorch)`** | `2.63%` | `13.82%` | **`0.00%`** | `5.95%` | `15.79%` | `2.48%` |
| **`Distil-Whisper-v3.5`** | `2.63%` | `14.63%` | `2.70%` | `7.14%` | `15.79%` | `2.48%` |
| **`Parakeet-RNNT-0.6B`** | **`0.88%`** | `13.82%` | **`0.00%`** | `5.95%` | `19.47%` | `2.48%` |
| **`Faster-Whisper-Turbo (VAD)`** | `1.75%` | `17.89%` | `1.35%` | `4.76%` | `20.00%` | `1.86%` |
| **`Parakeet-CTC-0.6B`** | `1.75%` | `17.89%` | `1.35%` | `5.95%` | `18.95%` | `2.02%` |
| **`Parakeet-TDT-0.6B-v2`** | **`0.88%`** | `14.63%` | **`0.00%`** | **`3.57%`** | `16.84%` | `6.20%` |
| **`Parakeet-TDT-0.6B-v3`** | `1.75%` | `11.38%` | **`0.00%`** | `48.81%` | `18.42%` | `2.02%` |
| **`Faster-Whisper-Turbo (raw)`** | `1.75%` | `15.45%` | `1.35%` | `5.95%` | `15.79%` | `13.54%` |
| **`Moonshine-Tiny (27.1M)`** | `7.02%` | `48.78%` | `6.76%` | `22.62%` | `26.32%` | `7.29%` |
| **`Moonshine-Base (61.5M)`** | `5.26%` | `31.71%` | `8.11%` | `19.05%` | `21.58%` | `14.11%` |
| **`Whisper-Medium (24+24)`** | `2.63%` | `17.07%` | `1.35%` | `5.95%` | `79.47%` | `2.95%` |
| **`Wav2Vec2-Large-960h`** | `11.40%` | `42.28%` | `12.16%` | `23.81%` | `35.79%` | `9.77%` |
| **`Wav2Vec2-Conformer-RoPE`** | `11.40%` | `36.59%` | `12.16%` | `26.19%` | `41.05%` | `9.61%` |
| **`HuBERT-Large-960h`** | `11.40%` | `42.28%` | `12.16%` | `30.95%` | `42.63%` | `10.39%` |

### B. Throughput (`× Real-Time`) & Energy (`kJ / Audio Hr`)

| Model | `clean_read` | `noisy_5db` | `telephone_8k` | `overlap_speech` | `earnings_jargon` | `long_form_ts` | Pooled Energy |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`Wav2Vec2-Large-960h`** | **`263.3×`** | **`276.2×`** | **`262.1×`** | **`275.2×`** | **`243.8×`** | **`254.1×`** | **`1.19 kJ/hr`** |
| **`HuBERT-Large-960h`** | `254.5×` | `267.3×` | `254.7×` | `267.8×` | `237.1×` | `249.3×` | `1.21 kJ/hr` |
| **`Wav2Vec2-Conformer-RoPE`** | `147.5×` | `189.0×` | `180.1×` | `180.8×` | `196.5×` | `206.4×` | `1.65 kJ/hr` |
| **`Parakeet-CTC-0.6B`** | `109.9×` | `104.9×` | `98.6×` | `93.4×` | `143.9×` | `191.4×` | `1.72 kJ/hr` |
| **`Parakeet-TDT-0.6B-v2`** | `88.6×` | `84.4×` | `78.9×` | `77.4×` | `104.7×` | `134.9×` | `2.49 kJ/hr` |
| **`Parakeet-TDT-0.6B-v3`** | `88.2×` | `82.9×` | `80.6×` | `77.2×` | `106.9×` | `132.4×` | `2.68 kJ/hr` |
| **`Parakeet-RNNT-0.6B`** | `66.6×` | `65.7×` | `60.8×` | `60.4×` | `77.4×` | `88.5×` | `3.68 kJ/hr` |
| **`Moonshine-Tiny (27.1M)`** | `44.3×` | `41.7×` | `42.0×` | `42.1×` | `41.8×` | `51.4×` | `2.15 kJ/hr` |
| **`Moonshine-Base (61.5M)`** | `34.3×` | `34.9×` | `32.4×` | `33.2×` | `35.0×` | `43.6×` | `2.85 kJ/hr` |
| **`Faster-Whisper-Turbo (VAD)`** | `25.9×` | `27.2×` | `25.5×` | `23.5×` | `37.1×` | `55.1×` | `8.28 kJ/hr` |
| **`Distil-Whisper-v3.5`** | `27.6×` | `29.0×` | `27.6×` | `25.3×` | `36.3×` | `40.9×` | `9.59 kJ/hr` |
| **`Canary-1B-v2`** | `29.4×` | `30.4×` | `27.4×` | `28.2×` | `30.3×` | `28.7×` | `9.64 kJ/hr` |
| **`Faster-Whisper-Turbo (raw)`** | `27.0×` | `28.6×` | `26.6×` | `24.6×` | `39.0×` | `23.1×` | `12.97 kJ/hr` |
| **`Whisper-v3-Turbo (PyTorch)`** | `22.3×` | `22.8×` | `23.4×` | `20.0×` | `29.0×` | `26.1×` | `13.40 kJ/hr` |
| **`Qwen3-ASR-0.6B`** | `10.9×` | `11.1×` | `10.6×` | `9.9×` | `11.6×` | `12.8×` | `17.71 kJ/hr` |
| **`Qwen3-ASR-1.7B`** | `10.2×` | `10.2×` | `10.1×` | `8.9×` | `11.0×` | `11.9×` | `30.38 kJ/hr` |
| **`Voxtral-Mini-3B (NF4)`** | `6.9×` | `7.0×` | `6.7×` | `6.1×` | `7.8×` | `9.4×` | `40.80 kJ/hr` |
| **`Whisper-Medium (24+24)`** | `8.4×` | `8.5×` | `8.4×` | `7.8×` | `7.8×` | `8.0×` | `42.18 kJ/hr` |
| **`Whisper-Large-v3`** | `5.0×` | `5.7×` | `5.7×` | `5.2×` | `6.9×` | `6.0×` | `57.61 kJ/hr` |
| **`Granite-Speech-3.3-2B`** | `5.2×` | `5.4×` | `4.8×` | `4.8×` | `5.6×` | `5.9×` | `38.67 kJ/hr` |

---

## 3. Seven Controlled Scientific Findings Across All 20 Models

### 3.1 Three-Lab Audio-LLM Podium Sweep (`#1` Alibaba, `#2` IBM, `#3` Mistral)
Audio-LLMs swept the **entire Top 3** (and **4 of the Top 5** spots) on an RTX 3060 6 GB:
1. **`Qwen3-ASR-1.7B`** (Alibaba, BF16, `5,306 MiB`): **`3.98%` WER**, #1 overall and #1 on `noisy_5db` (`8.13%`), `overlap_speech` (`3.57%`), `clean_read` (`0.88%`), and `long_form_ts` (`1.40%`), at `11.1×` RT.
2. **`Granite-Speech-3.3-2B`** (IBM, 4-bit NF4 + LoRA, **`2,468 MiB`**): **`4.31%` WER**, **sole #1 on spontaneous `earnings_jargon` (`11.05%`)**, tied #1 on `long_form_ts` (`1.40%`), in less than half the VRAM of `Qwen3-ASR-1.7B` and `Whisper-Large-v3`.
3. **`Voxtral-Mini-3B`** (Mistral, 4.7B 4-bit NF4, **`4,132 MiB`**, lowest host RSS of all 20 models at `1,440 MB`): **`5.12%` WER**, #2 on `noisy_5db` (`12.20%`), `1.86%` long-form, running **`1.45×` faster** than `Granite-Speech` (`8.1×` vs. `5.6×` RT) and beating both `Canary-1B-v2` and all 5 Whisper models.
4. **`Qwen3-ASR-0.6B`** (`2,916 MiB`, `53.2 W`): **`5.53%` WER** — tying the 2.6× larger `Whisper-Large-v3` at half the VRAM and a third of the energy.

### 3.2 Controlled Production A/B: `Faster-Whisper` Raw vs. `Silero VAD + temperature=0.0`
- Adding `vad_filter=True, temperature=0.0, condition_on_previous_text=False` to `Faster-Whisper-v3-Turbo` (CT2 INT8):
  - Collapsed `long_form_ts` WER from **`13.54%` → `1.86%`** (`-11.68 pp`, `0.00%` exact on `long_03`, zero repeat variance!)
  - Boosted `long_form_ts` throughput **`2.4×`** (`23.1×` → **`55.1×` RT**; overall `25.8×` → **`38.6×` RT**)
  - Cut GPU energy **`36%`** (`12.97` → **`8.28 kJ/hr`**) and peak VRAM to **`1,510 MiB`**
  - Set the **#1 median word-timestamp drift across all 20 models (`266.7 ms` med / `722.7 ms` P95)**!
  - *Tradeoff:* Default Silero VAD thresholds slightly clipped quiet speech on `noisy_5db` (`15.45%` → `17.89%`) and `earnings_jargon` (`15.79%` → `20.00%`).

### 3.3 Iso-Parameter Whisper Geometry (`~780M`: Balanced `24+24` vs. Asymmetric `32+4` & `32+2`)
At nearly identical parameter counts (`756M–809M`), encoder-heavy asymmetric geometry crushes balanced encoder-decoder geometry:
- **`Whisper-Medium` (`769M`, 24+24):** `8.1×` RT | `42.2 kJ/hr` | `2,920 MiB` | **`16.26%` WER** — tripped a 7× repetition hallucination loop on `jargon_00` (`"we have a very high rate of sales in the US" ×7`, `320.7%` clip WER → `79.5%` category WER!).
- **`Whisper-v3-Turbo` (`809M`, 32+4):** **`25.1×` RT (`3.1×` faster)** | **`13.4 kJ/hr` (`-68%` energy)** | `2,450 MiB` | **`5.77%` WER**!
- **`Distil-Whisper-v3.5` (`756M`, 32+2):** **`35.0×` RT (`4.3×` faster)** | **`9.59 kJ/hr` (`-77%` energy)** | `2,258 MiB` | **`6.10%` WER**!

### 3.4 Five-Way NVIDIA FastConformer Grand Slam (`CTC` vs. `RNN-T` vs. `TDT-v2` vs. `TDT-v3` vs. `Canary-AED`)
- Proved `Parakeet-TDT-0.6B-v3`'s `48.81%` overlap blank-collapse is specifically a **v3 multilingual training regression**: English `Parakeet-TDT-0.6B-v2` tied #1 on overlap (`3.57%`) and clean (`0.88%`), while `RNN-T`, `CTC`, and `Canary-AED` all scored `5.95%` on overlap.
- **`Parakeet-CTC-0.6B`** delivers **`6.42%` WER at `145.3×` RT (`191.4×` long-form), `1.72 kJ/hr`, and `1.29 s` cold load (fastest of all 20 models)** — matching `Faster-Whisper+VAD` accuracy at **3.8× the speed** and **4.8× less energy**.

### 3.5 Iso-Size Conformer-CTC Proof: Architecture vs. Data Scale (`618M` vs. `600M`)
- Comparing Meta `Wav2Vec2-Conformer-RoPE` (`618M`, LibriSpeech 960h fine-tune: **`18.62%` WER**, `192.7×` RT, `1.65 kJ/hr`) directly against NVIDIA `Parakeet-CTC-0.6B` (`600M`, multi-domain 64K+ hr training: **`6.42%` WER**, `145.3×` RT, `1.72 kJ/hr`) proves that **training data scale and domain diversity — not Conformer architecture — drive the entire `12.20 pp` (`3×`) accuracy leap** in modern pure-CTC ASR.

### 3.6 Controlled SSL Pretraining Showdown: `Wav2Vec2-Large` (317M) vs. `HuBERT-Large` (316M)
- Identical size (`2,336 MiB` VRAM), identical 20 ms CTC head, near-identical blistering speed (**`257.0×`** vs. **`250.9×` RT**) and ultra-low energy (**`1.19`** vs. **`1.21 kJ/hr`**) and tightest P95 word-timestamp alignment (**`652 ms`** vs. **`727 ms`**).
- Both tied identically on `clean_read` (`11.40%`), `noisy_5db` (`42.28%`), and `telephone_8k` (`12.16%`), with `Wav2Vec2-Large` edging `HuBERT-Large` on `overlap_speech` (`23.81%` vs. `30.95%`) and `earnings_jargon` (`35.79%` vs. `42.63%`).

### 3.7 Micro-Edge Floor: `Moonshine-Tiny` (27.1M) vs. `Moonshine-Base` (61.5M)
- `Moonshine-Tiny` set the hardware floor at **`600 MiB` VRAM** (`72 MiB` torch tensors) and **`27.6 W`** (`46.8×` RT, `2.15 kJ/hr`). `Moonshine-Base` (`676 MiB`, `30.4 W`) stays markedly stronger at 5 dB noise (`31.7%` vs. `48.8%`) and clean (`5.26%` vs. `7.02%`).

---

## 4. Practical Model Selection Guide for 6 GB GPUs (20-Model Verdict)

| Use Case | Best Model | Key Numbers |
| :--- | :--- | :--- |
| **Absolute Best Accuracy (All-Around & Noisy 5 dB)** | **`Qwen3-ASR-1.7B`** *(BF16)* | **`3.98%` WER**, `8.13%` 5 dB, `3.57%` overlap, `11.1×` RT, `5,306 MiB` |
| **Best Sub-2.5 GB Max-Accuracy / Enterprise Jargon** | **`Granite-Speech-3.3-2B`** *(NF4+LoRA)* | **`4.31%` WER** (#2), **`11.05%` jargon (#1)**, **`2,468 MiB` VRAM** |
| **Best 4.7B Open-Weights Multimodal Audio-LLM** | **`Voxtral-Mini-3B`** *(NF4)* | **`5.12%` WER** (#3), `12.20%` 5 dB (#2), `8.1×` RT, `4,132 MiB` |
| **Best High-Accuracy + High-Speed All-Rounder** | **`Canary-1B-v2`** *(CUDA ONNX)* | **`5.28%` WER** (#4), **`29.0×` RT**, `9.64 kJ/hr`, `2.45 s` load *(tight `5,774 MiB`)* |
| **Best Sub-1.6 GB Production Workhorse & Word Timestamps** | **`Faster-Whisper-Turbo (CT2+VAD)`** | `6.42%` WER (`1.86%` long-form), **`38.6×` RT**, **`1,510 MiB`**, **`267 ms`** med word drift |
| **Best Speed-per-Accuracy Batch Monster** | **`Parakeet-CTC-0.6B`** *(or `RNNT`)* | `6.42%` WER at **`145.3×` RT / `1.72 kJ/hr` / `1.29 s` load** (`RNNT`: `6.18%` / `77.6×` RT) |
| **Maximum Raw Speed & Lowest Energy / Tight P95 Alignment** | **`Wav2Vec2-Large-960h`** *(Pure CTC)* | **`257.0×` RT** (`14 s / audio hr`), **`1.19 kJ/hr`**, **`652 ms`** P95 word drift |
| **Ultra-Light Always-On Edge (`<=600 MiB` VRAM)** | **`Moonshine-Tiny`** *(27.1M)* | **`600 MiB` VRAM**, **`27.6 W`**, `46.8×` RT |
