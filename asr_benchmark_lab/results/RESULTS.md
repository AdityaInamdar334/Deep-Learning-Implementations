# RTX 3060 6 GB Master ASR & Audio Understanding Leaderboard (25 Models, 9 Architectures, 2,400 Measured Runs)

**Hardware:** NVIDIA GeForce RTX 3060 Laptop GPU (`6,144 MiB` total VRAM, `5,806 MiB` usable in CUDA, Compute Capability `8.6`, Driver `595.112.07`, CUDA `13.2`, 95W TDP) · AMD Ryzen 7 5800H (16 logical CPUs, 30 GiB RAM) · Ubuntu 26.04 Linux  
**Runtime Stack:** Python `3.12.16`, `torch==2.15.0+cu132`, `transformers==5.27.1`, `bitsandbytes==0.51.0`, `peft==0.22.0`, `mistral-common==1.13.1`, `sentencepiece==0.2.3`, `faster-whisper==1.2.1` (`ctranslate2==4.9.3`), `onnx-asr==0.13.0` (`onnxruntime-gpu==1.32.0`), `ziglang==0.17.1`, `jiwer==4.0.0`, `nvidia-ml-py==13.620.70`  
**Dataset:** 30 real-human-speech 16 kHz PCM16 clips (**495.2 s = 8.25 min**, 22+ distinct speakers from LibriSpeech `test-clean`/`test-other` & `distil-whisper/earnings22`) across **6 audio failure modes** (`clean_read`, `noisy_5db`, `telephone_8k`, `overlap_speech`, `earnings_jargon`, `long_form_ts`).  
**Total Completed Runs:** **2,400 / 2,400 (`100% OK`: `2,250` warm runs = `30` clips × `3` repeats × `25` models + `150` cold-start runs = `6` clips × `25` models)**

![RTX 3060 25-Model ASR Master Leaderboard](./leaderboard_overview.png)

---

## 1. Complete 25-Model Master Leaderboard (Warm Pooled Across All 6 Failure Modes)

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
| **12** | **`Faster-Whisper-Large-v3 (VAD)`** *(1.55B CT2 INT8 + VAD)* | 90/90 | `6.50%` | `4.72%` | `88.9%` | `0.0575` | `17.4×` | `428 / 1176 ms` *(word)* | `2,310 MiB` | `93.0 W` | `19,254 J` | `5.08 s` |
| **13** | **`Whisper-Small`** *(244M 12+12 / PyTorch FP16)* | 90/90 | `7.64%` | `4.26%` | `89.8%` | `0.0573` | `17.5×` | `759 / 1985 ms` *(seg)* | `1,356 MiB` | `91.1 W` | `19,069 J` | `4.59 s` |
| **14** | **`Parakeet-TDT-0.6B-v2`** *(600M EN TDT / CUDA ONNX)* | 90/90 | `7.64%` | `5.20%` | `89.5%` | `0.0092` | `109.1×` | `370 / 1369 ms` *(word)* | `3,858 MiB` | `71.5 W` | `2,489 J` | `1.35 s` |
| **15** | **`Parakeet-TDT-0.6B-v3`** *(600M Multi TDT / CUDA ONNX)* | 90/90 | `8.54%`* | `10.35%`* | `84.6%`* | `0.0092` | `108.4×` | `270 / 1263 ms` *(word)* | `3,982 MiB` | `77.9 W` | `2,682 J` | `1.58 s` |
| **16** | **`Distil-Whisper-Medium.en`** *(394M 24+2 / PyTorch FP16)* | 90/90 | `8.86%` | `5.14%` | `89.2%` | `0.0248` | `40.3×` | `672 / 1889 ms` *(seg)* | `1,410 MiB` | `87.1 W` | `7,927 J` | `4.48 s` |
| **17** | **`Faster-Whisper-Turbo (raw)`** *(809M CT2 INT8, no VAD)* | 90/90 | `11.73%`† | `5.23%` | `89.4%` | `0.0388` | `25.8×` | `391 / 844 ms` *(word)* | `1,606 MiB` | `91.5 W` | `12,972 J` | `3.19 s` |
| **18** | **`Whisper-Base`** *(74M 6+6 / PyTorch FP16)* | 90/90 | `11.95%` | `9.22%` | `81.6%` | `0.0311` | `32.1×` | `931 / 1919 ms` *(seg)* | `810 MiB` | `70.5 W` | `8,088 J` | `4.21 s` |
| **19** | **`SeamlessM4T-v2-Large`** *(Meta w2v-BERT2+UnitY2 / FP16)* | 90/90 | `14.88%`§ | `10.34%` | `83.4%` | `0.0784` | `12.8×` | `740 / 1727 ms` *(seg)* | `4,262 MiB` | `77.8 W` | `22,668 J` | `8.84 s` |
| **20** | **`Moonshine-Tiny`** *(27.1M Edge RoPE / PyTorch FP16)* | 90/90 | `15.37%` | `11.26%` | `81.6%` | `0.0214` | `46.8×` | `700 / 1528 ms` *(seg)* | **`600 MiB`** | **`27.6 W`** | `2,147 J` | `5.09 s` |
| **21** | **`Moonshine-Base`** *(61.5M Edge RoPE / PyTorch FP16)* | 90/90 | `16.18%` | `9.90%` | `86.6%` | `0.0258` | `38.8×` | `735 / 1570 ms` *(seg)* | `676 MiB` | `30.4 W` | `2,853 J` | `5.02 s` |
| **22** | **`Whisper-Medium`** *(769M 24+24 / PyTorch FP16)* | 90/90 | `16.26%`‡ | `13.31%` | `86.9%` | `0.1241` | `8.1×` | `818 / 2149 ms` *(seg)* | `2,920 MiB` | `94.1 W` | `42,175 J` | `5.51 s` |
| **23** | **`Wav2Vec2-Large-960h`** *(317M Transformer CTC / FP16)* | 90/90 | `18.29%` | `10.16%` | `63.6%` | **`0.0039`** | **`257.0×`** | `542` / **`652 ms`** *(word)* | `2,336 MiB` | `77.4 W` | **`1,187 J`** | `4.37 s` |
| **24** | **`Wav2Vec2-Conformer-RoPE`** *(618M Conformer CTC / FP16)* | 90/90 | `18.62%` | `10.57%` | `65.8%` | `0.0052` | `192.7×` | `543 / 676 ms` *(word)* | `2,862 MiB` | `84.3 W` | `1,650 J` | `5.43 s` |
| **25** | **`HuBERT-Large-960h`** *(316M HuBERT CTC / FP16)* | 90/90 | `20.16%` | `10.00%` | `64.2%` | `0.0040` | `250.9×` | `534 / 727 ms` *(word)* | `2,336 MiB` | `77.6 W` | `1,210 J` | `5.35 s` |

\* *`Parakeet-TDT-0.6B-v3` (multilingual) was the lone FastConformer model with overlap blank-collapse (`48.81%`).*  
† *`Faster-Whisper-Turbo (raw)` tripped stochastic temperature fallback `(0.0..1.0)` on long-form (`13.54%`); adding Silero VAD + `temperature=0.0` (Rank 10) dropped long-form WER to `1.86%` and took #1 median word-timestamp drift (`267 ms`).*  
‡ *`Whisper-Medium` triggered a 7× repetition loop on `jargon_00` (`320.7%` clip WER → `79.5%` category WER).*  
§ *`SeamlessM4T-v2-Large` scored `0.88%` clean and `0.00%` telephone, but `jargon_00`'s opening `"Uh,"` triggered a greedy filler-token loop (`"#ah #oh #oh ... [×75]"`, `262.1%` clip WER → `67.4%` category WER).*

---

## 2. Per-Category Failure-Mode Breakdown (25 Models)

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
| **`Faster-Whisper-Large-v3 (VAD)`** | **`0.88%`** | `18.70%` | **`0.00%`** | `4.76%` | `21.05%` | `1.86%` |
| **`Whisper-Small (244M)`** | `3.51%` | `16.26%` | `2.70%` | `9.52%` | `16.32%` | `4.50%` |
| **`Parakeet-TDT-0.6B-v2`** | **`0.88%`** | `14.63%` | **`0.00%`** | **`3.57%`** | `16.84%` | `6.20%` |
| **`Parakeet-TDT-0.6B-v3`** | `1.75%` | `11.38%` | **`0.00%`** | `48.81%` | `18.42%` | `2.02%` |
| **`Distil-Whisper-Medium.en`** | `3.51%` | `24.39%` | `2.70%` | `5.95%` | `14.21%` | `6.36%` |
| **`Faster-Whisper-Turbo (raw)`** | `1.75%` | `15.45%` | `1.35%` | `5.95%` | `15.79%` | `13.54%` |
| **`Whisper-Base (74M)`** | `5.26%` | `50.41%` | `5.41%` | `15.48%` | `15.26%` | `5.12%` |
| **`SeamlessM4T-v2-Large`** | **`0.88%`** | `24.39%` | **`0.00%`** | `5.95%` | `67.37%`§ | `2.95%` |
| **`Moonshine-Tiny (27.1M)`** | `7.02%` | `48.78%` | `6.76%` | `22.62%` | `26.32%` | `7.29%` |
| **`Moonshine-Base (61.5M)`** | `5.26%` | `31.71%` | `8.11%` | `19.05%` | `21.58%` | `14.11%` |
| **`Whisper-Medium (769M)`** | `2.63%` | `17.07%` | `1.35%` | `5.95%` | `79.47%`‡ | `2.95%` |
| **`Wav2Vec2-Large-960h`** | `11.40%` | `42.28%` | `12.16%` | `23.81%` | `35.79%` | `9.77%` |
| **`Wav2Vec2-Conformer-RoPE`** | `11.40%` | `36.59%` | `12.16%` | `26.19%` | `41.05%` | `9.61%` |
| **`HuBERT-Large-960h`** | `11.40%` | `42.28%` | `12.16%` | `30.95%` | `42.63%` | `10.39%` |

---

## 3. Ten Controlled Scientific Findings Across All 25 Models

1. **Three-Lab Audio-LLM Podium Sweep (`#1` Alibaba, `#2` IBM, `#3` Mistral):** `Qwen3-ASR-1.7B` (`3.98%`, `5,306 MiB`, #1 on 5 dB noise at `8.13%`), `Granite-Speech-3.3-2B` NF4+LoRA (`4.31%`, **`2,468 MiB`**, sole #1 on `earnings_jargon` at **`11.05%`**), and `Voxtral-Mini-3B` 4.7B NF4 (`5.12%`, `4,132 MiB`, #2 on 5 dB noise at `12.20%`, `8.1×` RT) sweep the entire top 3.
2. **Controlled `Faster-Whisper` CT2 INT8+VAD Rescue (Both `Turbo` & `Large-v3`):**
   - On `Turbo`: cut `long_form_ts` WER `13.54% → 1.86%`, boosted speed `1.5×` (`38.6×` RT; `55.1×` long-form), cut VRAM to `1,510 MiB`, and set the **#1 median word-timestamp drift across all 25 models (`267 ms` med / `723 ms` P95)**.
   - On `Large-v3`: cut VRAM **55% (`5,138 → 2,310 MiB`)**, boosted speed **`3.0×` (`5.9× → 17.4×` RT)**, cut energy **67% (`57.6 → 19.3 kJ/hr`)**, and hit `0.88%` clean / `0.00%` telephone — while confirming Silero VAD's mild clipping tradeoff on 5 dB noise (`13.0% → 18.7%`) and earnings jargon (`19.0% → 21.1%`).
3. **Controlled `Distil-Whisper-Medium.en` Distillation Proof (`769M` → `394M`):** Pruning `Whisper-Medium`'s 24-layer decoder to 2 layers **completely cured its `320.7%` repetition loop on `jargon_00`** (`6.90%` clip WER, `14.21%` category WER vs `79.47%`), slashed pooled WER nearly in half (`16.26% → 8.86%`), boosted speed **`5.0×` (`8.1× → 40.3×` RT)**, cut VRAM **52% (`2,920 → 1,410 MiB`)**, and cut GPU energy **81% (`42.2 → 7.93 kJ/hr`)**.
4. **Complete 8-Model Whisper Scaling Curve (`74M` → `1.55B`):** Balanced `Whisper-Small` (`244M`, `7.64%` WER, `1,356 MiB`, `17.5×` RT) beat `Whisper-Medium` (`769M`, `16.26%`) cleanly; asymmetric encoder-heavy `Turbo` (32+4, `5.77%`, `25.1×` RT) and `Distil-v3.5` (32+2, `6.10%`, `35.0×` RT) strictly dominate balanced `Medium` and `Large-v3` on 6 GB GPUs.
5. **Iso-Size Edge Shootout (`Whisper-Base 74M` vs. `Moonshine-Base 61.5M`):** `Whisper-Base` (`11.95%` WER, `810 MiB`, `32.1×` RT) beat `Moonshine-Base` (`16.18%`) on pooled WER, `earnings_jargon` (`15.3%` vs `21.6%`), and `long_form_ts` (`5.1%` vs `14.1%`); **but `Moonshine-Base` used `2.8×` less GPU energy (`2.85` vs `8.09 kJ/hr`)**, half the power (`30.4 W` vs `70.5 W`), and crushed `Whisper-Base` on **`noisy_5db` (`31.7%` vs `50.4%`)**.
6. **Five-Way NVIDIA FastConformer Grand Slam:** Proved `Parakeet-TDT-0.6B-v3`'s `48.8%` overlap blank-collapse is specifically a v3 multilingual training regression (`TDT-v2` EN tied #1 at `3.57%`; `RNNT`/`CTC`/`Canary-AED` all scored `5.95%`); `Parakeet-CTC-0.6B` hits `6.42%` WER at **`145.3×` RT, `1.72 kJ/hr`, and `1.29 s` cold load (fastest of all 25 models)**.
7. **Iso-Size Conformer-CTC Proof (`Wav2Vec2-Conformer-RoPE 618M` vs. `Parakeet-CTC-0.6B 600M`):** Same parameter budget, same Conformer-CTC architecture — multi-domain training data scale accounts for the entire **`12.20 pp` (`3×`) WER leap (`18.62%` → `6.42%`)**.
8. **Meta `SeamlessM4T-v2-Large` (`w2v-BERT 2.0 + UnitY2`, `4,262 MiB`):** Tied #1 on `clean_read` (`0.88%`) and `telephone_8k` (`0.00%`) at `12.8×` RT, while exposing a classic greedy filler-token loop (`"#ah #oh #oh ... [×75]"`, `262%` WER on `jargon_00`).
9. **Pure-CTC Speed/Energy Champions (`Wav2Vec2-Large` vs. `HuBERT-Large`):** `257.0×` and `250.9×` RT (`14 s / audio hr`), **`1.19–1.21 kJ/hr`**, and the tightest P95 word-timestamp alignment (`652–727 ms`).
10. **Absolute Hardware Floor (`Moonshine-Tiny`, 27.1M):** Just **`600 MiB` VRAM** (`72 MiB` torch tensors) and **`27.6 W`** at **`46.8×` RT** (`2.15 kJ/hr`).

---

## 4. Practical Model Selection Guide for 6 GB GPUs (25-Model Verdict)

| Use Case | Best Model | Key Numbers |
| :--- | :--- | :--- |
| **Absolute Best Accuracy (All-Around & Noisy 5 dB)** | **`Qwen3-ASR-1.7B`** *(BF16)* | **`3.98%` WER**, `8.13%` 5 dB, `3.57%` overlap, `11.1×` RT, `5,306 MiB` |
| **Best Sub-2.5 GB Max-Accuracy / Enterprise Jargon** | **`Granite-Speech-3.3-2B`** *(NF4+LoRA)* | **`4.31%` WER** (#2), **`11.05%` jargon (#1)**, **`2,468 MiB` VRAM** |
| **Best 4.7B Open-Weights Multimodal Audio-LLM** | **`Voxtral-Mini-3B`** *(NF4)* | **`5.12%` WER** (#3), `12.20%` 5 dB (#2), `8.1×` RT, `4,132 MiB` |
| **Best High-Accuracy + High-Speed All-Rounder** | **`Canary-1B-v2`** *(CUDA ONNX)* | **`5.28%` WER** (#4), **`29.0×` RT**, `9.64 kJ/hr`, `2.45 s` load |
| **Best Sub-1.6 GB Production Workhorse & Word Timestamps** | **`Faster-Whisper-Turbo (CT2+VAD)`** | `6.42%` WER (`1.86%` long-form), **`38.6×` RT**, **`1,510 MiB`**, **`267 ms`** med word drift |
| **Best Speed-per-Accuracy Batch Monster** | **`Parakeet-CTC-0.6B`** *(or `RNNT`)* | `6.42%` WER at **`145.3×` RT / `1.72 kJ/hr` / `1.29 s` load** (`RNNT`: `6.18%` / `77.6×` RT) |
| **Best Lightweight Classic Whisper (`<1.4 GB` VRAM)** | **`Whisper-Small`** *(244M)* or **`Distil-Medium.en`** | `7.64%` WER (`1,356 MiB`) / `8.86%` at **`40.3×` RT (`1,410 MiB`)** |
| **Maximum Raw Speed & Lowest Energy / Tight P95 Alignment** | **`Wav2Vec2-Large-960h`** *(Pure CTC)* | **`257.0×` RT** (`14 s / audio hr`), **`1.19 kJ/hr`**, **`652 ms`** P95 word drift |
| **Ultra-Light Always-On Edge (`<=600 MiB` VRAM)** | **`Moonshine-Tiny`** *(27.1M)* | **`600 MiB` VRAM**, **`27.6 W`**, `46.8×` RT |
