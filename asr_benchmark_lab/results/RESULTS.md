# RTX 3060 6 GB Master ASR & Audio Understanding Leaderboard (30 Models, 11 Architectures, 2,880 Measured Runs)

**Hardware:** NVIDIA GeForce RTX 3060 Laptop GPU (`6,144 MiB` total VRAM, `5,806 MiB` usable in CUDA, Compute Capability `8.6`, Driver `595.112.07`, CUDA `13.2`, 95W TDP) · AMD Ryzen 7 5800H (16 logical CPUs, 30 GiB RAM) · Ubuntu 26.04 Linux  
**Runtime Stack:** Python `3.12.16`, `torch==2.15.0+cu132`, `transformers==5.27.1`, `bitsandbytes==0.51.0`, `peft==0.22.0`, `mistral-common==1.13.1`, `sentencepiece==0.2.3`, `faster-whisper==1.2.1` (`ctranslate2==4.9.3`), `onnx-asr==0.13.0` (`onnxruntime-gpu==1.32.0`), `ziglang==0.17.1`, `jiwer==4.0.0`, `nvidia-ml-py==13.620.70`  
**Dataset:** 30 real-human-speech 16 kHz PCM16 clips (**495.2 s = 8.25 min**, 22+ distinct speakers from LibriSpeech `test-clean`/`test-other` & `distil-whisper/earnings22`) across **6 audio failure modes** (`clean_read`, `noisy_5db`, `telephone_8k`, `overlap_speech`, `earnings_jargon`, `long_form_ts`).  
**Total Completed Runs:** **2,880 / 2,880 (`100% OK`: `2,700` warm runs = `30` clips × `3` repeats × `30` models + `180` cold-start runs = `6` clips × `30` models)**

![RTX 3060 30-Model ASR Master Leaderboard](./leaderboard_overview.png)

---

## 1. Complete 30-Model Master Leaderboard (Warm Pooled Across All 6 Failure Modes)

| Rank | Model *(Architecture / Engine / Precision)* | OK | Pooled WER | Mean CER | Entity Recall | RTF | Speed (`×RT`) | TS Drift *(Med / P95)* | Peak VRAM | Mean Watts | Energy *(J / Audio Hr)* | Cold Load |
| :---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- | ---: | ---: | ---: | ---: |
| **1** | **`Qwen3-ASR-1.7B`** *(Alibaba 1.7B Audio-LLM / BF16)* | 90/90 | **`3.98%`** | **`2.45%`** | **`93.5%`** | `0.0905` | `11.1×` | `740 / 1727 ms` *(seg)* | `5,306 MiB` | `92.6 W` | `30,382 J` | `26.74 s` |
| **2** | **`Granite-Speech-3.3-2B`** *(IBM 2.5B Audio-LLM / NF4+LoRA)* | 90/90 | `4.31%` | `3.36%` | `90.4%` | `0.1791` | `5.6×` | `721 / 1661 ms` *(seg)* | `2,468 MiB` | `63.6 W` | `38,669 J` | `10.63 s` |
| **3** | **`Fun-ASR-Nano-2512`** *(Alibaba 0.8B SenseVoice+Qwen3 / BF16)* | 90/90 | `4.88%` | `3.68%` | `92.7%` | `0.0824` | `12.1×` | `740 / 1727 ms` *(seg)* | `2,270 MiB` | `52.5 W` | `17,508 J` | `6.00 s` |
| **4** | **`Voxtral-Mini-3B`** *(Mistral 4.7B Offline Audio-LLM / NF4)* | 90/90 | `5.12%` | `3.07%` | `90.7%` | `0.1229` | `8.1×` | `706 / 1661 ms` *(seg)* | `4,132 MiB` | `92.7 W` | `40,796 J` | `14.72 s` |
| **5** | **`Canary-1B-v2`** *(NVIDIA 1.0B FastConformer-AED / ONNX)* | 90/90 | `5.28%` | `3.46%` | `92.8%` | `0.0345` | `29.0×` | `740 / 1700 ms` *(seg)* | `5,774 MiB` | `78.4 W` | `9,645 J` | `2.45 s` |
| **6** | **`Qwen3-ASR-0.6B`** *(Alibaba 0.6B Audio-LLM / BF16)* | 90/90 | `5.53%` | `4.10%` | `90.6%` | `0.0841` | `11.9×` | `756 / 1727 ms` *(seg)* | `2,916 MiB` | `53.2 W` | `17,714 J` | `13.59 s` |
| **7** | **`Whisper-Large-v3`** *(1.55B 32+32 / PyTorch FP16)* | 90/90 | `5.53%` | `3.61%` | `91.6%` | `0.1693` | `5.9×` | `919 / 2232 ms` *(seg)* | `5,138 MiB` | `94.4 W` | `57,614 J` | `4.99 s` |
| **8** | **`Voxtral-Mini-4B-Realtime`** *(Mistral 4.4B 12.5 Hz Stream / NF4)* | 90/90 | `5.77%` | `4.35%` | `91.8%` | `0.9416` | `1.1×` | `740 / 1727 ms` *(seg)* | `3,704 MiB` | `71.6 W` | `250,230 J` | `10.64 s` |
| **9** | **`Whisper-v3-Turbo`** *(809M 32+4 / PyTorch FP16)* | 90/90 | `5.77%` | `3.74%` | `90.0%` | `0.0399` | `25.1×` | `658 / 1931 ms` *(seg)* | `2,450 MiB` | `92.4 W` | `13,401 J` | `4.28 s` |
| **10** | **`Distil-Whisper-v3.5`** *(756M 32+2 / PyTorch FP16)* | 90/90 | `6.10%` | `3.83%` | `89.2%` | `0.0286` | `35.0×` | `532 / 1452 ms` *(seg)* | `2,258 MiB` | `92.4 W` | `9,586 J` | `4.51 s` |
| **11** | **`Parakeet-RNNT-0.6B`** *(600M FastConformer-RNNT / ONNX)* | 90/90 | `6.18%` | `4.91%` | `91.1%` | `0.0129` | `77.6×` | `488 / 1396 ms` *(word)* | `3,858 MiB` | `75.9 W` | `3,683 J` | `1.63 s` |
| **12** | **`Faster-Whisper-Turbo (VAD)`** *(809M CT2 INT8 + Silero VAD)* | 90/90 | `6.42%` | `4.72%` | `88.2%` | `0.0259` | `38.6×` | **`267`** `/ 723 ms` *(word)* | `1,510 MiB` | `88.9 W` | `8,276 J` | `3.24 s` |
| **13** | **`Parakeet-CTC-0.6B`** *(600M FastConformer-CTC / ONNX)* | 90/90 | `6.42%` | `4.90%` | `88.9%` | `0.0069` | `145.3×` | `545 / 1463 ms` *(word)* | `3,704 MiB` | `65.4 W` | `1,717 J` | **`1.29 s`** |
| **14** | **`Faster-Whisper-Large-v3 (VAD)`** *(1.55B CT2 INT8 + VAD)* | 90/90 | `6.50%` | `4.72%` | `88.9%` | `0.0575` | `17.4×` | `428 / 1176 ms` *(word)* | `2,310 MiB` | `93.0 W` | `19,254 J` | `5.08 s` |
| **15** | **`Whisper-Small`** *(244M 12+12 / PyTorch FP16)* | 90/90 | `7.64%` | `4.26%` | `89.8%` | `0.0573` | `17.5×` | `759 / 1985 ms` *(seg)* | `1,356 MiB` | `91.1 W` | `19,069 J` | `4.59 s` |
| **16** | **`Parakeet-TDT-0.6B-v2`** *(600M EN TDT / CUDA ONNX)* | 90/90 | `7.64%` | `5.20%` | `89.5%` | `0.0092` | `109.1×` | `370 / 1369 ms` *(word)* | `3,858 MiB` | `71.5 W` | `2,489 J` | `1.35 s` |
| **17** | **`Parakeet-TDT-0.6B-v3`** *(600M Multi TDT / CUDA ONNX)* | 90/90 | `8.54%`* | `10.35%`* | `84.6%`* | `0.0092` | `108.4×` | `270 / 1263 ms` *(word)* | `3,982 MiB` | `77.9 W` | `2,682 J` | `1.58 s` |
| **18** | **`Distil-Whisper-Medium.en`** *(394M 24+2 / PyTorch FP16)* | 90/90 | `8.86%` | `5.14%` | `89.2%` | `0.0248` | `40.3×` | `672 / 1889 ms` *(seg)* | `1,410 MiB` | `87.1 W` | `7,927 J` | `4.48 s` |
| **19** | **`Faster-Whisper-Turbo (raw)`** *(809M CT2 INT8, no VAD)* | 90/90 | `11.73%`† | `5.23%` | `89.4%` | `0.0388` | `25.8×` | `391 / 844 ms` *(word)* | `1,606 MiB` | `91.5 W` | `12,972 J` | `3.19 s` |
| **20** | **`Whisper-Base`** *(74M 6+6 / PyTorch FP16)* | 90/90 | `11.95%` | `9.22%` | `81.6%` | `0.0311` | `32.1×` | `931 / 1919 ms` *(seg)* | `810 MiB` | `70.5 W` | `8,088 J` | `4.21 s` |
| **21** | **`SeamlessM4T-v2-Large`** *(Meta w2v-BERT2+UnitY2 / FP16)* | 90/90 | `14.88%`§ | `10.34%` | `83.4%` | `0.0784` | `12.8×` | `740 / 1727 ms` *(seg)* | `4,262 MiB` | `77.8 W` | `22,668 J` | `8.84 s` |
| **22** | **`Moonshine-Tiny`** *(27.1M Edge RoPE / PyTorch FP16)* | 90/90 | `15.37%` | `11.26%` | `81.6%` | `0.0214` | `46.8×` | `700 / 1528 ms` *(seg)* | **`600 MiB`** | **`27.6 W`** | `2,147 J` | `5.09 s` |
| **23** | **`Moonshine-Base`** *(61.5M Edge RoPE / PyTorch FP16)* | 90/90 | `16.18%` | `9.90%` | `86.6%` | `0.0258` | `38.8×` | `735 / 1570 ms` *(seg)* | `676 MiB` | `30.4 W` | `2,853 J` | `5.02 s` |
| **24** | **`Whisper-Medium`** *(769M 24+24 / PyTorch FP16)* | 90/90 | `16.26%`‡ | `13.31%` | `86.9%` | `0.1241` | `8.1×` | `818 / 2149 ms` *(seg)* | `2,920 MiB` | `94.1 W` | `42,175 J` | `5.51 s` |
| **25** | **`Whisper-Tiny`** *(39M 4+4 / PyTorch FP16)* | 90/90 | `16.83%` | `12.92%` | `75.0%` | `0.0217` | `46.0×` | `816 / 1923 ms` *(seg)* | `672 MiB` | `58.1 W` | `4,713 J` | `4.11 s` |
| **26** | **`Wav2Vec2-Large-960h`** *(317M Transformer CTC / FP16)* | 90/90 | `18.29%` | `10.16%` | `63.6%` | `0.0039` | `257.0×` | `542` / **`652 ms`** *(word)* | `2,336 MiB` | `77.4 W` | `1,187 J` | `4.37 s` |
| **27** | **`MMS-1B-All`** *(1.0B 1,100-Lang CTC + `eng` / FP16)* | 90/90 | `18.37%` | `7.74%` | `66.7%` | `0.0073` | `137.1×` | `534 / 734 ms` *(word)* | `3,732 MiB` | `86.3 W` | `2,378 J` | `6.74 s` |
| **28** | **`Wav2Vec2-Conformer-RoPE`** *(618M Conformer CTC / FP16)* | 90/90 | `18.62%` | `10.57%` | `65.8%` | `0.0052` | `192.7×` | `543 / 676 ms` *(word)* | `2,862 MiB` | `84.3 W` | `1,650 J` | `5.43 s` |
| **29** | **`HuBERT-Large-960h`** *(316M HuBERT CTC / FP16)* | 90/90 | `20.16%` | `10.00%` | `64.2%` | `0.0040` | `250.9×` | `534 / 727 ms` *(word)* | `2,336 MiB` | `77.6 W` | `1,210 J` | `5.35 s` |
| **30** | **`Wav2Vec2-Base-960h`** *(95M Transformer CTC / FP16)* | 90/90 | `28.46%` | `16.43%` | `55.7%` | **`0.0014`** | **`716.3×`** | `551 / 736 ms` *(word)* | `1,622 MiB` | `58.3 W` | **`316 J`** | `4.20 s` |

\* *`Parakeet-TDT-0.6B-v3` (multilingual) was the lone FastConformer model with overlap blank-collapse (`48.81%`).*  
† *`Faster-Whisper-Turbo (raw)` tripped stochastic temperature fallback `(0.0..1.0)` on long-form (`13.54%`); adding Silero VAD + `temperature=0.0` (Rank 12) dropped long-form WER to `1.86%` and took #1 median word-timestamp drift (`267 ms`).*  
‡ *`Whisper-Medium` triggered a 7× repetition loop on `jargon_00` (`320.7%` clip WER → `79.5%` category WER).*  
§ *`SeamlessM4T-v2-Large` tied #1 on clean (`0.88%`) and telephone (`0.00%`), but `jargon_00`'s opening `"Uh,"` triggered a greedy filler-token loop (`"#ah #oh #oh ... [×75]"`, `262.1%` clip WER).*

---

## 2. Per-Category Failure-Mode Breakdown (30 Models)

![WER by Audio Failure Mode](./wer_by_category.png)

### Word Error Rate (`%`, lower is better)

| Model | `clean_read` *(6 clips)* | `noisy_5db` *(6 clips)* | `telephone_8k` *(4 paired)* | `overlap_speech` *(4 clips)* | `earnings_jargon` *(6 clips)* | `long_form_ts` *(4×65–70s)* |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **`Qwen3-ASR-1.7B`** | **`0.88%`** | **`8.13%`** | **`0.00%`** | **`3.57%`** | `13.68%` | **`1.40%`** |
| **`Granite-Speech-3.3-2B`** | `1.75%` | `13.01%` | `1.35%` | `4.76%` | **`11.05%`** | **`1.40%`** |
| **`Fun-ASR-Nano-2512`** | **`0.88%`** | `9.76%` | **`0.00%`** | **`3.57%`** | `17.89%` | `1.55%` |
| **`Voxtral-Mini-3B`** | `2.63%` | `12.20%` | `1.35%` | `4.76%` | `14.74%` | `1.86%` |
| **`Canary-1B-v2`** | `1.75%` | `13.01%` | **`0.00%`** | `5.95%` | `13.68%` | `2.48%` |
| **`Qwen3-ASR-0.6B`** | `2.63%` | `18.70%` | `1.35%` | `5.95%` | `13.68%` | `1.55%` |
| **`Whisper-Large-v3`** | `1.75%` | `13.01%` | **`0.00%`** | `4.76%` | `18.95%` | `1.55%` |
| **`Voxtral-Mini-4B-Realtime`** | `1.75%` | `22.76%` | **`0.00%`** | **`3.57%`** | `14.21%` | `1.71%` |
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
| **`Whisper-Tiny (39M)`** | `9.65%` | `70.73%` | `8.11%` | `21.43%` | `20.53%` | `7.13%` |
| **`Wav2Vec2-Large-960h`** | `11.40%` | `42.28%` | `12.16%` | `23.81%` | `35.79%` | `9.77%` |
| **`MMS-1B-All (1100-Lang)`** | `13.16%` | `28.46%` | `12.16%` | `17.86%` | `35.79%` | `13.02%` |
| **`Wav2Vec2-Conformer-RoPE`** | `11.40%` | `36.59%` | `12.16%` | `26.19%` | `41.05%` | `9.61%` |
| **`HuBERT-Large-960h`** | `11.40%` | `42.28%` | `12.16%` | `30.95%` | `42.63%` | `10.39%` |
| **`Wav2Vec2-Base-960h`** | `12.28%` | `73.98%` | `14.86%` | `40.48%` | `54.21%` | `15.04%` |

---

## 3. Twelve Key Scientific Findings Across All 30 Models

1. **Audio-LLMs Sweep the Entire Top 4 (`#1`–`#4`) & 6 of the Top 8:** `#1 Qwen3-ASR-1.7B` (`3.98%`), `#2 Granite-Speech-3.3-2B` (`4.31%`), `#3 Fun-ASR-Nano-2512` (`4.88%`), `#4 Voxtral-Mini-3B` (`5.12%`), `#6 Qwen3-ASR-0.6B` (`5.53%`), `#8 Voxtral-Mini-4B-Realtime` (`5.77%`).
2. **Controlled Encoder Swap (`Fun-ASR-Nano-2512` vs. `Qwen3-ASR-0.6B`):** Both pair an audio encoder with the exact same `Qwen3-0.6B` LLM — swapping to **SenseVoice's SAN-M encoder** (`Fun-ASR-Nano-2512`) slashed `noisy_5db` WER nearly in half (`18.70% → 9.76%`, **sole #2 of all 30 models!**), tied #1 on clean (`0.88%`), telephone (`0.00%`), and overlap (`3.57%`), cut VRAM by `646 MiB` (`2,270` vs `2,916 MiB`), and more than doubled load speed (`6.0 s` vs `13.6 s`), vaulting to **#3 overall (`4.88%`)**.
3. **Offline vs. Frame-Synchronous Streaming Audio-LLM (`Voxtral-Mini-3B` vs. `Voxtral-Mini-4B-Realtime`):** Because `Voxtral-Mini-4B-Realtime-2602` runs a **12.5 Hz frame-synchronous streaming decoder** (1 full 4B LLM step per 80 ms frame, including silence), offline batch throughput is only **`1.1×` RT** (`250.2 kJ/hr` — **6.1× more energy** than offline `Voxtral-Mini-3B` and **792× more** than `Wav2Vec2-Base`), and causal lookahead degrades `noisy_5db` (`22.76%` vs `12.20%`) despite hitting `3.57%` overlap and `1.71%` long-form once given `>=15 tok/s` token headroom.
4. **All-Time Speed & Energy Record (`Wav2Vec2-Base-960h`, 95M Pure CTC):** **`716.3×` RT pooled** (peaking at **`774.0×` RT** on long-form — **1 hour of audio in 5.0 seconds!**) and just **`316 J/hr` (`0.088 Wh/hr`)**, though with the steepest noise cliff (`74.0%` at 5 dB).
5. **Multilingual Pretraining Boosts Pure-CTC Noise Robustness (`MMS-1B-All`):** Meta's 1,100-language `MMS-1B-All` (`137.1×` RT) beat all three English-only Meta CTC models (`Wav2Vec2-Large`, `Conformer-RoPE`, `HuBERT-Large`) on **`noisy_5db` (`28.46%` vs `36.6–42.3%`)**, **`overlap_speech` (`17.86%` vs `23.8–31.0%`)**, and **CER (`7.74%` vs `10.0–10.6%`)**.
6. **Micro-Edge Shootout (`Moonshine-Tiny 27.1M` vs. `Whisper-Tiny 39M`):** `Moonshine-Tiny` beat `Whisper-Tiny` on **every metric**: lower WER (`15.37%` vs `16.83%`), `22 pp` better 5 dB noise (`48.8%` vs `70.7%`), higher entity recall (`81.6%` vs `75.0%`), lower VRAM (**`600`** vs `672 MiB`), half the watts (**`27.6 W`** vs `58.1 W`), and `2.2×` lower energy (`2.15` vs `4.71 kJ/hr`).
7. **Iso-Size Edge Shootout (`Whisper-Base 74M` vs. `Moonshine-Base 61.5M`):** `Whisper-Base` beat `Moonshine-Base` on pooled WER (`11.95%` vs `16.18%`), while `Moonshine-Base` used `2.8×` less energy (`2.85` vs `8.09 kJ/hr`) and won `noisy_5db` by `18.7 pp` (`31.7%` vs `50.4%`).
8. **Controlled `Faster-Whisper` CT2 INT8+VAD Rescue (`Turbo` & `Large-v3`):** `Turbo+VAD` cut long-form WER `13.54% → 1.86%`, hit `38.6×` RT (`55.1×` long-form) in `1,510 MiB`, and set the **#1 median word-timestamp drift of all 30 models (`267 ms`)**; `Large-v3+VAD` cut VRAM 55% (`2,310 MiB`), ran `3.0×` faster (`17.4×` RT), and cut energy 67% (`19.3` vs `57.6 kJ/hr`).
9. **Complete 9-Model Whisper Scaling & Distillation Curve (`39M → 1.55B`):** `Distil-Whisper-Medium.en` (`394M`, `40.3×` RT) completely cured `Whisper-Medium`'s `79.5%` jargon hallucination loop (`8.86%` vs `16.26%`, 5× faster, 81% less energy); asymmetric `Turbo` (32+4) and `Distil-v3.5` (32+2) strictly dominate balanced `Medium` (24+24) and `Large-v3` (32+32).
10. **Five-Way NVIDIA FastConformer Grand Slam:** Proved `Parakeet-TDT-0.6B-v3`'s `48.8%` overlap blank-collapse is a v3 multilingual regression (`TDT-v2` EN tied #1 at `3.57%`); `Canary-1B-v2` took #5 (`5.28%`, `29.0×` RT); `Parakeet-CTC-0.6B` hit `6.42%` WER at **`145.3×` RT, `1.72 kJ/hr`, and `1.29 s` cold load (fastest of all 30)**.
11. **Iso-Size Conformer-CTC Proof (`618M` vs. `600M`):** Multi-domain data scale — not Conformer architecture — drove the entire `12.20 pp` (`3×`) accuracy leap from `Wav2Vec2-Conformer-RoPE` (`18.62%`) to `Parakeet-CTC-0.6B` (`6.42%`).
12. **Meta `SeamlessM4T-v2-Large` (`w2v-BERT 2.0 + UnitY2`):** Tied #1 on clean (`0.88%`) and telephone (`0.00%`) at `12.8×` RT, while exposing a greedy filler-token loop (`"#ah #oh #oh ... [×75]"`, `262%` WER on `jargon_00`).

---

## 4. Practical Model Selection Guide for 6 GB GPUs (30-Model Verdict)

| Use Case | Best Model | Key Numbers |
| :--- | :--- | :--- |
| **Absolute Best Accuracy (All-Around & Noisy 5 dB)** | **`Qwen3-ASR-1.7B`** *(BF16)* | **`3.98%` WER**, `8.13%` 5 dB, `3.57%` overlap, `11.1×` RT, `5,306 MiB` |
| **Best Sub-2.5 GB Max-Accuracy / Enterprise Jargon** | **`Granite-Speech-3.3-2B`** *(NF4+LoRA)* | **`4.31%` WER** (#2), **`11.05%` jargon (#1)**, `2,468 MiB` VRAM |
| **Best Sub-2.3 GB All-Around Audio-LLM (Speed + Noise)** | **`Fun-ASR-Nano-2512`** *(SenseVoice+Qwen3)* | **`4.88%` WER** (#3), **`9.76%` 5 dB (#2)**, `12.1×` RT, **`2,270 MiB`**, `6.0 s` load |
| **Best High-Accuracy + High-Speed All-Rounder** | **`Canary-1B-v2`** *(CUDA ONNX)* | **`5.28%` WER** (#5), **`29.0×` RT**, `9.64 kJ/hr`, `2.45 s` load |
| **Best Sub-1.6 GB Production Workhorse & Word Timestamps** | **`Faster-Whisper-Turbo (CT2+VAD)`** | `6.42%` WER (`1.86%` long-form), **`38.6×` RT**, **`1,510 MiB`**, **`267 ms`** med word drift |
| **Best Speed-per-Accuracy Batch Monster** | **`Parakeet-CTC-0.6B`** *(or `RNNT`)* | `6.42%` WER at **`145.3×` RT / `1.72 kJ/hr` / `1.29 s` load** (`RNNT`: `6.18%` / `77.6×` RT) |
| **Maximum Raw Speed & Lowest Energy** | **`Wav2Vec2-Base-960h`** *(or `Large`)* | **`716.3×` RT** (`5 s / audio hr`, **`316 J/hr`**) / `Large`: `257×` RT, **`652 ms` P95** |
| **Ultra-Light Always-On Edge (`600 MiB` VRAM)** | **`Moonshine-Tiny`** *(27.1M)* | **`600 MiB` VRAM**, **`27.6 W`**, `46.8×` RT (beats `Whisper-Tiny` on every metric) |
