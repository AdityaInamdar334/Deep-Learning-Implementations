# RTX 3060 6 GB Master ASR Leaderboard Summary (30 Models)

## Overall Leaderboard (Warm Pooled Across All 6 Categories)

| Model | OK | WER (%) | CER (%) | Entity Recall (%) | RTF | Speed (xRT) | TS Drift (ms) | Peak VRAM (MiB) | Watts | J / Audio Hr | Cold Load (s) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Qwen3-ASR-1.7B (Audio-LLM BF16)** | 90/90 | 3.98 | 2.45 | 93.5 | 0.0905 | 11.1x | 740 (segment) | 5306 | 92.6 | 30382 | 26.74 |
| **Granite-Speech-3.3-2B (Audio-LLM NF4)** | 90/90 | 4.31 | 3.36 | 90.4 | 0.1791 | 5.6x | 721 (segment) | 2468 | 63.6 | 38669 | 10.63 |
| **Fun-ASR-Nano-2512 (SenseVoice+Qwen3)** | 90/90 | 4.88 | 3.68 | 92.7 | 0.0824 | 12.1x | 740 (segment) | 2270 | 52.5 | 17508 | 6.00 |
| **Voxtral-Mini-3B (2507 Audio-LLM NF4)** | 90/90 | 5.12 | 3.07 | 90.7 | 0.1229 | 8.1x | 706 (segment) | 4132 | 92.7 | 40796 | 14.72 |
| **Canary-1B-v2 (FastConformer-AED ONNX)** | 90/90 | 5.28 | 3.46 | 92.8 | 0.0345 | 29.0x | 740 (segment) | 5774 | 78.4 | 9645 | 2.45 |
| **Qwen3-ASR-0.6B (Audio-LLM BF16)** | 90/90 | 5.53 | 4.10 | 90.6 | 0.0841 | 11.9x | 756 (segment) | 2916 | 53.2 | 17714 | 13.59 |
| **Whisper-Large-v3 (1.55B PyTorch FP16)** | 90/90 | 5.53 | 3.61 | 91.6 | 0.1693 | 5.9x | 919 (segment) | 5138 | 94.4 | 57614 | 4.99 |
| **Voxtral-Mini-4B-Realtime (2602 NF4)** | 90/90 | 5.77 | 4.35 | 91.8 | 0.9416 | 1.1x | 740 (segment) | 3704 | 71.6 | 250230 | 10.64 |
| **Whisper-v3-Turbo (809M PyTorch FP16)** | 90/90 | 5.77 | 3.74 | 90.0 | 0.0399 | 25.1x | 658 (segment) | 2450 | 92.4 | 13401 | 4.28 |
| **Distil-Whisper-v3.5 (756M PyTorch FP16)** | 90/90 | 6.10 | 3.83 | 89.2 | 0.0286 | 35.0x | 532 (segment) | 2258 | 92.4 | 9586 | 4.51 |
| **Parakeet-RNNT-0.6B (RNN-T CUDA ONNX)** | 90/90 | 6.18 | 4.91 | 91.1 | 0.0129 | 77.6x | 488 (word) | 3858 | 75.9 | 3683 | 1.63 |
| **Faster-Whisper-Turbo (CT2 INT8+VAD)** | 90/90 | 6.42 | 4.72 | 88.2 | 0.0259 | 38.6x | 267 (word) | 1510 | 88.9 | 8276 | 3.24 |
| **Parakeet-CTC-0.6B (CTC CUDA ONNX)** | 90/90 | 6.42 | 4.90 | 88.9 | 0.0069 | 145.3x | 545 (word) | 3704 | 65.4 | 1717 | 1.29 |
| **Faster-Whisper-Large-v3 (CT2 INT8+VAD)** | 90/90 | 6.50 | 4.72 | 88.9 | 0.0575 | 17.4x | 428 (word) | 2310 | 93.0 | 19254 | 5.08 |
| **Whisper-Small (244M 12+12 FP16)** | 90/90 | 7.64 | 4.26 | 89.8 | 0.0573 | 17.5x | 759 (segment) | 1356 | 91.1 | 19069 | 4.59 |
| **Parakeet-TDT-0.6B-v2 (EN CUDA ONNX)** | 90/90 | 7.64 | 5.20 | 89.5 | 0.0092 | 109.1x | 370 (word) | 3858 | 71.5 | 2489 | 1.35 |
| **Parakeet-TDT-0.6B-v3 (Multi CUDA ONNX)** | 90/90 | 8.54 | 10.35 | 84.6 | 0.0092 | 108.4x | 270 (word) | 3982 | 77.9 | 2682 | 1.58 |
| **Distil-Whisper-Medium.en (394M FP16)** | 90/90 | 8.86 | 5.14 | 89.2 | 0.0248 | 40.3x | 672 (segment) | 1410 | 87.1 | 7927 | 4.48 |
| **Faster-Whisper-Turbo (CT2 INT8 raw)** | 90/90 | 11.73 | 5.23 | 89.4 | 0.0388 | 25.8x | 391 (word) | 1606 | 91.5 | 12972 | 3.19 |
| **Whisper-Base (74M 6+6 FP16)** | 90/90 | 11.95 | 9.22 | 81.6 | 0.0311 | 32.1x | 931 (segment) | 810 | 70.5 | 8088 | 4.21 |
| **SeamlessM4T-v2-Large (w2v-BERT2 FP16)** | 90/90 | 14.88 | 10.34 | 83.4 | 0.0784 | 12.8x | 740 (segment) | 4262 | 77.8 | 22668 | 8.84 |
| **Moonshine-Tiny (27.1M FP16)** | 90/90 | 15.37 | 11.26 | 81.6 | 0.0214 | 46.8x | 700 (segment) | 600 | 27.6 | 2147 | 5.09 |
| **Moonshine-Base (61.5M FP16)** | 90/90 | 16.18 | 9.90 | 86.6 | 0.0258 | 38.8x | 735 (segment) | 676 | 30.4 | 2853 | 5.02 |
| **Whisper-Medium (769M 24+24 FP16)** | 90/90 | 16.26 | 13.31 | 86.9 | 0.1241 | 8.1x | 818 (segment) | 2920 | 94.1 | 42175 | 5.51 |
| **Whisper-Tiny (39M 4+4 FP16)** | 90/90 | 16.83 | 12.92 | 75.0 | 0.0217 | 46.0x | 816 (segment) | 672 | 58.1 | 4713 | 4.11 |
| **Wav2Vec2-Large-960h (317M CTC FP16)** | 90/90 | 18.29 | 10.16 | 63.6 | 0.0039 | 257.0x | 542 (word) | 2336 | 77.4 | 1187 | 4.37 |
| **MMS-1B-All (1.0B 1100-Lang CTC FP16)** | 90/90 | 18.37 | 7.74 | 66.7 | 0.0073 | 137.1x | 534 (word) | 3732 | 86.3 | 2378 | 6.74 |
| **Wav2Vec2-Conformer-RoPE (618M CTC)** | 90/90 | 18.62 | 10.57 | 65.8 | 0.0052 | 192.7x | 543 (word) | 2862 | 84.3 | 1650 | 5.43 |
| **HuBERT-Large-960h (316M CTC FP16)** | 90/90 | 20.16 | 10.00 | 64.2 | 0.0040 | 250.9x | 534 (word) | 2336 | 77.6 | 1210 | 5.35 |
| **Wav2Vec2-Base-960h (95M CTC FP16)** | 90/90 | 28.46 | 16.43 | 55.7 | 0.0014 | 716.3x | 551 (word) | 1622 | 58.3 | 316 | 4.20 |

## Per-Category WER (%) Breakdown

| Model | `clean_read` | `noisy_5db` | `telephone_8k` | `overlap_speech` | `earnings_jargon` | `long_form_ts` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Qwen3-ASR-1.7B (Audio-LLM BF16)** | 0.88 | 8.13 | 0.00 | 3.57 | 13.68 | 1.40 |
| **Granite-Speech-3.3-2B (Audio-LLM NF4)** | 1.75 | 13.01 | 1.35 | 4.76 | 11.05 | 1.40 |
| **Fun-ASR-Nano-2512 (SenseVoice+Qwen3)** | 0.88 | 9.76 | 0.00 | 3.57 | 17.89 | 1.55 |
| **Voxtral-Mini-3B (2507 Audio-LLM NF4)** | 2.63 | 12.20 | 1.35 | 4.76 | 14.74 | 1.86 |
| **Canary-1B-v2 (FastConformer-AED ONNX)** | 1.75 | 13.01 | 0.00 | 5.95 | 13.68 | 2.48 |
| **Qwen3-ASR-0.6B (Audio-LLM BF16)** | 2.63 | 18.70 | 1.35 | 5.95 | 13.68 | 1.55 |
| **Whisper-Large-v3 (1.55B PyTorch FP16)** | 1.75 | 13.01 | 0.00 | 4.76 | 18.95 | 1.55 |
| **Voxtral-Mini-4B-Realtime (2602 NF4)** | 1.75 | 22.76 | 0.00 | 3.57 | 14.21 | 1.71 |
| **Whisper-v3-Turbo (809M PyTorch FP16)** | 2.63 | 13.82 | 0.00 | 5.95 | 15.79 | 2.48 |
| **Distil-Whisper-v3.5 (756M PyTorch FP16)** | 2.63 | 14.63 | 2.70 | 7.14 | 15.79 | 2.48 |
| **Parakeet-RNNT-0.6B (RNN-T CUDA ONNX)** | 0.88 | 13.82 | 0.00 | 5.95 | 19.47 | 2.48 |
| **Faster-Whisper-Turbo (CT2 INT8+VAD)** | 1.75 | 17.89 | 1.35 | 4.76 | 20.00 | 1.86 |
| **Parakeet-CTC-0.6B (CTC CUDA ONNX)** | 1.75 | 17.89 | 1.35 | 5.95 | 18.95 | 2.02 |
| **Faster-Whisper-Large-v3 (CT2 INT8+VAD)** | 0.88 | 18.70 | 0.00 | 4.76 | 21.05 | 1.86 |
| **Whisper-Small (244M 12+12 FP16)** | 3.51 | 16.26 | 2.70 | 9.52 | 16.32 | 4.50 |
| **Parakeet-TDT-0.6B-v2 (EN CUDA ONNX)** | 0.88 | 14.63 | 0.00 | 3.57 | 16.84 | 6.20 |
| **Parakeet-TDT-0.6B-v3 (Multi CUDA ONNX)** | 1.75 | 11.38 | 0.00 | 48.81 | 18.42 | 2.02 |
| **Distil-Whisper-Medium.en (394M FP16)** | 3.51 | 24.39 | 2.70 | 5.95 | 14.21 | 6.36 |
| **Faster-Whisper-Turbo (CT2 INT8 raw)** | 1.75 | 15.45 | 1.35 | 5.95 | 15.79 | 13.54 |
| **Whisper-Base (74M 6+6 FP16)** | 5.26 | 50.41 | 5.41 | 15.48 | 15.26 | 5.12 |
| **SeamlessM4T-v2-Large (w2v-BERT2 FP16)** | 0.88 | 24.39 | 0.00 | 5.95 | 67.37 | 2.95 |
| **Moonshine-Tiny (27.1M FP16)** | 7.02 | 48.78 | 6.76 | 22.62 | 26.32 | 7.29 |
| **Moonshine-Base (61.5M FP16)** | 5.26 | 31.71 | 8.11 | 19.05 | 21.58 | 14.11 |
| **Whisper-Medium (769M 24+24 FP16)** | 2.63 | 17.07 | 1.35 | 5.95 | 79.47 | 2.95 |
| **Whisper-Tiny (39M 4+4 FP16)** | 9.65 | 70.73 | 8.11 | 21.43 | 20.53 | 7.13 |
| **Wav2Vec2-Large-960h (317M CTC FP16)** | 11.40 | 42.28 | 12.16 | 23.81 | 35.79 | 9.77 |
| **MMS-1B-All (1.0B 1100-Lang CTC FP16)** | 13.16 | 28.46 | 12.16 | 17.86 | 35.79 | 13.02 |
| **Wav2Vec2-Conformer-RoPE (618M CTC)** | 11.40 | 36.59 | 12.16 | 26.19 | 41.05 | 9.61 |
| **HuBERT-Large-960h (316M CTC FP16)** | 11.40 | 42.28 | 12.16 | 30.95 | 42.63 | 10.39 |
| **Wav2Vec2-Base-960h (95M CTC FP16)** | 12.28 | 73.98 | 14.86 | 40.48 | 54.21 | 15.04 |

## Per-Category Speed (x Real-Time) Breakdown

| Model | `clean_read` | `noisy_5db` | `telephone_8k` | `overlap_speech` | `earnings_jargon` | `long_form_ts` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Wav2Vec2-Base-960h (95M CTC FP16)** | 589.0x | 644.2x | 625.5x | 641.8x | 749.6x | 774.0x |
| **Wav2Vec2-Large-960h (317M CTC FP16)** | 263.3x | 276.2x | 262.1x | 275.2x | 243.8x | 254.1x |
| **HuBERT-Large-960h (316M CTC FP16)** | 254.5x | 267.3x | 254.7x | 267.8x | 237.1x | 249.3x |
| **Wav2Vec2-Conformer-RoPE (618M CTC)** | 147.5x | 189.0x | 180.1x | 180.8x | 196.5x | 206.4x |
| **Parakeet-CTC-0.6B (CTC CUDA ONNX)** | 109.9x | 104.9x | 98.6x | 93.4x | 143.9x | 191.4x |
| **MMS-1B-All (1.0B 1100-Lang CTC FP16)** | 127.3x | 132.8x | 127.7x | 133.9x | 133.6x | 142.5x |
| **Parakeet-TDT-0.6B-v2 (EN CUDA ONNX)** | 88.6x | 84.4x | 78.9x | 77.4x | 104.7x | 134.9x |
| **Parakeet-TDT-0.6B-v3 (Multi CUDA ONNX)** | 88.2x | 82.9x | 80.6x | 77.2x | 106.9x | 132.4x |
| **Parakeet-RNNT-0.6B (RNN-T CUDA ONNX)** | 66.6x | 65.7x | 60.8x | 60.4x | 77.4x | 88.5x |
| **Moonshine-Tiny (27.1M FP16)** | 44.3x | 41.7x | 42.0x | 42.1x | 41.8x | 51.4x |
| **Whisper-Tiny (39M 4+4 FP16)** | 45.6x | 42.8x | 46.3x | 40.9x | 54.9x | 45.3x |
| **Distil-Whisper-Medium.en (394M FP16)** | 35.4x | 35.7x | 35.1x | 32.7x | 45.7x | 42.8x |
| **Moonshine-Base (61.5M FP16)** | 34.3x | 34.9x | 32.4x | 33.2x | 35.0x | 43.6x |
| **Faster-Whisper-Turbo (CT2 INT8+VAD)** | 25.9x | 27.2x | 25.5x | 23.5x | 37.1x | 55.1x |
| **Distil-Whisper-v3.5 (756M PyTorch FP16)** | 27.6x | 29.0x | 27.6x | 25.3x | 36.3x | 40.9x |
| **Whisper-Base (74M 6+6 FP16)** | 31.3x | 31.6x | 31.8x | 29.2x | 38.8x | 31.3x |
| **Canary-1B-v2 (FastConformer-AED ONNX)** | 29.4x | 30.4x | 27.4x | 28.2x | 30.3x | 28.7x |
| **Faster-Whisper-Turbo (CT2 INT8 raw)** | 27.0x | 28.6x | 26.6x | 24.6x | 39.0x | 23.1x |
| **Whisper-v3-Turbo (809M PyTorch FP16)** | 22.3x | 22.8x | 23.4x | 20.0x | 29.0x | 26.1x |
| **Whisper-Small (244M 12+12 FP16)** | 17.2x | 17.3x | 17.2x | 16.0x | 20.4x | 17.1x |
| **Faster-Whisper-Large-v3 (CT2 INT8+VAD)** | 12.4x | 13.9x | 11.8x | 11.0x | 18.3x | 22.1x |
| **SeamlessM4T-v2-Large (w2v-BERT2 FP16)** | 11.1x | 11.5x | 10.5x | 10.6x | 10.1x | 15.2x |
| **Fun-ASR-Nano-2512 (SenseVoice+Qwen3)** | 11.1x | 11.2x | 11.1x | 10.5x | 12.5x | 12.8x |
| **Qwen3-ASR-0.6B (Audio-LLM BF16)** | 10.9x | 11.1x | 10.6x | 9.9x | 11.6x | 12.8x |
| **Qwen3-ASR-1.7B (Audio-LLM BF16)** | 10.2x | 10.2x | 10.1x | 8.9x | 11.0x | 11.9x |
| **Voxtral-Mini-3B (2507 Audio-LLM NF4)** | 6.9x | 7.0x | 6.7x | 6.1x | 7.8x | 9.4x |
| **Whisper-Medium (769M 24+24 FP16)** | 8.4x | 8.5x | 8.4x | 7.8x | 7.8x | 8.0x |
| **Whisper-Large-v3 (1.55B PyTorch FP16)** | 5.0x | 5.7x | 5.7x | 5.2x | 6.9x | 6.0x |
| **Granite-Speech-3.3-2B (Audio-LLM NF4)** | 5.2x | 5.4x | 4.8x | 4.8x | 5.6x | 5.9x |
| **Voxtral-Mini-4B-Realtime (2602 NF4)** | 1.0x | 1.0x | 1.0x | 1.0x | 1.1x | 1.1x |
