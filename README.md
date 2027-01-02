# Deep Learning & AI Research Labs

**Reproducible implementations, controlled hardware benchmarks, and engineering notes across modern AI.**

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/Framework-PyTorch-EE4C2C.svg)](https://pytorch.org/)
[![Labs](https://img.shields.io/badge/Research%20Labs-193-238636.svg)](#research-labs)
[![Hardware](https://img.shields.io/badge/Measured%20on-RTX%203060%206%20GB-76B900.svg)](#flagship-rtx-3060-6-gb-benchmarks)

This monorepo collects runnable companion code for technical writing on **deep learning foundations, local GPU benchmarking, AI agents, and applied research**. Each lab tests a concrete hypothesis with a clean implementation, controlled baselines, saved machine-readable artifacts, and an honest discussion of failure modes.

Most smaller labs are **independent educational implementations** designed to make research ideas **understandable, executable, and testable** on consumer hardware—not official reproductions of large-scale paper scores.

## Quick navigation

- [Flagship RTX 3060 6 GB benchmarks](#flagship-rtx-3060-6-gb-benchmarks)
- [Start here: 3-lab foundations path](#start-here-for-a-three-lab-learning-path)
- [Research labs (173 total)](#research-labs)
  - [Hardware benchmarks & leaderboards (OCR, ASR & RAG)](#hardware-benchmarks-and-leaderboards-ocr-asr-and-rag)
  - [AI agents, safety, evaluation & systems](#ai-agents-safety-and-systems)
  - [Model architectures & representation learning](#model-architectures-and-representation-learning)
  - [Learning, memory & forecasting](#learning-memory-and-forecasting)
  - [Math, physics, quantum systems & scientific computing](#physics-quantum-systems-and-scientific-computing)
- [Getting started](#getting-started)
- [How the experiments are designed](#how-the-experiments-are-designed)
- [Repository structure](#repository-structure)
- [Adding a new lab](#adding-a-new-lab)
- [Research attribution and license](#research-attribution-and-license)

## Flagship RTX 3060 6 GB benchmarks

Measured end-to-end on a single consumer laptop GPU (**NVIDIA RTX 3060 6 GB**, `sm_86`, Ryzen 7 5800H):

| Suite | Scope | Standout measured result | Hub |
| :--- | :--- | :--- | :--- |
| **OCR VLMs & Document Parsers** | **21 labs · 26 models · 4,772 runs** | `Qwen3-VL-4B (NF4)` hits `192/192` exact `0.0000` CER in `3.67 GiB` VRAM (`1.00 GiB` less than BF16 `2B`); `Granite-Docling-V2-500M` runs `29–32 ppm` in `1.67 GiB`; `dots.ocr` `transformers 5.x` RoPE meta-init bug found & fixed (`0% → 100%` recall). | [Master Leaderboard](./dots_ocr_lab) |
| **ASR & Audio Understanding** | **30 models · 11 architectures · 2,880 runs** | Audio-LLMs sweep Top 4: `#1 Qwen3-ASR-1.7B` (`3.98%` WER), `#2 Granite-Speech-3.3-2B NF4` (`4.31%`), `#3 Fun-ASR-Nano-2512` (`4.88%`), `#4 Voxtral-Mini-3B NF4` (`5.12%`). | [ASR Leaderboard](./asr_benchmark_lab) |
| **Embeddings, Hybrid RRF & Rerankers** | **12 retrievers · 11 RRF pairs · 3 rerankers** | Two-stage `bge-large-en-v1.5 → bge-reranker-v2-m3` reaches **`0.9867` R@1 (`74/75` #1) / `0.9951` NDCG@10**; exposes why naive unweighted RRF hurts all 11/11 dense models. | [RAG Leaderboard](./embedding_benchmark_lab) |
| **Small Agent Continual Learning** | **8 arms · 2 models (`LFM2.5-1.2B`, `Qwen3.5-0.8B`)** | Unbalanced LoRA collapses abstention (`50% → 0%` on Qwen, `25–100%` overcall); **`lora_balanced`** achieves `100%` abstain, `91.7–100%` probe, and `100%` transfer in `≤2.45 GiB` VRAM (`2.4×` fewer prompt tokens than retrieval). | [Agent Results](./small-agent-learning-lab/results/RESULTS.md) |
| **Tool-Calling & Strict JSON** | **8 models (`0.8B–4B`) · 5 regimes · 400 tasks** | **`Qwen3-1.7B` (BF16)** wins capability (`90.0%` strict, `100%` on all 4 tool/JSON regimes) but suffers `40%` prompt-injection hijack; **`Phi-4-mini` (NF4)** wins safety (`90%`, `0%` hijack) while emitting only `28%` raw un-fenced JSON (`98%` fence-stripped). | [Tool-Calling Leaderboard](./tool_calling_benchmark_lab) |

## Start here for a three-lab learning path

| Lab | Learn by doing |
| --- | --- |
| [Byte-Pair Tokenization from Scratch](./byte_pair_tokenizer_lab) | Train and replay byte-level merges, then inspect held-out token counts. |
| [Gradient Accumulation and Effective Batch Size](./gradient_accumulation_lab) | Verify weighted microbatch gradients against a full batch and finite differences. |
| [Split Conformal Prediction and Coverage](./conformal_prediction_lab) | Calibrate prediction intervals and test marginal coverage under distribution shift. |

Each starter lab runs with Python 3.10+ and the standard library only. Companion essays live in [`./articles/`](./articles/).

## Research labs

### Hardware benchmarks and leaderboards (OCR, ASR, and RAG)

| Lab | What it explores |
| --- | --- |
| [CPU vs GPU Document Parsing Lab](./ocr_benchmark_lab) | Cold-process single-PDF benchmark (`270/270` runs on 30 synthetic invoices × 3 repeats, Ryzen 7 5800H & RTX 3060 6 GB): `ocria-nano` CPU (`1.11–1.27 s`, `~350 MB` RSS) vs CPU-staged `PaddleOCR-VL v1.8` GPU (`28.02–28.22 s`, `3.82 GiB` VRAM, OOM & CUDA hang fixes); both reach `0.0000` clean CER and `360/360` exact table rows. |
| [LightOnOCR-3 vs OCRia vs PaddleOCR-VL Lab](./lighton_ocr_lab) | Warm & cold OCR VLM benchmark (`464/464` runs on RTX 3060 6 GB across 30 parity invoices + 24 hard PDFs): `LightOnOCR-3-1B` (`2.72–3.06 GiB` VRAM, `5.5–16.3 s`) & `PaddleOCR-VL v1.8` (`4.0–4.1 GiB`, `3.35–11.1 s`) hold `100%` recall on noisy receipts where CPU `ocria-nano` drops to `57.1%`, while `LightOnOCR-3-0.8B` (`2.38 GiB` VRAM) hits `100%` recall across every category (`0.0058` fine-print CER) but exposes Qwen3.5 Gated DeltaNet's `causal_conv1d` decode bottleneck in `transformers` (`3.0–3.6 tok/s`). |
| [GLM-OCR (0.9B) Benchmark Lab](./glm_ocr_lab) | MIT-licensed `zai-org/GLM-OCR` (`0.9B`, `3.49 GiB` VRAM, `240/240` runs on RTX 3060 6 GB): fastest cold GPU VLM (`11.06 s`) and warm noisy-receipt (`3.99 s`, `15.0 ppm`, `0.0000` CER) / dense-table (`6.19 s`, `0.0000` CER) parser, plus `30/30` exact zero-shot structured JSON invoice extraction (`4.25 s/page`), while highlighting standalone full-page title-banner skips without `PP-DocLayoutV3`. |
| [IBM Granite-Docling V2-500M vs 258M Lab](./granite_docling_lab) | Apache-2.0 generational OCR shootout (`246/246` runs on RTX 3060 6 GB with `docling-core` DocLang/DocTags): `granite-docling-v2-500m` wins the 6 GB GPU leaderboard at just `1.67 GiB` VRAM, `29–32 ppm` warm parity (`1.87–2.07 s`), `100%` valid DocLang XML (`192/192`), `0.0000` CER on two-column/table/receipt, and `0.0072` CER on fine print (`54x` lower than `258M` v1, eliminating v1's 30% degraded-scan repetition loops). |
| [DeepSeek-OCR-2 (4-Bit NF4) Benchmark Lab](./deepseek_ocr_lab) | 4-bit `bitsandbytes` NF4 benchmark of `deepseek-ai/DeepSeek-OCR-2` (3B MoE, `6.78 GB` BF16 → `4.75 GiB` device VRAM, `216/216` runs on RTX 3060 6 GB): `Free OCR.` hits `4.05 s/page` (`14.8 ppm`, `0.0000` CER) on parity invoices and `100%` recall on two-column (`7.77 s`), dense tables (`13.38 s`), and noisy receipts (`7.95 s`), while comparing grounded Markdown's header/footer omission and `2.3x` receipt latency overhead. |
| [NVIDIA Nemotron-3.5-Parse (0.63B) Benchmark Lab](./nemotron_parse_lab) | C-RADIOv4-SO400M + causal mBART encoder-decoder (`192/192` runs & `192/192` `ParseOK` on RTX 3060 6 GB at `2.03 GiB` VRAM): new hard-suite speed record (`3.03 s` two-column, `3.95 s` dense table, `2.08 s` noisy receipt, `3.51 s` fineprint) and `0.0000` clean CER across all 120 parity runs, while diagnosing & fixing a `>50x` silent KV-cache regression under `transformers>=5.20`. |
| [MinerU2.5-Pro-2605-1.2B Benchmark Lab](./mineru_ocr_lab) | Apache-2.0 two-stage layout-then-crop parser (`192/192` runs on RTX 3060 6 GB at `2.99 GiB` VRAM): `0.0000` CER on all 120 parity runs & `dense_table` (`7.63 s`) and `0.0029` CER on `mixed_fineprint` (`8.06 s`) with semantic block classes (`code`, `table_caption`, `table_footnote`), exposing how per-block cropping scales latency on 13-block receipts (`10.27 s`). |
| [Qwen3-VL-2B-Instruct Generalist OCR Lab](./qwen3_vl_ocr_lab) | General-purpose `2B` Apache-2.0 VLM control baseline in native BF16 (`192/192` runs, `0` OOMs at `4.70 GiB` device VRAM on RTX 3060 6 GB): `0.0000` clean CER across 6 of 7 categories (`3.10 s` parity, `5.36 s` two-column, `9.06 s` dense table, `5.61 s` receipt) and `0.0014` CER on `mixed_fineprint` (1 sans-serif `lr→Ir` char error across 192 runs). |
| [Nanonets-OCR2-3B (4-Bit NF4) Benchmark Lab & 9-Lab Leaderboard](./nanonets_ocr_lab) | 4-bit `bitsandbytes` NF4 benchmark of `nanonets/Nanonets-OCR2-3B` (`3.26 GiB` device VRAM, `ziglang` Triton CC fallback, `192/192` runs on RTX 3060 6 GB): `0.0000` clean CER & `100%` recall on every single run across all 7 categories (`8.44–23.75 s` hard) with rich semantic HTML tables. |
| [ByteDance Dolphin (0.39B Swin+mBART) Benchmark Lab](./dolphin_ocr_lab) | MIT-licensed ACL 2025 two-stage parallel-batched anchor parser (`804 MB`, `192/192` runs on RTX 3060 6 GB): fastest warm parity (`1.23–1.43 s`, `42–49 ppm`, `1.59 GiB` VRAM) and strong structured-report accuracy (`2.64–2.98 s`, `0.0026–0.0058` CER), while exposing unrecoverable Stage-1 crop failures on minimal invoices and noisy receipts (`50%` recall). |
| [GOT-OCR-2.0 (0.56B) Benchmark Lab](./got_ocr2_lab) | Historical 2024 unified OCR-2.0 baseline (`stepfun-ai/GOT-OCR-2.0-hf`, `168/168` runs in `plain` & `format=True` on RTX 3060 6 GB): fastest cold GPU start (`8.91–9.03 s`) and `0.0000` CER on two-column prose (`3.16 s`), while exposing `4.28 GiB` SAM ViT-B activation VRAM (`2.56x` Granite-V2), column-major invoice reading, and `plain`-mode repetition loops on fine print. |
| [Tencent HunyuanOCR-1.5 (1.12B) Benchmark Lab](./hunyuan_ocr_lab) | Native BF16 benchmark of `tencent/HunyuanOCR` (`2.46 GiB` VRAM, `216/216` runs on RTX 3060 6 GB): `plain` prompt delivers fastest `0.0000`-CER cold GPU start (`9.65 s`), `2.36–2.38 s` warm parity (`25.2–25.5 ppm`), and zero true transcription errors across all 192 runs, while exposing a severe "ignore headers/footers" prompt trap in the default `parse` snippet. |
| [FireRed-OCR (2.13B Qwen3-VL) Benchmark Lab](./firered_ocr_lab) | Controlled specialist OCR fine-tuning ablation on `Qwen3-VL-2B` (`4.80 GiB` native BF16, `192/192` runs on RTX 3060 6 GB): achieves the fastest `0.0000`-CER / `100%`-recall `mixed_fineprint` score (`6.63 s`, fixing base `Qwen3-VL-2B`'s `lr→Ir` error), while quantifying its `+36–40%` HTML token tax and OmniDocBench header-stripping prior (`85.7%` on `two_column`). |
| [Qwen2.5-VL-3B-Instruct (4-Bit NF4) Lab & 14-Lab Master Leaderboard](./qwen25_vl_ocr_lab) | Controlled generalist-vs-specialist ablation vs `Nanonets-OCR2-3B` (`3.25 GiB` VRAM, `192/192` runs on RTX 3060 6 GB): base `Qwen2.5-VL-3B-Instruct` matches `Nanonets-OCR2-3B` at **`192/192` exact `0.0000` clean CER & `100%` recall across all 7 categories** while running `1.6–2.0x` faster (`4.77–4.88 s` parity, `12.26 s` dense table), plus the complete **14-lab / 18-model / 3,164-run** RTX 3060 leaderboard. |
| [Classic Det+Rec OCR Baselines: RapidOCR (CPU) vs EasyOCR (GPU)](./classic_ocr_lab) | Non-VLM classical OCR baselines (`384/384` runs on Ryzen 7 5800H & RTX 3060 6 GB): `RapidOCR` PP-OCRv4 ONNX (`0 MiB` VRAM) hits `0.87–1.49 s` with `0.0000` CER on `dense_table` & `noisy_receipt` (beating GPU `EasyOCR` at `2.78 GiB` VRAM, which corrupts `$` to `5`/`8`/`S`), while proving why classic line-box OCR fails two-column reading order (`~0.63` CER) where VLMs shine. |
| [LiquidAI LFM2.5-VL-3B (4-Bit NF4 Hybrid Conv+Attention) OCR Lab](./lfm25_vl_ocr_lab) | Non-Transformer hybrid gated short-conv + attention VLM (`3.12B`, `3.02 GiB` VRAM, `192/192` runs on RTX 3060 6 GB): decodes at `29.8–32.3 tok/s` (`1.5x` faster than 4-bit Transformer 3Bs, `10x` faster than Qwen3.5 DeltaNet) with `0.0000` CER on parity, `two_column` (`5.04 s`), and `noisy_receipt` (`5.10 s`), while documenting & fixing a critical `bitsandbytes` + `SigLIP2` `nn.Linear` `patch_embedding` `uint8` silent-blinding bug. |
| [ByteDance Dolphin-v2 (3.75B Qwen2.5-VL 4-Bit NF4) Benchmark Lab](./dolphin_v2_ocr_lab) | Generational `Dolphin v1 → v2` leap and 3-way `Qwen2.5-VL-3B` 4-bit showdown (`3.25 GiB` VRAM, `192/192` runs on RTX 3060 6 GB): cures Dolphin v1's 50% receipt collapse (`100%` recall) and hits `0.0000` raw+clean CER on `two_column` (`11.42 s`) & `mixed_fineprint` (`12.77 s`) with grounded 2D bounding boxes, while exposing Stage-1 tight-crop truncation on `5/30` sparse borderless parity invoices vs single-stage `Qwen2.5-VL-3B`. |
| [Qwen3-VL-4B-Instruct (4-Bit NF4) Lab & 18-Lab Master Leaderboard](./qwen3_vl_4b_ocr_lab) | Controlled **Scale-vs-Precision** ablation vs native BF16 `Qwen3-VL-2B-Instruct` (`3.67 GiB` VRAM, `192/192` runs on RTX 3060 6 GB): 4-bit `4B` uses **`1.00 GiB` LESS VRAM** than BF16 `2B` (`3,672` vs `4,700 MiB`), joins the **`192/192` exact `0.0000` CER club** (fixing `2B`'s `lr→Ir` fine-print error) with `0.0000` raw CER on `two_column` & `noisy_receipt`, and houses the complete **18-lab / 23-model / 4,124-run** RTX 3060 6 GB Master Leaderboard. |
| [InternVL3.5-2B-HF (Native BF16) Vision-Encoder Ablation Lab](./internvl35_ocr_lab) | Controlled dynamic-tiling (`InternViT-300M`, `448×448`) vs native-resolution ViT (`Qwen3-VL-2B`) ablation (`192/192` runs in native BF16 on RTX 3060 6 GB): hits **`174/192` exact `0.0000` CER** across parity (`3.09–3.10 s`), `two_column` (`5.65 s`), `dense_table` (`10.44 s`), and `noisy_receipt` (`5.87 s`), while quantifying dynamic tiling's `+608 MiB` VRAM penalty (`5,308` vs `4,700 MiB`) and matching `lr→Ir` fine-print error (`0.0072` CER). |
| [SmolVLM2-2.2B-Instruct (Native BF16 Non-Qwen) OCR Lab](./smolvlm2_ocr_lab) | Completely non-Qwen Western open-data VLM (`SigLIP-SO400M` + `SmolLM2-1.7B` Llama, `4.96 GiB` VRAM, `192/192` runs on RTX 3060 6 GB): decodes `1.4x` faster (`42–45 tok/s`) with `0.0000` raw+clean CER on `dense_table` (`5.83 s`) and `0.0017` CER on `noisy_receipt` (`4.47 s`), while exposing LLM-prior hallucination on technical code/math (`0.2424` CER on `mixed_fineprint`), degraded-invoice header drops (`0.2348` CER), and a fabricated `## 3.` heading on `two_column`. |
| [dots.ocr (3B 4-Bit NF4) Lab & 21-Lab Master Leaderboard](./dots_ocr_lab) | MIT-licensed single-pass JSON layout+OCR specialist (`1.2B` custom ViT + `1.5B` Qwen2.5, `3.23 GiB` VRAM, `264/264` runs on RTX 3060 6 GB): diagnoses & fixes a silent `transformers 5.x` meta-init bug overwriting non-persistent `VisionRotaryEmbedding.inv_freq` with `N(0,0.02)` noise (`0% → 100%` recall!), achieves **`192/192` `ParseOK` & `100%` recall across all 7 categories** in `layout` mode (eliminating `prompt_ocr`'s header-stripping trap), and houses the complete **21-lab / 26-model / 4,772-run** RTX 3060 6 GB Master Leaderboard. |
| [RTX 3060 6 GB ASR & Audio Understanding Leaderboard (30 Models, 2,880 Runs)](./asr_benchmark_lab) | Standardized 6-failure-mode real-speech ASR suite (`clean_read`, `noisy_5db`, `telephone_8k`, `overlap_speech`, `earnings_jargon`, `long_form_ts`) across **30 open-weight models / 11 architectures** (`27.1M → 4.7B`, `2,880/2,880` measured RTX 3060 runs): Audio-LLMs sweep the entire Top 4 (`#1 Qwen3-ASR-1.7B` `3.98%`, `#2 Granite-Speech-3.3-2B NF4` `4.31%` in `2.47 GB`, `#3 Fun-ASR-Nano-2512` SenseVoice+Qwen3 `4.88%` in `2.27 GB` & `9.76%` 5 dB noise, `#4 Voxtral-Mini-3B NF4` `5.12%`) plus offline vs 12.5 Hz streaming `Voxtral-Mini-4B-Realtime` (`5.77%`, `1.1×` RT), 5-way NVIDIA FastConformer grand slam (`Canary-1B-v2`, `Parakeet-CTC/RNNT/TDT-v2/v3`), complete 9-model Whisper scaling/distillation & CT2+VAD shootouts (`Faster-Whisper-Turbo+VAD` `267 ms` word drift & `1.51 GB` VRAM), Meta `SeamlessM4T-v2-Large` & `MMS-1B-All`, `716×` RT / `316 J/hr` `Wav2Vec2-Base-960h` pure-CTC record, and `600 MiB` `Moonshine-Tiny` edge winner. |
| [RTX 3060 6 GB Embedding, Hybrid RRF & Reranker Leaderboard](./embedding_benchmark_lab) | Completes the **OCR + ASR + RAG** RTX 3060 6 GB trilogy on a deterministic 5-regime suite (`120` docs, `75` queries): **12 first-stage retrievers** (`BM25` + 11 dense GPU models: `bge-small/base/large`, `e5-small/base/large`, `bge-m3`, `gte-modernbert-base`, `nomic-embed-text-v1.5`, `Qwen3-Embedding-0.6B`, `all-MiniLM-L6-v2`), **11 Hybrid RRF pairings + weighted sweep**, **Matryoshka `768→64d` ablation**, and **3 cross-encoder rerankers**. Two-stage `bge-large-en-v1.5 → bge-reranker-v2-m3` hits **`0.9867` R@1 (`74/75` #1) / `0.9951` NDCG@10**; exposes why naive unweighted RRF hurt all 11/11 dense models and fixes a `transformers 5.x` `NomicBertModel` `get_extended_attention_mask` bug. |
| [RTX 3060 6 GB Tool-Calling & Strict JSON Leaderboard](./tool_calling_benchmark_lab) | New **8-model (`0.8B–4B`), 5-regime, 400-task** benchmark (`single_tool`, `multi_tool_parallel`, `multi_step_chain`, `strict_json_schema`, `abstention_and_safety`): **`Qwen3-1.7B` BF16** tops capability at **`90.0%` strict** (`100%` across all 4 tool/JSON regimes) but has `40%` prompt-injection hijack; **`Phi-4-mini` NF4** tops safety (`90%`, `0%` hijack) while exposing a `70 pp` markdown-fence tax (`28%` raw vs `98%` fence-stripped JSON); proves BF16 `1.5–1.7B` beats NF4 `3–4B` on both accuracy and speed. |

### AI agents, safety, and systems

| Lab | What it explores |
| --- | --- |
| [Elephant-Goldfish Design Review Lab](./elephant_goldfish_review_lab) | Fresh-agent zero-context design reviews, SHA-256 specification binding, and fail-closed gate evaluation. |
| [IDE Trust Boundary Lab](./ide_trust_boundary_lab) | Publisher ID vs content provenance, Win32 canonicalization bypasses, Langflow vulnerability triage, and read-only IOC detection. |
| [Benchmark Auditing & Evaluation Integrity](./benchmark_auditing_lab) | Measurement layer defects, multi-step cascading recovery, Bloom's cognitive complexity collapse, and the rebuilt evaluation stack. |
| [Clocktower Evidence & Belief Updates](./clocktower_belief_lab) | Social deduction benchmarks, Bayesian belief updating under targeted information poisoning, and paired game ratings. |
| [Superagent Context, Authority & Lifecycle](./superagent_lifecycle_lab) | Admission boundaries, immutable mandates against prompt injection, policy cache invalidation, and human stop interlocks. |
| [Trusted Compiler Comparison](./compiler_comparison_lab) | Cyclic round-robin permutation, fresh-process wall time, and bitwise output signature parity across optimization flags. |
| [Distributed Scientific Analysis](./distributed_science_agent_lab) | Specialist workers, parallel execution, holdout verification, and the cost of scientific investigation. |
| [AI Agent Cost Optimization](./agent_cost_optimization_lab) | Token-level accounting, prompt-cache simulations, workflow overhead, and quality-aware optimization. |
| [SpikeGuard Bounded Agent Lab](./spikelab_bounded_agent_lab) | Bounded tool contracts, spike-timing tiling (STTC), surrogate statistics, and independent scientific evaluation. |
| [Roast Room Decision Lab](./roast_room_decision_lab) | Multi-agent councils, correlated errors, conformity dynamics, and non-compensatory ruin caps. |
| [Frontier Model Monitoring](./frontier_monitor_lab) | Layered monitors, independent telemetry, escalation thresholds, and failure under distribution shift. |
| [Evolver Experiential Agent Memory](./evolver_lab) | Procedural Gene/Capsule distillation, the 320 paired-outcome benchmark matrix, break-even token economics, and lexical recall verification vulnerabilities. |
| [Pocock Skills & Contract Audit Lab](./pocock_lab) | Matt Pocock's skills repository evolution (v1.0.0 to v1.3.2), batched interview dependency grouping, and mutation testing for state-machine cancellation contracts. |
| [Spotify Shunt Routing](./spotify_shunt_routing_lab) | Delegating context-heavy tasks to cheaper workers, with token, latency, and information-loss tradeoffs. |
| [n8n AI Agent Tool Calling Architecture](./n8n-agent-lab) | Split-tool vs atomic by-ID architectures, LLM parameter drift between chained tools, and fail-closed returns agent workflows. |
| [Five Tools, One 4B Local Model](./local-five-tools-lab) | Small-model tool calling fidelity, AST-safe arithmetic, path traversal sandboxing, human write approval gates, and prompt injection defense. |
| [AI Attractor & Model-to-Model Dialogue](./ai-attractor-lab) | Autonomous two-instance recursive dialogue, conversational entropy collapse, mutual sycophancy, and semantic attractor drift. |
| [1,000-Document Local RAG & Grounding](./local-rag-1000-lab) | SQLite FTS5 vs FAISS dense retrieval, cross-encoder reranking, evidence-bearing Recall@k, citation hallucination audits, and unanswerable abstention. |
| [Search Everything on Your Laptop](./laptop-search-lab) | Local-only read-only document search, SQLite FTS5 BM25, SentenceTransformers dense retrieval, Reciprocal Rank Fusion, and PDF page provenance. |
| [BotPsy 0.8B Offline Agent & Safety Gates](./botpsy_offline_agent_lab) | Sub-billion parameter local tool calling, schema-enforcing interceptors, bounded execution loops, and human approval interlocks. |
| [Agent With Its Own Computer (Nod Architecture)](./nod_agent_os_lab) | Tool allowlists, read-vs-write approval gates, SQLite persistent memory, and immutable UTC audit trails inspired by n8n Nod. |
| [Intelligence as Finding Another Way (Detours & Optionality)](./intelligence_detours_lab) | Fixed-plan blockage vs adaptive online BFS replanning, belief-map updates, and finite-horizon reachable-state optionality counts. |
| [RSI Evaluation Blind Spots](./rsi_evaluation_lab) | Synthetic 5-domain R&D bottleneck modeling, narrow vs full benchmark coverage divergence, evaluator judge bias, and dev vs holdout separation. |
| [Capability & Oversight Pacing Lab](./ai_pacing_oversight_lab) | Synthetic capability-vs-oversight trajectory pacing, uncovered monitoring-gap modeling, and sensitivity across fast, paced, and oversight-invested regimes. |
| [Decision Models from Scratch](./decision-models-from-scratch) | Typed customer-support decision engine (Jev/Laya/MAYA-inspired), permutation-equivariant shared scoring (`0.00%` vs `53.27%` flip rate), temperature scaling, confidence deferral gates, and optional Qwen3 LoRA readout. |
| [Contract-First Engine Lab](./agent-engine-lab) | Zero-dependency reference engine (`World`/`Editor`), hierarchy-preserving deferred destruction, play-session isolation, allowlisted RPC + shared undo, 8 contract tests, and 5/5 architectural mutation kills. |
| [Beyond Chat: Structured AI Interface Lab](./structured-ai-lab) | Strict Pydantic schema validation vs free-form fault injection (`n=240`, `50%` to `100%` valid while `16.7%` valid-but-wrong remain), local grammar masking (`[0.5, 0.5]`) vs global conditioning (`[0.1, 0.9]`), retry economics, and live OpenAI-compatible eval harness. |
| [Graph Retrieval: Evidence Paths Lab](./graph-rag-lab) | Multi-hop evidence completeness across 1,200 queries (1–4 hops): single-query TF-IDF collapse (`100%` to `0.0%` complete at 4 hops), iterative retrieval (`100%`), directed graph traversal (`100%`), and 20% edge-drop decay (`77%` to `39.3%`, ~`0.8^h`). |
| [Four-Layer Evaluation Lab](./four-layer-eval-lab) | 4-layer eval harness (structure, Jaccard blindness `100%`, deterministic oracle `94.8%` vs `82.8%`, `all_10` `62%` to `19%`, paired bootstrap CI `[-14%, -10%]` fail-closed gate, `kappa=0` judge calibration trap, and Layer-4 authorization). |
| [Local Agent Routing Lab](./local-agent-routing-lab) | Validation-trained task-type routing (`n=12,000`) comparing direct (`65.8%`), majority vote (`68.1%`), revision pipeline (`74.7%`, `3.0` calls), and routed policy (`77.1%`, `1.66` calls, `+1.8%` to `+3.0%` CI over pipeline), plus optional Ollama JSON-schema harness. |
| [Local Specialist Agents Lab](./specialist-agent-lab) | Tool-catalog filtering (`6–48` tools, `192,000` comparisons: full vs top-1/top-2/oracle), logical context accounting (`15,780` to `4,130` tokens, `73.8%` saved), tamper-checked `Evidence`/`Analysis` handoffs, and optional Ollama tool-choice harness. |
| [RAG Retrieval: Chunking, Representation & Budgets Lab](./rag-retrieval-lab) | 129,024-row factorial sweep (word/char TF-IDF, LSA, BM25 × 16–128w chunks × overlap × k/word budgets): BM25 `k=5` (`37.2%` to `91.3%`) flips under 128w budget (`68.8%` vs `1.0%`), exact bitmask-DP oracle (`91.0%` feasible), and paired bootstrap. |
| [Qwen4 + oMLX + Pi Companion Lab](./qwen4-omlx-pi-lab) | Zero-dependency loopback SSE benchmark (`fresh_prefix` vs `repeat_prefix` first-visible latency, wall time, and cache-hit reporting), isolated Pi `models.json` generator, and an inclusive interval-merger coding-agent repair fixture with 5-test oracle. |
| [Qwen4 Local Prompt-Length Benchmark Lab](./qwen4-lab) | Exact-token `llama.cpp` prompt-length sweep (`1,024` vs `4,096` input tokens, `128` output, `cache_prompt: false`) measured on Apple M5 Pro 64 GB (`Qwen4-35B-A3B Q4_K_M`, Metal): first-text wait jumped `4.43x` (`855.2 → 3,790.9 ms`) while decode stayed flat (`49.1 → 47.8 tok/s`, `0 MB` swap), with step-by-step reproduction guide, chart, and raw logs. |
| [LLM Persistent Resource Lab](./llm-persistent-resource-lab) | SwiftReboot-inspired persistent shared-memory weights (`40 MB`, 5 paired spawned trials on Apple M5 Pro: `31.22 → 0.049 ms` init, `90.73 → 59.50 ms` readiness, `1.52x` speedup, `12.1%` lower 5-restart cumulative cost) and dependency-aware resource reconstruction (`10/0/5/4/8s`). |
| [Least-Privilege Agent Lab](./least-privilege-agent-lab) | SnapClaw-inspired comparison of static task-level vs stepwise authorization across a 3-step workflow: stepwise cuts exposure by `66.7%` (`9.0 → 3.0` perm-steps) and blocks `9/9` unauthorized probes (vs `3/9` static) at `100%` workflow completion (`47.19` vs `47.22 µs` median suite timing on Apple M5 Pro, `9/9` tests). |
| [GPU Bandwidth Contention Lab](./gpu-bandwidth-contention-lab) | Edro-inspired memory-bandwidth contention lab (`1,000`-step trace, seed `42`): causal adaptive control (`period=1, margin=20`) nearly doubles background work (`34.44` vs `17.29` static, `0.1%` contention, `0.00` p99 overload), plus PyTorch device benchmark, full article, 5 figures, and `4/4` tests. |
| [Swift-Qwen4 Local Lab](./swift-qwen4-local-lab) | Zero-dependency OpenAI-compatible streaming benchmark comparing `Swift-Qwen4-35B-A3B` vs `Qwen4-35B-A3B` across 3 coding tasks (`merge_intervals`, `longest_unique`, `topological_sort`), reasoning-token & `--effort` tracking, isolated review exporter, interactive HTML prompts, and `3/3` tests. |
| [Nanbeige Local Agent Companion Lab](./nanbeige-local-agent) | Live Apple M5 Pro (`llama-server`, Metal) benchmark of `Nanbeige4.3-3B-GGUF:Q6_K` across 5 tool-calling tasks × 3 repeats (`15/15` grounded tool runs, `3/15` strict-JSON passes at `9.64s` median vs `12/15` markdown-fenced JSON failures), full article, plots, `LoopedTransformer` demo, and `6/6` tests. |
| [Mini Research-Agent Lab](./research_agent_lab) | Mini-Frontier-Lab-inspired controlled hyperparameter search over a 108-config grid on RTX 3060 6 GB (3 paired seeds, `qwen2.5:3b` via Ollama): `local` (`2.3289`) and `explore` (`2.3326`) beat `random` (`2.3430`) and `agent` (`2.3549`, `72.7%` fallback rate), with full logs, plot, and `3/3` tests. |
| [Small Agent Continual Learning Lab](./small-agent-learning-lab) | 8-arm continual learning & tool-use harness (`frozen`, `retry`, `notes`, `retrieve_teach/judge`, `lora_teach/judge/balanced`) on RTX 3060 6 GB (`LFM2.5-1.2B-Instruct` & `Qwen3.5-0.8B`, `1.73–2.45 GiB` VRAM): unbalanced LoRA collapses abstention (`50% → 0%` on Qwen, `25–100%` overcall), while `lora_balanced` hits **`100%` abstain / `91.7–100%` probe / `100%` transfer** at `2.4×` fewer prompt tokens than retrieval. |
| [Agent Skill Evaluation Lab](./agent-skill-eval-lab) | Pure Python stdlib mock-agent skill-evaluation harness (`48` stratified cases × `4` paired policies = `192` runs): shows how `stale_skill` matches `baseline`'s `50%` aggregate pass rate while masking `+12` v1 gains / `-12` v2 regressions (`v2=0%`), and how `verbose_skill` inflates ops `+83%` (`11.0` vs `6.0`) for identical `100%` pass rate, with `5/5` tests. |
| [Beautiful Code Lab: An Invariant Is Stronger Than an Instruction](./beautiful-code-lab) | Pure Python + SQLite multi-tenant order-writer lab (`3` architectures × `18` checks = `54` runs): `scattered` leaks `5/15` invalid writes across `3` SQL sites vs `0/15` for `centralized` (`1` write boundary), plus direct SQLite `CHECK` fault-injection showing partial defense-in-depth (`3/5` blocked; tenant & boolean coercion unblocked) and `6/6` tests. |
| [Voice Agent Scheduling Lab (LLaDA3.0-Live)](./llada_live_lab) | Pure Python stdlib duplex voice-agent scheduling simulator (`arXiv:2612.44721`, `4` interruption scenarios × `3` policies): `duplex_guarded` cuts worst-case ack latency `24×` (`3,600 → 150 ms` on `rapid_changes`) while suppressing all `4/4` stale tool completions (`0 ms` vs `2,000 ms` obsolete audio in `blocking` / `duplex_unguarded`), with `6/6` tests. |
| [Engineering Judgment Companion Lab](./engineering-judgment-lab) | Pure Python stdlib companion to *Teaching Coding Agents Engineering Judgment* (`arXiv:2612.42393`, `10` seeds × `200` REINFORCE updates): `smoke_pass`-only training splits mass across unsafe/unverified patches (`32.2%` all-gates, `66.4%` tenant isolation) while `rubric_reward` concentrates `98.9%` on `scoped_verified` (`99.7%` isolation, `99.6%` truthful reporting, `0.991` reward), with `8/8` tests. |
| [Decoy Budget Lab (Trapman Deception Model)](./trapman-deception-lab) | Pure Python stdlib offline finite-budget Monte Carlo (`450,000` episodes across `45` conditions, goal=`8` steps) + exact binomial tail: `none` and `single` decoys allow `100%` completion across budgets `12/24/48`, whereas `persistent` decoys cut budget-`12` completion to `19.75%` (`p=0.50`) and `0.20%` (`p=0.75`), with `7/7` tests. |
| [Bounded Verification Tutorial Lab](./bounded-verification-lab) | Pure Python stdlib companion to Yi & Xu (`arXiv:2612.19294`, `24` candidates: `4` exact + `20` capped across `n=0..32`): shows false-acceptance share dropping monotonically from `83.3%` (`H=1`) to `50.0%` (`H=16`) to `0.0%` (`H=32`), with first-counterexample witnesses (`n=K+1`) and `7/7` tests. |
| [Adaptive GPU Memory Companion Lab (Infmem)](./infmem-memory-lab) | Pure Python stdlib analytical companion to *Infmem* (`arXiv:2612.32023`, `8 GiB` budget, `15.3 GiB` weights, `240` steps): adaptive weight residency cuts transferred bytes `21.39%` overall (`31.30%` light KV / `11.47%` busy KV, `1.262×` modeled time ratio) vs oracle static residency, with `4/4` tests. |
| [Harness² Companion Lab: Harness Evolution with a Frozen Executor](./harness2-companion-lab) | Pure Python stdlib companion to *Harness²* (`arXiv:2610.14224`, `30` seeds × `90` tasks = `2,700` tasks/policy): `persistent` harness memory with invalidation lifts exact success from `33.63%` (`task_only`) to `84.07%` (`89.44%` familiar / `73.33%` shifted) vs `0%` static and `100%` `trace_router`, with `5/5` tests. |
| [ProtoGuard-Inspired Release-Gate Companion Lab](./protoguard-companion-lab) | Pure Python stdlib exhaustive release-gate companion to *ProtoGuard* (`arXiv:2612.48936`, `16` verdict assignments × `24` arrival orders = `384` cases): deterministic `ReleaseGate` hits `384/384` (`100%`) correct and `0` unsafe `DEPLOY`s while blocking all `1,536` premature attempts vs `168/384` (`43.75%`) and `72` unsafe deploys for an early 2-vote baseline, with `6/6` tests. |
| [llama.cpp v1.3.0 Prompt-Cache Benchmark Harness](./LlamaCPP-1.3.0-Companion-Lab) | Pure Python stdlib benchmark harness for `llama.cpp` v1.3.0 persistent disk prompt caching: alternates `disk-off` vs `disk-on` across cold, warm-RAM, and `SIGINT` post-restart requests, logging first-visible-text ms, `cache_n`, `prompt_ms`, decode `tok/s`, Prometheus `disk_load_delta`, and output hashes, verified with `3/3` mock-server protocol tests. |
| [Budget-Aware Agent Planning (DECAF-Inspired Lab)](./decaf-budget-lab) | Pure Python stdlib companion to *DECAF* (`arXiv:2612.47551`, `36,000` episodes: `1,000` tasks × `3` caps `[30,45,65]` × `2` noise levels × `6` policies, `0` cap violations): `adaptive_priced_gated` hits `87.9%` at `32.84` credits (`37.36`/succ) under cap `45` clean (`84.2%` noisy) vs `75.6%` (`fixed_2`) and `10.8%` (`fixed_4_repair_all`), and `95.3%` at `35.10` credits under cap `65`, with `5/5` tests. |
| [Agent Selective Undo Companion Lab](./Agent-Selective-Undo-Companion-Lab) | Pure Python stdlib counterfactual-replay companion to Huang et al. (`arXiv:2612.48887`, `8` families × `25` instances = `200` histories, `150` uniquely defined): matched-evidence policies resolve `100` (`unique op`), `125` (`each-step`), and `150/150` (`final agreement`) with `0` wrong commits vs `125` wrong for `literal`/`first compatible`, while omitting copy candidates causes `50` wrong commits, with `10/10` tests. |
| [LegatoServe-Inspired Streaming TTS Scheduling Lab](./LegatoServe-Companion-Lab) | Pure Python stdlib discrete-event simulator inspired by *LegatoServe* (`arXiv:2612.46294`, 3 Poisson traces × 4 GPU/SLO configs @ `≥99%` SLO): `split` (1 init + N−1 continuation) loses at 2 GPUs (`6` vs `14 req/s` @ `200 ms`) but delivers `1.75×` shared throughput at 8 GPUs under tight `120 ms` TTFA (`56` vs `32 req/s`, `mean batch 7.04` vs `2.41`), with `9/9` tests. |
| [Memory-Traffic Lab: Two Passes vs Kernel Fusion](./grok5-performance-lab) | Zero-dependency C++17 CPU microbenchmark (`N=16,777,216` floats = `64 MiB`/array, `15` alternating repeats, `-ffp-contract=off`, `max_abs_error=0`): eliminating an intermediate array cuts runtime **`1.83×`** in included `results.json` (`8.537 → 4.664 ms`, `31.4 / 28.8 GB/s`) and **`1.90×`** live on Apple M5 Pro (`2.378 → 1.249 ms`, `112.9 / 107.4 GB/s` vs `1.195 ms` copy). |

### Model architectures and representation learning

| Lab | What it explores |
| --- | --- |
| [MoE Architecture & Routing Mechanics](./moe_frontier_lab) | NumPy top-k routing implementation, active arithmetic vs stored weight scaling, and CPU dispatch dynamics. |
| [Trillion-Parameter MoE Serving & Capacity](./trillion_moe_serving_lab) | Sparse Mixture-of-Experts memory planning, KV-cache scaling at 1M tokens, MLA compression, and benchmark version traps. |
| [MoE Expert Streaming & LRU Caching](./moe_streaming_lab) | On-demand SSD expert offloading, bounded LRU cache reuse, workload locality cliffs, and bitwise parity on memory-constrained hardware. |
| [gMLP and Spatial Gating](./gmlp_spatial_gating_lab) | Attention-free token mixing, causal masking, and generalization to unseen token positions. |
| [Grouped-Query Attention (GQA)](./gqa_companion_lab) | Multi-Query vs Grouped-Query attention, KV-cache scaling, and checkpoint mean-pooling. |
| [Vision Transformers](./vit_patch_lab) | Patch embedding, learned positional encodings, classification tokens, and CNN comparisons. |
| [Activation Steering and Interpretability](./llm_steering_interpretability_lab) | Residual-stream steering, neuron interventions, projection edits, and KL-based damage checks. |
| [LoRA from Scratch](./lora_companion_lab) | Low-rank adapter factorizations, asymmetric step-0 gradient dynamics, and zero-latency weight merging. |
| [GPT-NeoX from Scratch](./neox_companion_lab) | Parallel residual blocks, partial RoPE (25%), fused QKV layouts, and causal KV-cache parity. |
| [GPT-NeoX Autoregressive Generation](./neox_generation_lab) | KV-cache prefill vs incremental decoding, request isolation, and sampling dynamics. |
| [GPT-NeoX LLM.int8() Mixed Precision](./neox-int8-lab) | Emergent outlier feature decomposition (6.7B+), row-wise INT8 with INT32 accumulation, scale inflation, and bitsandbytes integration. |
| [Primer EZ Transformer](./primer_ez_transformer_lab) | Squared ReLU, causal Multi-DConv-Head Attention, time-to-quality efficiency, and structural shift. |
| [Hourglass Transformer](./hourglass_transformer_lab) | Hierarchical token shortening, causal right-shift downsampling, and length extrapolation. |
| [Weight-Space Programming](./weight_space_programming_lab) | Direct weight inspection, permutation symmetries, circuit compiling, and gradient-free model repair. |
| [Weight-Space Reading Audit](./weight_space_reading_audit_lab) | Auditing whether LLMs read weight space vs memorize labels; output permutation, shuffle controls, and hidden symmetries. |
| [Interpretable Weight-Space Programming (iWSP)](./iwsp_companion_lab) | Handcrafted zero-gradient networks, deterministic ReLU detectors, iterative Euclidean GCD blocks, and transparent neural compilation. |
| [Self-Rewriting Weights & Rank-One Projection](./self_rewriting_weights_lab) | Rank-one directional projection edits $W' = W - \alpha u(u^\top W)$, orthogonal invariance, problem-clustered paired evaluation, and token-budget truncation controls. |
| [Neural Weight Topology Dynamics](./neural-weight-topology-lab) | Persistent homology of neural network weight evolution, Vietoris–Rips $H_0/H_1$ filtration, $\mathbb{F}_2$ boundary reduction, and non-stationary supervision. |
| [Qwenputer Educational Lab](./qwenputer_educational_lab) | Delta-rule-inspired addressable memory, binary logic, and a miniature RISC-V execution exercise. |
| [LLM Inference Server from Scratch (Episodes 1–5)](./inference_lab) | Full-prefix recomputation baseline, static KV caching, dynamic left-padded batching, vLLM PagedAttention virtual memory, and Orca continuous iteration-level scheduling. |
| [BitDecoding-FP4 Attention & KV Quantization](./fp4-attention-lab) | Collective weight underflow in microscaling FP4 KV caches, E4M3FN scale grids, small-block repair rules, and dual-residual query quantization. |
| [CPU-ARC Procedural Reasoning Caches](./cpu_arc_lab) | NVIDIA's executable procedural caching, 16.3x to 291.1x invocation cost reduction, break-even economics across 8 benchmarks, and semantic boundary qualifier enforcement. |
| [Intent-Aware KV Prefix Caching (IAC)](./iac-lab) | Conversational continuation probabilities, return delay geometric windows, intent-conditioned eviction, and behavioral distribution shift. |
| [Clustered Attention Head Dropout](./head-mask-lab) | Multi-step reasoning breakdown under spatiotemporally concentrated vs diffuse attention head failure, cortical off-states, and McNemar exact paired tests. |
| [Denoising Diffusion Probabilistic Models (DDPM)](./ddpm-lab) | Forward Gaussian Markov chains, exact analytical Bayesian oracles, Tweedie's score formula, and reverse sampling from scratch. |
| [Latent Diffusion 0.18215 Scaling Dynamics](./latent-lab) | The mathematical necessity of the 0.18215 latent scale in Stable Diffusion, autoencoder round-trip contract masking, and 22x error explosion under unscaled latents. |
| [Stable Diffusion U-Net Attention & Tiling](./attention-lab) | Spatial self-attention vs text cross-attention memory asymmetry, 16x quadratic resolution explosion, and FlashAttention online tiled reduction. |
| [AMD ROCm Dense Retrieval Benchmarking](./amd-first-run) | First-run setup on AMD GPUs, batched exact dot-product search, HIP synchronization barriers, and top-1 float64 agreement verification. |
| [e-means: Outperforming k-means](./emeans-lab) | Mini-batch exponential moving average (EMA) updates, dead-cluster donor revival, power-law step/batch scaling laws, and Euclidean distortion vs manifold ARI. |
| [Two-Level Cluster Routing (o-means)](./o-means-lab) | IVF-style two-level coarse-to-fine Voronoi cells, multi-probe candidate routing, boundary missed-winner dynamics, and implicit codebook regularization. |
| [Local Inference Duel: Ollama vs llama.cpp](./local-inference-duel-lab) | Controlled GGUF byte parity, raw text completion without template bias, prefill vs decode throughput telemetry, and memory contention. |
| [The 8GB Context Window Lab](./context-window-8gb-lab) | Configured context vs actual prompt scaling, GQA KV-cache memory preallocation cliffs, uncached prefill vs decode telemetry, and needle retrieval on consumer VRAM. |
| [Quantization Quality Lab: Q4_K_M vs Q8_0 vs F16](./quantization-quality-lab) | Single-checkpoint precision evaluation across Q4, Q8, and F16 GGUFs, strict JSON schema compliance, throughput trade-offs, and VRAM scaling. |
| [Local LLM Diagnostics: Why Your Local Model Is Slow](./local-llm-diagnostics-lab) | Automated stream profiler, time-to-first-text (TTFT), prefill vs decode bottleneck detection, CPU layer offloading, and GPU memory pressure. |
| [Apple Silicon Local Inference: MLX vs Ollama vs llama.cpp](./apple-silicon-inference-lab) | Client-observed TTFT streaming latency, GGUF vs MLX 4-bit formats, unified memory dynamics, and Metal kernel throughput. |
| [Private Speech Recognition: whisper.cpp](./offline-whisper-lab) | Zero-telemetry offline speech-to-text, 2D dynamic programming Word Error Rate (WER), Real-Time Factor (RTF), and SRT subtitle extraction. |
| [One GPU, Five Users: Concurrency & Queuing](./one-gpu-five-users-lab) | Closed-loop concurrency scaling (1–16 users), Ollama NUM_PARALLEL saturation, p95 latency cliffs, and aggregate vs per-user throughput. |
| [C XOR Neural Network from Scratch](./c_xor_neural_network_lab) | Pure C11 2-4-1 MLP implementation, contiguous row-major matrix math, stabilized sigmoid, analytic backprop vs central finite differences, and gradient checking. |
| [From Tensors to Circuits: Mini FPGA Compiler](./pytorch_fpga_companion_lab) | Int8 dot-product lane scheduling, cycle-by-cycle unrolling tradeoffs (1/2/4/8 lanes), behavioral SystemVerilog RTL codegen, and testbench verification. |
| [SwiGLU From Scratch: Geometry & Matched FFNs](./swiglu_from_scratch_lab) | ReLU vs unbounded SiLU activations, multiplicative gate-value surfaces, and equal-parameter $8d/3$ SwiGLU vs $4d$ plain FFN architectures. |
| [Why Representation Matters (Concentric Rings)](./representation_learning_lab) | Identical NumPy logistic regression on Cartesian $(x, y)$ vs radial $r^2 = x^2 + y^2$ coordinates, demonstrating $49.8\%$ to $100.0\%$ separability without changing the classifier. |
| [Linear Algebra Visual Lab (Eigenvectors, PCA & Conditioning)](./linear_algebra_visual_lab) | Symmetric matrix unit-circle geometry, SVD rank-1 PCA projection ($93.3\%$ variance), and $\kappa(A)=10^5$ perturbation amplification. |
| [Probability & Information Theory Lab (Bayes, KL & Calibration)](./probability_information_lab) | Bayesian base-rate posteriors, KL divergence asymmetry, validation-fit temperature scaling (ECE $0.136 \to 0.010$), and Jacobian density transforms. |
| [Numerical Computation Lab (Softmax, Float32 & KKT)](./numerical_computation_lab) | Log-sum-exp softmax stability, float32 precision absorption, ill-conditioned gradient descent vs Newton's step, and ball-constrained KKT least squares. |
| [Generalization & Machine Learning Basics (Ch. 5 Lab)](./research-generalization-lab) | 15-experiment study of memorization vs generalization (shuffled labels), polynomial capacity, Ridge regularization, label corruption, MLE vs Bayes, and 5-fold CV. |
| [Deep Feedforward Networks (Ch. 6 Lab)](./feedforward_research_lab) | Exact vs trained NumPy XOR backprop, BCE vs MSE saturation ($22{,}000\times$), tent-map depth folding, 24-layer Xavier vs He gradient norms, and noisy XOR generalization. |
| [Regularization for Deep Learning (Ch. 7 Lab)](./regularization-lab) | 7-way controlled ablation (dropout, AdamW weight decay, Gaussian noise, label smoothing, Mixup, early stopping) tracking accuracy, NLL, and ECE across 3 seeds. |
| [Optimization for Deep Models (Ch. 8 Lab)](./optimization-lab) | 7-optimizer quadratic canyon comparison (GD, Momentum, Nesterov, AdaGrad, RMSProp, Adam, Newton), 20-layer signal propagation, and 21-run Digits benchmark. |
| [Optimizer Debugging & Gradient Diagnostics Lab](./optimizer-debug-lab) | Learning-rate regime probes (`0.0001` flatline vs `0.1` smooth vs `10.0` catapult spike), relative update-to-weight ratios, and exact $1/\sqrt{B}$ minibatch gradient noise scaling. |
| [Convolutional Networks (Ch. 9 Lab)](./cnn-lab) | Exact `im2col`/unfold conv parity ($10^{-15}$), transposed-conv gradients, circular equivariance vs pooling aliasing, and 18-run shift/permutation ablations. |
| [Sequence Modeling: BPTT, RNN/LSTM & Attention (Ch. 10 Lab)](./sequence-lab) | Manual BPTT parity ($10^{-17}$), vanishing/exploding gradient scaling, and $T=8\text{--}128$ long-range recall comparing RNN, GRU, LSTM, and dot-product attention. |
| [Neural Memory: Selective Gating, Delta Overwrite & Parallel Scans](./neural-memory-lab) | Selective gating vs fixed decay (`100%` vs `49.8%` at `T=512`), delta-rule vs additive key overwrite, and Hillis–Steele associative prefix scan (`8.88e-16` error). |
| [Practical ML Methodology (Ch. 11 Lab)](./ml-methodology-lab) | Group leakage (`100%` vs `44.6%`), asymmetric-cost thresholding (`1,384` to `644`), selective abstention, bias/variance learning curves, random vs grid search (`88%` win rate), and gradient checks. |
| [Applied Deep Learning (Ch. 12 Lab)](./applied-deep-learning-lab) | Teacher/student distillation, INT8/INT4/INT2 weight quantization cliffs (`97.8%` to `48.5%`), confidence cascades (`2.1%` teacher routing), exact CTC enumeration parity, smoothed bigrams, and rank-4 matrix factorization. |
| [Linear Factor Models from Scratch (Ch. 13 Lab)](./linear-factor-lab) | PCA nuisance-variance failure (`100%` vs `50.5%`), PPCA vs Factor Analysis heterogeneous noise, ICA (`0.9998` recovery), SFA (`0.9958` slow correlation), ISTA/dictionary learning, 3-seed SAEs, and identifiability invariance (`8.88e-16`). |
| [Looped Transformers from Scratch](./looped-transformers-lab) | Recurrent-depth transformers (`dense2`/`dense6` vs `loop_fixed`/`loop_variable`/`loop_moe`) on 8-node multi-hop pointer chasing (1–3 train, 4–6 test), top-2 sparse MoE dispatch, input reinjection, and KV-cache memory modeling. |
| [Autoencoders: Guided Research Lab (Ch. 14 Lab)](./autoencoder-guided-lab) | Clean, denoising, sparse, contractive, and masked autoencoders vs PCA/Pixels across $\sigma \in \{0, 0.15, 0.3, 0.5\}$, frozen linear probes (`97.8%` to `20.9%` pixels vs `66.4%` PCA / `59.0%` DAE), and a 2D VAE lesson. |
| [Representation Learning: SSL, Collapse & Transfer (Ch. 15 Lab)](./representation-learning-lab) | 3-seed frozen probes (1–100 shot, clean & noisy) comparing Pixels, PCA, AE, plain matching collapse (`std=6.7e-5`), Contrastive (`rank=15.7`), and VICReg (`79.5%` noisy), plus color-shortcut reversal (`99.8%` to `33.5%`) and zero-shot compositionality. |
| [Representation Learning from Scratch (Illustrated Ch. 15 Lab)](./representation-learning-from-scratch) | 3-seed Digits probes (Pixels, PCA, AE, DAE, SimCLR), 63-copy nuisance salience (`50.5%` vs `100.0%`), color-shortcut shift (`98.2%` to `9.3%` vs `81.7%` augmented), compositional MAE (`1.78e-15` vs `4.67`), and 16 illustrated diagrams. |
| [Structured Probabilistic Models from Scratch (Ch. 16 Lab)](./structured-probability-lab) | Collider explaining-away, Markov chain filtering, 8-spin Ising Gibbs mode-trapping ($\beta=3.0$, `TV=0.50`), latent sum-product circuits, exact-MLE binary RBM (`4.16` to `2.34` NLL, `TV=0.051`), and 16 illustrated diagrams. |
| [Monte Carlo Methods from Scratch (Ch. 17 Lab)](./monte-carlo-lab) | $1/\sqrt{N}$ $\pi$ & Sobol QMC (`1,950x` lower RMSE), rare-event importance sampling (`86x` lower RMSE), 10-seed bimodal MH vs parallel tempering (`0.50` vs `0.030` mode error), and $\rho=0.99$ Gibbs vs HMC (`52.4` vs `684.5` median ESS). |
| [Confronting the Partition Function (Ch. 18 Lab)](./partition-function-lab) | 12-spin Ising ring exact vs CD1/PCD1/pseudolikelihood/ratio matching, 30-seed $\log Z$ estimation (AIS `0.049` vs Bridge `0.294` vs IS `1.198` RMSE), NCE, score matching, and multi-scale DSM. |
| [Approximate Inference from Scratch (Ch. 19 Lab)](./approximate-inference-lab) | Mean-field Gaussian variance collapse (`0.0199` ratio at $\rho=0.99$), binary explaining-away mode-locking (`KL = ln 2`), monotonic 2-component EM, MAP sparse coding via ISTA, amortization gap (`KL = 0.0483`), and 21 illustrated diagrams. |
| [Deep Generative Models: Guided Lab (Ch. 20 Lab)](./generative-models-lab) | Exact RBM + REINFORCE variance reduction, 3-seed 8-mode comparison of VAE, GAN, RealNVP (`W1=0.138`), Diffusion, and Flow Matching (`W1=0.151`), Euler vs Heun solvers, and one-step endpoint distillation (`W1=0.156`). |
| [Plato's Key: Coordinate Alignment Lab](./platos-key-lab) | 5-seed Procrustes + scale/offset alignment across 3 rotated 16D spaces (`13.7%` raw / `10.0%` shuffled to `100.0%` aligned & chained, `RMSE=3.0e-15`) plus missing-feature negative control (`50.6%`). |
| [Local LLM Economics Lab](./local-llm-economics-lab) | Analytical local-vs-API unit economics (hardware amortization, idle/active power, break-even volumes across `$0.25–$60/M`, prompt-cache pricing, and hybrid cascades) plus an OpenAI-compatible streaming throughput harness. |
| [Speculative Decoding Research Lab](./speculative-research-lab) | Exact rejection + positive residual sampling (`TV=0.012` vs `0.220` naive over 60k sequences), adaptive $K$ controller (`1.60x` vs `1.39x` best fixed $K$), tiny causal transformer parity (`52.9%` fewer target calls, CPU no-KV negative result), and vLLM harness. |
| [Transformer Depth Pruning Research Lab](./depth-pruning-lab) | 3-seed 6-block causal transformer pruning (tail/head/cosine/ablation/random/greedy; `k=3` greedy `PPL=3.29` vs `6.21` head, `1.77x` CPU speedup), attention vs FFN bypass (`33.25` vs `3.79` PPL), recovery (`2.00` PPL), and HF sweep harness. |
| [Arrow-of-Time Video Encoding Shortcut Lab](./arrow-of-time-lab) | H.264 compression-artifact shortcut audit (`120` train / `60` test synthetic videos, `CRF=35`): `encode_then_reverse` hits `91.67%` via I/P-frame drift, collapses to `50.00%` (`reverse_then_encode`) and `51.67%` (`lossless`), inverts to `8.33%` (`opposite_encoding`), and scales monotonically across `CRF 18–40` (`56.7% → 91.7%`). |
| [Bonsai Ternary Companion Lab](./bonsai-ternary-lab) | Cross-platform 27B ternary benchmark (`Ternary-Bonsai-2.5-27B PTQ1_0-mtp`, `5.80 GiB`, `c=2048`): Apple M5 Pro 64 GB MTP off `15.03` → on `16.42 tok/s` (`+9.2%`, `86.8%` draft acc) vs NVIDIA RTX 3060 6 GB MTP off `17.69 tok/s` (`60/65` layers, `13m 55s`) → on `8.39 tok/s` (`52/66` layers, `-52.6%`), `38/38` completed correct across both platforms, plus CPU/MPS STE classifier, `10x` base-3 packing, rotation (`-21%` MSE), and `3/3` tests. |
| [Causal Vision Transformer Companion Lab](./causal_vit_lab) | 3-seed CIFAR-10 ablation (`809k` params, RTX 3060 6 GB) comparing `bidirectional`, `causal`, and `causal_prefix` ViTs: `causal` beats `bidirectional` (`70.23%` vs `67.99%` full-image test acc, `+2.24 pp`), while `causal_prefix` boosts early-prefix accuracy by `+16.42 pp` at 16 patches (`41.68%`) and `+10.57 pp` at 32 patches (`57.13%`), with zero-leakage mask test & plot. |
| [Qwen3.5 2B Thinking vs 4B Direct Lab](./qwen-lab) | Controlled `llama.cpp` CUDA reasoning harness comparing `Qwen3.5-2B` thinking vs `Qwen3.5-4B` direct under a shared `2,048`-token ceiling across GSM8K, MMLU, HumanEval (Docker-sandboxed), IFEval, and synthetic tasks, with RTX 3060 6 GB smoke findings (`2B-on` `134–149 tok/s` at `5.4–5.7 GiB` VRAM; `4B-on` OOM at `ctx=8192`). |
| [Byte-Pair Tokenization from Scratch](./byte_pair_tokenizer_lab) | Pure Python 3.10+ stdlib byte-level BPE lab (`5/5` tests): UTF-8 byte initialization (`0–255`), frequency-ordered nonoverlapping pair merges without crossing document boundaries, deterministic merge replay, and held-out compression inspection. |
| [Gradient Accumulation and Effective Batch Size](./gradient_accumulation_lab) | Pure Python 3.10+ stdlib logistic-regression lab (`4/4` tests): exact weighted vs unweighted microbatch gradient accumulation ($g = \sum_j n_j g_j / \sum_j n_j$), finite-difference verification, uneven final-microbatch bias, and post-accumulation clipping vs per-microbatch stepping. |
| [Split Conformal Prediction and Coverage](./conformal_prediction_lab) | Pure Python 3.10+ stdlib uncertainty-quantification lab (`4/4` tests): finite-sample split conformal quantiles ($k = \lceil(n+1)(1-\alpha)\rceil$), constant-width regression intervals, classification prediction sets, and marginal coverage degradation under heteroscedastic noise shift. |
| [KV Cache: Reading Memory Lab](./kv-cache-lab) | Exact cached vs dense causal attention parity (`8.88e-16` max abs error, `2,080` vs `89,440` dot products), synthetic memory-bound attention scaling (`17.02 µs` @ 256 to `2,403.29 µs` @ 65,536 tokens), Qwen2.5-0.5B KV payload analysis (`12 KiB/tok`, `384 MiB` @ 32k), optional real-model PyTorch harness, animated hero GIF, article, and `4/4` tests. |
| [Prefix Caching: One Token Can Break the Cache](./prefix-cache-lab) | Exact-prefix block-cache simulator (`100` reqs × `8,192` shared + `128` unique tokens): early vs late personalization (`0.76%` vs `97.48%` reuse, `39.33×` fresh-position ratio), LRU capacity cliff (`512` → `520` blocks flips `0%` → `97.48%`), 2-layer causal KV divergence (`0` L1 / `1.193` L2), optional vLLM harness, hero GIF, article, and `7/7` tests. |
| [PagedAttention and KV-Cache Fragmentation Lab](./paged-attention-lab) | Pure Python stdlib allocator benchmark (`10` seeds × `2,000` reqs, `4,096`-slot pool): paging eliminates all fragmentation rejections (`0` vs `3,192` first-fit / `2,920` best-fit), lifts long-request admissions `+61.8%` (`1,047` → `1,694`), proves exact `0.0`-diff paged vs contiguous attention, plus capacity sweep, optional vLLM observer, hero GIF, article, and `8/8` tests. |
| [KV Quantization: Same Bits, Different Grouping](./kv-quantization-lab) | Groupwise 2/4/8-bit KV bit-packing & dequantization (`10` seeds, identical `48 KiB` 4-bit budget = `2.67×` vs FP16): asymmetric `K-channel / V-token` cuts relative attention-output L2 error `3.90×` (`52.60%` → `13.48%`, KL `0.0928` → `0.0084`, top-1 `57.8%` → `86.9%`) on structured outliers vs flat `10.8–11.3%` `iid` control, plus Qwen2.5-7B budget, optional CUDA harness, hero GIF, article, and `7/7` tests. |
| [KV Cache Eviction: Which Tokens to Keep](./kv-eviction-lab) | StreamingLLM / H₂O / SnapKV-inspired attention-eviction lab (`2,048` → `128` budget, `10` seeds): `Sink + recent` cuts relative L2 error from `541.26%` to `0.091%` (`99.92%` mass retained), while `Observed + recent` hits `100%` recurrent-old top-1 retrieval vs `0.21%` unseen-old (blind-spot tradeoff), plus optional Qwen2.5 inspector, hero GIF, article, and `7/7` tests. |
| [The 2 KB Token: Shared Cross-Layer KV Cache Lab](./two-kb-token-lab) | NumPy companion to *The 2KB Token* (`arXiv:2612.40502`): exact algebraic folding vs materialized attention over nibble-packed int4 codes (`1.07–1.35e-15` rel L2 across 3 seeds), cross-layer PCA control (`2.9%` correlated vs `96.8%` independent), 32K-token payload calculator (`45.6–55.7×` hybrid compression for Qwen3 / Llama-3.1-8B), and `5/5` tests. |
| [Angle-Scheduled Muon: Scale-Invariant Optimization Lab](./angle-scheduled-muon-lab) | CPU NumPy companion to *Angle-Scheduled Muon* (`arXiv:2612.34357`, `27` runs: scales `1/4/16` × `3` rules × `3` seeds, exact thin-SVD polar direction): `fixed` degrades `9,209×` (`7.79e-5` → `0.7176`) while `asm` (`1.91e-4`) and `asm_decay` (`2.02e-5`) stay exactly scale-invariant across all scales, with `9/9` tests. |
| [Looped ConvNet Teaching Lab](./looped-convnet-lab) | CPU NumPy companion to *Looped Vision Models* (`arXiv:2612.37755`, `3` seeds on 13×13 center-readout reach task): weight-tied `shared3` (`11` params, `3` passes) expands receptive field to hit `100.0%` acc (`0.0297` loss), matching unshared `independent3` (`29` params, `0.0298`) vs `50.0%` chance for `single` (`11` params), with `5/5` tests. |
| [Slice-Aware MoE Expert Locality Lab](./moe-slice-lab) | Pure Python stdlib companion to *Efficient Serving of LLM Agents on MoE Models* (`arXiv:2612.44757`, `64` experts, `top_k=4`, `16`-expert cache, `3` seeds): at `0.9` locality, `slice_local` lifts cache hit rate `41.8% → 91.9%` and cuts offloaded reads `3.6–6.6×` (`1.53 → 0.31` reads/tok at batch `16`) vs flat `25%` on zero-locality control, with `6/6` tests. |
| [Think Long, Read Once: Attention Dilution Lab](./think-long-read-once-lab) | CPU NumPy companion to Fang et al. (`arXiv:2612.46915`, `1,024` positions × `3,000` trials): softmax target mass plunges `89.45% → 3.14%` from `4` to `1,023` competitors while staying `96.27%` top-1, temperature sharpening (`β=8`) amplifies right winners (`99.97%`) and wrong winners (`0.03%`), plus 2D Q/K alignment, optional Ollama runner, and `8/8` tests. |
| [Epoch-Zero: When Invariance Suppresses a Useful Feature](./epoch-zero-lab) | Analytic eigenvector companion to *Between Randomness and Meaning* (`arXiv:2612.48837`, `5` seeds, `8D → 4D` orthonormal projection): `learned_drop_detail` retains `99.58%` signal accuracy while crushing detail energy to `2.36e-7` (`49.64%` chance vs `99.64%` for `learned_keep_detail` and `66.85%` random), with `4/4` tests. |
| [InvariKV-Inspired Schedule Invariance Companion Lab](./invarikv-companion-lab) | Pure Python stdlib companion to *InvariKV* (`arXiv:2612.48839`, `64` seeds × `96` tokens, refresh interval `8`, keep `6`): position-aligned `invariant` scheduling matches the `[1]` reference `64/64` across all 5 schedules (`[1],[3],[4],[7],[2,7,1,5,3]`), while `delayed` diverges `0/64` at pos `9` on unaligned steps (`[3],[7],mixed`), plus speculative draft-vote rollback isolation (`54` vs leaked `83`) and `5/5` tests. |
| [QDecay-Inspired Query-Conditioned Attention Decay Lab](./qdecay-companion-lab) | CPU NumPy companion to *QDecay* (`arXiv:2612.49109`, trained @ `128`, tested @ `128–8,192`, `200` examples/cell): `fit_query` (`α_local=0.84`, `α_remote=0.0`) hits `100.0%` top-1 accuracy on both local (`75.6–77.1%` mass) and remote retrieval up to `8,192`, whereas `nope` fails local (`0%`), `fixed` (`0.08`) fails remote (`0%`, NLL `481.8`), and `fit_shared` (`0.02`) fails local (`0%`) and collapses remote at `512+` (`100% → 0%`), with `6/6` tests. |
| [DreamDraw Vector Representation Companion Lab](./dreamdraw-vector-lab) | CPU NumPy/SciPy/Pillow companion to *DreamDraw v40* (`arXiv:2612.48847`, `1,600` train / `400` test contours): PCA contour codec rises from `0.8487` IoU (`2` comps) to `0.9928` (`16`) and `0.9995` (`64`), Hungarian bipartite matching cuts 15D token MSE `29.7%–51.4%` across `8–64` paths, plus permutation-invariant SVG (`674 B` / `265 B` gzip), optional official-model runner, and `5/5` tests. |
| [PreMo-Inspired Toy Trajectory Codec Lab](./premo-trajectory-lab) | CPU NumPy companion to *PreMo* (`arXiv:2612.47921`, `3` seeds × `3` families × `100` trials × `6` budgets = `5,400` rows): clamped cubic B-spline + greedy quantized $C^2$ basis refinement cuts overall RMSE `87.8%` (`0.03273 → 0.00400`, `0.0` endpoint error) from budget `0` to `12` (`smooth` stops early at `1.80` updates, `detour` drops `-91.6%`, `fine` drops `-84.5%`), with `5/5` tests. |
| [Optimizer Budget: Matching Effective Weight Decay](./Optimizer-Budget-Companion-Lab) | CPU NumPy companion to Ravi (`arXiv:2612.45397`, `2,400` steps × `5` paired seeds on `16×32` heteroscedastic regression, `0.01` MSE noise floor): matching per-step multiplicative shrinkage (`87.66%` retention) lets Muon-like updates hit `0.01060 ± 0.00015` MSE, whereas reusing the nominal decay coefficient collapses retention to `0.51%` and inflates MSE `1,602×` (`16.988 ± 7.464`), with `4/4` tests. |
| [Platonic Alignment Lab](./platonic-alignment-lab) | CPU NumPy/Matplotlib representational-alignment diagnostics (`3` seeds): independent Gaussian matrices inflate raw linear CKA to `0.94159` at width `2,048` (`n=128`) vs `0.94146` permuted null (`+0.00014` diff), and Orthogonal Procrustes on private-detail clusters keeps `0.785` CKA & `100%` class accuracy while `k=5` NN overlap drops to `17.81%` and exact retrieval to `1.95%`, with plot, article, and `3/3` tests. |
| [DreamOne-Inspired Endpoint Learning Lab](./dreamone-lab) | CPU NumPy companion to *DreamOne* (`arXiv:2612.51192`, `5` seeds × `24` goals × `100` rollouts = `12,000` rollouts/arm): with a frozen linear inverse-dynamics decoder and `50` candidates/goal (`25.52%` acceptance), goal-filtered visual supervision reaches `99.74%` success (`0.0877` mean error) vs `15.63%` (`0.4227`) for matched-budget random selection and `3.48%` (`0.5993`) for the biased prior. |
| [River-1-Base Inspired MoE Routing & Occupancy Lab](./river-moe-lab) | CPU NumPy conditional-expert dispatch & occupancy lab (`512` tokens, `64` experts, `top_k=2`, `32,768 → 1,024` active pairs): grouped sparse dispatch matches dense output within `float32` (`≤3.58e-7`) at **`8.09×`** speedup in included `results.json` (`18.10 → 2.24 ms`) and **`3.35×`** on Apple M5 Pro (`3.25 → 0.97 ms`), plus `E=1,536 / k=16` batch occupancy (`16 → 1,536` distinct experts across batch `1–1,024`). |

### Learning, memory, and forecasting

| Lab | What it explores |
| --- | --- |
| [Decision Transformers with Memory](./dt_mem_working_memory_lab) | Content-addressable working memory, task adaptation, and low-rank fine-tuning concepts. |
| [Sleep-Inspired Continual Learning](./sleep_framework_lab) | Replay, frozen-backbone expansion, distillation, and catastrophic forgetting. |
| [TimesFM-3 Forecasting](./timesfm3_forecasting_lab) | Multivariate forecasting, rolling-origin evaluation, strong baselines, and distribution shift. |
| [Majority-Vote Reliability in Test-Time RL](./vote_lab) | Majority-vote pseudo-label amplification vs collapse, PC-Dr.DPO prompt-conditional robust temperature, unanimous replay, and Table 1 benchmark audit. |
| [Maya a1 Option-Order Sensitivity Audit](./maya_option_order_lab) | Multiple-choice positional bias, cyclic permutation flip rates, slot priors via identical options, and parallel layout order-invariance. |
| [World Models vs Pixel Prediction (JEPA)](./world-models-jepa-lab) | Latent-state transition learning, irreducible pixel entropy vs predictable dynamics, and action-conditioned planning without generative video decoders. |
| [From Demonstrations to Deployment: Physical AI Lab](./physical_ai_deployment_lab) | 2D ridge behavioral cloning, actuator clamping, and closed-loop feedback recovery vs open-loop replay under mid-rollout perturbations. |
| [Chronos-3 Text-Conditioned Forecasting Lab](./chronos-3-article-and-companion-lab) | 12-fold rolling restaurant demand forecasting under `no_note`, `correct_note`, and `wrong_note` calendar arms comparing OLS reference (`38.28 → 8.98` concert-day MAE) vs Amazon Chronos-3 Tiny (`35.67 → 10.50` MAE, `83.3%` coverage) with full article and saved artifacts. |
| [LoopRL Feedback and Test-Time Scaling Lab](./looprl-feedback-lab) | Pure Python stdlib companion to *LoopRL* (`arXiv:2612.32382`): context-selection filter (`accuracy <= 0.5`, `1 < diversity <= 4`), 4-action group-relative policy update (`0.0` advantage on constant-reward groups vs `0.250 → 0.308` on mixed), 20k-trial `k=8` Monte Carlo comparing independent vs correlated errors (`89.8%` vs `68.1%` plurality, `98.3%` vs `75.7%` mixed groups), and `11/11` tests. |

### Physics, quantum systems, and scientific computing

| Lab | What it explores |
| --- | --- |
| [Superfluid Helium Physics Lab](./superfluid_helium_lab) | Lambda phase transitions, Bose-Einstein condensate vs superfluid density fractions, Landau critical velocity ($v_c \approx 58.4$ m/s), phonon-roton dispersion, and two-fluid hydrodynamics. |
| [Black-Hole Bomb Nonlinear Dynamics Lab](./black_hole_bomb_lab) | Superradiant instability saturation, Stuart-Landau Stuart amplitude equations, harmonic mode generation ($A_2 \propto A_1^2$), and synthetic bicoherence phase-locking controls. |
| [Shannon Entropy, Prefix Coding & Language Modeling](./shannon_entropy_lab) | Claude Shannon's source coding theorem, optimal Huffman prefix trees, cross-entropy penalties, and n-gram conditional entropy reduction. |
| [Lorenz Attractor & Stable/Unstable Manifolds](./lorenz_manifolds_lab) | Lorenz-63 chaotic flow (DOP853), exponential sensitivity to $10^{-8}$ perturbations, Jacobian saddle eigen-directions at the origin, and phase-space volume contraction. |
| [From Proofs to Programs in Lean 4](./lean4_proofs_to_programs_lab) | Curry–Howard propositions-as-types, zero-`sorry` Lean 4 kernel proofs (`identity`, `add_zero`, `add_comm`, `double`), and executable Lake build packaging. |
| [Laplace Transforms From Scratch: Poles & Springs](./laplace_transform_from_scratch_lab) | Unilateral Laplace integrals vs meromorphic continuation, regions of convergence ($\text{Re}(s) > \text{Re}(a)$), complex spiral paths, and residue-mode ODE reconstruction. |
| [Forced Damped Oscillator & Transient Decomposition](./laplace_forced_oscillator_lab) | Analytic Laplace transient vs steady-state decomposition, system vs input pole maps, resonance curves, and $10^{-12}$ agreement with `solve_ivp`. |
| [Van der Pol Solution Operator with DeepONet](./neural_operator_vanderpol_lab) | Nonlinear Van der Pol limit-cycle dynamics ($\mu = 1$), branch-trunk DeepONet operator learning on 41 forcing sensors + initial states, and held-out trajectory generalization. |
| [Post-Quantum Cryptography Research Lab](./pqc-research-lab) | OpenSSL 3.5+ ML-KEM-512/768/1024 (`768–1,568 B`), ML-DSA-44/65/87 (`2,420–4,627 B`), SLH-DSA (`7,856 B`) vs RSA-3072 (`384 B`), HKDF/AES-GCM implicit-rejection checks, and loopback TLS 1.3 `X25519MLKEM768` handshake verification. |
| [Model 7 Math Demonstrations](./model7-lab) | Pure Python 3.10+ stdlib exact rational DP for the Deng & Wang (2026) graph coupon-collector counterexample (`3+3+3+3` vs `4+4+4` vs `12`) and log-space figure-eight Kashaev invariant convergence (`N=10 → 10,000`, `2.0384` toward `2.0299`). |
| [Optical Transmission Calibration Lab (OpticsLab)](./opticslab-calibration-lab) | Pure Python stdlib companion to *OpticsLab* (`arXiv:2612.13082`, `1,000` tasks, `30`-read budget): dark+bright+sample `calibrated` cuts MAE `12.7×` (`0.0842 → 0.0066`) for `100%` accuracy / `94.9%` strict pass vs `5.7%` `raw` and `18.3%` `overconfident_calibrated`, with `6/6` tests. |

**Where to begin?** For GPU benchmarking, start with the [OCR Master Leaderboard](./dots_ocr_lab), [ASR Leaderboard](./asr_benchmark_lab), or [Embedding & Reranker Leaderboard](./embedding_benchmark_lab). For architectures, try [Vision Transformers](./vit_patch_lab) or [gMLP](./gmlp_spatial_gating_lab). For agents, see [Small Agent Continual Learning](./small-agent-learning-lab) or [Agent Cost Optimization](./agent_cost_optimization_lab).

## Getting started

Each directory is self-contained. Install dependencies inside the lab you want to run rather than treating the monorepo as a single package.

**1. Clone the repository and choose a lab.**

```bash
git clone https://github.com/AdityaInamdar334/Deep-Learning-Implementations.git
cd Deep-Learning-Implementations
cd vit_patch_lab
```

**2. Create a virtual environment.**

```bash
python3 -m venv .venv
source .venv/bin/activate
```

On Windows PowerShell: `.venv\Scripts\Activate.ps1`.

**3. Install dependencies and run tests.**

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
```

**4. Run an experiment.** Check the lab's `README.md` for its exact entry point, flags, runtime, and optional model/dataset downloads.

```bash
python -m vit_lab.benchmark --seeds 3 --output results/benchmark.json
```

## How the experiments are designed

1. **Start with a question.** Every experiment tests a mechanism or hypothesis, not just a headline metric.
2. **Use simple baselines.** Complex architectures and training loops are compared directly against simpler alternatives.
3. **Control randomness.** Experiments expose seeds and save machine-readable JSON/CSV artifacts.
4. **Probe failure modes.** Ablations, corrupted inputs, distribution shifts, library regressions, and negative results are documented openly.
5. **Verify the implementation.** Unit tests check tensor shapes, causal masking, numerical invariants, and contracts.
6. **Separate evidence from inspiration.** Toy simulations and small-hardware runs are never presented as official paper replications.

> Read each lab's `README.md`, `BENCHMARK_NOTES.md`, or `results/` before comparing numbers—results are scoped to their specific task, dataset, and hardware.

## Repository structure

```text
Deep-Learning-Implementations/
├── README.md
├── LICENSE
├── .gitignore
├── articles/
├── agent-engine-lab/
├── Agent-Selective-Undo-Companion-Lab/
├── agent-skill-eval-lab/
├── agent_cost_optimization_lab/
├── ai-attractor-lab/
├── ai_pacing_oversight_lab/
├── amd-first-run/
├── angle-scheduled-muon-lab/
├── apple-silicon-inference-lab/
├── applied-deep-learning-lab/
├── approximate-inference-lab/
├── arrow-of-time-lab/
├── asr_benchmark_lab/
├── attention-lab/
├── autoencoder-guided-lab/
├── beautiful-code-lab/
├── benchmark_auditing_lab/
├── black_hole_bomb_lab/
├── bonsai-ternary-lab/
├── botpsy_offline_agent_lab/
├── bounded-verification-lab/
├── byte_pair_tokenizer_lab/
├── c_xor_neural_network_lab/
├── causal_vit_lab/
├── chronos-3-article-and-companion-lab/
├── classic_ocr_lab/
├── clocktower_belief_lab/
├── cnn-lab/
├── compiler_comparison_lab/
├── conformal_prediction_lab/
├── context-window-8gb-lab/
├── cpu_arc_lab/
├── ddpm-lab/
├── decaf-budget-lab/
├── decision-models-from-scratch/
├── deepseek_ocr_lab/
├── depth-pruning-lab/
├── distributed_science_agent_lab/
├── dolphin_ocr_lab/
├── dolphin_v2_ocr_lab/
├── dots_ocr_lab/
├── dreamdraw-vector-lab/
├── dreamone-lab/
├── dt_mem_working_memory_lab/
├── elephant_goldfish_review_lab/
├── embedding_benchmark_lab/
├── emeans-lab/
├── engineering-judgment-lab/
├── epoch-zero-lab/
├── evolver_lab/
├── feedforward_research_lab/
├── firered_ocr_lab/
├── four-layer-eval-lab/
├── fp4-attention-lab/
├── frontier_monitor_lab/
├── generative-models-lab/
├── glm_ocr_lab/
├── gmlp_spatial_gating_lab/
├── got_ocr2_lab/
├── gpu-bandwidth-contention-lab/
├── gqa_companion_lab/
├── gradient_accumulation_lab/
├── granite_docling_lab/
├── graph-rag-lab/
├── grok5-performance-lab/
├── harness2-companion-lab/
├── head-mask-lab/
├── hourglass_transformer_lab/
├── hunyuan_ocr_lab/
├── iac-lab/
├── ide_trust_boundary_lab/
├── inference_lab/
├── infmem-memory-lab/
├── intelligence_detours_lab/
├── internvl35_ocr_lab/
├── invarikv-companion-lab/
├── iwsp_companion_lab/
├── kv-cache-lab/
├── kv-eviction-lab/
├── kv-quantization-lab/
├── laplace_forced_oscillator_lab/
├── laplace_transform_from_scratch_lab/
├── laptop-search-lab/
├── latent-lab/
├── lean4_proofs_to_programs_lab/
├── least-privilege-agent-lab/
├── LegatoServe-Companion-Lab/
├── lfm25_vl_ocr_lab/
├── lighton_ocr_lab/
├── linear-factor-lab/
├── linear_algebra_visual_lab/
├── llada_live_lab/
├── LlamaCPP-1.3.0-Companion-Lab/
├── llm-batching-goodput-figures/
├── llm-persistent-resource-lab/
├── llm_steering_interpretability_lab/
├── local-agent-routing-lab/
├── local-five-tools-lab/
├── local-inference-duel-lab/
├── local-llm-diagnostics-lab/
├── local-llm-economics-lab/
├── local-rag-1000-lab/
├── looped-convnet-lab/
├── looped-transformers-lab/
├── looprl-feedback-lab/
├── lora_companion_lab/
├── lorenz_manifolds_lab/
├── maya_option_order_lab/
├── mineru_ocr_lab/
├── ml-methodology-lab/
├── model7-lab/
├── moe_frontier_lab/
├── moe-slice-lab/
├── moe_streaming_lab/
├── monte-carlo-lab/
├── n8n-agent-lab/
├── nanbeige-local-agent/
├── nanonets_ocr_lab/
├── nemotron_parse_lab/
├── neox-int8-lab/
├── neox_companion_lab/
├── neox_generation_lab/
├── neural-memory-lab/
├── neural-weight-topology-lab/
├── neural_operator_vanderpol_lab/
├── nod_agent_os_lab/
├── numerical_computation_lab/
├── o-means-lab/
├── ocr_benchmark_lab/
├── offline-whisper-lab/
├── one-gpu-five-users-lab/
├── opticslab-calibration-lab/
├── optimization-lab/
├── Optimizer-Budget-Companion-Lab/
├── optimizer-debug-lab/
├── paged-attention-lab/
├── partition-function-lab/
├── physical_ai_deployment_lab/
├── platonic-alignment-lab/
├── platos-key-lab/
├── pocock_lab/
├── pqc-research-lab/
├── prefix-cache-lab/
├── premo-trajectory-lab/
├── primer_ez_transformer_lab/
├── probability_information_lab/
├── protoguard-companion-lab/
├── pytorch_fpga_companion_lab/
├── qdecay-companion-lab/
├── quantization-quality-lab/
├── qwen-lab/
├── qwen25_vl_ocr_lab/
├── qwen3_vl_4b_ocr_lab/
├── qwen3_vl_ocr_lab/
├── qwen4-lab/
├── qwen4-omlx-pi-lab/
├── qwenputer_educational_lab/
├── rag-retrieval-lab/
├── regularization-lab/
├── representation-learning-from-scratch/
├── representation-learning-lab/
├── representation_learning_lab/
├── research-generalization-lab/
├── research_agent_lab/
├── river-moe-lab/
├── roast_room_decision_lab/
├── rsi_evaluation_lab/
├── self_rewriting_weights_lab/
├── sequence-lab/
├── shannon_entropy_lab/
├── sleep_framework_lab/
├── small-agent-learning-lab/
├── smolvlm2_ocr_lab/
├── specialist-agent-lab/
├── speculative-research-lab/
├── spikelab_bounded_agent_lab/
├── spotify_shunt_routing_lab/
├── structured-ai-lab/
├── structured-probability-lab/
├── superagent_lifecycle_lab/
├── superfluid_helium_lab/
├── swift-qwen4-local-lab/
├── swiglu_from_scratch_lab/
├── think-long-read-once-lab/
├── timesfm3_forecasting_lab/
├── tool_calling_benchmark_lab/
├── trapman-deception-lab/
├── trillion_moe_serving_lab/
├── two-kb-token-lab/
├── vit_patch_lab/
├── vote_lab/
├── weight_space_programming_lab/
├── weight_space_reading_audit_lab/
└── world-models-jepa-lab/
```

## Adding a new lab

1. Create a clearly named folder at the repository root.
2. Include a focused `README.md` covering the research question, setup, commands, evaluation methodology, and limitations.
3. Include executable code, tests, a dependency spec, and saved benchmark outputs where feasible.
4. Cite original research and clearly label any independent reproductions or deviations.
5. Add the lab to the relevant catalog table above and bump the lab count badge.
6. Commit and push:

```bash
git add <lab_dir> README.md
git commit -m "Add <lab_dir>"
git push origin main
```

## Research attribution and license

Each project acknowledges the papers, engineering reports, and repositories that motivated it in its own documentation. Original publications and their reported figures belong to their respective authors. Unless stated otherwise, code here is an independent educational implementation and is **not affiliated with or endorsed by** the original research organizations.

The repository's own code is distributed under the [MIT License](LICENSE). Third-party models, datasets, checkpoints, and upstream code carry their own licenses.

---

**Read the explanation. Run the experiment. Challenge the result.**
