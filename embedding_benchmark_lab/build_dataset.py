"""Deterministic 5-regime retrieval benchmark corpus & labeled queries.

Generates:
  - data/corpus.jsonl   (120 realistic technical, financial, legal, and OCR/ASR benchmark documents)
  - data/queries.jsonl  (75 labeled queries: 15 per regime across 5 failure modes)

All documents and queries are deterministic and committed in git so anyone cloning
this lab gets bitwise-identical Recall@k, MRR@10, and NDCG@10 comparisons.
"""

from __future__ import annotations

import json
from pathlib import Path


OUT_DIR = Path(__file__).parent / "data"


DOCS: list[dict] = [
    # --- Cluster 1: Exact Lexical / Operational Records (24 docs) ---
    {
        "id": "lex-001",
        "domain": "invoice",
        "text": "Invoice reference INV-1004 issued to Meridian Cloud Labs. Storage: 251.00, Compute: 320.00, Support: 115.00, Network: 412.00. Total amount due: 1098.00 USD. Payment terms Net-30.",
    },
    {
        "id": "lex-002",
        "domain": "invoice",
        "text": "Invoice reference INV-1009 issued to Meridian Cloud Labs. Storage: 484.00, Compute: 637.00, Support: 392.00, Network: 283.00. Total amount due: 1796.00 USD. Payment terms Net-45.",
    },
    {
        "id": "lex-003",
        "domain": "invoice",
        "text": "Invoice reference INV-1017 issued to Harbor Robotics Inc. Storage: 192.00, Compute: 814.00, Support: 210.00, Network: 154.00. Total amount due: 1370.00 USD. Paid via ACH reference ACH-90412.",
    },
    {
        "id": "lex-004",
        "domain": "invoice",
        "text": "Invoice reference INV-1022 issued to Cedar BioAnalytics. Storage: 640.00, Compute: 1120.00, Support: 450.00, Network: 310.00. Total amount due: 2520.00 USD. Purchase order PO-77319-B.",
    },
    {
        "id": "lex-005",
        "domain": "receipt",
        "text": "NORTHSTAR HARDWARE #400, 418 INDUSTRIAL WAY SUITE B. DATE 2026-11-10 14:20. RECEIPT TXN-8800-K9. SKU-101 HEX BOLT PACK 5 $49.95, SKU-205 EPOXY ADHESIVE 1 $16.20, SKU-319 SANDING DISCS 4 $51.48, SKU-442 WORK GLOVES L 1 $13.91. SUBTOTAL $131.54, TAX 8.25% $10.85, TOTAL DUE $142.39. AUTH CODE 731000.",
    },
    {
        "id": "lex-006",
        "domain": "receipt",
        "text": "NORTHSTAR HARDWARE #401, 418 INDUSTRIAL WAY SUITE B. DATE 2026-11-11 14:21. RECEIPT TXN-8801-K9. SKU-102 HEX BOLT PACK 4 $56.56, SKU-206 EPOXY ADHESIVE 2 $34.06, SKU-320 SANDING DISCS 2 $34.78, SKU-443 WORK GLOVES L 2 $26.28. SUBTOTAL $151.68, TAX 8.25% $12.51, TOTAL DUE $164.19. AUTH CODE 731137.",
    },
    {
        "id": "lex-007",
        "domain": "receipt",
        "text": "PACIFIC SUPPLY DEPOT #118. DATE 2026-10-03 09:42. RECEIPT TXN-9412-M4. SKU-884 TORQUE WRENCH 1 $89.00, SKU-512 SILICONE SEALANT 3 $27.75. SUBTOTAL $116.75, TAX 7.50% $8.76, TOTAL DUE $125.51. AUTH CODE 418902.",
    },
    {
        "id": "lex-008",
        "domain": "spec",
        "text": "Technical Specification SPEC-5000: Quantized Attention Kernel. The fused block-sparse operator runs in O(n log n) time with learning rate lr = 3e-4, stability constant eps = 1e-8, and L = 20 layers. Unauthorized redistribution incurs liquidated damages of $36,000 per incident under Agreement REF-5500.",
    },
    {
        "id": "lex-009",
        "domain": "spec",
        "text": "Technical Specification SPEC-5005: Quantized Attention Kernel. The fused block-sparse operator runs in O(n log n) time with learning rate lr = 1e-4, stability constant eps = 1e-6, and L = 26 layers. Unauthorized redistribution incurs liquidated damages of $48,000 per incident under Agreement REF-5505.",
    },
    {
        "id": "lex-010",
        "domain": "incident",
        "text": "Incident INC-4418 (Severity 1): Production API gateway returned HTTP 503 for 11 minutes in us-east-1 due to TLS certificate expiry on ingress-prod-03. Root cause: cert-manager webhook secret mismatch. Remediation: rotated secret key cm-wh-v4 and pinned alert threshold to 14 days.",
    },
    {
        "id": "lex-011",
        "domain": "incident",
        "text": "Incident INC-4429 (Severity 2): Elevated p99 latency on embedding-worker-07 triggered CUDA error ERR_OOM_8007 during batch_size=256 inference. Fixed by enabling dynamic token batching capped at max_tokens=16384 and setting PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True.",
    },
    {
        "id": "lex-012",
        "domain": "incident",
        "text": "Incident INC-4451 (Severity 3): Nightly ETL snapshot job DAG-billing-v2 stalled on shard pg_part_2026_11 awaiting lock from vacuum process PID 28419. Resolved by rescheduling autovacuum outside the 02:00-03:30 UTC window.",
    },
    {
        "id": "lex-013",
        "domain": "legal",
        "text": "Agreement REF-7102 Section 14.2(b): Customer data processed via the OCR extraction endpoint must be purged within 24 hours of task completion. No training or fine-tuning on Customer Content is permitted without signed Addendum ADD-2026-09.",
    },
    {
        "id": "lex-014",
        "domain": "legal",
        "text": "Agreement REF-7108 Section 9.4(a): Enterprise SLA guarantees 99.95% monthly uptime excluding scheduled maintenance windows announced 72 hours in advance. Service credits cap at 20% of the affected monthly invoice.",
    },
    {
        "id": "lex-015",
        "domain": "config",
        "text": "Deployment manifest for worker-ocr-eu: image registry.internal/ocr-vlm:2.4.1, environment flag BNB_4BIT_COMPUTE_DTYPE=bfloat16, flag TRANSFORMERS_VER=5.19.0, GPU limit 6144Mi, readiness probe /healthz every 10s.",
    },
    {
        "id": "lex-016",
        "domain": "config",
        "text": "Deployment manifest for worker-asr-us: image registry.internal/asr-ct2:1.8.0, environment flag CT2_COMPUTE_TYPE=int8_float16, flag VAD_MIN_SILENCE_MS=350, GPU limit 4096Mi, readiness probe /ready every 5s.",
    },
    {
        "id": "lex-017",
        "domain": "support",
        "text": "Ticket ZD-90342: User reports 401 Unauthorized when rotating API key prefix sk-live-7a9c. Cause: client SDK cached Authorization header across HTTP/2 pooled connections. Fix: upgrade SDK to v3.2.4 which invalidates pool on 401.",
    },
    {
        "id": "lex-018",
        "domain": "support",
        "text": "Ticket ZD-90388: Enterprise SSO login failed with SAML error ERR_AUD_MISMATCH after migrating Okta app ID 0oa18f4k. Fix: update SP Entity ID URI to https://auth.example.com/saml/v2/metadata.",
    },
    {
        "id": "lex-019",
        "domain": "release",
        "text": "Release Note v4.12.0 (Build b84bc0e): Added Byte-Pair Tokenizer lab, Weighted Gradient Accumulation lab, and Split Conformal Prediction lab. All 13 unit tests run on pure Python 3.10+ standard library with zero external dependencies.",
    },
    {
        "id": "lex-020",
        "domain": "release",
        "text": "Release Note v4.11.3 (Build eb32fbf): Added InternVL3.5-2B-HF, SmolVLM2-2.2B-Instruct, and dots.ocr labs to the RTX 3060 OCR suite, bringing total verified coverage to 21 labs, 26 models, and 4,772 measured runs.",
    },
    {
        "id": "lex-021",
        "domain": "hardware",
        "text": "Host profile gpu-node-nitro: NVIDIA GeForce RTX 3060 Laptop GPU, 6144 MiB total VRAM (5806 MiB usable CUDA), Compute Capability sm_86, Driver 595.112.07, CUDA 13.2, AMD Ryzen 7 5800H (16 logical CPUs), Linux x86_64.",
    },
    {
        "id": "lex-022",
        "domain": "hardware",
        "text": "Host profile mac-node-m5: Apple M5 Pro SoC with 64 GB unified memory, Metal 3 MPS backend, running llama.cpp Q4_K_M and PTQ1_0 ternary models at 16.42 tok/s with MTP enabled.",
    },
    {
        "id": "lex-023",
        "domain": "audit",
        "text": "Audit Ref AUD-3100: Regional revenue reconciliation completed for FY2024 Q1-Q4. Parenthesized figures indicate net accounting adjustments. Final sign-off recorded by Controller M. Chen on 2025-01-18.",
    },
    {
        "id": "lex-024",
        "domain": "audit",
        "text": "Audit Ref AUD-3214: Security penetration test identified zero critical issues, one medium CSRF token rotation flaw in /api/v1/export, and two informational TLS header findings. Re-test passed on 2026-04-09.",
    },

    # --- Cluster 2: Semantic Paraphrase / Conceptual ML & AI (24 docs) ---
    {
        "id": "sem-001",
        "domain": "ml_concept",
        "text": "Catastrophic forgetting occurs when a neural network trained sequentially on a new task rapidly overwrites the parameters needed to perform well on earlier tasks. Replay buffers, elastic weight consolidation, and distillation help retain prior knowledge.",
    },
    {
        "id": "sem-002",
        "domain": "ml_concept",
        "text": "Temperature scaling divides logits by a single scalar parameter fitted on a held-out validation set before softmax. It preserves argmax classification accuracy while sharply reducing expected calibration error (ECE) for overconfident networks.",
    },
    {
        "id": "sem-003",
        "domain": "ml_concept",
        "text": "Gradient accumulation lets a trainer simulate a large effective batch size on limited GPU memory by summing gradients over multiple small microbatches before performing a single optimizer step. Proper scaling weights each microbatch by its sample or token count.",
    },
    {
        "id": "sem-004",
        "domain": "ml_concept",
        "text": "Split conformal prediction uses residual scores computed on an independent calibration split to construct finite-sample prediction intervals with distribution-free marginal coverage guarantees under exchangeability.",
    },
    {
        "id": "sem-005",
        "domain": "ml_concept",
        "text": "Byte-pair encoding (BPE) starts with individual characters or UTF-8 bytes and iteratively merges the most frequent adjacent pair into a new subword symbol until the target vocabulary size is reached.",
    },
    {
        "id": "sem-006",
        "domain": "ml_concept",
        "text": "Grouped-query attention (GQA) reduces KV-cache memory during autoregressive decoding by sharing each key and value projection head across a group of multiple query heads while keeping multi-head query expressiveness.",
    },
    {
        "id": "sem-007",
        "domain": "ml_concept",
        "text": "Direct Preference Optimization (DPO) aligns a language model with human preferences directly from chosen-vs-rejected pairs using a closed-form binary cross-entropy objective, removing the need to train a separate reward model or run PPO.",
    },
    {
        "id": "sem-008",
        "domain": "ml_concept",
        "text": "Speculative decoding pairs a tiny fast draft model with a larger target verifier. The target checks multiple drafted tokens in a single parallel forward pass and applies exact rejection sampling so the output distribution matches the target exactly.",
    },
    {
        "id": "sem-009",
        "domain": "ml_concept",
        "text": "Rotary Position Embeddings (RoPE) inject relative token distances into self-attention by rotating query and key vector pairs in 2D subspaces at geometrically decaying frequencies.",
    },
    {
        "id": "sem-010",
        "domain": "ml_concept",
        "text": "Reciprocal Rank Fusion (RRF) combines ranked retrieval lists from heterogeneous systems such as BM25 and dense vectors by summing 1 / (k + rank) across lists, requiring no score normalization between lexical and cosine similarities.",
    },
    {
        "id": "sem-011",
        "domain": "ml_concept",
        "text": "Maximal Marginal Relevance (MMR) reranks candidate passages to balance query relevance against inter-document diversity, penalizing candidates that are overly similar to documents already selected.",
    },
    {
        "id": "sem-012",
        "domain": "ml_concept",
        "text": "Cross-encoder rerankers concatenate the query and candidate passage together so self-attention can attend directly between every query term and passage word, achieving higher precision than bi-encoders at the cost of higher per-query latency.",
    },
    {
        "id": "sem-013",
        "domain": "ml_concept",
        "text": "Matryoshka Representation Learning trains embedding vectors so that early prefix dimensions carry the most useful semantic signal, allowing vectors to be truncated from 768d to 256d or 128d with graceful accuracy decay.",
    },
    {
        "id": "sem-014",
        "domain": "ml_concept",
        "text": "LoRA freezes pretrained weight matrices and injects trainable low-rank adapter pairs A and B whose product BA approximates the fine-tuning weight update, cutting optimizer memory dramatically.",
    },
    {
        "id": "sem-015",
        "domain": "ml_concept",
        "text": "FlashAttention avoids materializing the full N x N attention matrix in slow HBM by tiling query, key, and value blocks inside fast on-chip SRAM using online softmax rescaling.",
    },
    {
        "id": "sem-016",
        "domain": "ml_concept",
        "text": "Mixed-precision training stores master weights in FP32 while executing forward and backward matrix multiplications in BF16 or FP16 on Tensor Cores, reducing memory bandwidth pressure and accelerating throughput.",
    },
    {
        "id": "sem-017",
        "domain": "ml_concept",
        "text": "Mixture-of-Experts (MoE) layers route each token to only the top-k specialized feed-forward experts, increasing total parameter capacity while keeping per-token FLOPs roughly constant.",
    },
    {
        "id": "sem-018",
        "domain": "ml_concept",
        "text": "Contrastive representation learning pulls embeddings of positive pairs together while pushing negative pairs apart on the unit hypersphere, preventing dimensional collapse where all inputs map to a constant vector.",
    },
    {
        "id": "sem-019",
        "domain": "ml_concept",
        "text": "Grad-CAM generates visual attribution heatmaps for convolutional and vision classifiers by weighting final spatial feature maps with the global-average-pooled gradients of the target class score.",
    },
    {
        "id": "sem-020",
        "domain": "ml_concept",
        "text": "Voice Activity Detection (VAD) segments continuous audio into speech and silence frames so downstream speech-to-text models avoid wasting compute or hallucinating words on background noise.",
    },
    {
        "id": "sem-021",
        "domain": "ml_concept",
        "text": "Barge-in handling in full-duplex voice agents immediately flushes queued text-to-speech playback buffers when the user starts speaking, creating natural conversational interruptions.",
    },
    {
        "id": "sem-022",
        "domain": "ml_concept",
        "text": "World models such as RSSM learn a compact latent dynamics transition function from observations and actions, enabling an agent to simulate future trajectories in imagination without predicting raw pixels.",
    },
    {
        "id": "sem-023",
        "domain": "ml_concept",
        "text": "Prompt caching reuses precomputed KV-cache states for repeated system instructions and long document prefixes, slashing time-to-first-token (TTFT) and API input-token billing.",
    },
    {
        "id": "sem-024",
        "domain": "ml_concept",
        "text": "Group leakage in machine learning evaluation happens when closely related records from the same user, patient, or document appear in both training and test splits, producing deceptively inflated validation accuracy.",
    },

    # --- Cluster 3: Technical Systems & OCR/ASR Engineering Findings (24 docs) ---
    {
        "id": "tech-001",
        "domain": "ocr_bug",
        "text": "In Nemotron-3.5-Parse, upgrading to transformers>=5.20 caused a silent >50x slowdown because generate() switched from past_key_values= to cache=, and custom forward/prepare_inputs_for_generation called del kwargs, discarding the KV cache and re-running the 400M vision encoder every token. Pinning transformers==5.19.0 restored 2.08-3.95 s/page.",
    },
    {
        "id": "tech-002",
        "domain": "ocr_bug",
        "text": "In LiquidAI LFM2.5-VL-3B, default 4-bit bitsandbytes quantization silently blinded the model (0% recall) because Siglip2VisionEmbeddings.patch_embedding is an nn.Linear instead of nn.Conv2d. Casting pixel_values to the quantized uint8 weight dtype truncated [-1, +1] pixels to integers. Skipping vision_tower and patch_embedding fixed it completely.",
    },
    {
        "id": "tech-003",
        "domain": "ocr_bug",
        "text": "In dots.ocr under transformers 5.x, meta-tensor initialization overwrote the non-persistent VisionRotaryEmbedding.inv_freq buffer with random N(0, 0.02) noise (max diff 1.026 vs 1/10000^(2i/d)), scrambling 2D ViT RoPE so every page returned a blank Picture bbox. Restoring inv_freq raised recall from 0% to 100% across all 192 layout runs.",
    },
    {
        "id": "tech-004",
        "domain": "ocr_system",
        "text": "Qwen3-VL-4B-Instruct quantized to 4-bit NF4 consumed 3,672 MiB peak device VRAM on an RTX 3060 6 GB—1,028 MiB less than native BF16 Qwen3-VL-2B-Instruct (4,700 MiB)—while achieving 192/192 exact 0.0000 clean CER and fixing 2B's sans-serif lr->Ir error on mixed fine print.",
    },
    {
        "id": "tech-005",
        "domain": "ocr_system",
        "text": "Base Qwen2.5-VL-3B-Instruct (4-bit NF4) tied OCR-finetuned Nanonets-OCR2-3B at 192/192 exact 0.0000 clean CER and 100% recall across all 7 categories while running 1.6-2.0x faster (4.77-4.88 s parity, 12.26 s dense table) because compact GFM Markdown uses half the output tokens of HTML tables.",
    },
    {
        "id": "tech-006",
        "domain": "ocr_system",
        "text": "ByteDance Dolphin v1 (0.39B Swin+mBART) suffered Stage-1 crop collapse on 3/6 noisy receipts (0% recall). Dolphin-v2 (3.75B Qwen2.5-VL 4-bit NF4) cured receipt collapse to 100% recall, though tight Stage-1 table boxes still truncated bottom rows on 5/30 sparse borderless parity invoices.",
    },
    {
        "id": "tech-007",
        "domain": "ocr_system",
        "text": "Classic det+rec OCR engines RapidOCR (PP-OCRv4 CPU ONNX, 0 MiB VRAM) and EasyOCR (CRAFT+CRNN GPU, 2,778 MiB VRAM) excel on single-column receipts and tables (RapidOCR 0.0000 CER in 0.87-1.45 s) but collapse to ~0.63 CER on two-column layouts because line-box sorting interleaves left and right columns.",
    },
    {
        "id": "tech-008",
        "domain": "ocr_system",
        "text": "InternVL3.5-2B-HF uses dynamic 448x448 tiling via InternViT-300M paired with Qwen3-1.7B in native BF16. It tied Qwen3-VL-2B-Instruct at 174/192 exact 0.0000 CER but required +608 MiB more VRAM (5,308 vs 4,700 MiB) and 5-15% longer hard-page latency due to multi-tile activations.",
    },
    {
        "id": "tech-009",
        "domain": "ocr_system",
        "text": "SmolVLM2-2.2B-Instruct (SigLIP-SO400M + SmolLM2-1.7B) decoded 1.4x faster at 42-45 tok/s and achieved 0.0000 raw+clean CER on dense tables, but suffered LLM-prior hallucination on technical code/math (0.2424 CER on mixed_fineprint) and dropped invoice headers on 100% of degraded scans.",
    },
    {
        "id": "tech-010",
        "domain": "ocr_system",
        "text": "Granite-Docling-V2-500M achieved the lowest VRAM among accurate GPU parsers at 1,668-1,672 MiB and the fastest accurate warm parity throughput (1.87-2.07 s/page, 29-32 ppm) with 100% valid DocLang/OTSL XML across all 192 runs.",
    },
    {
        "id": "tech-011",
        "domain": "ocr_system",
        "text": "LightOnOCR-3-0.8B and Qwen3.5-based models use Gated DeltaNet layers. Without compiled causal_conv1d CUDA kernels on a gcc-less host, transformers falls back to slow Python recurrence at only 3.0-3.6 tok/s.",
    },
    {
        "id": "tech-012",
        "domain": "ocr_system",
        "text": "On gcc-less Linux hosts, bitsandbytes and Triton raise 'Failed to find C compiler'. Installing ziglang via pip and pointing CC to a .venv/bin/zig-cc wrapper script compiles Triton CUDA glue cleanly without root privileges or apt install gcc.",
    },
    {
        "id": "tech-013",
        "domain": "ocr_prompt",
        "text": "FireRed-OCR-2B, GLM-OCR, HunyuanOCR-1.5 (parse mode), and dots.ocr (prompt_ocr mode) all exhibit an OmniDocBench header-stripping prior that omits page headers and title banners, scoring ~0.0789 CER on two_column. Structured layout prompting in dots.ocr restores 100% recall.",
    },
    {
        "id": "tech-014",
        "domain": "asr_system",
        "text": "On the 30-model RTX 3060 6 GB ASR leaderboard, Audio-LLMs swept the Top 4: #1 Qwen3-ASR-1.7B (3.98% WER), #2 Granite-Speech-3.3-2B NF4 (4.31% WER, 2.47 GB), #3 Fun-ASR-Nano-2512 (4.88% WER, 2.27 GB, 9.76% on 5 dB noise), and #4 Voxtral-Mini-3B NF4 (5.12% WER).",
    },
    {
        "id": "tech-015",
        "domain": "asr_system",
        "text": "Voxtral-Mini-4B-Realtime operates in a streaming 12.5 Hz causal regime achieving 5.77% WER at 1.1x real-time on an RTX 3060 6 GB, trading slight accuracy relative to offline Whisper-Large-v3 for continuous low-latency emission.",
    },
    {
        "id": "tech-016",
        "domain": "asr_system",
        "text": "Wav2Vec2-Base-960h pure-CTC set the throughput and energy efficiency records on the RTX 3060 6 GB ASR leaderboard at 716x real-time and 316 Joules per audio hour, while Moonshine-Tiny won edge VRAM at just 600 MiB.",
    },
    {
        "id": "tech-017",
        "domain": "asr_system",
        "text": "Faster-Whisper-Turbo paired with Silero VAD achieved 267 ms median word-timestamp drift while running inside 1.51 GB VRAM using CTranslate2 quantized kernels.",
    },
    {
        "id": "tech-018",
        "domain": "systems",
        "text": "In the Bonsai 27B ternary benchmark (Ternary-Bonsai-2.5-27B PTQ1_0-mtp, 5.80 GiB), enabling Multi-Token Prediction (MTP) accelerated Apple M5 Pro 64 GB by +9.2% (15.03 to 16.42 tok/s, 86.8% draft acceptance), whereas on RTX 3060 6 GB it dropped throughput by -52.6% (17.69 to 8.39 tok/s) because extra draft layers forced CPU offloading from 60/65 to 52/66 GPU layers.",
    },
    {
        "id": "tech-019",
        "domain": "systems",
        "text": "In the Causal Vision Transformer CIFAR-10 ablation (809k params, 3 seeds), causal attention beat bidirectional attention on full-image test accuracy (70.23% vs 67.99%, +2.24 pp), while causal_prefix boosted 16-patch early-prefix accuracy by +16.42 pp.",
    },
    {
        "id": "tech-020",
        "domain": "rag_system",
        "text": "AthenaPrep combines CAT-aware Okapi BM25 (preserving math tokens like 40%, x^2, gcd) with TF-IDF/TruncatedSVD dense vectors (FAISS IndexFlatIP), RRF fusion (k=60), and MMR (lambda=0.85). Pure RRF reached 1.000 MRR, 1.000 Recall@3, and 0.992 NDCG@3.",
    },
    {
        "id": "tech-021",
        "domain": "rag_system",
        "text": "AthenaPrep's 5-layer validator runs structural integrity checks, independent SymPy symbolic answer-key verification, ambiguity/domain detection (e.g., flagging 4x + 9/x without x > 0), TF-IDF/3-gram Jaccard deduplication, and cognitive-load difficulty calibration, achieving F1=1.00 on 12 adversarial fault cases.",
    },
    {
        "id": "tech-022",
        "domain": "rag_system",
        "text": "In the 129,024-row RAG chunking sweep, BM25 k=5 jumped from 37.2% to 91.3% recall as chunk size grew, but inverted sharply under a fixed 128-word context budget where smaller overlapping chunks achieved 68.8% vs 1.0% for oversized chunks.",
    },
    {
        "id": "tech-023",
        "domain": "eval_system",
        "text": "In the four-layer evaluation harness, Jaccard token overlap was blind to semantic contradictions (100% pass rate on inverted answers), whereas deterministic oracle checks separated strong (94.8%) from degraded (82.8%) runs with paired bootstrap CI [-14%, -10%].",
    },
    {
        "id": "tech-024",
        "domain": "agent_system",
        "text": "Stepwise least-privilege authorization in a 3-step agent workflow cut cumulative permission exposure by 66.7% (9.0 to 3.0 permission-steps) and blocked 9/9 unauthorized probes (vs 3/9 under static task-level grants) with zero workflow completion loss.",
    },

    # --- Cluster 4: Numeric / Financial / Pricing Tables (24 docs) ---
    {
        "id": "fin-001",
        "domain": "revenue",
        "text": "FY2024 Regional Revenue (FIN-3000): North America Q1 $15.8M, Q2 $28.9M, Q3 ($16.7M) net adjustment, Q4 $23.9M, YoY -0.4%.",
    },
    {
        "id": "fin-002",
        "domain": "revenue",
        "text": "FY2024 Regional Revenue (FIN-3000): Europe Q1 $13.0M, Q2 $48.5M, Q3 $25.9M, Q4 $13.3M, YoY +0.5%.",
    },
    {
        "id": "fin-003",
        "domain": "revenue",
        "text": "FY2024 Regional Revenue (FIN-3000): Asia Pacific Q1 $50.2M, Q2 $28.0M, Q3 $82.8M, Q4 $36.9M, YoY +14.3%.",
    },
    {
        "id": "fin-004",
        "domain": "revenue",
        "text": "FY2024 Regional Revenue (FIN-3000): Latin America Q1 $41.1M, Q2 $20.4M, Q3 $48.1M, Q4 $68.9M, YoY +7.1%.",
    },
    {
        "id": "fin-005",
        "domain": "revenue",
        "text": "FY2024 Regional Revenue (FIN-3000): Middle East Q1 $65.3M, Q2 $22.1M, Q3 $23.6M, Q4 $22.8M, YoY +7.2%.",
    },
    {
        "id": "fin-006",
        "domain": "revenue",
        "text": "FY2024 Consolidated Total (FIN-3000): Q1 $185.4M, Q2 $147.9M, Q3 $163.7M, Q4 $165.8M, YoY +13.1%.",
    },
    {
        "id": "fin-007",
        "domain": "ops_brief",
        "text": "Quarterly Operations Brief Q1 2024 (OPS-2000): Total quarterly revenue reached $194.4M, gross margin 25.9%, active engineering headcount 588, planned capital expenditure $60.0M, annualized customer churn 2.6%, committed contract backlog $149M.",
    },
    {
        "id": "fin-008",
        "domain": "ops_brief",
        "text": "Quarterly Operations Brief Q2 2024 (OPS-2004): Total quarterly revenue reached $212.8M, gross margin 28.4%, active engineering headcount 614, planned capital expenditure $54.5M, annualized customer churn 2.1%, committed contract backlog $173M.",
    },
    {
        "id": "fin-009",
        "domain": "pricing",
        "text": "Cloud Inference Tier Starter: $0.15 per 1M input tokens, $0.60 per 1M output tokens, rate limit 60 RPM, max context 32K tokens, prompt cache discount 50% on repeated prefixes.",
    },
    {
        "id": "fin-010",
        "domain": "pricing",
        "text": "Cloud Inference Tier Pro: $0.80 per 1M input tokens, $2.40 per 1M output tokens, rate limit 600 RPM, max context 128K tokens, prompt cache discount 75% on repeated prefixes.",
    },
    {
        "id": "fin-011",
        "domain": "pricing",
        "text": "Cloud Inference Tier Dedicated H100: $3.25 per GPU-hour on 1-year commit, $4.10 on-demand, 80 GB HBM3 VRAM, 3.35 TB/s memory bandwidth, private VPC peering included.",
    },
    {
        "id": "fin-012",
        "domain": "pricing",
        "text": "Cloud Vector Index Storage: $0.08 per GB-month for HNSW FP32 vectors, $0.04 per GB-month for FP16 vectors, $0.02 per GB-month for INT8 scalar-quantized vectors. Queries billed at $0.40 per million searches.",
    },
    {
        "id": "fin-013",
        "domain": "budget",
        "text": "Local LLM Economics Break-Even: A $1,800 consumer GPU workstation drawing 220W active / 35W idle ($0.14/kWh) amortized over 36 months breaks even against a $2.00/M-token cloud API at roughly 42M tokens/month.",
    },
    {
        "id": "fin-014",
        "domain": "budget",
        "text": "Hybrid Cascade Economics: Routing 82% of routine queries to a local 3B model and escalating 18% of hard queries to a frontier API reduced monthly inference spend from $4,920 to $1,085 (77.9% savings).",
    },
    {
        "id": "fin-015",
        "domain": "bench_num",
        "text": "Quantization Memory Math: Storing 1,000,000 dense embeddings at 1024 dimensions requires 4,096 MB in FP32, 2,048 MB in FP16, 1,024 MB in INT8, and 128 MB in 1-bit binary quantization.",
    },
    {
        "id": "fin-016",
        "domain": "bench_num",
        "text": "Quantization Memory Math: Storing 1,000,000 dense embeddings at 384 dimensions requires 1,536 MB in FP32, 768 MB in FP16, 384 MB in INT8, and 48 MB in 1-bit binary quantization.",
    },
    {
        "id": "fin-017",
        "domain": "bench_num",
        "text": "Quantization Memory Math: Storing 1,000,000 dense embeddings at 768 dimensions requires 3,072 MB in FP32, 1,536 MB in FP16, 768 MB in INT8, and 96 MB in 1-bit binary quantization.",
    },
    {
        "id": "fin-018",
        "domain": "sla",
        "text": "Billing SLA Metrics: Enterprise tier p50 TTFT <= 250 ms, p95 TTFT <= 600 ms, p99 end-to-end streaming completion <= 4.5 s, error rate <= 0.15% over any rolling 30-day window.",
    },
    {
        "id": "fin-019",
        "domain": "sla",
        "text": "Billing SLA Metrics: Standard tier p50 TTFT <= 650 ms, p95 TTFT <= 1,800 ms, p99 end-to-end streaming completion <= 9.0 s, error rate <= 0.50% over any rolling 30-day window.",
    },
    {
        "id": "fin-020",
        "domain": "hr_metric",
        "text": "Annual Compensation Band L4 ML Engineer (NY Metro): Base salary $165,000 - $195,000, target bonus 15%, annual equity refresh $45,000, relocation stipend up to $12,000.",
    },
    {
        "id": "fin-021",
        "domain": "hr_metric",
        "text": "Annual Compensation Band L5 Senior AI Systems Engineer (NY Metro): Base salary $205,000 - $245,000, target bonus 20%, annual equity refresh $95,000, relocation stipend up to $18,000.",
    },
    {
        "id": "fin-022",
        "domain": "logistics",
        "text": "Warehouse Energy Audit Q3 2026: Site NJ-04 consumed 142,800 kWh (solar offset 38%), peak demand 410 kW, chilled storage accounted for 47% of load, total quarterly utility bill $18,564.",
    },
    {
        "id": "fin-023",
        "domain": "logistics",
        "text": "Warehouse Energy Audit Q3 2026: Site TX-09 consumed 219,400 kWh (solar offset 22%), peak demand 625 kW, HVAC cooling accounted for 61% of load, total quarterly utility bill $26,328.",
    },
    {
        "id": "fin-024",
        "domain": "forecast",
        "text": "Chronos-3 Demand Forecasting (12-fold rolling): Adding correct calendar event notes lowered concert-day MAE from 38.28 to 8.98 on OLS and from 35.67 to 10.50 on Chronos-3 Tiny (83.3% 90%-interval coverage).",
    },

    # --- Cluster 5: Hard Negatives / Confusable Policies & Negations (24 docs) ---
    {
        "id": "hn-001",
        "domain": "policy",
        "text": "Production Deployment Rule (OCR Models): Qwen2.5-VL-3B-Instruct 4-bit NF4 IS approved for commercial SaaS deployment because it carries an Apache-2.0 license and passes all 192/192 exact-match checks.",
    },
    {
        "id": "hn-002",
        "domain": "policy",
        "text": "Production Deployment Rule (OCR Models): ocria-nano 1.5.0 is NOT approved for unrestricted commercial redistribution without reviewing its OpenRAIL-M use-case restrictions.",
    },
    {
        "id": "hn-003",
        "domain": "policy",
        "text": "Production Deployment Rule (OCR Models): Qwen3-VL-2B-Instruct BF16 IS approved for commercial SaaS deployment (Apache-2.0) but requires 4,700 MiB VRAM—NOT recommended over Qwen3-VL-4B NF4 (3,672 MiB) when VRAM is constrained below 4.5 GB.",
    },
    {
        "id": "hn-004",
        "domain": "policy",
        "text": "Data Retention Policy — EU Region: Raw PDF uploads are deleted IMMEDIATELY after markdown extraction (0-day retention). Audit metadata hashes are retained for 90 days.",
    },
    {
        "id": "hn-005",
        "domain": "policy",
        "text": "Data Retention Policy — US Region: Raw PDF uploads are encrypted at rest and retained for 30 days to support customer dispute review unless the tenant explicitly enables zero-retention mode.",
    },
    {
        "id": "hn-006",
        "domain": "policy",
        "text": "Data Retention Policy — HIPAA Tier: Raw medical PDFs and chest X-ray DICOMs are stored strictly in customer-owned KMS buckets and NEVER enter shared vendor training or evaluation logs.",
    },
    {
        "id": "hn-007",
        "domain": "version",
        "text": "Library Pin Notice: Nemotron-3.5-Parse requires transformers==5.19.0 (<5.20). Do NOT upgrade to transformers>=5.20 until the custom forward() method accepts cache= instead of dropping it via del kwargs.",
    },
    {
        "id": "hn-008",
        "domain": "version",
        "text": "Library Pin Notice: Qwen3-VL-4B-Instruct and InternVL3.5-2B-HF work cleanly on transformers==5.27.1 with torch==2.15.0+cu132 and bitsandbytes==0.51.0.",
    },
    {
        "id": "hn-009",
        "domain": "version",
        "text": "Library Pin Notice: dots.ocr runs on transformers==5.19.0 ONLY when paired with the runtime prepare_inputs_for_generation prefill shim AND manual restoration of vision_tower.rotary_pos_emb.inv_freq.",
    },
    {
        "id": "hn-010",
        "domain": "access",
        "text": "Agent Tool Gate — Read-Only Mode: The research assistant CAN read files, run AST-safe arithmetic, and query SQLite FTS5. It CANNOT write files, execute shell commands, or send outbound emails.",
    },
    {
        "id": "hn-011",
        "domain": "access",
        "text": "Agent Tool Gate — Supervised Write Mode: The coding agent CAN create and edit files inside the active workspace after human approval. It CANNOT delete git branches, push to force-protected main, or access ~/.ssh.",
    },
    {
        "id": "hn-012",
        "domain": "access",
        "text": "Agent Tool Gate — CI Evaluator Mode: The regression runner CAN execute golden test suites and return non-zero exit codes to block PR merges. It CANNOT modify golden reference answers automatically.",
    },
    {
        "id": "hn-013",
        "domain": "benchmark_note",
        "text": "Benchmark Validity Warning: Timing measurements recorded on laptop battery (AC_ONLINE=0) throttle the RTX 3060 by 2.5-3.0x and MUST be discarded and re-run on full AC power (AC_ONLINE=1).",
    },
    {
        "id": "hn-014",
        "domain": "benchmark_note",
        "text": "Benchmark Validity Warning: Cold-start latency includes subprocess launch, Python imports, CUDA init, and weight loading. Warm steady-state latency excludes model loading and one untimed warmup pass. Never average cold and warm runs together.",
    },
    {
        "id": "hn-015",
        "domain": "benchmark_note",
        "text": "Benchmark Validity Warning: Running two GPU inference benchmarks concurrently on a single RTX 3060 6 GB causes PCIe/VRAM contention and invalidates latency numbers. Always execute GPU suites sequentially after confirming nvidia-smi is idle.",
    },
    {
        "id": "hn-016",
        "domain": "eval_note",
        "text": "Evaluation Trap — Raw vs Clean CER: A model emitting valid HTML <table> tags or LaTeX \\sum macros can show high raw CER (1.26) despite perfect 0.0000 clean CER and 100% field recall. Always inspect outputs qualitatively before penalizing markup.",
    },
    {
        "id": "hn-017",
        "domain": "eval_note",
        "text": "Evaluation Trap — Median vs Mean CER: Dolphin-v2 achieved 0.0000 median parity CER because 25/30 invoices were exact, while 5/30 sparse borderless invoices suffered Stage-1 crop truncation (0.026-0.052 mean CER). Always report nonzero error counts alongside medians.",
    },
    {
        "id": "hn-018",
        "domain": "eval_note",
        "text": "Evaluation Trap — Format vs Plain Mode: GOT-OCR-2.0 achieved only 14.3% recall on noisy receipts in plain mode, yet jumped to 100% recall (0.0334 CER) when switched to format=True mode.",
    },
    {
        "id": "hn-019",
        "domain": "quant_note",
        "text": "Quantization Rule: For SigLIP2-based VLMs (like LFM2.5-VL-3B), you MUST add vision_tower and patch_embedding to llm_int8_skip_modules in BitsAndBytesConfig so nn.Linear patch weights are NOT quantized to uint8.",
    },
    {
        "id": "hn-020",
        "domain": "quant_note",
        "text": "Quantization Rule: For Qwen3-VL models (like Qwen3-VL-4B-Instruct), patch_embed uses nn.Conv3d rather than nn.Linear, so default 4-bit NF4 bitsandbytes leaves patch projection intact in BF16 with no vision degradation.",
    },
    {
        "id": "hn-021",
        "domain": "quant_note",
        "text": "Quantization Rule: Under INT8/INT4/INT2 weight quantization cliffs in the applied deep learning lab, INT8 preserved near-FP32 accuracy while INT2 collapsed sharply from 97.8% down to 48.5%.",
    },
    {
        "id": "hn-022",
        "domain": "auth",
        "text": "Refund Policy — Annual Plans: Customers canceling within 14 days of initial purchase receive a full prorated refund. Cancellations after day 14 do NOT qualify for refunds; access continues through the billing cycle.",
    },
    {
        "id": "hn-023",
        "domain": "auth",
        "text": "Refund Policy — Monthly Plans: Monthly subscriptions are non-refundable once the cycle starts, EXCEPT when downtime exceeds the 99.95% SLA threshold, in which case service credits apply.",
    },
    {
        "id": "hn-024",
        "domain": "auth",
        "text": "Refund Policy — Enterprise Custom Contracts: Refund and termination terms are governed exclusively by Section 12 of the signed Master Services Agreement (MSA), overriding standard self-serve policies.",
    },
]


QUERIES: list[dict] = [
    # --- Regime 1: exact_lexical (15 queries) ---
    {"id": "q-lex-01", "regime": "exact_lexical", "query": "INV-1004 total amount due", "relevant": ["lex-001"]},
    {"id": "q-lex-02", "regime": "exact_lexical", "query": "INV-1022 purchase order PO-77319-B", "relevant": ["lex-004"]},
    {"id": "q-lex-03", "regime": "exact_lexical", "query": "TXN-8800-K9 auth code", "relevant": ["lex-005"]},
    {"id": "q-lex-04", "regime": "exact_lexical", "query": "TXN-8801-K9 SKU-206 epoxy adhesive", "relevant": ["lex-006"]},
    {"id": "q-lex-05", "regime": "exact_lexical", "query": "SKU-884 torque wrench receipt", "relevant": ["lex-007"]},
    {"id": "q-lex-06", "regime": "exact_lexical", "query": "SPEC-5005 Agreement REF-5505 damages", "relevant": ["lex-009"]},
    {"id": "q-lex-07", "regime": "exact_lexical", "query": "INC-4418 HTTP 503 cert-manager", "relevant": ["lex-010"]},
    {"id": "q-lex-08", "regime": "exact_lexical", "query": "ERR_OOM_8007 expandable_segments", "relevant": ["lex-011"]},
    {"id": "q-lex-09", "regime": "exact_lexical", "query": "DAG-billing-v2 PID 28419 lock", "relevant": ["lex-012"]},
    {"id": "q-lex-10", "regime": "exact_lexical", "query": "ADD-2026-09 REF-7102 data purge", "relevant": ["lex-013"]},
    {"id": "q-lex-11", "regime": "exact_lexical", "query": "ZD-90342 sk-live-7a9c 401 fix", "relevant": ["lex-017"]},
    {"id": "q-lex-12", "regime": "exact_lexical", "query": "ERR_AUD_MISMATCH Okta 0oa18f4k", "relevant": ["lex-018"]},
    {"id": "q-lex-13", "regime": "exact_lexical", "query": "Build eb32fbf release note", "relevant": ["lex-020"]},
    {"id": "q-lex-14", "regime": "exact_lexical", "query": "Driver 595.112.07 sm_86 CUDA 13.2", "relevant": ["lex-021"]},
    {"id": "q-lex-15", "regime": "exact_lexical", "query": "AUD-3214 CSRF /api/v1/export", "relevant": ["lex-024"]},

    # --- Regime 2: semantic_paraphrase (15 queries, minimal keyword overlap) ---
    {"id": "q-sem-01", "regime": "semantic_paraphrase", "query": "why do neural nets forget old skills when trained on new ones", "relevant": ["sem-001"]},
    {"id": "q-sem-02", "regime": "semantic_paraphrase", "query": "simple post-hoc trick to stop classifiers from being overconfident", "relevant": ["sem-002"]},
    {"id": "q-sem-03", "regime": "semantic_paraphrase", "query": "faking a bigger training batch when GPU RAM is too tiny", "relevant": ["sem-003"]},
    {"id": "q-sem-04", "regime": "semantic_paraphrase", "query": "uncertainty bands with math guarantees that don't assume Gaussian errors", "relevant": ["sem-004"]},
    {"id": "q-sem-05", "regime": "semantic_paraphrase", "query": "how modern tokenizers invent subword units from raw text bytes", "relevant": ["sem-005"]},
    {"id": "q-sem-06", "regime": "semantic_paraphrase", "query": "shrinking attention cache footprint by sharing K and V projections", "relevant": ["sem-006"]},
    {"id": "q-sem-07", "regime": "semantic_paraphrase", "query": "tuning LLMs with thumbs-up thumbs-down pairs without PPO or reward model", "relevant": ["sem-007"]},
    {"id": "q-sem-08", "regime": "semantic_paraphrase", "query": "speeding up LLM decoding with a tiny guesser verified in parallel", "relevant": ["sem-008"]},
    {"id": "q-sem-09", "regime": "semantic_paraphrase", "query": "merging search rankings from keyword and vector engines without normalizing scores", "relevant": ["sem-010"]},
    {"id": "q-sem-10", "regime": "semantic_paraphrase", "query": "avoiding redundant near-duplicate snippets in retrieved top-k context", "relevant": ["sem-011"]},
    {"id": "q-sem-11", "regime": "semantic_paraphrase", "query": "shrinking vector lengths after training while keeping decent retrieval quality", "relevant": ["sem-013"]},
    {"id": "q-sem-12", "regime": "semantic_paraphrase", "query": "fine-tuning huge models by only updating small factorized delta matrices", "relevant": ["sem-014"]},
    {"id": "q-sem-13", "regime": "semantic_paraphrase", "query": "keeping attention inside fast chip SRAM instead of slow GPU memory", "relevant": ["sem-015"]},
    {"id": "q-sem-14", "regime": "semantic_paraphrase", "query": "stopping robot voice playback the instant a caller starts interrupting", "relevant": ["sem-021"]},
    {"id": "q-sem-15", "regime": "semantic_paraphrase", "query": "why accuracy looks falsely amazing when related patients leak into the test set", "relevant": ["sem-024"]},

    # --- Regime 3: technical_systems (15 queries) ---
    {"id": "q-tech-01", "regime": "technical_systems", "query": "why did Nemotron-3.5-Parse become 50x slower on transformers 5.20+", "relevant": ["tech-001"]},
    {"id": "q-tech-02", "regime": "technical_systems", "query": "how to fix SigLIP2 LFM2.5-VL-3B getting 0% recall under 4-bit bitsandbytes", "relevant": ["tech-002"]},
    {"id": "q-tech-03", "regime": "technical_systems", "query": "why did dots.ocr output only blank Picture bounding boxes on transformers 5.x", "relevant": ["tech-003"]},
    {"id": "q-tech-04", "regime": "technical_systems", "query": "does 4-bit Qwen3-VL-4B use less VRAM than BF16 Qwen3-VL-2B on RTX 3060", "relevant": ["tech-004"]},
    {"id": "q-tech-05", "regime": "technical_systems", "query": "how did base Qwen2.5-VL-3B compare against Nanonets-OCR2-3B", "relevant": ["tech-005"]},
    {"id": "q-tech-06", "regime": "technical_systems", "query": "why do RapidOCR and EasyOCR score 0.63 CER on two-column documents", "relevant": ["tech-007"]},
    {"id": "q-tech-07", "regime": "technical_systems", "query": "dynamic 448x448 tiling VRAM penalty in InternVL3.5-2B vs Qwen3-VL-2B", "relevant": ["tech-008"]},
    {"id": "q-tech-08", "regime": "technical_systems", "query": "lowest VRAM accurate GPU document parser with DocLang XML output", "relevant": ["tech-010"]},
    {"id": "q-tech-09", "regime": "technical_systems", "query": "how to compile Triton kernels on Linux without gcc or root access", "relevant": ["tech-012"]},
    {"id": "q-tech-10", "regime": "technical_systems", "query": "which speech model ranked #1 WER on the 30-model RTX 3060 ASR leaderboard", "relevant": ["tech-014"]},
    {"id": "q-tech-11", "regime": "technical_systems", "query": "which ASR model set the 716x real-time throughput and energy record", "relevant": ["tech-016"]},
    {"id": "q-tech-12", "regime": "technical_systems", "query": "why did MTP speed up 27B ternary on M5 Pro but hurt RTX 3060 speed", "relevant": ["tech-018"]},
    {"id": "q-tech-13", "regime": "technical_systems", "query": "how does AthenaPrep verify math answer keys independently", "relevant": ["tech-021"]},
    {"id": "q-tech-14", "regime": "technical_systems", "query": "how much chunk size affects BM25 recall under a fixed 128-word budget", "relevant": ["tech-022"]},
    {"id": "q-tech-15", "regime": "technical_systems", "query": "how much permission exposure did stepwise least-privilege cut for agents", "relevant": ["tech-024"]},

    # --- Regime 4: numeric_financial (15 queries) ---
    {"id": "q-fin-01", "regime": "numeric_financial", "query": "North America Q3 net adjustment and YoY growth in FIN-3000", "relevant": ["fin-001"]},
    {"id": "q-fin-02", "regime": "numeric_financial", "query": "Asia Pacific Q3 revenue and YoY percentage", "relevant": ["fin-003"]},
    {"id": "q-fin-03", "regime": "numeric_financial", "query": "Middle East Q1 revenue FY2024", "relevant": ["fin-005"]},
    {"id": "q-fin-04", "regime": "numeric_financial", "query": "consolidated FY2024 total Q1-Q4 revenue and YoY", "relevant": ["fin-006"]},
    {"id": "q-fin-05", "regime": "numeric_financial", "query": "Q2 2024 gross margin and engineering headcount in OPS-2004", "relevant": ["fin-008"]},
    {"id": "q-fin-06", "regime": "numeric_financial", "query": "Pro tier price per million output tokens and cache discount", "relevant": ["fin-010"]},
    {"id": "q-fin-07", "regime": "numeric_financial", "query": "Dedicated H100 GPU-hour pricing on-demand vs 1-year commit", "relevant": ["fin-011"]},
    {"id": "q-fin-08", "regime": "numeric_financial", "query": "vector storage cost per GB-month for INT8 vs FP32 HNSW", "relevant": ["fin-012"]},
    {"id": "q-fin-09", "regime": "numeric_financial", "query": "local $1800 GPU workstation break-even token volume per month", "relevant": ["fin-013"]},
    {"id": "q-fin-10", "regime": "numeric_financial", "query": "how much RAM do 1 million 1024-dim vectors take in FP16 and INT8", "relevant": ["fin-015"]},
    {"id": "q-fin-11", "regime": "numeric_financial", "query": "how much RAM do 1 million 384-dim vectors take in FP32", "relevant": ["fin-016"]},
    {"id": "q-fin-12", "regime": "numeric_financial", "query": "Enterprise SLA p95 TTFT and rolling error rate cap", "relevant": ["fin-018"]},
    {"id": "q-fin-13", "regime": "numeric_financial", "query": "L5 Senior AI Systems Engineer base salary range and equity refresh", "relevant": ["fin-021"]},
    {"id": "q-fin-14", "regime": "numeric_financial", "query": "TX-09 warehouse Q3 kWh usage and utility bill", "relevant": ["fin-023"]},
    {"id": "q-fin-15", "regime": "numeric_financial", "query": "Chronos-3 Tiny concert-day MAE improvement with correct calendar notes", "relevant": ["fin-024"]},

    # --- Regime 5: hard_negatives (15 queries with confusable distractors / negations) ---
    {"id": "q-hn-01", "regime": "hard_negatives", "query": "which OCR model is NOT approved for unrestricted commercial redistribution", "relevant": ["hn-002"]},
    {"id": "q-hn-02", "regime": "hard_negatives", "query": "EU region raw PDF retention duration after markdown extraction", "relevant": ["hn-004"]},
    {"id": "q-hn-03", "regime": "hard_negatives", "query": "US region raw PDF retention duration for dispute review", "relevant": ["hn-005"]},
    {"id": "q-hn-04", "regime": "hard_negatives", "query": "HIPAA medical PDF storage rule for shared evaluation logs", "relevant": ["hn-006"]},
    {"id": "q-hn-05", "regime": "hard_negatives", "query": "should I upgrade transformers above 5.20 for Nemotron-3.5-Parse", "relevant": ["hn-007"]},
    {"id": "q-hn-06", "regime": "hard_negatives", "query": "does Qwen3-VL-4B work on transformers 5.27.1 without pinning", "relevant": ["hn-008"]},
    {"id": "q-hn-07", "regime": "hard_negatives", "query": "what extra fixes does dots.ocr need on transformers 5.19.0", "relevant": ["hn-009"]},
    {"id": "q-hn-08", "regime": "hard_negatives", "query": "which actions are forbidden for the coding agent in supervised write mode", "relevant": ["hn-011"]},
    {"id": "q-hn-09", "regime": "hard_negatives", "query": "can the CI evaluator runner automatically edit golden reference answers", "relevant": ["hn-012"]},
    {"id": "q-hn-10", "regime": "hard_negatives", "query": "why must RTX 3060 timing runs on laptop battery be discarded", "relevant": ["hn-013"]},
    {"id": "q-hn-11", "regime": "hard_negatives", "query": "difference between cold-start and warm steady-state benchmark latency", "relevant": ["hn-014"]},
    {"id": "q-hn-12", "regime": "hard_negatives", "query": "why can raw CER be 1.26 even when clean CER is 0.0000", "relevant": ["hn-016"]},
    {"id": "q-hn-13", "regime": "hard_negatives", "query": "why does Qwen3-VL NOT suffer the SigLIP2 uint8 patch_embedding bug", "relevant": ["hn-020"]},
    {"id": "q-hn-14", "regime": "hard_negatives", "query": "when can a customer get a refund after day 14 on an annual plan", "relevant": ["hn-022"]},
    {"id": "q-hn-15", "regime": "hard_negatives", "query": "when do monthly plans allow credits despite being non-refundable", "relevant": ["hn-023"]},
]


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    doc_ids = {d["id"] for d in DOCS}
    assert len(doc_ids) == len(DOCS), "Duplicate doc IDs!"
    q_ids = {q["id"] for q in QUERIES}
    assert len(q_ids) == len(QUERIES), "Duplicate query IDs!"
    for q in QUERIES:
        for rid in q["relevant"]:
            assert rid in doc_ids, f"Query {q['id']} references unknown doc {rid}"

    (OUT_DIR / "corpus.jsonl").write_text(
        "\n".join(json.dumps(d) for d in DOCS) + "\n", encoding="utf-8"
    )
    (OUT_DIR / "queries.jsonl").write_text(
        "\n".join(json.dumps(q) for q in QUERIES) + "\n", encoding="utf-8"
    )
    by_regime: dict[str, int] = {}
    for q in QUERIES:
        by_regime[q["regime"]] = by_regime.get(q["regime"], 0) + 1
    print(f"Wrote {len(DOCS)} docs and {len(QUERIES)} queries -> {OUT_DIR}")
    print("Regimes:", by_regime)


if __name__ == "__main__":
    main()
