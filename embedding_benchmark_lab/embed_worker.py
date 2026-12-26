"""Isolated worker for benchmarking one lexical (BM25) or dense embedding model."""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import statistics as s
import subprocess
import sys
import time
from pathlib import Path

if not os.environ.get("CC") and not shutil.which("gcc") and not shutil.which("cc"):
    _zig_cc = Path(sys.executable).parent / "zig-cc"
    if _zig_cc.exists():
        os.environ["CC"] = str(_zig_cc)

import numpy as np

from metrics import evaluate_rankings, index_memory_mb


def device_vram_mib() -> int | None:
    try:
        q = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits", "-i", "0"],
            text=True,
            timeout=3,
        )
        return int(q.strip())
    except Exception:
        return None


def tokenize_bm25(text: str) -> list[str]:
    # Preserve alphanumeric IDs, hyphens, dots, percentages, and paths for lexical fidelity.
    return re.findall(r"[a-z0-9][a-z0-9._:/%+-]*", text.casefold())


def percentile(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    xs = sorted(values)
    idx = min(len(xs) - 1, max(0, int(round((p / 100.0) * (len(xs) - 1)))))
    return xs[idx]


def run_bm25(corpus: list[dict], queries: list[dict], top_k: int) -> dict:
    from rank_bm25 import BM25Okapi

    doc_ids = [d["id"] for d in corpus]
    t_load0 = time.perf_counter()
    tokenized_docs = [tokenize_bm25(d["text"]) for d in corpus]
    bm25 = BM25Okapi(tokenized_docs)
    load_s = time.perf_counter() - t_load0

    # Index throughput (3 warm repeats)
    idx_times = []
    for _ in range(3):
        t0 = time.perf_counter()
        toks = [tokenize_bm25(d["text"]) for d in corpus]
        _ = BM25Okapi(toks)
        idx_times.append(time.perf_counter() - t0)
    idx_med = s.median(idx_times)

    # Query latency (warm, all 75 queries)
    q_lat_ms = []
    rankings: dict[str, list[str]] = {}
    for q in queries:
        t0 = time.perf_counter()
        qtok = tokenize_bm25(q["query"])
        scores = bm25.get_scores(qtok)
        order = np.argsort(-scores)[:top_k]
        q_lat_ms.append((time.perf_counter() - t0) * 1000.0)
        rankings[q["id"]] = [doc_ids[int(i)] for i in order]

    overall, by_regime = evaluate_rankings(rankings, queries)
    return {
        "name": "bm25-okapi",
        "model_id": "rank_bm25.BM25Okapi",
        "family": "lexical",
        "params_m": 0.0,
        "dim": 0,
        "device": "cpu",
        "dtype": "cpu",
        "load_seconds": round(load_s, 4),
        "index_seconds_median": round(idx_med, 4),
        "docs_per_sec": round(len(corpus) / idx_med, 1) if idx_med > 0 else 0.0,
        "query_p50_ms": round(percentile(q_lat_ms, 50), 3),
        "query_p95_ms": round(percentile(q_lat_ms, 95), 3),
        "peak_torch_vram_mib": 0.0,
        "peak_device_vram_mib": 0,
        "index_ram": {"fp32_mb_per_1m": 0.0, "fp16_mb_per_1m": 0.0, "int8_mb_per_1m": 0.0},
        "overall": overall,
        "by_regime": by_regime,
        "rankings": rankings,
    }


def run_dense(args, corpus: list[dict], queries: list[dict]) -> dict:
    import torch
    from sentence_transformers import SentenceTransformer

    doc_ids = [d["id"] for d in corpus]
    raw_docs = [d["text"] for d in corpus]
    raw_queries = [q["query"] for q in queries]
    doc_texts = [args.doc_prefix + t for t in raw_docs]
    query_texts = [args.query_prefix + t for t in raw_queries]

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    t_load0 = time.perf_counter()
    model_kwargs = {"torch_dtype": torch.bfloat16}
    model = SentenceTransformer(
        args.model_id,
        device="cuda",
        trust_remote_code=args.trust_remote_code,
        model_kwargs=model_kwargs,
    )
    model.max_seq_length = args.max_seq_length

    # Compatibility shim for custom BERT models (e.g. nomic-embed-text-v1.5) under transformers 5.x,
    # where PreTrainedModel.get_extended_attention_mask was removed.
    import types
    inner = getattr(model[0], "auto_model", None)
    if inner is not None and not hasattr(inner, "get_extended_attention_mask"):
        def _get_extended_attention_mask(self, attention_mask, input_shape, device=None, dtype=None):
            if dtype is None:
                dtype = next(self.parameters()).dtype
            if attention_mask.dim() == 2:
                ext = attention_mask[:, None, None, :]
            elif attention_mask.dim() == 3:
                ext = attention_mask[:, None, :, :]
            else:
                ext = attention_mask
            ext = ext.to(dtype=dtype)
            return (1.0 - ext) * torch.finfo(dtype).min
        inner.get_extended_attention_mask = types.MethodType(_get_extended_attention_mask, inner)

    torch.cuda.synchronize()
    load_s = time.perf_counter() - t_load0

    params_m = sum(p.numel() for p in model.parameters()) / 1e6

    # One untimed warmup pass for CUDA/Triton/SDPA kernels
    with torch.inference_mode():
        _ = model.encode(doc_texts[:8], batch_size=8, normalize_embeddings=True, show_progress_bar=False)
        _ = model.encode(query_texts[:1], batch_size=1, normalize_embeddings=True, show_progress_bar=False)
    torch.cuda.synchronize()

    # Reset VRAM stats after warmup load to capture steady-state peak
    idx_times = []
    doc_emb = None
    for _ in range(3):
        t0 = time.perf_counter()
        with torch.inference_mode():
            doc_emb = model.encode(
                doc_texts,
                batch_size=args.batch_size,
                normalize_embeddings=True,
                convert_to_numpy=True,
                show_progress_bar=False,
            )
        torch.cuda.synchronize()
        idx_times.append(time.perf_counter() - t0)
    idx_med = s.median(idx_times)
    dim = int(doc_emb.shape[1])

    # Single-query latency (warm, batch_size=1, all 75 queries)
    q_lat_ms = []
    q_embs = []
    for qt in query_texts:
        t0 = time.perf_counter()
        with torch.inference_mode():
            qe = model.encode(
                [qt],
                batch_size=1,
                normalize_embeddings=True,
                convert_to_numpy=True,
                show_progress_bar=False,
            )
        torch.cuda.synchronize()
        q_lat_ms.append((time.perf_counter() - t0) * 1000.0)
        q_embs.append(qe[0])
    q_emb = np.vstack(q_embs)

    # Cosine similarity (embeddings already L2-normalized)
    sim = q_emb @ doc_emb.T
    rankings: dict[str, list[str]] = {}
    for qi, q in enumerate(queries):
        order = np.argsort(-sim[qi])[: args.top_k]
        rankings[q["id"]] = [doc_ids[int(i)] for i in order]

    overall, by_regime = evaluate_rankings(rankings, queries)

    # Optional Matryoshka dimension-truncation sweep
    mrl_results = {}
    if args.mrl_dims:
        for mdim in [int(x) for x in args.mrl_dims.split(",") if x.strip()]:
            if mdim > dim:
                continue
            d_sub = doc_emb[:, :mdim].astype(np.float32)
            q_sub = q_emb[:, :mdim].astype(np.float32)
            d_sub /= np.linalg.norm(d_sub, axis=1, keepdims=True).clip(min=1e-12)
            q_sub /= np.linalg.norm(q_sub, axis=1, keepdims=True).clip(min=1e-12)
            s_sub = q_sub @ d_sub.T
            r_sub = {
                q["id"]: [doc_ids[int(i)] for i in np.argsort(-s_sub[qi])[: args.top_k]]
                for qi, q in enumerate(queries)
            }
            ov_sub, _ = evaluate_rankings(r_sub, queries)
            mrl_results[str(mdim)] = {
                "overall": ov_sub,
                "index_ram": index_memory_mb(1_000_000, mdim),
            }

    peak_torch = torch.cuda.max_memory_allocated() / (1024 ** 2)
    peak_dev = device_vram_mib() or 0

    return {
        "name": args.name,
        "model_id": args.model_id,
        "family": args.family,
        "params_m": round(params_m, 1),
        "dim": dim,
        "device": "cuda",
        "dtype": "bfloat16",
        "max_seq_length": args.max_seq_length,
        "batch_size": args.batch_size,
        "doc_prefix": args.doc_prefix,
        "query_prefix": args.query_prefix,
        "load_seconds": round(load_s, 3),
        "index_seconds_median": round(idx_med, 4),
        "docs_per_sec": round(len(corpus) / idx_med, 1) if idx_med > 0 else 0.0,
        "query_p50_ms": round(percentile(q_lat_ms, 50), 2),
        "query_p95_ms": round(percentile(q_lat_ms, 95), 2),
        "peak_torch_vram_mib": round(peak_torch, 1),
        "peak_device_vram_mib": peak_dev,
        "index_ram": index_memory_mb(1_000_000, dim),
        "overall": overall,
        "by_regime": by_regime,
        "mrl_ablation": mrl_results,
        "rankings": rankings,
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--name", required=True)
    p.add_argument("--model-id", required=True)
    p.add_argument("--family", default="dense")
    p.add_argument("--corpus", default="data/corpus.jsonl")
    p.add_argument("--queries", default="data/queries.jsonl")
    p.add_argument("--out-json", required=True)
    p.add_argument("--top-k", type=int, default=20)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--max-seq-length", type=int, default=512)
    p.add_argument("--doc-prefix", default="")
    p.add_argument("--query-prefix", default="")
    p.add_argument("--trust-remote-code", action="store_true")
    p.add_argument("--mrl-dims", default="")
    args = p.parse_args()

    corpus = [json.loads(l) for l in Path(args.corpus).read_text().splitlines() if l.strip()]
    queries = [json.loads(l) for l in Path(args.queries).read_text().splitlines() if l.strip()]

    if args.family == "lexical":
        res = run_bm25(corpus, queries, args.top_k)
    else:
        res = run_dense(args, corpus, queries)

    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(res, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
