"""Isolated worker for benchmarking one cross-encoder reranker over top-k candidate lists."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

if not os.environ.get("CC") and not shutil.which("gcc") and not shutil.which("cc"):
    _zig_cc = Path(sys.executable).parent / "zig-cc"
    if _zig_cc.exists():
        os.environ["CC"] = str(_zig_cc)

import numpy as np

from metrics import evaluate_rankings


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


def percentile(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    xs = sorted(values)
    idx = min(len(xs) - 1, max(0, int(round((p / 100.0) * (len(xs) - 1)))))
    return xs[idx]


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--name", required=True)
    p.add_argument("--model-id", required=True)
    p.add_argument("--corpus", default="data/corpus.jsonl")
    p.add_argument("--queries", default="data/queries.jsonl")
    p.add_argument("--candidates-json", required=True, help="JSON mapping source_name -> {qid: [doc_ids]}")
    p.add_argument("--out-json", required=True)
    p.add_argument("--batch-size", type=int, default=20)
    p.add_argument("--max-length", type=int, default=512)
    args = p.parse_args()

    import torch
    from sentence_transformers import CrossEncoder

    corpus = {d["id"]: d["text"] for d in (json.loads(l) for l in Path(args.corpus).read_text().splitlines() if l.strip())}
    queries = [json.loads(l) for l in Path(args.queries).read_text().splitlines() if l.strip()]
    sources: dict[str, dict[str, list[str]]] = json.loads(Path(args.candidates_json).read_text())

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    t_load0 = time.perf_counter()
    model = CrossEncoder(
        args.model_id,
        device="cuda",
        max_length=args.max_length,
        model_kwargs={"torch_dtype": torch.bfloat16},
    )
    torch.cuda.synchronize()
    load_s = time.perf_counter() - t_load0
    params_m = sum(p.numel() for p in model.model.parameters()) / 1e6

    # Warmup
    with torch.inference_mode():
        _ = model.predict([("warmup query", "warmup document text")], batch_size=1, show_progress_bar=False)
    torch.cuda.synchronize()

    source_results = {}
    for src_name, cand_map in sources.items():
        lat_ms = []
        reranked: dict[str, list[str]] = {}
        for q in queries:
            cids = cand_map[q["id"]][:20]
            pairs = [(q["query"], corpus[cid]) for cid in cids]
            t0 = time.perf_counter()
            with torch.inference_mode():
                scores = model.predict(pairs, batch_size=args.batch_size, show_progress_bar=False)
            torch.cuda.synchronize()
            lat_ms.append((time.perf_counter() - t0) * 1000.0)
            order = np.argsort(-np.asarray(scores))
            reranked[q["id"]] = [cids[int(i)] for i in order]
        overall, by_regime = evaluate_rankings(reranked, queries)
        source_results[src_name] = {
            "p50_ms_per_20docs": round(percentile(lat_ms, 50), 2),
            "p95_ms_per_20docs": round(percentile(lat_ms, 95), 2),
            "overall": overall,
            "by_regime": by_regime,
            "rankings": reranked,
        }

    peak_torch = torch.cuda.max_memory_allocated() / (1024 ** 2)
    peak_dev = device_vram_mib() or 0

    out = {
        "name": args.name,
        "model_id": args.model_id,
        "params_m": round(params_m, 1),
        "dtype": "bfloat16",
        "load_seconds": round(load_s, 3),
        "peak_torch_vram_mib": round(peak_torch, 1),
        "peak_device_vram_mib": peak_dev,
        "sources": source_results,
    }
    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
