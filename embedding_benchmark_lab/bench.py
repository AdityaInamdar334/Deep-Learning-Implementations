"""Benchmark orchestrator for RTX 3060 6 GB Embeddings, Hybrid RRF & Cross-Encoder Rerankers."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import tempfile
import time
from pathlib import Path

import psutil

from metrics import evaluate_rankings, rrf_fuse


RETRIEVERS: list[dict] = [
    {"name": "bm25-okapi", "model_id": "rank_bm25.BM25Okapi", "family": "lexical"},
    {"name": "all-MiniLM-L6-v2", "model_id": "sentence-transformers/all-MiniLM-L6-v2", "family": "minilm", "batch_size": 64},
    {"name": "bge-small-en-v1.5", "model_id": "BAAI/bge-small-en-v1.5", "family": "bge", "batch_size": 64, "query_prefix": "Represent this sentence for searching relevant passages: "},
    {"name": "bge-base-en-v1.5", "model_id": "BAAI/bge-base-en-v1.5", "family": "bge", "batch_size": 32, "query_prefix": "Represent this sentence for searching relevant passages: "},
    {"name": "bge-large-en-v1.5", "model_id": "BAAI/bge-large-en-v1.5", "family": "bge", "batch_size": 16, "query_prefix": "Represent this sentence for searching relevant passages: "},
    {"name": "e5-small-v2", "model_id": "intfloat/e5-small-v2", "family": "e5", "batch_size": 64, "query_prefix": "query: ", "doc_prefix": "passage: "},
    {"name": "e5-base-v2", "model_id": "intfloat/e5-base-v2", "family": "e5", "batch_size": 32, "query_prefix": "query: ", "doc_prefix": "passage: "},
    {"name": "e5-large-v2", "model_id": "intfloat/e5-large-v2", "family": "e5", "batch_size": 16, "query_prefix": "query: ", "doc_prefix": "passage: "},
    {"name": "nomic-embed-text-v1.5", "model_id": "nomic-ai/nomic-embed-text-v1.5", "family": "nomic", "batch_size": 32, "query_prefix": "search_query: ", "doc_prefix": "search_document: ", "trust_remote_code": True, "mrl_dims": "768,512,256,128,64"},
    {"name": "gte-modernbert-base", "model_id": "Alibaba-NLP/gte-modernbert-base", "family": "gte-modernbert", "batch_size": 32},
    {"name": "bge-m3", "model_id": "BAAI/bge-m3", "family": "bge-m3", "batch_size": 16},
    {"name": "qwen3-embedding-0.6b", "model_id": "Qwen/Qwen3-Embedding-0.6B", "family": "qwen3-embed", "batch_size": 8, "query_prefix": "Instruct: Given a technical query, retrieve relevant passages that answer the query\nQuery: "},
]

RERANKERS: list[dict] = [
    {"name": "ms-marco-MiniLM-L-6-v2", "model_id": "cross-encoder/ms-marco-MiniLM-L-6-v2", "batch_size": 20},
    {"name": "bge-reranker-base", "model_id": "BAAI/bge-reranker-base", "batch_size": 20},
    {"name": "bge-reranker-v2-m3", "model_id": "BAAI/bge-reranker-v2-m3", "batch_size": 10},
]


def run_monitored(cmd: list[str], timeout_s: int = 600) -> tuple[float, float, int]:
    t0 = time.perf_counter()
    peak_rss = 0
    peak_gpu = 0
    with tempfile.TemporaryFile() as out, tempfile.TemporaryFile() as err:
        proc = subprocess.Popen(cmd, stdout=out, stderr=err, env=dict(os.environ))
        root = psutil.Process(proc.pid)
        while proc.poll() is None:
            if time.perf_counter() - t0 > timeout_s:
                proc.kill()
                proc.wait()
                raise RuntimeError(f"Timeout after {timeout_s}s")
            try:
                rss = 0
                for child in [root, *root.children(recursive=True)]:
                    try:
                        rss += child.memory_info().rss
                    except psutil.Error:
                        pass
                peak_rss = max(peak_rss, rss)
            except psutil.Error:
                pass
            try:
                q = subprocess.check_output(
                    ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits", "-i", "0"],
                    text=True,
                    timeout=3,
                )
                peak_gpu = max(peak_gpu, int(q.strip()))
            except Exception:
                pass
            time.sleep(0.15)
        out.seek(0)
        err.seek(0)
        if proc.returncode:
            msg = err.read().decode(errors="replace")[-3000:] or out.read().decode(errors="replace")[-3000:]
            raise RuntimeError(msg)
    return time.perf_counter() - t0, peak_rss / (1024 ** 2), peak_gpu


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--python", default=".venv/bin/python")
    p.add_argument("--out-root", default="results")
    p.add_argument("--only", default="", help="Comma-separated retriever names (empty = all)")
    p.add_argument("--skip-rerank", action="store_true")
    args = p.parse_args()

    out_root = Path(args.out_root)
    (out_root / "retrievers").mkdir(parents=True, exist_ok=True)
    (out_root / "rerankers").mkdir(parents=True, exist_ok=True)

    queries = [json.loads(l) for l in Path("data/queries.jsonl").read_text().splitlines() if l.strip()]
    only_set = {x.strip() for x in args.only.split(",") if x.strip()}
    selected = [r for r in RETRIEVERS if not only_set or r["name"] in only_set]

    loaded_retrievers: dict[str, dict] = {}
    for cfg in selected:
        out_json = out_root / "retrievers" / f"{cfg['name']}.json"
        cmd = [
            args.python, "embed_worker.py",
            "--name", cfg["name"],
            "--model-id", cfg["model_id"],
            "--family", cfg["family"],
            "--batch-size", str(cfg.get("batch_size", 32)),
            "--doc-prefix", cfg.get("doc_prefix", ""),
            "--query-prefix", cfg.get("query_prefix", ""),
            "--out-json", str(out_json),
        ]
        if cfg.get("trust_remote_code"):
            cmd.append("--trust-remote-code")
        if cfg.get("mrl_dims"):
            cmd.extend(["--mrl-dims", cfg["mrl_dims"]])

        print(f"=== Retriever: {cfg['name']} ({cfg['model_id']}) ===", flush=True)
        try:
            wall_s, peak_rss, peak_gpu = run_monitored(cmd, timeout_s=600)
            data = json.loads(out_json.read_text())
            data["wall_seconds"] = round(wall_s, 2)
            data["peak_sampled_rss_mb"] = round(peak_rss, 1)
            if cfg["family"] != "lexical":
                data["peak_device_vram_mib"] = max(data.get("peak_device_vram_mib", 0), peak_gpu)
            out_json.write_text(json.dumps(data, indent=2))
            ov = data["overall"]
            print(
                f"  OK  dim={data['dim']:4d}  docs/s={data['docs_per_sec']:7.1f}  "
                f"q_p50={data['query_p50_ms']:5.2f}ms  vram={data['peak_device_vram_mib']:4d}MiB  "
                f"R@1={ov['r@1']:.4f}  R@5={ov['r@5']:.4f}  MRR@10={ov['mrr@10']:.4f}  NDCG@10={ov['ndcg@10']:.4f}",
                flush=True,
            )
            loaded_retrievers[cfg["name"]] = data
        except Exception as e:
            print(f"  ERR {cfg['name']}: {str(e)[:800]}", flush=True)

    if args.skip_rerank:
        return

    # Load all existing retriever JSONs so Hybrid RRF picks the global best dense model
    all_ret = {}
    for fp in sorted((out_root / "retrievers").glob("*.json")):
        d = json.loads(fp.read_text())
        all_ret[d["name"]] = d

    if "bm25-okapi" not in all_ret:
        print("Skipping hybrid/rerank: bm25-okapi not found.")
        return

    dense_items = [(n, d) for n, d in all_ret.items() if d["family"] != "lexical"]
    if not dense_items:
        return
    dense_items.sort(key=lambda kv: (-kv[1]["overall"]["ndcg@10"], -kv[1]["overall"]["mrr@10"]))
    best_dense_name, best_dense = dense_items[0]
    print(f"\n=== Hybrid RRF: bm25-okapi + {best_dense_name} (k=60) ===", flush=True)

    bm25_r = all_ret["bm25-okapi"]["rankings"]
    dense_r = best_dense["rankings"]
    hybrid_r = {q["id"]: rrf_fuse([bm25_r[q["id"]], dense_r[q["id"]]], k=60, top_n=20) for q in queries}
    hyb_ov, hyb_reg = evaluate_rankings(hybrid_r, queries)
    hyb_out = {
        "name": f"rrf(bm25+{best_dense_name})",
        "sources": ["bm25-okapi", best_dense_name],
        "k": 60,
        "overall": hyb_ov,
        "by_regime": hyb_reg,
        "rankings": hybrid_r,
    }
    (out_root / "hybrid_rrf.json").write_text(json.dumps(hyb_out, indent=2))
    print(f"  RRF  R@1={hyb_ov['r@1']:.4f}  R@5={hyb_ov['r@5']:.4f}  MRR@10={hyb_ov['mrr@10']:.4f}  NDCG@10={hyb_ov['ndcg@10']:.4f}", flush=True)

    # Also evaluate Hybrid RRF across ALL dense models with BM25!
    hyb_all = {}
    for dn, dd in dense_items:
        hr = {q["id"]: rrf_fuse([bm25_r[q["id"]], dd["rankings"][q["id"]]], k=60, top_n=20) for q in queries}
        hov, _ = evaluate_rankings(hr, queries)
        hyb_all[dn] = {"overall": hov, "delta_ndcg10": round(hov["ndcg@10"] - dd["overall"]["ndcg@10"], 4)}
    (out_root / "hybrid_all.json").write_text(json.dumps(hyb_all, indent=2))

    # Cross-Encoder Reranking over BM25 top-20, Best Dense top-20, and Hybrid RRF top-20
    cands = {
        "bm25-okapi": bm25_r,
        best_dense_name: dense_r,
        f"rrf(bm25+{best_dense_name})": hybrid_r,
    }
    with tempfile.TemporaryDirectory() as tmp:
        cands_path = Path(tmp) / "candidates.json"
        cands_path.write_text(json.dumps(cands))
        for rcfg in RERANKERS:
            out_json = out_root / "rerankers" / f"{rcfg['name']}.json"
            cmd = [
                args.python, "rerank_worker.py",
                "--name", rcfg["name"],
                "--model-id", rcfg["model_id"],
                "--candidates-json", str(cands_path),
                "--batch-size", str(rcfg.get("batch_size", 20)),
                "--out-json", str(out_json),
            ]
            print(f"\n=== Reranker: {rcfg['name']} ({rcfg['model_id']}) ===", flush=True)
            try:
                wall_s, peak_rss, peak_gpu = run_monitored(cmd, timeout_s=600)
                rdata = json.loads(out_json.read_text())
                rdata["wall_seconds"] = round(wall_s, 2)
                rdata["peak_sampled_rss_mb"] = round(peak_rss, 1)
                rdata["peak_device_vram_mib"] = max(rdata.get("peak_device_vram_mib", 0), peak_gpu)
                out_json.write_text(json.dumps(rdata, indent=2))
                for sn, sr in rdata["sources"].items():
                    ov = sr["overall"]
                    print(
                        f"  [{sn}]  p50={sr['p50_ms_per_20docs']:5.2f}ms  vram={rdata['peak_device_vram_mib']:4d}MiB  "
                        f"R@1={ov['r@1']:.4f}  R@5={ov['r@5']:.4f}  MRR@10={ov['mrr@10']:.4f}  NDCG@10={ov['ndcg@10']:.4f}",
                        flush=True,
                    )
            except Exception as e:
                print(f"  ERR {rcfg['name']}: {str(e)[:800]}", flush=True)


if __name__ == "__main__":
    main()
