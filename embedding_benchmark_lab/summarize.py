"""Generate Markdown leaderboards from results/ JSON files."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--root", default="results")
    args = p.parse_args()
    root = Path(args.root)

    ret_files = sorted((root / "retrievers").glob("*.json"))
    retrievers = [json.loads(f.read_text()) for f in ret_files]
    retrievers.sort(key=lambda d: (-d["overall"]["ndcg@10"], -d["overall"]["mrr@10"], -d["overall"]["r@1"]))

    print("## 1. First-Stage Retriever Leaderboard (Sorted by NDCG@10)\n")
    print("| Model | Params | Dim | 1M FP16 RAM | Docs/s | Query p50/p95 (ms) | Peak VRAM (MiB) | Peak RSS (MB) | R@1 | R@5 | R@10 | MRR@10 | NDCG@10 |")
    print("| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for d in retrievers:
        ov = d["overall"]
        mem = f"{d['index_ram']['fp16_mb_per_1m']:.0f} MB" if d["dim"] else "—"
        params = f"{d['params_m']:.1f}M" if d["params_m"] else "CPU"
        print(
            f"| `{d['name']}` | {params} | {d['dim'] or '—'} | {mem} | {d['docs_per_sec']:.1f} | "
            f"{d['query_p50_ms']:.2f} / {d['query_p95_ms']:.2f} | {d['peak_device_vram_mib']} | "
            f"{d.get('peak_sampled_rss_mb', 0):.0f} | **{ov['r@1']:.4f}** | {ov['r@5']:.4f} | "
            f"{ov['r@10']:.4f} | **{ov['mrr@10']:.4f}** | **{ov['ndcg@10']:.4f}** |"
        )

    regimes = ["exact_lexical", "semantic_paraphrase", "technical_systems", "numeric_financial", "hard_negatives"]
    print("\n## 2. Per-Regime NDCG@10 Breakdown\n")
    print("| Model | `exact_lexical` | `semantic_paraphrase` | `technical_systems` | `numeric_financial` | `hard_negatives` |")
    print("| :--- | ---: | ---: | ---: | ---: | ---: |")
    for d in retrievers:
        vals = " | ".join(f"{d['by_regime'][r]['ndcg@10']:.4f}" for r in regimes)
        print(f"| `{d['name']}` | {vals} |")

    # Matryoshka ablation
    for d in retrievers:
        if d.get("mrl_ablation"):
            print(f"\n## 3. Matryoshka Truncation Ablation (`{d['name']}`)\n")
            print("| Dim | 1M FP32 RAM | 1M FP16 RAM | 1M INT8 RAM | R@1 | R@5 | MRR@10 | NDCG@10 |")
            print("| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
            for mdim, md in sorted(d["mrl_ablation"].items(), key=lambda x: -int(x[0])):
                ov = md["overall"]
                ir = md["index_ram"]
                print(
                    f"| {mdim} | {ir['fp32_mb_per_1m']:.0f} MB | {ir['fp16_mb_per_1m']:.0f} MB | {ir['int8_mb_per_1m']:.0f} MB | "
                    f"{ov['r@1']:.4f} | {ov['r@5']:.4f} | {ov['mrr@10']:.4f} | **{ov['ndcg@10']:.4f}** |"
                )

    hyb_path = root / "hybrid_rrf.json"
    if hyb_path.exists():
        hyb = json.loads(hyb_path.read_text())
        hov = hyb["overall"]
        print("\n## 4. Hybrid Fusion (`BM25 + Dense RRF k=60`) & Cross-Encoder Reranking\n")
        print("| Pipeline | Rerank p50/p95 (ms / 20 docs) | Rerank VRAM (MiB) | R@1 | R@5 | R@10 | MRR@10 | NDCG@10 |")
        print("| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
        print(
            f"| `{hyb['name']}` | — | 0 | **{hov['r@1']:.4f}** | {hov['r@5']:.4f} | "
            f"{hov['r@10']:.4f} | **{hov['mrr@10']:.4f}** | **{hov['ndcg@10']:.4f}** |"
        )
        for rf in sorted((root / "rerankers").glob("*.json")):
            rd = json.loads(rf.read_text())
            for sn, sr in rd["sources"].items():
                ov = sr["overall"]
                print(
                    f"| `{sn}` → **`{rd['name']}`** | {sr['p50_ms_per_20docs']:.2f} / {sr['p95_ms_per_20docs']:.2f} | "
                    f"{rd['peak_device_vram_mib']} | **{ov['r@1']:.4f}** | {ov['r@5']:.4f} | "
                    f"{ov['r@10']:.4f} | **{ov['mrr@10']:.4f}** | **{ov['ndcg@10']:.4f}** |"
                )

    hyb_all_path = root / "hybrid_all.json"
    if hyb_all_path.exists():
        hall = json.loads(hyb_all_path.read_text())
        print("\n## 5. BM25 + Dense RRF Lift Across Every Dense Model\n")
        print("| Dense Model | Dense NDCG@10 | + BM25 RRF NDCG@10 | Delta |")
        print("| :--- | ---: | ---: | ---: |")
        by_name = {d["name"]: d for d in retrievers}
        for dn, hd in sorted(hall.items(), key=lambda kv: -kv[1]["overall"]["ndcg@10"]):
            dense_n = by_name[dn]["overall"]["ndcg@10"]
            sign = "+" if hd["delta_ndcg10"] >= 0 else ""
            print(f"| `{dn}` | {dense_n:.4f} | **{hd['overall']['ndcg@10']:.4f}** | `{sign}{hd['delta_ndcg10']:.4f}` |")


if __name__ == "__main__":
    main()
