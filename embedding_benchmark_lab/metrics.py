"""Information Retrieval metrics and Reciprocal Rank Fusion utilities."""

from __future__ import annotations

import math
from collections import defaultdict


def score_ranking(ranked_doc_ids: list[str], relevant_ids: list[str]) -> dict[str, float]:
    rel_set = set(relevant_ids)
    n_rel = len(rel_set)
    if n_rel == 0:
        return {"r@1": 0.0, "r@5": 0.0, "r@10": 0.0, "mrr@10": 0.0, "ndcg@10": 0.0}

    top10 = ranked_doc_ids[:10]
    r1 = sum(1 for d in top10[:1] if d in rel_set) / n_rel
    r5 = sum(1 for d in top10[:5] if d in rel_set) / n_rel
    r10 = sum(1 for d in top10[:10] if d in rel_set) / n_rel

    mrr10 = 0.0
    dcg = 0.0
    for rank, doc_id in enumerate(top10, start=1):
        if doc_id in rel_set:
            if mrr10 == 0.0:
                mrr10 = 1.0 / rank
            dcg += 1.0 / math.log2(rank + 1)

    ideal_hits = min(n_rel, 10)
    idcg = sum(1.0 / math.log2(rank + 1) for rank in range(1, ideal_hits + 1))
    ndcg10 = (dcg / idcg) if idcg > 0 else 0.0

    return {
        "r@1": r1,
        "r@5": r5,
        "r@10": r10,
        "mrr@10": mrr10,
        "ndcg@10": ndcg10,
    }


def evaluate_rankings(
    rankings: dict[str, list[str]], queries: list[dict]
) -> tuple[dict[str, float], dict[str, dict[str, float]]]:
    overall_sums: dict[str, float] = defaultdict(float)
    by_regime_sums: dict[str, dict[str, float]] = defaultdict(lambda: defaultdict(float))
    by_regime_counts: dict[str, int] = defaultdict(int)

    for q in queries:
        scores = score_ranking(rankings[q["id"]], q["relevant"])
        regime = q["regime"]
        by_regime_counts[regime] += 1
        for k, v in scores.items():
            overall_sums[k] += v
            by_regime_sums[regime][k] += v

    n = len(queries)
    overall = {k: overall_sums[k] / n for k in ("r@1", "r@5", "r@10", "mrr@10", "ndcg@10")}
    by_regime = {
        reg: {k: by_regime_sums[reg][k] / by_regime_counts[reg] for k in ("r@1", "r@5", "r@10", "mrr@10", "ndcg@10")}
        for reg in sorted(by_regime_counts)
    }
    return overall, by_regime


def rrf_fuse(
    ranked_lists: list[list[str]], k: int = 60, weights: list[float] | None = None, top_n: int = 20
) -> list[str]:
    if weights is None:
        weights = [1.0] * len(ranked_lists)
    scores: dict[str, float] = defaultdict(float)
    for w, rlist in zip(weights, ranked_lists):
        for rank, doc_id in enumerate(rlist, start=1):
            scores[doc_id] += w / (k + rank)
    return [doc_id for doc_id, _ in sorted(scores.items(), key=lambda x: (-x[1], x[0]))[:top_n]]


def index_memory_mb(n_docs: int, dim: int) -> dict[str, float]:
    bytes_fp32 = n_docs * dim * 4
    return {
        "fp32_mb_per_1m": round(bytes_fp32 / (1024 ** 2), 1),
        "fp16_mb_per_1m": round((bytes_fp32 / 2) / (1024 ** 2), 1),
        "int8_mb_per_1m": round((bytes_fp32 / 4) / (1024 ** 2), 1),
    }
