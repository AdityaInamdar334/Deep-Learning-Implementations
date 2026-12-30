#!/usr/bin/env python3
"""Synthetic MoE expert locality experiment; no model or GPU required."""
import argparse
import csv
import json
import random
import statistics
from collections import Counter, defaultdict
from pathlib import Path

SLICES = ("plan/reason", "plan/answer", "summarize/reason", "summarize/answer")
N_EXPERTS = 64
TOP_K = 4

def hot(s):
    i = SLICES.index(s)
    return tuple(range(4)) + tuple(range(4 + 12*i, 16 + 12*i))

def make_trace(seed, tokens_per_slice, locality):
    rng = random.Random(seed)
    trace = []
    for s in SLICES:
        for i in range(tokens_per_slice):
            chosen = set()
            while len(chosen) < TOP_K:
                choices = hot(s) if rng.random() < locality else range(N_EXPERTS)
                chosen.add(rng.choice(choices))
            trace.append((s, tuple(sorted(chosen))))
    rng.shuffle(trace)
    return trace

def top_experts(rows, cap):
    counts = Counter(e for _, experts in rows for e in experts)
    return frozenset(sorted(range(N_EXPERTS), key=lambda e: (-counts[e], e))[:cap])

def build_caches(train, cap):
    return top_experts(train, cap), {
        s: top_experts([r for r in train if r[0] == s], cap)
        for s in SLICES
    }

def schedule(rows, batch_size, homogeneous):
    if homogeneous:
        groups = [[r for r in rows if r[0] == s] for s in SLICES]
    else:
        groups = [rows]
    return [group[i:i+batch_size] for group in groups
            for i in range(0, len(group), batch_size)]

def evaluate(batches, global_cache, local_caches=None):
    distinct, misses, tokens, hit_activations, activations = 0, 0, 0, 0, 0
    for batch in batches:
        if local_caches is not None:
            assert len({s for s, _ in batch}) == 1
            cache = local_caches[batch[0][0]]
        else:
            cache = global_cache
        union = set(e for _, es in batch for e in es)
        distinct += len(union)
        misses += len(union - cache)
        tokens += len(batch)
        hit_activations += sum(e in cache for _, es in batch for e in es)
        activations += sum(len(es) for _, es in batch)
    return {
        "batches": len(batches), "tokens": tokens,
        "distinct_experts_per_batch": distinct/len(batches),
        "offloaded_reads_per_batch": misses/len(batches),
        "offloaded_reads_per_token": misses/tokens,
        "activation_hit_rate": hit_activations/activations,
    }

def run(seed, locality, batch_size, cap, count):
    if count % batch_size:
        raise ValueError("tokens per slice must be divisible by batch size")
    if not 0 <= locality <= 1 or not 0 <= cap <= N_EXPERTS:
        raise ValueError("invalid locality or capacity")
    train = make_trace(seed, count, locality)
    test = make_trace(seed+100000, count, locality)
    global_cache, local_caches = build_caches(train, cap)
    mixed = schedule(test, batch_size, False)
    homo = schedule(test, batch_size, True)
    # Identical routing decisions, tokens, per-batch token count; only regrouping and cache change.
    assert Counter(r for b in mixed for r in b) == Counter(r for b in homo for r in b)
    return [dict(seed=seed, locality=locality, batch_size=batch_size, cache_capacity=cap,
                 policy=name, **evaluate(batches, global_cache, caches))
            for name, batches, caches in [
                ("mixed_global", mixed, None),
                ("slice_global", homo, None),
                ("slice_local", homo, local_caches),
            ]]

def summarize(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[(row["locality"], row["batch_size"], row["cache_capacity"], row["policy"])].append(row)
    metrics = ("distinct_experts_per_batch", "offloaded_reads_per_batch",
               "offloaded_reads_per_token", "activation_hit_rate")
    return [dict(locality=k[0], batch_size=k[1], cache_capacity=k[2], policy=k[3],
                 seeds=len(rs), **{m: statistics.mean(r[m] for r in rs) for m in metrics})
            for k, rs in groups.items()]

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seeds", nargs="+", type=int, default=[42,43,44])
    p.add_argument("--localities", nargs="+", type=float, default=[0.0,0.5,0.9])
    p.add_argument("--batch-sizes", nargs="+", type=int, default=[4,16,32])
    p.add_argument("--cache-capacity", type=int, default=16)
    p.add_argument("--tokens-per-slice", type=int, default=2048)
    p.add_argument("--output", type=Path, default=Path("results"))
    a = p.parse_args()
    rows = [r for seed in a.seeds for loc in a.localities for b in a.batch_sizes
            for r in run(seed, loc, b, a.cache_capacity, a.tokens_per_slice)]
    summary = summarize(rows)
    a.output.mkdir(parents=True, exist_ok=True)
    with (a.output/"runs.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys()); w.writeheader(); w.writerows(rows)
    (a.output/"report.json").write_text(json.dumps({"assumptions":
        {"experts":N_EXPERTS,"top_k":TOP_K,"slices":SLICES,"tokens_per_slice":a.tokens_per_slice,
         "cache":a.cache_capacity,"seeds":a.seeds,
         "note":"Synthetic routing; counts, not measured GPU latency. Offline balanced full batches."},
        "summary":summary},indent=2)+"\n")
    for r in summary:
        if r["batch_size"] == 16:
            print(f'locality={r["locality"]:.1f} {r["policy"]:13} distinct={r["distinct_experts_per_batch"]:6.2f} '
                  f'offload reads={r["offloaded_reads_per_batch"]:6.2f} hit={r["activation_hit_rate"]:.1%}')

if __name__ == "__main__":
    main()
