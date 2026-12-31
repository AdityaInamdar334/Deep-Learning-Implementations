"""A deterministic analytical model, not a GPU benchmark."""
import argparse
import csv
import json
import random
from pathlib import Path

def trace(seed=42, steps=240):
    rng = random.Random(seed)
    for i in range(steps):
        busy = (i // 30) % 2 == 1
        prefill = i % 12 == 0
        yield dict(step=i, phase="busy" if busy else "light",
                   kv=rng.uniform(2.5, 4.4) if busy else rng.uniform(.4, 1.2),
                   activation=1.3 if prefill else .3,
                   compute_ms=80 if prefill else 30)

def simulate(rows, budget=8., weight=15.3, overhead=.6, bandwidth=12.):
    if bandwidth <= 0 or weight < 0 or not rows:
        raise ValueError("positive bandwidth and nonempty trace required")
    available = [budget-overhead-r["kv"]-r["activation"] for r in rows]
    if min(available) < 0:
        raise ValueError("KV and activations alone exceed budget")
    fixed = min(weight, min(available))
    out = []
    previous = None
    for r, free in zip(rows,available):
        adaptive = min(weight, free)
        # Charge persistent weight promotion separately from streamed weights.
        promotion = 0 if previous is None else max(0, adaptive-previous)
        previous = adaptive
        static_bytes = weight-fixed
        adaptive_bytes = weight-adaptive+promotion
        out.append(dict(**r, fixed_resident=fixed, adaptive_resident=adaptive,
            fixed_idle=free-fixed, adaptive_idle=free-adaptive,
            promotion=promotion, static_transfer=static_bytes, adaptive_transfer=adaptive_bytes,
            static_ms=r["compute_ms"]+1000*static_bytes/bandwidth,
            adaptive_ms=r["compute_ms"]+1000*adaptive_bytes/bandwidth))
    return out

def summarize(rows):
    def calc(group):
        a=sum(r["adaptive_transfer"] for r in group)
        s=sum(r["static_transfer"] for r in group)
        t=sum(r["static_ms"] for r in group)
        u=sum(r["adaptive_ms"] for r in group)
        return dict(steps=len(group), static_GiB=s, adaptive_GiB=a,
                    transfer_reduction_pct=100*(1-a/s) if s else 0,
                    static_model_seconds=t/1000, adaptive_model_seconds=u/1000,
                    modeled_ratio=t/u if u else 1)
    return dict(all=calc(rows), light=calc([r for r in rows if r["phase"]=="light"]),
                busy=calc([r for r in rows if r["phase"]=="busy"]))

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed",type=int,default=42)
    p.add_argument("--budget",type=float,default=8.)
    p.add_argument("--weights",type=float,default=15.3)
    p.add_argument("--overhead",type=float,default=.6)
    p.add_argument("--bandwidth",type=float,default=12.)
    p.add_argument("--out",type=Path,default=Path("results"))
    args=p.parse_args()
    rows=simulate(list(trace(args.seed)),args.budget,args.weights,args.overhead,args.bandwidth)
    report={"assumptions":vars(args)|{"out":str(args.out)}, "results":summarize(rows)}
    args.out.mkdir(parents=True,exist_ok=True)
    with (args.out/"trace.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    (args.out/"summary.json").write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps(report,indent=2))
if __name__=="__main__":
    main()
