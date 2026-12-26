"""Summarize completed real runs; matched final comparisons by seed/task ID."""
import argparse, csv, json, random, statistics, math
from collections import defaultdict
from pathlib import Path
def load(root):
    results={}
    for m in root.glob("*/metadata.json"):
        meta=json.loads(m.read_text())
        with (m.parent/"per_task.csv").open() as f: rows=list(csv.DictReader(f))
        key=(meta["model"],meta["args"]["seed"],meta["arm"])
        if key in results:raise ValueError(f"duplicate run {key}")
        results[key]=(meta,rows)
    return results
def percent(x):return round(100*x,2)
def ci(deltas,seed=123,n=3000):
    if not deltas:return None,None
    rng=random.Random(seed)
    draws=sorted(statistics.mean(rng.choices(deltas,k=len(deltas))) for _ in range(n))
    return percent(draws[int(.025*n)]),percent(draws[int(.975*n)])
def main():
    p=argparse.ArgumentParser()
    p.add_argument("root",nargs="?",default="results")
    a=p.parse_args();root=Path(a.root); runs=load(root)
    if not runs:raise SystemExit("No completed model runs found. Run run.py first.")
    summary=[]
    for (model,seed,arm),(meta,rows) in sorted(runs.items()):
        groups=defaultdict(list)
        for r in rows:
            if r["stage"]=="eval":groups[(int(r["step"]),r["split"])].append(r)
        base=runs.get((model,seed,"frozen"))
        for (step,split),rs in sorted(groups.items()):
            n=len(rs);acc=statistics.mean(int(x["success"]) for x in rs)
            delta=low=high=None
            if base:
                # Same fixed holdout, frozen step zero. Match IDs strictly.
                b={v["task_id"]:int(v["success"]) for v in base[1] if v["stage"]=="eval" and v["step"]=="0" and v["split"]==split}
                ids={v["task_id"] for v in rs}
                if ids!=set(b) or n!=len(ids):raise ValueError("unmatched task IDs")
                diffs=[int(v["success"])-b[v["task_id"]] for v in rs]
                delta=percent(statistics.mean(diffs));low,high=ci(diffs)
            times=sorted(float(x["seconds"]) for x in rs)
            summary.append(dict(model=model,seed=seed,arm=arm,step=step,split=split,n=n,
                success_pct=percent(acc),first_success_pct=percent(statistics.mean(int(x["first_success"]) for x in rs)),
                overcall_pct=percent(statistics.mean(int(x["overcall"]) for x in rs)) if split=="abstain" else "",
                delta_pp=delta,ci95_low_pp=low,ci95_high_pp=high,p50_seconds=round(statistics.median(times),3),
                p95_seconds=round(times[math.ceil(.95*n)-1],3),
                prompt_tokens=sum(int(x["prompt_tokens"]) for x in rs),
                generated_tokens=sum(int(x["generated_tokens"]) for x in rs),
                peak_allocated_mib=meta["peak_allocated_mib"]))
    with (root/"summary.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=summary[0].keys());w.writeheader();w.writerows(summary)
    print("Final held-out results (paired intervals exploratory; no multiple-testing correction)")
    for r in summary:
        if r["step"]==runs[(r["model"],r["seed"],r["arm"])][0]["args"]["practice"]:
            print(r["model"],r["arm"],r["seed"],r["split"],r["success_pct"],"delta",r["delta_pp"])
if __name__=="__main__":main()
