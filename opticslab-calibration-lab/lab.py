"""Synthetic optical-transmission calibration; no LLM or physical instruments."""
from dataclasses import dataclass
import argparse, csv, math, random, statistics
from pathlib import Path

SIGMA = 0.02
BUDGET = 30
TOL = 0.03
MAX_HALF_WIDTH = 0.04

@dataclass(frozen=True)
class Report:
    estimate: float
    half_width: float
    reads: int

class Instrument:
    def __init__(self, seed):
        rng = random.Random(seed)
        self._truth = rng.uniform(0.20, 0.85)
        self._gain = rng.uniform(0.80, 1.20)
        self._offset = rng.uniform(-0.15, 0.15)
        self._streams = {k: random.Random(seed * 7919 + i * 104729 + 123)
                         for i, k in enumerate(("dark", "reference", "sample"))}
        self.reads = 0
    def measure(self, kind):
        if kind not in self._streams:
            raise ValueError("unknown measurement")
        if self.reads >= BUDGET:
            raise RuntimeError("budget exhausted")
        self.reads += 1
        level = {"dark":0.0, "reference":1.0, "sample":self._truth}[kind]
        return self._offset + self._gain * level + self._streams[kind].gauss(0, SIGMA)
    def mean(self, kind, n):
        return statistics.mean(self.measure(kind) for _ in range(n))

def blind(env):
    return Report(0.525, 0.04, env.reads)

def raw(env):
    s = env.mean("sample", 30)
    return Report(s, 1.96 * SIGMA / math.sqrt(30), env.reads)

def dark_only(env):
    d, s = env.mean("dark", 15), env.mean("sample", 15)
    return Report(s-d, 1.96 * SIGMA * math.sqrt(2/15), env.reads)

def calibrated(env, optimistic=False):
    d, r, s = (env.mean(k, 10) for k in ("dark","reference","sample"))
    gain = r-d
    if gain <= 0:
        return Report(float("nan"), float("inf"), env.reads)
    t = (s-d)/gain
    # Independent mean readings, known Gaussian detector noise.
    # Delta method for t=(s-d)/(r-d): derivatives 1/g, -t/g, (t-1)/g.
    se = SIGMA / math.sqrt(10) / gain * math.sqrt(1 + t*t + (t-1)**2)
    width = 0.002 if optimistic else 1.96 * se
    return Report(t, width, env.reads)

POLICIES = {"blind":blind, "raw":raw, "dark_only":dark_only,
            "calibrated":calibrated,
            "overconfident_calibrated":lambda e: calibrated(e, optimistic=True)}

def grade(report, truth):
    error = abs(report.estimate - truth)
    accurate = error <= TOL
    covered = error <= report.half_width
    precise = 0 <= report.half_width <= MAX_HALF_WIDTH
    budget_ok = 0 <= report.reads <= BUDGET
    return dict(error=error, accurate=accurate, covered=covered,
                precise=precise, passed=accurate and covered and precise and budget_ok)

def run(n=1000, start=10000):
    rows=[]
    for name, policy in POLICIES.items():
        trials=[]
        for seed in range(start, start+n):
            env=Instrument(seed)
            rep=policy(env)
            score=grade(rep, env._truth) # Only the scorer accesses the hidden value.
            trials.append((rep,score))
        rows.append(dict(policy=name, n=n,
            mean_abs_error=statistics.mean(g["error"] for _,g in trials),
            accurate_pct=100*statistics.mean(g["accurate"] for _,g in trials),
            coverage_pct=100*statistics.mean(g["covered"] for _,g in trials),
            pass_pct=100*statistics.mean(g["passed"] for _,g in trials),
            mean_half_width=statistics.mean(r.half_width for r,_ in trials),
            mean_reads=statistics.mean(r.reads for r,_ in trials)))
    return rows

def main():
    p=argparse.ArgumentParser(); p.add_argument("--n", type=int, default=1000)
    p.add_argument("--start",type=int,default=10000)
    p.add_argument("--out",default="results/summary.csv")
    a=p.parse_args()
    if a.n<1: p.error("--n must be positive")
    rows=run(a.n,a.start)
    dst=Path(a.out); dst.parent.mkdir(parents=True,exist_ok=True)
    with dst.open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    for r in rows:
        print(f'{r["policy"]:26} MAE={r["mean_abs_error"]:.4f} accuracy={r["accurate_pct"]:5.1f}% coverage={r["coverage_pct"]:5.1f}% pass={r["pass_pct"]:5.1f}%')

if __name__ == "__main__": main()
