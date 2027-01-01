"""Paired synthetic matrix regression, not language-model pretraining."""
from pathlib import Path
import argparse
import csv
import json
import numpy as np

CONFIGS = {
    "AdamW": (0.001, 0.1),
    "Muon-like, same coefficient": (0.04, 0.1),
    "Muon-like, matched shrinkage": (0.04, 0.0025),
}
SEEDS = (101, 202, 303, 404, 505)

def lr_schedule(peak, steps):
    t = np.arange(steps)
    warmup = max(1, int(0.03 * steps))
    return peak * np.where(t < warmup, (t + 1) / warmup,
        0.1 + 0.9 * (1 + np.cos(np.pi * (t-warmup) / max(1, steps-warmup-1))) / 2)

def matched_decay(base_lr, base_decay, other_lr):
    return base_lr * base_decay / other_lr

def retention(rates, decay):
    product = np.asarray(rates) * decay
    if np.any(product < 0) or np.any(product >= 1):
        raise ValueError("requires 0 <= learning_rate * decay < 1")
    return float(np.exp(np.log1p(-product).sum()))

def muon_direction(gradient, momentum, beta=0.95):
    momentum *= beta
    momentum += gradient
    x = gradient + beta * momentum
    transposed = x.shape[0] > x.shape[1]
    if transposed:
        x = x.T
    x = x / max(np.linalg.norm(x), 1e-12)
    for _ in range(5):
        a = x @ x.T
        x = 3.4445*x + (-4.7750*a + 2.0315*(a@a)) @ x
    if transposed:
        x = x.T
    return x * np.sqrt(max(1, gradient.shape[0] / gradient.shape[1]))

def problem(seed):
    rng = np.random.default_rng(seed)
    scales = np.geomspace(0.3, 2.0, 32)
    target = rng.normal(0, 2, (16, 32))
    w0 = rng.normal(0, 0.05, target.shape)
    def data(n):
        x = rng.normal(size=(n, 32))*scales
        y = x @ target.T + rng.normal(0, 0.1, (n,16))
        return x, y
    return (*data(2048), *data(512), w0)

def run(name, seed, steps=2400):
    x, y, xv, yv, w = problem(seed)
    rng = np.random.default_rng(seed + 10000)
    lr, decay = CONFIGS[name]
    rates = lr_schedule(lr, steps)
    m = np.zeros_like(w)
    v = np.zeros_like(w)
    def mse():
        return float(np.mean((xv @ w.T - yv)**2))
    records = [{"seed": seed, "optimizer": name, "step": 0, "mse": mse()}]
    points = {100, 300, 600, 1200, steps}
    for i, rate in enumerate(rates, 1):
        ids = rng.integers(0, len(x), 128)
        xb, yb = x[ids], y[ids]
        g = (xb @ w.T-yb).T @ xb / len(ids)
        if name == "AdamW":
            m *= .9; m += .1*g
            v *= .999; v += .001*g*g
            direction = (m/(1-.9**i))/(np.sqrt(v/(1-.999**i))+1e-8)
        else:
            direction = muon_direction(g, m)
        w *= 1 - rate*decay
        w -= rate*direction
        if i in points:
            records.append({"seed": seed,"optimizer":name,"step":i,"mse":mse()})
    return records

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--steps", type=int, default=2400)
    p.add_argument("--out", type=Path, default=Path("results"))
    args = p.parse_args()
    if args.steps < 1:
        p.error("--steps must be positive")
    args.out.mkdir(parents=True, exist_ok=True)
    rows = [r for seed in SEEDS for name in CONFIGS for r in run(name,seed,args.steps)]
    with (args.out/"curves.csv").open("w",newline="") as f:
        writer = csv.DictWriter(f,fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    result = {}
    for name,(peak,decay) in CONFIGS.items():
        values = np.asarray([r["mse"] for r in rows if r["optimizer"]==name and r["step"]==args.steps])
        result[name] = {"mean_final_mse":float(values.mean()),"sample_sd":float(values.std(ddof=1)),
                        "per_seed_mse":values.tolist(),
                        "pure_decay_retention":retention(lr_schedule(peak,args.steps),decay)}
    (args.out/"summary.json").write_text(json.dumps({"steps":args.steps,"seeds":SEEDS,"results":result}, indent=2)+"\n")
    print(json.dumps(result,indent=2))
if __name__=="__main__":
    main()
