"""Synthetic query-dependent additive attention bias, CPU/NumPy only."""
import argparse
import csv
import json
import platform
from pathlib import Path
import numpy as np

KINDS = ("local", "remote")
LENGTHS = (128, 512, 2048, 8192)
GRID = np.linspace(0, 1.5, 151)
FIXED = 0.08

def make_queries(length, n, kind, seed):
    """Distance zero is most recent. Content scores are deliberately engineered."""
    rng = np.random.default_rng(seed)
    scores = rng.uniform(-1.0, 1.0, (n, length))
    if kind == "local":
        target = np.ones(n, dtype=int)
        # Repeated near-matches; recency distinguishes the correct one.
        positions = np.arange(6, length, 7)
        scores[:, positions] = rng.uniform(2.6, 3.0, (n, len(positions)))
        scores[np.arange(n), target] = 2.5
    elif kind == "remote":
        target = rng.integers(length//2, length, n)
        scores[np.arange(n), target] = 5.0
    else:
        raise ValueError(kind)
    return scores, target

def metrics(scores, targets, alpha):
    if alpha < 0:
        raise ValueError("Decay must be non-negative")
    distance = np.arange(scores.shape[1], dtype=float)
    z = scores - alpha * distance
    a = z - z.max(axis=1, keepdims=True)
    lognorm = np.log(np.exp(a).sum(axis=1))
    logp = a[np.arange(len(targets)), targets] - lognorm
    return {"accuracy": float((z.argmax(axis=1)==targets).mean()),
            "target_mass": float(np.exp(logp).mean()),
            "nll": float(-logp.mean())}

def fit():
    data = {kind: make_queries(128, 256, kind, 100+i) for i,kind in enumerate(KINDS)}
    losses = {kind: np.array([metrics(*data[kind], float(a))["nll"] for a in GRID]) for kind in KINDS}
    shared_alpha = float(GRID[np.argmin((losses["local"]+losses["remote"])/2)])
    # With one-hot query features, a ReLU linear controller can represent both
    # fitted nonnegative slopes. Here we grid-search the two coefficients.
    controller = {kind: float(GRID[np.argmin(losses[kind])]) for kind in KINDS}
    return shared_alpha, controller

def run(out):
    out.mkdir(parents=True, exist_ok=True)
    shared, controller = fit()
    rows=[]
    for length in LENGTHS:
        for i,kind in enumerate(KINDS):
            data = make_queries(length, 200, kind, 9000+length+i)
            for model,alpha in (("nope",0.0),("fixed",FIXED),("fit_shared",shared),("fit_query",controller[kind])):
                rows.append(dict(length=length,kind=kind,model=model,alpha=alpha,**metrics(*data,alpha)))
    with (out/"results.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    metadata={"train_length":128,"train_per_type":256,"test_per_type_length":200,
              "fixed_alpha":FIXED,"shared_alpha":shared,"controller":controller,
              "grid_min":0.0,"grid_max":1.5,"grid_step":0.01,
              "python":platform.python_version(),"numpy":np.__version__}
    (out/"metadata.json").write_text(json.dumps(metadata,indent=2)+"\n")
    print(json.dumps(metadata,indent=2))
    for r in rows:
        print(r["length"],r["kind"],r["model"],f'{r["accuracy"]:.3f}',f'{r["target_mass"]:.6g}',f'{r["nll"]:.3f}')
    return rows, metadata

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",default="results")
    run(Path(p.parse_args().out))
