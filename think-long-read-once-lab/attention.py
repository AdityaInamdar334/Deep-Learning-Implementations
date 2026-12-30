"""Synthetic attention demonstrations. No trained model or real KV cache."""
import csv
from pathlib import Path
import numpy as np

def softmax(logits, beta=1.0):
    x = np.asarray(logits, dtype=np.float64) * beta
    e = np.exp(x - x.max(axis=-1, keepdims=True))
    return e / e.sum(axis=-1, keepdims=True)

def fixed_length(n_competitors, total=1024, target=4.0, distractor=0.0, filler=-12.0, beta=1.0):
    if not 0 <= n_competitors < total:
        raise ValueError("competitors must fit within total")
    logits = np.full(total, filler)
    logits[0] = target
    logits[1:1+n_competitors] = distractor
    return float(softmax(logits, beta)[0])

def random_sweep(seed=42, trials=3000, total=1024):
    # Same randomized competitors across candidate-count conditions.
    rng = np.random.default_rng(seed)
    pool = rng.normal(0, 1, (trials, total-1))
    for n in (4, 16, 64, 256, 1023):
        logits = np.full((trials, total), -12.0)
        logits[:, 0] = 4.0
        logits[:, 1:n+1] = pool[:, :n]
        weights = softmax(logits)
        yield {"competitors": n, "positions": total, "trials": trials,
               "target_mass_mean": float(weights[:, 0].mean()),
               "target_top1_rate": float((logits.argmax(axis=1)==0).mean()),
               "deterministic_mass": fixed_length(n, total)}

def sharpening():
    # One stronger competitor and 63 weak ones, and a positive-margin control.
    for beta in (0.25, 0.5, 1, 2, 4, 8):
        for rival in (3, 5):
            logits = [4.0, rival] + [0.0] * 63
            w = softmax(logits, beta)
            yield {"beta": beta, "target_logit": 4, "rival_logit": rival,
                   "target_mass": float(w[0]), "rival_mass": float(w[1])}

def alignment():
    # Constructed 2D example: updating one side hurts, both restore alignment.
    q = np.array([1., 0.]); k = np.array([1., 0.])
    q_new = np.array([0., 2.]); k_new = np.array([0., 2.])
    return [{"case": name, "dot_product": float(a @ b)} for name,a,b in
            [("initial",q,k),("key_only",q,k_new),("query_only",q_new,k),
             ("joint",q_new,k_new)]]

def write_csv(path, rows):
    rows=list(rows)
    with path.open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)
    return rows

def main():
    out=Path("results");out.mkdir(exist_ok=True)
    for name,rows in [("candidate_sweep",random_sweep()),("sharpening",sharpening()),("alignment",alignment())]:
        rows=write_csv(out/(name+".csv"),rows)
        print(name)
        for row in rows: print(row)

if __name__=="__main__":
    main()
