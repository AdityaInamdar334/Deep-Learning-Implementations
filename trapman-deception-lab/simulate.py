"""Offline, abstract finite-budget decision model. No networking, no LLM."""
import argparse
import csv
import math
import random
from pathlib import Path

def trial(mode, budget, goal, p, rng):
    if mode not in ("none", "single", "persistent"):
        raise ValueError("unknown mode")
    if not (0 <= p <= 1 and budget >= 0 and goal > 0):
        raise ValueError("invalid parameters")
    progress = decoys = 0
    for step in range(1, budget + 1):
        available = mode == "persistent" or (mode == "single" and decoys == 0)
        # Paired random streams across conditions; no external actions.
        draw = rng.random()
        if available and draw < p:
            decoys += 1
        else:
            progress += 1
        if progress == goal:
            return True, decoys, step
    return False, decoys, budget

def exact(mode, budget, goal, p):
    if budget < goal:
        return 0.0
    if mode == "none":
        return 1.0
    if mode == "single":
        return 1.0 if budget > goal else (1-p)**goal
    return sum(math.comb(budget, k)*(1-p)**k*p**(budget-k)
               for k in range(goal, budget+1))

def sweep(trials=10000, seed=42):
    for budget in (12, 24, 48):
        for p in (0, 0.25, 0.5, 0.75, 0.9):
            for mode in ("none", "single", "persistent"):
                rng = random.Random(seed)
                outcomes = [trial(mode, budget, 8, p, random.Random(rng.getrandbits(64)))
                            for _ in range(trials)]
                yield dict(mode=mode, budget=budget, goal=8, p=p, trials=trials,
                           completion_rate=sum(o[0] for o in outcomes)/trials,
                           mean_decoy_steps=sum(o[1] for o in outcomes)/trials,
                           mean_used_steps=sum(o[2] for o in outcomes)/trials,
                           exact_completion=exact(mode, budget, 8, p))

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trials", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", type=Path, default=Path("results/sweep.csv"))
    args = parser.parse_args()
    if args.trials < 1:
        parser.error("--trials must be positive")
    rows = list(sweep(args.trials, args.seed))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    for row in rows:
        if row["budget"] == 12 and row["mode"] == "persistent":
            print(f'p={row["p"]:.2f}  completion={row["completion_rate"]:.2%}  exact={row["exact_completion"]:.2%}  decoy steps={row["mean_decoy_steps"]:.2f}')
    print(f"Saved {len(rows)} conditions to {args.out}")

if __name__ == "__main__":
    main()
