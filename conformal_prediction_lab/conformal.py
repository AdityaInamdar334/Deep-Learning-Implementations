"""Split conformal prediction with held-out calibration and a shift experiment."""
import argparse
import math
import random


def conformal_quantile(scores, alpha):
    """Finite-sample upper order statistic; infinity if calibration is too small."""
    if not 0 < alpha < 1:
        raise ValueError("alpha must lie strictly between zero and one")
    if not scores or any(not math.isfinite(s) for s in scores):
        raise ValueError("Calibration scores must be nonempty and finite")
    k = math.ceil((len(scores) + 1) * (1 - alpha))
    return math.inf if k > len(scores) else sorted(scores)[k - 1]


def fit_line(data):
    """Ordinary least squares with an intercept."""
    if len(data) < 2:
        raise ValueError("At least two training examples are required")
    mx = sum(x for x, _ in data) / len(data)
    my = sum(y for _, y in data) / len(data)
    denom = sum((x-mx)**2 for x, _ in data)
    if denom == 0:
        raise ValueError("Training inputs must vary")
    slope = sum((x-mx)*(y-my) for x, y in data) / denom
    return slope, my - slope * mx


def interval(model, x, q):
    slope, intercept = model
    center = slope * x + intercept
    return center - q, center + q


def classification_set(probabilities, q):
    """Labels whose nonconformity score 1-p is at most q."""
    if not probabilities or any(p < 0 or p > 1 for p in probabilities):
        raise ValueError("Probabilities must be in [0, 1]")
    if not math.isclose(sum(probabilities), 1.0, abs_tol=1e-8):
        raise ValueError("Probabilities must sum to one")
    return [i for i, p in enumerate(probabilities) if 1 - p <= q]


def sample(rng, n, noise_scale=1.0):
    rows = []
    for _ in range(n):
        x = rng.uniform(-2, 2)
        noise = rng.gauss(0, noise_scale * (0.2 + 0.4 * abs(x)))
        rows.append((x, 1.5 * x + 0.5 + noise))
    return rows


def coverage(model, q, data):
    if not data:
        raise ValueError("Evaluation data must be nonempty")
    hits = 0
    for x, y in data:
        lo, hi = interval(model, x, q)
        hits += lo <= y <= hi
    return hits / len(data)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--alpha", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=19)
    args = parser.parse_args()
    rng = random.Random(args.seed)
    train, calibration = sample(rng, 300), sample(rng, 300)
    test, shifted = sample(rng, 3000), sample(rng, 3000, noise_scale=2)
    model = fit_line(train)
    a, b = model
    q = conformal_quantile([abs(y - (a*x+b)) for x, y in calibration], args.alpha)
    print(f"Target marginal coverage: {1-args.alpha:.1%}")
    print(f"Calibration radius: {q:.3f}; interval width: {2*q:.3f}")
    for name, rows in [("Exchangeable test", test), ("Noise-shifted test", shifted)]:
        low = [(x, y) for x, y in rows if abs(x) < 1]
        high = [(x, y) for x, y in rows if abs(x) >= 1]
        print(f"{name}: coverage {coverage(model, q, rows):.1%}; "
              f"|x|<1 {coverage(model, q, low):.1%}; |x|>=1 {coverage(model, q, high):.1%}")


if __name__ == "__main__":
    main()
