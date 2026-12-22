"""Explore gradient accumulation with a scalar logistic regression model."""
import argparse
import math
import random


def sigmoid(z):
    if z >= 0:
        return 1 / (1 + math.exp(-z))
    e = math.exp(z)
    return e / (1 + e)


def mean_gradient(weights, examples):
    """Mean binary cross-entropy gradient, including the intercept feature."""
    if not examples:
        raise ValueError("A batch must contain examples")
    if any(len(x) != len(weights) for x, _ in examples):
        raise ValueError("Feature and weight dimensions differ")
    grad = [0.0] * len(weights)
    for x, y in examples:
        error = sigmoid(sum(w * v for w, v in zip(weights, x))) - y
        for i, value in enumerate(x):
            grad[i] += error * value
    return [v / len(examples) for v in grad]


def accumulated_gradient(weights, microbatches, weighted=True):
    batches = [batch for batch in microbatches if batch]
    if not batches:
        raise ValueError("At least one nonempty microbatch is required")
    gradients = [mean_gradient(weights, batch) for batch in batches]
    sizes = [len(batch) for batch in batches] if weighted else [1] * len(batches)
    return [sum(g[i] * n for g, n in zip(gradients, sizes)) / sum(sizes)
            for i in range(len(weights))]


def clip_norm(gradient, limit):
    if limit <= 0:
        raise ValueError("Clipping limit must be positive")
    norm = math.sqrt(sum(v * v for v in gradient))
    scale = min(1.0, limit / norm) if norm else 1.0
    return [v * scale for v in gradient]


def update(weights, gradient, learning_rate):
    if len(weights) != len(gradient):
        raise ValueError("Dimensions differ")
    return [w - learning_rate * g for w, g in zip(weights, gradient)]


def make_data(seed=7, count=37):
    rng = random.Random(seed)
    data = []
    for _ in range(count):
        x = [rng.gauss(0, 1), rng.gauss(0, 1), 1.0]
        p = sigmoid(2 * x[0] - x[1] + 0.3)
        data.append((x, int(rng.random() < p)))
    return data


def loss(weights, examples):
    def softplus(z):
        return max(z, 0) + math.log1p(math.exp(-abs(z)))
    return sum(softplus(sum(w * v for w, v in zip(weights, x))) -
               y * sum(w * v for w, v in zip(weights, x))
               for x, y in examples) / len(examples)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--microbatch", type=int, default=8)
    args = parser.parse_args()
    if args.microbatch < 1:
        parser.error("--microbatch must be positive")
    data = make_data()
    batches = [data[i:i + args.microbatch] for i in range(0, len(data), args.microbatch)]
    weights = [0.2, -0.1, 0.0]
    full = mean_gradient(weights, data)
    weighted = accumulated_gradient(weights, batches)
    naive = accumulated_gradient(weights, batches, weighted=False)
    distance = lambda a, b: max(abs(x - y) for x, y in zip(a, b))
    print("Microbatch sizes:", [len(b) for b in batches])
    print(f"Weighted gradient max error: {distance(full, weighted):.3g}")
    print(f"Equal-microbatch gradient max error: {distance(full, naive):.3g}")
    once = update(weights, clip_norm(weighted, 1.0), 0.1)
    sequential = weights
    for batch in batches:
        sequential = update(sequential, clip_norm(mean_gradient(sequential, batch), 1.0), 0.1)
    print(f"One accumulated update loss: {loss(once, data):.4f}")
    print(f"Per-microbatch updates loss: {loss(sequential, data):.4f}")


if __name__ == "__main__":
    main()
