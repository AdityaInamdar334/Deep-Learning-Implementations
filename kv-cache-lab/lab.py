"""Reproducible KV cache correctness check and CPU decode microbenchmark."""
import os
# Set before numpy import to keep the small microbenchmark single-threaded.
for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[name] = "1"
import argparse
import csv
import json
import math
import platform
import time
from pathlib import Path
import numpy as np


def softmax(x, axis=-1):
    z = x - np.max(x, axis=axis, keepdims=True)
    e = np.exp(z)
    return e / np.sum(e, axis=axis, keepdims=True)


def uncached_last(prefix, wq, wk, wv):
    """Reproject all prefix tokens, dense causal attention, return the last row."""
    q, k, v = prefix @ wq, prefix @ wk, prefix @ wv
    scores = q @ k.T / math.sqrt(k.shape[-1])
    future = np.triu(np.ones(scores.shape, dtype=bool), k=1)
    scores[future] = -np.inf
    return (softmax(scores) @ v)[-1]


def correctness(seed=42, n=64, d=32):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n, d))
    wq, wk, wv = [rng.normal(size=(d, d)) / math.sqrt(d) for _ in range(3)]
    keys, values = np.empty_like(x), np.empty_like(x)
    errors = []
    for t in range(1, n + 1):
        h = x[t-1]
        keys[t-1] = h @ wk
        values[t-1] = h @ wv
        q = h @ wq
        y = softmax(q @ keys[:t].T / math.sqrt(d)) @ values[:t]
        expected = uncached_last(x[:t], wq, wk, wv)
        errors.append(float(np.max(np.abs(y - expected))))
    assert max(errors) < 1e-10
    dense = sum(t*t for t in range(1, n+1))
    cached = sum(range(1, n+1))
    return {"seed": seed, "tokens": n, "head_dim": d, "dtype": "float64",
            "max_abs_error": max(errors),
            "dense_query_key_dot_products": dense,
            "cached_query_key_dot_products": cached,
            "dot_product_ratio": dense/cached}


def kv_bytes(tokens, layers, kv_heads, head_dim, bytes_per_element, batch=1):
    return 2 * batch * tokens * layers * kv_heads * head_dim * bytes_per_element


def attention_step(q, k, v):
    """One synthetic query, contiguous K/V, one head. No cache allocation."""
    return softmax(k @ q / math.sqrt(k.shape[-1])) @ v


def bench(lengths, head_dim, repeats, inner, seed=42):
    rng = np.random.default_rng(seed)
    records = []
    for n in lengths:
        # The same Q, K, V are reused within a timed group; no allocations of K,V.
        q = rng.standard_normal(head_dim, dtype=np.float32)
        k = rng.standard_normal((n, head_dim), dtype=np.float32)
        v = rng.standard_normal((n, head_dim), dtype=np.float32)
        for _ in range(5):
            attention_step(q, k, v)
        samples = []
        for _ in range(repeats):
            start = time.perf_counter_ns()
            for _ in range(inner):
                result = attention_step(q, k, v)
            samples.append((time.perf_counter_ns() - start)/inner/1000.0)
        assert np.isfinite(result).all()
        records.append({"context_tokens": n, "kv_payload_bytes": k.nbytes+v.nbytes,
                        "median_us": float(np.median(samples)),
                        "p25_us": float(np.percentile(samples, 25)),
                        "p75_us": float(np.percentile(samples, 75)),
                        "group_mean_samples_us": samples})
    return records


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--lengths", nargs="+", type=int, default=[256,1024,4096,16384,32768,65536])
    p.add_argument("--head-dim", type=int, default=64)
    p.add_argument("--repeats", type=int, default=9)
    p.add_argument("--inner", type=int, default=20)
    p.add_argument("--out", type=Path, default=Path("results"))
    a = p.parse_args()
    if min(a.lengths) < 1 or min(a.head_dim, a.repeats, a.inner) < 1:
        p.error("positive lengths, dimension, repeats and inner required")
    a.out.mkdir(parents=True, exist_ok=True)
    cpu = platform.processor() or platform.machine()
    try:
        cpu = next(line.split(":",1)[1].strip() for line in Path("/proc/cpuinfo").read_text().splitlines() if line.startswith("model name"))
    except (OSError, StopIteration):
        pass
    results = {"environment": {"python": platform.python_version(), "numpy": np.__version__,
                              "os": platform.platform(), "cpu": cpu, "blas_threads_requested": 1,
                              "settings": {"head_dim":a.head_dim,"repeats":a.repeats,"inner":a.inner,"seed":42}},
               "correctness": correctness(), "decode_microbenchmark": bench(a.lengths, a.head_dim, a.repeats, a.inner),
               "qwen2_5_0_5b_analytical": [{"context_tokens":t,
                    "fp16_kv_bytes":kv_bytes(t,24,2,64,2),
                    "counterfactual_mha_fp16_bytes":kv_bytes(t,24,14,64,2)}
                    for t in (1024,4096,8192,16384,32768)]}
    (a.out/"results.json").write_text(json.dumps(results,indent=2)+"\n")
    with (a.out/"decode.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=["context_tokens","kv_payload_bytes","median_us","p25_us","p75_us"])
        w.writeheader()
        for row in results["decode_microbenchmark"]:
            w.writerow({k: row[k] for k in w.fieldnames})
    print(json.dumps(results,indent=2))


if __name__ == "__main__":
    main()
