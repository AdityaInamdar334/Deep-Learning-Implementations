"""CPU teaching experiment for shared int4 codes. Not KVBits or an LLM benchmark."""
import argparse
import json
import math
from pathlib import Path
import numpy as np

def kv_bytes_per_token(layers, kv_heads, head_dim, bytes_per_value=2):
    return 2 * layers * kv_heads * head_dim * bytes_per_value

def hybrid_cache_bytes(tokens, base_bytes, code_bytes=2048, exact=132):
    n_exact = min(tokens, exact)
    return n_exact * base_bytes + (tokens - n_exact) * code_bytes

def pack_nibbles(codes):
    """Pack integers 0..15, preserving coordinate order."""
    codes = np.asarray(codes)
    if codes.ndim != 2 or codes.shape[1] % 2 or codes.dtype.kind not in "iu" or np.any(codes < 0) or np.any(codes > 15):
        raise ValueError("Expected integer [tokens, even width] in 0..15")
    codes = codes.astype(np.uint8)
    return codes[:, 0::2] | (codes[:, 1::2] << 4)

def unpack_slice(packed, indices):
    """Select and unpack only the requested 4-bit code coordinates."""
    indices = np.asarray(indices, dtype=np.int64)
    if np.any(indices < 0) or np.any(indices >= 2 * packed.shape[1]):
        raise ValueError("Index out of range")
    return ((packed[:, indices // 2] >> (4 * (indices % 2))) & 15).astype(np.uint8)

def cyclic_indices(layer, layers, width=128, global_width=8, local_width=40):
    if not 0 <= layer < layers or not 0 < local_width <= width - global_width:
        raise ValueError("Invalid sector")
    ring = width - global_width
    # Teaching version: no GPU alignment or fused tile constraints.
    start = round(layer * ring / layers)
    return np.concatenate((np.arange(global_width), global_width + (start + np.arange(local_width)) % ring))

def softmax(x):
    exp = np.exp(x - x.max())
    return exp / exp.sum()

def compute_attention(packed, indices, q, dk, dv, k_exact, v_exact):
    """Both paths use the same decoded approximation and the same exact buffer."""
    z = (2.0 * unpack_slice(packed, indices).astype(np.float64) - 15.0) / 8.0
    scale = math.sqrt(q.size)
    # Explicitly reconstruct approximate K,V per token.
    k_hat = z @ dk
    v_hat = z @ dv
    scores_ref = np.concatenate((k_hat @ q, k_exact @ q)) / scale
    p_ref = softmax(scores_ref)
    y_ref = p_ref @ np.concatenate((v_hat, v_exact))

    # Move the linear decode to the query and to the final weighted sum.
    # No per-token K,V arrays in this path.
    scores_direct = np.concatenate((z @ (dk @ q), k_exact @ q)) / scale
    p_direct = softmax(scores_direct)
    n = len(z)
    y_direct = (p_direct[:n] @ z) @ dv + p_direct[n:] @ v_exact
    return {
        "logit_max_abs_error": float(np.max(np.abs(scores_ref - scores_direct))),
        "output_max_abs_error": float(np.max(np.abs(y_ref - y_direct))),
        "output_relative_l2_error": float(np.linalg.norm(y_ref-y_direct) / max(np.linalg.norm(y_ref), 1e-15)),
    }

def identity_experiment(seed=42, tokens=4096, layers=8):
    rng = np.random.default_rng(seed)
    width, d = 128, 32
    codes = rng.integers(0, 16, size=(tokens, width), dtype=np.uint8)
    packed = pack_nibbles(codes)
    max_errors = []
    for layer in range(layers):
        ix = cyclic_indices(layer, layers, width)
        assert np.array_equal(unpack_slice(packed, ix), codes[:, ix])
        dk = rng.standard_normal((len(ix), d)) / math.sqrt(len(ix))
        dv = rng.standard_normal((len(ix), d)) / math.sqrt(len(ix))
        q = rng.standard_normal(d)
        k_exact = rng.standard_normal((16, d))
        v_exact = rng.standard_normal((16, d))
        max_errors.append(compute_attention(packed, ix, q, dk, dv, k_exact, v_exact))
    return {"seed":seed, "tokens":tokens, "layers":layers,
            "packed_bytes":packed.nbytes, "raw_uint8_bytes":codes.nbytes,
            **{k:max(row[k] for row in max_errors) for k in max_errors[0]}}

def pca_experiment(seed=42):
    """Optional demonstration of why compressibility depends on redundancy."""
    rng = np.random.default_rng(seed)
    width, rank = 256, 16
    # Correlated observations depend on a shared rank-16 latent plus noise.
    mixing = rng.standard_normal((rank, width)) / math.sqrt(rank)
    result = {}
    for label in ("correlated", "independent"):
        def sample(n):
            if label == "correlated":
                return rng.standard_normal((n, rank)) @ mixing + 0.03 * rng.standard_normal((n,width))
            return rng.standard_normal((n,width))
        train, test = sample(1000), sample(512)
        mean = train.mean(axis=0)
        x = train - mean
        _, vec = np.linalg.eigh(x.T @ x / len(x))
        basis = vec[:, -rank:]
        train_code = x @ basis
        test_code = (test - mean) @ basis
        # Simple per-coordinate symmetric quantization, NOT KVBits' trained codec.
        scale = np.maximum(np.max(np.abs(train_code),axis=0) / 7, 1e-12)
        levels = np.clip(np.rint(test_code/scale), -7, 7)
        zhat = levels * scale
        rec_float = test_code @ basis.T + mean
        rec_int4 = zhat @ basis.T + mean
        norm = np.linalg.norm(test - mean)
        result[label] = {"pca_relative_error":float(np.linalg.norm(test-rec_float)/norm),
                         "pca_int4_relative_error":float(np.linalg.norm(test-rec_int4)/norm)}
    return result

def capacity():
    out = {}
    for name,layers in [("Qwen3-0.6B",28), ("Qwen3-4B",36), ("Llama-3.1-8B-Instruct",32)]:
        base=kv_bytes_per_token(layers,8,128)
        exact=32000*base
        hybrid=hybrid_cache_bytes(32000,base)
        out[name]={"bf16_bytes_per_token":base,"packed_bytes_per_old_token":2048,
                   "raw_compression":base/2048,"full_bf16_32k_bytes":exact,
                   "hybrid_32k_bytes":hybrid,"hybrid_compression":exact/hybrid,
                   "bf16_layer_read_bytes":2*8*128*2,
                   "sector_two_pass_read_bytes":2*(1536//2)}
    return out

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--tokens",type=int,default=4096)
    p.add_argument("--out",type=Path,default=Path("results"))
    a=p.parse_args()
    if a.tokens <= 0: p.error("--tokens must be positive")
    rows=[identity_experiment(seed,a.tokens) for seed in (42,43,44)]
    pca=[{"seed":s,**pca_experiment(s)} for s in (42,43,44)]
    summary={"identity":rows, "pca":pca,"capacity":capacity()}
    a.out.mkdir(parents=True,exist_ok=True)
    (a.out/"summary.json").write_text(json.dumps(summary,indent=2)+"\n")
    print(json.dumps(summary,indent=2))

if __name__=="__main__":
    main()
